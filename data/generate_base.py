from argparse import ArgumentParser
import json
import os

import cv2
import numpy as np
import torch
import torch.utils.data
from PIL import Image
from tqdm import tqdm

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points

from stp3.datas.reducedNuscenesData import FuturePredictionDataset
from stp3.trainer import TrainingModule

# nuScenes lidarseg classes kept when picking a point on an object:
# 14-23 are the vehicle classes (bicycle, bus, car, construction vehicle,
# emergency vehicles, motorcycle, trailer, truck). Same list as Click2Chat.
LABELS_ALLOWED = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]

CAM_NAMES = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
CALIBRATION_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


def init_sam(checkpoint, model_type="vit_h", device="cuda:0"):
    from segment_anything import sam_model_registry, SamPredictor

    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to(device=device)
    return SamPredictor(sam)


def find_bounding_box(image):
    foreground_pixels = np.array(np.where(np.any(image != 0, axis=2)))
    min_y, min_x = np.min(foreground_pixels, axis=1)
    max_y, max_x = np.max(foreground_pixels, axis=1)
    return min_y, min_x, max_y, max_x


def find_bounding_box_masks(image):
    foreground_pixels = np.array(np.where(image != 0))
    min_y, min_x = np.min(foreground_pixels, axis=1)
    max_y, max_x = np.max(foreground_pixels, axis=1)
    return min_y, min_x, max_y, max_x


def crop_around_bounding_box(image, masks, get_black=False):
    if get_black:
        min_y, min_x, max_y, max_x = find_bounding_box(masks)
    else:
        min_y, min_x, max_y, max_x = find_bounding_box_masks(masks)
    return image[min_y:max_y + 1, min_x:max_x + 1, :]


def get_image_projection(cam_imgs, arr, calibration_data):
    """Project lidar point(s) `arr` into the first camera that sees them.

    Returns (cam_img, points, matched_cam); matched_cam is None when no camera sees the point.
    """
    min_dist = 1.0
    for cam_ind, cam_key in enumerate(CAM_NAMES):
        ppc = LidarPointCloud(np.copy(arr).T)
        ppc.translate(np.array(calibration_data[cam_key]['translation']))
        ppc.rotate(np.array(calibration_data[cam_key]['rotation']))
        depths = ppc.points[2, :]
        points = view_points(ppc.points[:3, :], np.array(calibration_data[cam_key]['camera_intrinsic']), normalize=True)

        mask = depths > min_dist
        mask &= (points[0, :] > 1) & (points[0, :] < 1600 - 1)
        mask &= (points[1, :] > 1) & (points[1, :] < 900 - 1)

        if mask.sum() > 0:
            return cam_imgs[cam_ind], points[:, mask], cam_key
    return None, None, None


def extract_mask(predictor, cam_img, points):
    """Segment the object under `points` with SAM and crop the camera image around it."""
    predictor.set_image(cam_img)
    input_point = np.array(points.astype(np.int32).T[:, :2])
    input_label = np.ones(len(points[0]), dtype=int)
    masks, scores, logits = predictor.predict(point_coords=input_point, point_labels=input_label, multimask_output=True)
    img_cropped = crop_around_bounding_box(np.copy(cam_img), masks[-1])
    return img_cropped, masks


def tensors_to_lists(ann):
    for key in ann.keys():
        if isinstance(ann[key], torch.Tensor):
            ann[key] = ann[key].tolist()
            continue
        for itemind, item in enumerate(ann[key]):
            if isinstance(item, torch.Tensor):
                ann[key][itemind] = item.tolist()
            elif isinstance(item, list):
                for listind in range(len(item)):
                    if isinstance(item[listind], torch.Tensor):
                        ann[key][itemind][listind] = item[listind].tolist()
    return ann


def generate(args):
    device = torch.device(args.device)
    predictor = init_sam(args.sam_checkpoint, device=args.sam_device)
    print("Initialized SAM")
    calibration_data = json.load(open(CALIBRATION_PATH))

    trainer = TrainingModule.load_from_checkpoint(args.checkpoint, strict=True)
    trainer.cfg.INSTANCE_FLOW.ENABLED = True
    trainer.cfg.INSTANCE_SEG.ENABLED = True
    print(f'Loaded weights from \n {args.checkpoint}')
    trainer.eval()
    trainer.to(device)
    model = trainer.model

    cfg = model.cfg
    cfg.GPUS = "[0]"
    cfg.BATCHSIZE = 1
    cfg.LIFT.GT_DEPTH = False
    cfg.DATASET.DATAROOT = args.data_path
    cfg.DATASET.MAP_FOLDER = args.data_path
    cfg.DEBUG = True

    nusc = NuScenes(version='v1.0-trainval', dataroot=args.data_path, verbose=False)
    valdata = FuturePredictionDataset(nusc, 0, cfg)
    valloader = torch.utils.data.DataLoader(
        valdata, batch_size=cfg.BATCHSIZE, shuffle=False, num_workers=0, pin_memory=True, drop_last=False
    )

    is_pred = args.bev == "pred"
    crop_suffix = "_pred" if is_pred else ""

    for index, batch in enumerate(tqdm(valloader)):
        cur_scene_token = batch['scene_token'][0]
        out_dir = os.path.join(args.save_path, str(cur_scene_token[0]) + "_" + "{0:0=6d}".format(index))
        for sub in ("cam_imgs", "crops", "scene"):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

        with torch.no_grad():
            output = model(
                batch['image'].to(device), batch['intrinsics'].to(device),
                batch['extrinsics'].to(device), batch['future_egomotion'].to(device)
            )

        cam_imgs = [batch['unnormalized_images'][0, 2, cin].numpy() for cin in range(6)]
        for idx in range(6):
            Image.fromarray(cam_imgs[idx].astype(np.uint8)).save(os.path.join(out_dir, CAM_NAMES[idx] + ".png"))

        # BEV image: white = drivable area, blue (0, 0, 255) = objects
        arr = np.zeros((200, 200, 3))
        whe = np.where(batch['hdmap'].squeeze()[2, 1] > 0)
        arr[whe[0], whe[1]] = np.array([255, 255, 255])
        if is_pred:
            pred = torch.argmax(output['segmentation'], dim=2).squeeze()[2].cpu().numpy()
            whe = np.where(pred > 0)
        else:
            whe = np.where(batch['hdmap'].squeeze()[2, 1] > 0)
        arr[whe[0], whe[1]] = np.array([0, 0, 255])
        Image.fromarray(arr.astype(np.uint8)).save(os.path.join(out_dir, "bev_pred.png" if is_pred else "bev_gt.png"))

        # lidar points on vehicle classes only
        lidardata = batch['point_clouds'][2].squeeze()[2].numpy()
        lidarlabels = batch['point_clouds_labels'][2].squeeze()[2]
        pts = [pt for ptind, pt in enumerate(lidardata.T) if lidarlabels[ptind] in LABELS_ALLOWED]
        if len(pts) == 0:
            print(f"No vehicle lidar points in sample {index}, skipping")
            continue
        all_pts = np.array(pts)

        bev_2d = np.logical_and(arr[:, :, 2] > 0, arr[:, :, 0] == 0)
        labels, pts_ = cv2.connectedComponents(bev_2d.astype(np.uint8))

        matched_imgs = []
        objects_json = []
        for idx in range(1, labels):  # label 0 is the background
            x, y = np.where(pts_ == idx)
            bevy, bevx = np.where(pts_ == idx)
            bevy = 200 - bevy

            obj = {
                "object_id": idx,
                "bev_centroid": [(int(np.mean(bevx)) - 100) / 2, (int(np.mean(bevy)) - 100) / 2],
                "matched_coords": [x.tolist(), y.tolist()],
                "bev_area": len(x) / 4,
            }
            # plain ints: a uint8 cast here made (target - 100) wrap around for the left half of the BEV
            target_x, target_y = int(np.mean(x)), int(np.mean(y))

            min_ann_dist = 1e11
            best_ann = {}
            for anns in batch["categories_map"][2]:
                dist = np.linalg.norm(anns[1][0][:2] - np.array([(target_x - 100) / 2, (target_y - 100) / 2]))
                if dist < min_ann_dist:
                    min_ann_dist = dist
                    best_ann = anns[0]
            if min_ann_dist > 5:
                continue
            obj["annotation"] = tensors_to_lists(best_ann)

            # keep the lidar points inside the matched annotation's box
            bbox = batch["bottom_corners"][2][best_ann["token"][0]].squeeze().T.numpy()
            mask = np.ones(len(all_pts), dtype=bool)
            for dim in range(3):
                mask &= (all_pts[:, dim] >= np.min(bbox[:, dim])) & (all_pts[:, dim] <= np.max(bbox[:, dim]))
            dts = all_pts[mask]
            if len(dts) == 0:
                # no lidar return inside this box (e.g. nuScenes scenes 4 and 419): nothing to project
                continue

            max_dist = max(abs(target_x - 100), abs(target_y - 100))
            elem = int(min(np.ceil(((max_dist + 50) / 100) * (len(dts) - 1)), len(dts) - 1))
            z_filter = sorted(dts[:, 2])[elem]
            minind = np.argmin(np.linalg.norm(dts[:, :3] - np.array([[0.0, 0.0, z_filter]]), axis=1))
            point = np.expand_dims(dts[minind], axis=1).T

            cam_img, points, matched_cam = get_image_projection(cam_imgs, point, calibration_data)
            if matched_cam is None:
                continue
            obj["matched_cam"] = matched_cam
            obj["matched_point"] = points.tolist()
            img_cropped, masks = extract_mask(predictor, cam_img, points)
            matched_imgs.append(img_cropped)
            objects_json.append(obj)

        for matched_img_ind, matched_img in enumerate(matched_imgs):
            np.save(os.path.join(out_dir, "crops", f"{matched_img_ind + 1}_matched_img{crop_suffix}.npy"), matched_img)
        for cimg_ind, cimg in enumerate(cam_imgs):
            np.save(os.path.join(out_dir, "cam_imgs", f"{cimg_ind + 1}_cimg.npy"), cimg)

        json_name = "answer_pred_both.json" if is_pred else "answer_gt.json"
        with open(os.path.join(out_dir, "scene", json_name), "w") as f:
            json.dump(objects_json, f, indent=4)
        print("Saved", out_dir)


if __name__ == '__main__':
    parser = ArgumentParser(description='Generate Talk2BEV-Base from nuScenes with ST-P3')
    parser.add_argument('--checkpoint', default='last.ckpt', type=str, help='path to the ST-P3 checkpoint')
    parser.add_argument('--sam_checkpoint', default='sam_vit_h_4b8939.pth', type=str, help='path to the SAM ViT-H checkpoint')
    parser.add_argument('--bev', default="pred", choices=["pred", "gt"], help='use predicted or ground-truth BEV', type=str)
    parser.add_argument('--data_path', required=True, help='path to nuscenes v1.0 trainval dataset', type=str)
    parser.add_argument('--save_path', default="./", help='saving data directory', type=str)
    parser.add_argument('--device', default="cuda:0", help='device for ST-P3', type=str)
    parser.add_argument('--sam_device', default="cuda:0", help='device for SAM (use a second GPU if one is short on memory)', type=str)
    args = parser.parse_args()
    generate(args)

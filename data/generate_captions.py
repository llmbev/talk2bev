import argparse
import json
import os

import numpy as np
from tqdm import tqdm

from utils import cam_keys

SCENE_PROMPTS = {
    "description": "Describe this image.",
    "unusual": "Is there anything unusual about this image?",
    "weather": "Describe the weather in this image. Is it day or night?",
}

OBJECT_PROMPTS = {
    "crop_brief": "Describe the central object in this image.",
    "crop_lights1": "Is the object's indicator on? If yes, what direction does it want to turn. Please answer carefully.",
    "crop_lights2": "In this image, are the object's rear lights closer  to the viewer or forward lights? Please answer in one word - forward/rear.",
    "crop_text": "Is there any text written on the object? Please look carefully, and describe it.",
}


def load_captioner(model, device, cfg_path):
    """Return a function (image, prompt) -> answer for the chosen model."""
    import utils

    if model == "minigpt4":
        chat = utils.init_minigp4(cfg_path=cfg_path, gpu_id=int(device.split(":")[-1]))
        return lambda img, prompt: utils.minigpt4_inference(chat, img, prompt)
    if model == "instructblip2":
        net, vis = utils.init_instructblip2(device=device)
    elif model == "blip2":
        net, vis = utils.init_blip2(device=device)
    else:
        raise ValueError(f"unknown model {model}; use minigpt4, instructblip2 or blip2")
    return lambda img, prompt: utils.instructblip2_inference(net, img, vis, device=device, user_message=prompt)


def run(model, caption, index_start, index_end, data_path, save_path, json_name):
    # sample folders are named <token>_<index>, as written by generate_base.py
    num_to_folder = {}
    for folder in os.listdir(data_path):
        if os.path.exists(os.path.join(data_path, folder, "scene", json_name)):
            num_to_folder[int(folder.split("_")[1])] = folder

    crop_suffix = "_pred" if "pred" in json_name else ""
    for ind in tqdm(range(index_start, index_end)):
        if ind not in num_to_folder:
            print(f"No {json_name} for sample {ind}, skipping")
            continue
        folder = num_to_folder[ind]
        objs = json.load(open(os.path.join(data_path, folder, "scene", json_name)))

        scene_captions = {}
        for j, cam in enumerate(cam_keys):
            img = np.load(os.path.join(data_path, folder, "cam_imgs", f"{j + 1}_cimg.npy"))
            scene_captions[cam] = {key: caption(img, prompt) for key, prompt in SCENE_PROMPTS.items()}

        for indd, obj in enumerate(objs):
            img = np.load(os.path.join(data_path, folder, "crops", f"{indd + 1}_matched_img{crop_suffix}.npy"))
            for key, prompt in OBJECT_PROMPTS.items():
                answer = caption(img, prompt)
                obj[f"{model}_{key}"] = answer.lower() if key == "crop_lights2" else answer
            for key in SCENE_PROMPTS:
                obj[f"{model}_bg_{key}"] = scene_captions[obj["matched_cam"]][key]

        # captions are added as <model>_* keys, so several models can caption the same file in turn
        out_dir = os.path.join(save_path, folder, "scene")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, json_name), "w") as f:
            json.dump(objs, f, indent=4)
        print("Saved", os.path.join(out_dir, json_name))


def main():
    parser = argparse.ArgumentParser(description='Generate Talk2BEV-Captions for a Talk2BEV-Base folder.')
    parser.add_argument('--model', type=str, required=True, choices=["minigpt4", "instructblip2", "blip2"], help='captioning model')
    parser.add_argument('--data_path', type=str, required=True, help='Talk2BEV-Base folder made by generate_base.py')
    parser.add_argument('--save_path', type=str, default=None, help='where to write captioned jsons (default: data_path)')
    parser.add_argument('--bev', type=str, default="pred", choices=["pred", "gt"], help='caption the predicted or ground-truth BEV objects')
    parser.add_argument('--gpu', type=str, default="cuda:0", help='device, e.g. cuda:0')
    parser.add_argument('--cfg_path', type=str, default="eval_configs/minigpt4_eval.yaml", help='MiniGPT-4 eval config')
    parser.add_argument('--start', type=int, default=0, help='start index')
    parser.add_argument('--end', type=int, default=100, help='end index (exclusive)')
    args = parser.parse_args()

    json_name = "answer_pred_both.json" if args.bev == "pred" else "answer_gt.json"
    caption = load_captioner(args.model, args.gpu, args.cfg_path)
    run(args.model, caption, args.start, args.end, args.data_path, args.save_path or args.data_path, json_name)


if __name__ == "__main__":
    main()

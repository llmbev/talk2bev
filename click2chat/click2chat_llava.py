import argparse
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import gradio as gr

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria

from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points

def parse_args():
    parser = argparse.ArgumentParser(description="Talk2BEV Click2Chat (LLaVA)")
    parser.add_argument("--sam-checkpoint", type=str, default="sam_vit_h_4b8939.pth", help="path to sam weights.")
    parser.add_argument("--model-path", type=str, required=True, help="path to llava weights.")
    parser.add_argument("--gpu-id", type=int, default=0, help="specify the gpu to load the model.")
    parser.add_argument("--conv-mode", type=str, default="llava_v1", help="LLaVA conversation template, e.g. llava_v1.")
    parser.add_argument("--load-8bit", action="store_true", help="load LLaVA in 8-bit to save GPU memory.")
    args = parser.parse_args()
    return args

def distance(x1, y1, z1, x2, y2, z2):
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2 + 0 * (z1 - z2) ** 2) ** ( 1 / 2)
 
# Function to calculate K closest points
def kClosest(points, target, K):
    pts = []
    n = len(points)
    d = []

    for i in range(n):
        d.append({
            "first": distance(points[i][0], points[i][1], points[i][2], target[0], target[1], target[2]),
            "second": i
        })
     
    d = sorted(d, key=lambda l:l["first"])
 
    for i in range(K):
        pt = []
        pt.append(points[d[i]["second"]][0])
        pt.append(points[d[i]["second"]][1])
        pt.append(points[d[i]["second"]][2])
        pt.append(points[d[i]["second"]][3])
        pts.append(pt)
 
    return pts

def get_image_projected_points(cam_left, cam_front, cam_right, cam_rear_left, cam_rear, cam_rear_right, arr):
    """
        arr: points to be back-projected: (K closest points)
    """
    cam_imgs = [cam_left, cam_front, cam_right, cam_rear_left, cam_rear, cam_rear_right]
    cam_keys = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
    calibration_data = {
        'CAM_FRONT_LEFT':{
            'translation': [-1.57525595, -0.50051938, -1.50696033],
            'rotation': [[ 0.82254604, -0.56868433, -0.00401771], [ 0.00647832,  0.01643407, -0.99984396], [ 0.56866162,  0.82239167,  0.01720189]],
            'camera_intrinsic': [[1257.8625342125129, 0.0, 827.2410631095686], [0.0, 1257.8625342125129, 450.915498205774], [0.0, 0.0, 1.0]]
        },
        'CAM_FRONT':{
            'translation': [-1.72200568, -0.00475453, -1.49491292],
            'rotation': [[ 0.01026021, -0.99987258, -0.01222952], [ 0.00843345,  0.01231626, -0.99988859], [ 0.9999118 ,  0.01015593,  0.00855874]],
            'camera_intrinsic': [[1252.8131021185304, 0.0, 826.588114781398], [0.0, 1252.8131021185304, 469.9846626224581], [0.0, 0.0, 1.0]]
        },
        'CAM_FRONT_RIGHT':{
            'translation': [-1.58082566,  0.49907871, -1.51749368],
            'rotation': [[-0.84397973, -0.53614138, -0.01583178], [ 0.01645551,  0.00362107, -0.99985804], [ 0.5361226 , -0.84412044,  0.00576637]],
            'camera_intrinsic': [[1256.7485116440405, 0.0, 817.7887570959712], [0.0, 1256.7485116440403, 451.9541780095127], [0.0, 0.0, 1.0]]
        },
        'CAM_BACK_LEFT':{
            'translation': [-1.035691  , -0.48479503, -1.59097015],
            'rotation': [[ 0.94776036,  0.31896113,  0.00375564], [ 0.00866572, -0.0139763 , -0.99986478], [-0.31886551,  0.94766474, -0.01601021]],
            'camera_intrinsic': [[1256.7414812095406, 0.0, 792.1125740759628], [0.0, 1256.7414812095406, 492.7757465151356], [0.0, 0.0, 1.0]]
        },
        'CAM_BACK':{
            'translation': [-0.02832603, -0.00345137, -1.57910346],
            'rotation': [[ 0.00242171,  0.99998907, -0.00400023], [-0.01675361, -0.00395911, -0.99985181], [-0.99985672,  0.00248837,  0.01674384]],
            'camera_intrinsic': [[809.2209905677063, 0.0, 829.2196003259838], [0.0, 809.2209905677063, 481.77842384512485], [0.0, 0.0, 1.0]]
        },
        'CAM_BACK_RIGHT':{
            'translation': [-1.0148781 ,  0.48056822, -1.56239545],
            'rotation': [[-0.93477554,  0.35507456, -0.01080503], [ 0.01587584,  0.0113705 , -0.99980932], [-0.35488399, -0.93476883, -0.01626597]],
            'camera_intrinsic': [[1259.5137405846733, 0.0, 807.2529053838625], [0.0, 1259.5137405846733, 501.19579884916527], [0.0, 0.0, 1.0]]
        }
    }

    min_dist = 1.0
    flag = 0
    cam_img = None
    for cam_ind, cam_key in enumerate(cam_keys):
        barr = np.copy(arr)
        ppc = LidarPointCloud(barr.T);
        ppc.translate(np.array(calibration_data[cam_key]['translation']))
        ppc.rotate(np.array(calibration_data[cam_key]['rotation']))
        ddepths_img = ppc.points[2, :]
        points = view_points(ppc.points[:3, :], np.array(calibration_data[cam_key]['camera_intrinsic']), normalize=True)
        print(points)
        mask = np.ones(ddepths_img.shape[0], dtype=bool)
        mask = np.logical_and(mask, ddepths_img > min_dist)
        mask = np.logical_and(mask, points[0, :] > 1)
        mask = np.logical_and(mask, points[0, :] < 1600 - 1)
        mask = np.logical_and(mask, points[1, :] > 1)
        mask = np.logical_and(mask, points[1, :] < 900 - 1)

        print(mask)
        if mask.sum() > 0:
            # found
            flag = 1
            points = points[:, mask]
            ddepths_img = ddepths_img[mask]
            cam_img = cam_imgs[cam_ind]
            print(points.shape, " points")
            break

        if flag == 0:
            # no point able to back-project, just use front cam
            print("AAAAAAAAA no point found")
            cam_img = cam_front
    return cam_img

# ========================================
#             Model Initialization
# ========================================


print('Initializing Chat')
args = parse_args()
torch.cuda.set_device(args.gpu_id)
device = f"cuda:{args.gpu_id}"

################ LLAVA #############
# the builder only loads the multimodal model when "llava" is in the name
model_name = "llava"
# positional arguments only: LLaVA v1.1's builder has no `device` argument
tokenizer, model, image_processor, context_len = load_pretrained_model(args.model_path, None, model_name, args.load_8bit)
device = model.device
conv_template = conv_templates[args.conv_mode]
print('Initialization Finished')

####################################


# ========================================
#             Sam Initialization
# ========================================

from segment_anything import sam_model_registry, SamPredictor

sam = sam_model_registry["vit_h"](checkpoint=args.sam_checkpoint)
sam.to(device=f"cuda:{args.gpu_id}")
predictor = SamPredictor(sam)

# ========================================
#             Gradio Setting
# ========================================
# Each browser session keeps its own conversation and image in gr.State, so
# turns and users never share a conversation. The image token goes into the
# first user turn only, and each reply is stored back into the conversation.

def gradio_reset():
    return ([], None, None, gr.update(value=None, interactive=True),
            gr.update(value='', placeholder='Please upload your image first', interactive=False),
            gr.update(value="Submit Mask & Start Chat", interactive=True))

def upload_img(gr_img):
    if gr_img is None:
        return None, None, gr.update(interactive=True), gr.update(interactive=False), gr.update(interactive=True)
    image_tensor = image_processor.preprocess(gr_img, return_tensors='pt')['pixel_values'].half().to(device)
    conv = conv_template.copy()
    return (image_tensor, conv, gr.update(interactive=False),
            gr.update(interactive=True, placeholder='Type and press Enter'),
            gr.update(value="Start Chatting", interactive=False))

def gradio_ask(user_message, conv, chatbot):
    if conv is None:
        return gr.update(value='', placeholder='Please upload your image first'), conv, chatbot
    if len(user_message.strip()) == 0:
        return gr.update(interactive=True, placeholder='Input should not be empty!'), conv, chatbot
    if len(conv.messages) == 0:  # first turn carries the image
        if model.config.mm_use_im_start_end:
            user_message_with_image = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + user_message
        else:
            user_message_with_image = DEFAULT_IMAGE_TOKEN + '\n' + user_message
        conv.append_message(conv.roles[0], user_message_with_image)
    else:
        conv.append_message(conv.roles[0], user_message)
    conv.append_message(conv.roles[1], None)
    return '', conv, chatbot + [[user_message, None]]

def gradio_answer(conv, image_tensor, chatbot, temperature):
    if conv is None or image_tensor is None or not chatbot or chatbot[-1][1] is not None:
        return conv, chatbot
    prompt = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device)
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            do_sample=temperature > 0,
            temperature=temperature,
            max_new_tokens=1024,
            use_cache=True,
            stopping_criteria=[stopping_criteria])

    outputs = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
    if outputs.endswith(stop_str):
        outputs = outputs[:-len(stop_str)].strip()
    conv.messages[-1][-1] = outputs
    chatbot[-1][1] = outputs
    return conv, chatbot

title = """<h1 align="center">Talk2BEV: Demo</h1>"""
description = """<h3>Upload BEV, perspective images, LiDAR point cloud and start chatting!</h3>"""
article = """<p><a href='https://minigpt-4.github.io'><img src='https://img.shields.io/badge/Project-Page-Green'></a></p><p><a href='https://github.com/Vision-CAIR/MiniGPT-4'><img src='https://img.shields.io/badge/Github-Code-blue'></a></p><p><a href='https://raw.githubusercontent.com/Vision-CAIR/MiniGPT-4/main/MiniGPT_4.pdf'><img src='https://img.shields.io/badge/Paper-PDF-red'></a></p>
"""

#TODO show examples below

def find_bounding_box(image):
    # Find the coordinates of non-zero (foreground) pixels along each channel
    foreground_pixels = np.array(np.where(np.any(image != 0, axis=2)))

    # Calculate the bounding box coordinates
    min_y, min_x = np.min(foreground_pixels, axis=1)
    max_y, max_x = np.max(foreground_pixels, axis=1)

    return min_y, min_x, max_y, max_x

def crop_around_bounding_box(image):
    min_y, min_x, max_y, max_x = find_bounding_box(image)

    # Crop the image using the bounding box coordinates
    cropped_image = image[min_y:max_y+1, min_x:max_x+1, :]

    return cropped_image

with gr.Blocks() as demo:
    gr.Markdown(title)
    gr.Markdown(description)
    # gr.Markdown(article)

    image_tensor = gr.State()
    conv_state = gr.State()

    tolerance = gr.Slider(label="Tolerance", info="How different colors can be in a segment.", minimum=0, maximum=256*3, value=50)

    with gr.Row():
        cam_left = gr.Image(label="CAM_LEFT - Upload")
        cam_front = gr.Image(label="CAM_FRONT - Upload")
        cam_right = gr.Image(label="CAM_RIGHT - Upload")
    
    with gr.Row():
        cam_rear_left = gr.Image(label="CAM_REAR_LEFT - Upload")
        cam_rear = gr.Image(label="CAM_REAR - Upload")
        cam_rear_right = gr.Image(label="CAM_REAR_RIGHT - Upload")

    with gr.Row():
        bev_img = gr.Image(label="BEV Image - Click a segment")
        image = gr.Image(label="Selected Segment", type="pil")                    
        lidar_data = gr.File(label="LiDAR Data - Upload a file")

    with gr.Row():
        upload_button = gr.Button(value="Submit Mask & Start Chat", interactive=True, variant="primary")
        clear = gr.Button("Clear All")

    with gr.Row():
        temperature = gr.Slider(
            minimum=0.1,
            maximum=2.0,
            value=1.0,
            step=0.1,
            interactive=True,
            label="Temperature",
        )

    with gr.Row():
        with gr.Column():
            chatbot = gr.Chatbot(label='LLava')
            text_input = gr.Textbox(label='User', placeholder='Please upload your image first', interactive=False)

    def get_select_coords(cam_left, cam_front, cam_right, cam_rear_left, cam_rear, cam_rear_right, bev, lidar, tolerance, evt: gr.SelectData):
        lidardata = np.load(lidar.name)
        # import pdb; pdb.set_trace()
        print(evt.index[1], evt.index[0])
        print(bev[evt.index[1], evt.index[0]])

        labels_allowed_seg = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
        labels_allowed_hdmap = [24, 25, 26, 27]
        print(np.array(bev[evt.index[1], evt.index[0]]).shape, np.array([0,0,255]).shape)
        if bev[evt.index[1], evt.index[0]][0] == 0 and bev[evt.index[1], evt.index[0]][1] == 0 and bev[evt.index[1], evt.index[0]][2] == 255:
            labels_allowed = labels_allowed_seg
        else:
            labels_allowed = labels_allowed_hdmap
        print(labels_allowed)
        input_point = np.array([[evt.index[0], evt.index[1]]])
        input_label = np.array([1])

        print(lidardata.shape)
        target = np.array([(evt.index[1] - 100)/2, (evt.index[0] - 100)/2, 0])
        pts = []
        for pt in lidardata.T:
            if pt[-1] in labels_allowed:
                pts.append(pt)
        print("final shape lidar: ", np.array(pts).shape)

        arr = np.array(kClosest(np.array(pts), target, 1))
    
        # CAM_BACK
        translation = np.array([-0.02832603, -0.00345137, -1.57910346])
        rotation = np.array([[ 0.00242171,  0.99998907, -0.00400023], [-0.01675361, -0.00395911, -0.99985181], [-0.99985672,  0.00248837,  0.01674384]])
        camera_intrinsic = np.array([[809.2209905677063, 0.0, 829.2196003259838], [0.0, 809.2209905677063, 481.77842384512485], [0.0, 0.0, 1.0]])

        cam_imgs = [cam_left, cam_front, cam_right, cam_rear_left, cam_rear, cam_rear_right]
        cam_keys = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
        calibration_data = {
            'CAM_FRONT_LEFT':{
                'translation': [-1.57525595, -0.50051938, -1.50696033],
                'rotation': [[ 0.82254604, -0.56868433, -0.00401771], [ 0.00647832,  0.01643407, -0.99984396], [ 0.56866162,  0.82239167,  0.01720189]],
                'camera_intrinsic': [[1257.8625342125129, 0.0, 827.2410631095686], [0.0, 1257.8625342125129, 450.915498205774], [0.0, 0.0, 1.0]]
            },
            'CAM_FRONT':{
                'translation': [-1.72200568, -0.00475453, -1.49491292],
                'rotation': [[ 0.01026021, -0.99987258, -0.01222952], [ 0.00843345,  0.01231626, -0.99988859], [ 0.9999118 ,  0.01015593,  0.00855874]],
                'camera_intrinsic': [[1252.8131021185304, 0.0, 826.588114781398], [0.0, 1252.8131021185304, 469.9846626224581], [0.0, 0.0, 1.0]]
            },
            'CAM_FRONT_RIGHT':{
                'translation': [-1.58082566,  0.49907871, -1.51749368],
                'rotation': [[-0.84397973, -0.53614138, -0.01583178], [ 0.01645551,  0.00362107, -0.99985804], [ 0.5361226 , -0.84412044,  0.00576637]],
                'camera_intrinsic': [[1256.7485116440405, 0.0, 817.7887570959712], [0.0, 1256.7485116440403, 451.9541780095127], [0.0, 0.0, 1.0]]
            },
            'CAM_BACK_LEFT':{
                'translation': [-1.035691  , -0.48479503, -1.59097015],
                'rotation': [[ 0.94776036,  0.31896113,  0.00375564], [ 0.00866572, -0.0139763 , -0.99986478], [-0.31886551,  0.94766474, -0.01601021]],
                'camera_intrinsic': [[1256.7414812095406, 0.0, 792.1125740759628], [0.0, 1256.7414812095406, 492.7757465151356], [0.0, 0.0, 1.0]]
            },
            'CAM_BACK':{
                'translation': [-0.02832603, -0.00345137, -1.57910346],
                'rotation': [[ 0.00242171,  0.99998907, -0.00400023], [-0.01675361, -0.00395911, -0.99985181], [-0.99985672,  0.00248837,  0.01674384]],
                'camera_intrinsic': [[809.2209905677063, 0.0, 829.2196003259838], [0.0, 809.2209905677063, 481.77842384512485], [0.0, 0.0, 1.0]]
            },
            'CAM_BACK_RIGHT':{
                'translation': [-1.0148781 ,  0.48056822, -1.56239545],
                'rotation': [[-0.93477554,  0.35507456, -0.01080503], [ 0.01587584,  0.0113705 , -0.99980932], [-0.35488399, -0.93476883, -0.01626597]],
                'camera_intrinsic': [[1259.5137405846733, 0.0, 807.2529053838625], [0.0, 1259.5137405846733, 501.19579884916527], [0.0, 0.0, 1.0]]
            }
        }

        min_dist = 1.0
        flag = 0
        cam_img = None
        for cam_ind, cam_key in enumerate(cam_keys):
            barr = np.copy(arr)
            ppc = LidarPointCloud(barr.T);
            ppc.translate(np.array(calibration_data[cam_key]['translation']))
            ppc.rotate(np.array(calibration_data[cam_key]['rotation']))
            ddepths_img = ppc.points[2, :]
            points = view_points(ppc.points[:3, :], np.array(calibration_data[cam_key]['camera_intrinsic']), normalize=True)
            print(points)
            mask = np.ones(ddepths_img.shape[0], dtype=bool)
            mask = np.logical_and(mask, ddepths_img > min_dist)
            mask = np.logical_and(mask, points[0, :] > 1)
            mask = np.logical_and(mask, points[0, :] < 1600 - 1)
            mask = np.logical_and(mask, points[1, :] > 1)
            mask = np.logical_and(mask, points[1, :] < 900 - 1)

            print(mask)
            if mask.sum() > 0:
                # found
                flag = 1
                points = points[:, mask]
                ddepths_img = ddepths_img[mask]
                cam_img = cam_imgs[cam_ind]
                print(points.shape, " points")
                break

        if flag == 0:
            # no point able to back-project, just use front cam
            print("AAAAAAAAA no point found")
            cam_img = cam_front

        predictor.set_image(cam_img)
        input_point = np.array(points.astype(np.int32).T[:, :2])
        input_label = np.array([1 for i in range(len(points[0]))])
        print(input_point, input_label)
        masks, scores, logits = predictor.predict(point_coords=input_point,point_labels=input_label,multimask_output=True)
        print(masks.shape, " masks")
        idxs = (masks[-1].astype(np.uint8) * 200) > 0
        img_copy = np.copy(cam_img)
        img_copy[~idxs] = 0
        img_copy = crop_around_bounding_box(img_copy)
        return img_copy

    bev_img.select(get_select_coords, [cam_left, cam_front, cam_right, cam_rear_left, cam_rear, cam_rear_right, bev_img, lidar_data, tolerance], image)
    
    upload_button.click(upload_img, [image], [image_tensor, conv_state, image, text_input, upload_button])

    text_input.submit(gradio_ask, [text_input, conv_state, chatbot], [text_input, conv_state, chatbot]).then(
        gradio_answer, [conv_state, image_tensor, chatbot, temperature], [conv_state, chatbot]
    )
    clear.click(gradio_reset, [], [chatbot, image_tensor, conv_state, image, text_input, upload_button], queue=False)

demo.queue().launch(share=True)

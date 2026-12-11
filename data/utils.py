"""Captioning model helpers.

Each model's library is imported inside its own init function, so only the
library for the model you run has to be installed.
"""
import argparse
import importlib

from PIL import Image

cam_keys = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']


# ========================================
#             InstructBLIP-2 / BLIP-2 Initialization (LAVIS)
# ========================================
def init_instructblip2(model_name="blip2_vicuna_instruct", device="cuda:0", model_type="vicuna13b"):
    from lavis.models import load_model_and_preprocess

    model, vis_processors, _ = load_model_and_preprocess(
        name=model_name,
        model_type=model_type,
        is_eval=True,
        device=device,
    )
    return model, vis_processors


def init_blip2(model_name="blip2_t5", device="cuda:0", model_type="pretrain_flant5xxl"):
    return init_instructblip2(model_name=model_name, device=device, model_type=model_type)


# ========================================
#             MiniGPT4 Initialization
# ========================================
def init_minigp4(cfg_path="eval_configs/minigpt4_eval.yaml", gpu_id=0):
    from minigpt4.common.config import Config
    from minigpt4.common.registry import registry
    from minigpt4.conversation.conversation import Chat

    # these imports register MiniGPT-4's models, processors and tasks
    for module in ("datasets.builders", "models", "processors", "runners", "tasks"):
        importlib.import_module(f"minigpt4.{module}")

    # Config only reads cfg_path and options; build them here instead of
    # parsing sys.argv, which holds generate_captions.py's own arguments
    args = argparse.Namespace(cfg_path=cfg_path, gpu_id=gpu_id, options=None)
    print('Initializing Chat')
    cfg = Config(args)

    model_config = cfg.model_cfg
    model_config.device_8bit = gpu_id
    model_cls = registry.get_model_class(model_config.arch)
    model = model_cls.from_config(model_config).to(f'cuda:{gpu_id}')

    vis_processor_cfg = cfg.datasets_cfg.cc_sbu_align.vis_processor.train
    vis_processor = registry.get_processor_class(vis_processor_cfg.name).from_config(vis_processor_cfg)
    return Chat(model, vis_processor, device=f'cuda:{gpu_id}')


def reset_conv(model_name="llava"):
    from llava.conversation import conv_templates

    if 'llama-2' in model_name.lower():
        conv_mode = "llava_llama_2"
    elif "v1" in model_name.lower():
        conv_mode = "llava_v1"
    elif "mpt" in model_name.lower():
        conv_mode = "mpt"
    else:
        conv_mode = "llava_v0"
    return conv_templates[conv_mode].copy()


def minigpt4_inference(chat, img_cropped, user_message):
    from minigpt4.conversation.conversation import CONV_VISION

    img_list = []
    chat_state = CONV_VISION.copy()  # fresh conversation for every question
    chat.upload_img(Image.fromarray(img_cropped), chat_state, img_list)
    chat.ask(user_message, chat_state)
    return chat.answer(
        conv=chat_state,
        img_list=img_list,
        num_beams=1,
        temperature=0.7,
        max_new_tokens=300,
        max_length=2000,
    )[0]


def instructblip2_inference(model_instructblip, img_cropped, vis_processors, device="cuda:0", user_message="describe the central object in the scene."):
    image = vis_processors["eval"](Image.fromarray(img_cropped)).unsqueeze(0).to(device)
    samples = {"image": image, "prompt": user_message}
    output_blip = model_instructblip.generate(
        samples,
        length_penalty=float(1),
        repetition_penalty=float(1),
        num_beams=5,
        max_length=256,
        min_length=1,
        top_p=0.2,
        use_nucleus_sampling=False,
    )
    return output_blip[0]

# Talk2BEV-Dataset from Scratch

## Installation

To generate captions, setup the baselines using the following commands:

### LLava

```bash
git clone https://github.com/haotian-liu/LLaVA parent-folder
mv parent-folder/llava ./
rm -rf parent-folder
```

Please download the preprocessed weights for [vicuna-13b](https://huggingface.co/liuhaotian/llava-v1-0719-336px-lora-vicuna-13b-v1.3)

### MiniGPT-4 (optional)

```bash
git clone https://github.com/Vision-CAIR/MiniGPT-4 parent-folder
mv parent-folder/minigpt4 ./
rm -rf parent-folder
```

Please download the preprocessed weights for Vicuna. After downloading the weights, you change the following line in `minigpt4/configs/models/minigpt4.yaml`.

```bash
16: llama_model: "path-to-llama-preprocessed-weights"
```

Please download the minigpt4 weights [here](https://drive.google.com/file/d/1RY9jV0dyqLX-o38LrumkKRh6Jtaop58R/view) and change the link in `eval_configs/minigpt4_eval.yaml`:

```bash
11: ckpt: 'path-to-prerained_minigpt4_7b-weights'
```

### FastSAM

```bash
git clone https://github.com/CASIA-IVA-Lab/FastSAM parent-folder
mv parent-folder/FastSAM/fastsam ./
rm -rf parent-folder
```

Download the weights from [here](https://drive.google.com/file/d/1m1sjY4ihXBU1fZXdQ-Xdj-mDltW-2Rqv/view)

### Install SAM (optional)

```bash
pip3 install segment-anything
```

Download the sam weights from [here](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth).


## Base

To generate the base, please run the following commands:

The base uses [ST-P3](https://github.com/OpenDriveLab/ST-P3) to predict the BEV. Download its released checkpoint ([`last.ckpt`](https://drive.google.com/file/d/1fPAzrgohTVeFfyXSUh5wUHB_US8v9HFa/view)) and the nuScenes-lidarseg annotations, then run:

```bash
cd data
python3 generate_base.py --data_path <path-to-nuscenes-v1.0-trainval> --save_path <path-to-save> \
    --checkpoint <path-to-last.ckpt> --sam_checkpoint <path-to-sam_vit_h_4b8939.pth> --bev pred
```

Use `--bev gt` for the ground-truth BEV. This step needs the ST-P3 environment only; it does not import LLaVA, MiniGPT-4 or LAVIS. ST-P3 and SAM ViT-H together may not fit on a 16 GB GPU: pass `--sam_device cuda:1` to put SAM on a second GPU.

## Captioning

To caption each scene object, run this in the environment of the captioning model you choose:

```bash
python3 generate_captions.py --model minigpt4|instructblip2|blip2 --data_path <path-to-base-folder> --bev pred --start <start-index> --end <end-index>
```

Captions are added to `scene/answer_pred_both.json` (or `scene/answer_gt.json` with `--bev gt`) as `<model>_*` keys, so you can run several models on the same folder one after another. Pass `--save_path` to write the captioned files elsewhere.

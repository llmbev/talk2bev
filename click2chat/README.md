# Talk2BEV Click2Chat Interface

Code for:

1. Click2Chat interface

2. JSON generation

## Installation
Please run the following commands
### Setup Talk2BEV

```
git clone https://github.com/llmbev/talk2bev
```

Click2Chat needs the chat model's environment plus SAM, the nuScenes devkit and Gradio:

- **LLaVA:** install [LLaVA](https://github.com/haotian-liu/LLaVA). We used [LLaVA v1.1 (vicuna-13b-v1.3)](https://huggingface.co/liuhaotian/llava-v1-0719-336px-lora-merge-vicuna-13b-v1.3); other LLaVA versions can fail with tokenizer errors (#1).
- **MiniGPT-4:** install [MiniGPT-4](https://github.com/Vision-CAIR/MiniGPT-4) and prepare the Vicuna weights ([PrepareVicuna.md](../PrepareVicuna.md)).

Then:

```
pip install nuscenes-devkit gradio "segment-anything @ git+https://github.com/facebookresearch/segment-anything.git"
```

## Usage (for Click2Chat Interface)
If using LLaVa
```
python click2chat/click2chat_llava.py --sam-checkpoint <path-to-sam-checkpoint> --model-path <path-llava-model> --gpu-id <gpu num> [--conv-mode llava_v1] [--load-8bit]
```

If using MiniGPT-4
```
python click2chat/click2chat_minigpt4.py --sam-checkpoint <path-to-sam-checkpoint> --cfg-path <path-to-minigpt4-eval-config> --gpu-id <gpu num>
```

Upload the six camera images, the BEV image and the LiDAR `.npy` file, click an object in the BEV, then press **Submit Mask & Start Chat**. Each browser tab keeps its own conversation; **Clear All** starts a new one.

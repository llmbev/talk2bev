# Talk2BEV: Language-Enhanced Bird's Eye View Maps

[**Project Page**](https://llmbev.github.io/talk2bev/) |
[**ArXiv**](https://arxiv.org/abs/2310.02251) |
[**Video**](https://www.youtube.com/watch?v=TvMeekCAfRs)

[Vikrant Dewangan](https://vikr-182.github.io/)\* <sup>**1**</sup>,
[Tushar Choudhary](https://tusharc31.github.io/)\* <sup>**1**</sup>,
[Shivam Chandhok](https://scholar.google.com/citations?user=ZER2BeIAAAAJ&hl=en)\* <sup>**2**</sup>,
[Shubham Priyadarshan](https://rudeninja.github.io/) <sup>**1**</sup>,
[Anushka Jain](https://anushkaj1.github.io) <sup>**1**</sup>,
[Arun K. Singh](https://scholar.google.co.in/citations?user=0zgDoIEAAAAJ&hl=en) <sup>**3**</sup>,
[Siddharth Srivastava](https://siddharthsrivastava.github.io/) <sup>**4**</sup>,
[Krishna Murthy Jatavallabhula](https://krrish94.github.io/) $^\dagger$ <sup>**5**</sup>,
[K. Madhava Krishna](https://scholar.google.co.in/citations?user=QDuPGHwAAAAJ&hl=en) $^\dagger$ <sup>**1**</sup>

<sup>**1**</sup> International Institute of Information Technology Hyderabad,
<sup>**2**</sup> University of British Columbia,
<sup>**3**</sup> University of Tartu
<sup>**4**</sup> TensorTour Inc
<sup>**5**</sup> MIT-CSAIL

> *denotes equal contribution,
$^\dagger$ denotes equal advising

> [ICRA 2024](https://2024.ieee-icra.org/)


https://github.com/llmbev/talk2bev/assets/44745884/251ffffd-2bd7-4838-895a-83939ec5b87f

## Abstract

We introduce Talk2BEV, a large vision- language model (LVLM) interface for bird’s-eye view (BEV) maps commonly used in autonomous driving.

While existing perception systems for autonomous driving scenarios have largely focused on a pre-defined (closed) set of object categories and driving scenarios, Talk2BEV eliminates the need for BEV- specific training, relying instead on performant pre-trained LVLMs. This enables a single system to cater to a variety of autonomous driving tasks encompassing visual and spatial reasoning, predicting the intents of traffic actors, and decision- making based on visual cues.

We extensively evaluate Talk2BEV on a large number of scene understanding tasks that rely on both the ability to interpret freefrom natural language queries, and in grounding these queries to the visual context embedded into the language-enhanced BEV map. To enable further research in LVLMs for autonomous driving scenarios, we develop and release Talk2BEV-Bench, a benchmark encom- passing 1000 human-annotated BEV scenarios, with more than 20,000 questions and ground-truth responses from the NuScenes dataset.

## Environments

Talk2BEV builds on several projects that each need their own environment, so each stage runs in its own:

| Stage | Script | Environment |
| --- | --- | --- |
| Talk2BEV-Base | `data/generate_base.py` | [ST-P3](https://github.com/OpenDriveLab/ST-P3)'s conda env + [`requirements/base.txt`](./requirements/base.txt) |
| Talk2BEV-Captions | `data/generate_captions.py` | the captioning model's env ([MiniGPT-4](https://github.com/Vision-CAIR/MiniGPT-4), or `pip install salesforce-lavis` for BLIP-2 / InstructBLIP) + [`requirements/captions.txt`](./requirements/captions.txt) |
| Evaluation | `evaluation/*.py` | any Python 3.8+ env + [`requirements/eval.txt`](./requirements/eval.txt) |
| Click2Chat | `click2chat/*.py` | see [Click2Chat](./click2chat/README.md) |

Run the base step, then switch environments and run captioning on its output.

### GPU memory

- **Base:** running ST-P3 and SAM ViT-H on one 16 GB GPU runs out of memory (#6). Put SAM on a second GPU with `--sam_device cuda:1`, or use a GPU with more than 16 GB.
- **Captions and Click2Chat:** the 13B Vicuna-based models need about 26 GB for their 16-bit weights alone. MiniGPT-4's `low_resource` option loads them in 8-bit, which roughly halves that.

## Data Preparation

Please download the [NuScenes v1.0-trainval](https://www.nuscenes.org/download) dataset. Our dataset consists of 2 parts - Talk2BEV-Base and Talk2BEV-Captions, consisting of base (crops, perspective images, bev area centroids) and crop captions respectively.

### Download links

We provide 2 Links to the Talk2BEV dataset (_Talk2BEV-Mini_ (captions only) and _Talk2BEV-Full_) are provided below. The dataset is hosted on Google Drive. Please download the dataset and extract the files to the `data` folder.

| Name | Base | Captions | Bench | Link |
| --- | --- | --- | --- | --- |
| Talk2BEV-_Mini_ |  &check; | &cross; | &cross; | [link](https://drive.google.com/file/d/1B5Uong8xYGRDkufR33T9sCNyNdRzPxc4/view?usp=sharing) |
| Talk2BEV-_Full_ | &cross; | &cross; | &cross; | _TODO_ |

If you want to generate the dataset from scratch, please follow the process [here](./data/scratch.md). The format for each of the data parts is described in [format](./data/format.md).

## Evaluation

Evaluation on Talk2BEV happens via 2 methods - MCQs and Spatial Operators. Both read a Talk2BEV-Base folder in which each sample has `scene/answer_gt.json` and `scene/answer_pred_both.json` (see [format](./data/format.md)). We use GPT-4 for our evaluation; install `openai>=1.0` and set your [OpenAI](https://platform.openai.com/) key in your environment:

```bash
pip install "openai>=1.0"
export OPENAI_API_KEY=<your-api-key>
export OPENAI_ORG_ID=<your-organization>   # optional
```

### Evaluating - MCQs

GPT-4 writes multiple-choice questions from the ground-truth BEV and answers them from the predicted BEV; an answer counts as correct when its option letter matches. To obtain the accuracy:

```bash
cd evaluation
python eval_mcq.py --data_path <talk2bev-base-folder>
```

This prints the accuracy per question type and overall, and writes every question and answer to `logs.csv`. Use `--question_model` and `--answer_model` to choose other models.

### Evaluating Spatial Operators

To obtain the distance score and IoU of spatial-operator queries on the predicted BEV against the ground-truth BEV (no API key needed):

```bash
cd evaluation
python eval_spops.py --data_path <talk2bev-base-folder>
```

## Click2Chat

We also allow free-form conversation with the BEV. Please follow the instructions in [Click2Chat](./click2chat/README.md) to chat with the BEV.

### Talk2BEV-Bench

TO BE RELEASED

## 👉 TODO 

- [x] Spatial operators evaluation pipeline
- [ ] Add links to BEV crops -- Release Talk2BEV-Full
- [ ] Release Talk2BEV-Bench

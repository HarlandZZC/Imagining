<p align="center">
  <a href="assets/title_page.pdf"><img src="assets/title_page.png" width="100%" alt="Imagining — A robot bear imagines a scene from a stream of text."></a>
</p>

<h1 align="center">The Official Repo of Imagining</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.38500"><img src="assets/arxiv.svg" alt="arXiv" height="24"></a>
  <a href="https://huggingface.co/papers/2612.38500"><img src="assets/hf-daily-papers.svg" alt="Upvote on Hugging Face Daily Papers" height="24"></a>
  <a href="LICENSE"><img src="assets/mit-license.svg" alt="MIT License" height="24"></a>
</p>

<p align="center">
  <strong>Imagining</strong> is a text-only training methodology for streaming omni-modal interaction in which models <a href="prompts/training.txt">imagine video and audio from streaming text-only descriptions</a>. At inference, we <a href="prompts/inference.txt">remove the imagination instruction</a> so models can decide when to reply or stay silent as their frozen encoders process real streams.
</p>

<p align="center">
  Using only <strong>36,000 text-only dialogues</strong> synthesized by a large language model, we adapt turn-based Qwen3-Omni to streaming interaction with Imagining. Compared with four other open-source SOIMs, our model achieves the highest score on <strong>five of six benchmarks</strong> in streaming video and audio-visual interaction.
</p>

## 1 News

- **2026-12-22** · Initial code release for data generation, training, inference and evaluation.

## 2 Quick Start

Run the commands from the repository root with **Python 3.11+**. For training and inference, install matching PyTorch and torchvision builds for your hardware. The eight-GPU training command uses DeepSpeed. Video decoding requires `ffmpeg` and `ffprobe`.

```bash
python -m pip install -r requirements.txt
python -m pip install deepspeed
```

### 2.1 Data Pipeline

<p align="center">
  <a href="assets/figure-5-data-pipeline.svg"><img src="assets/figure-5-data-pipeline.png" width="85%" alt="A language model uses a task card and an English passage to generate one text-only record. The task card selects checks for reply format and count."></a>
</p>

<p align="center"><em>How task cards guide dialogue generation and format validation.</em></p>

Set `AUTHOR_ENDPOINT` to your text model’s full chat completions URL and `AUTHOR_MODEL` to its model name. In `data/passages.jsonl`, give each passage a unique `id` and put the English passage in `text`. `pipeline/generate.py` prompts the model for one complete dialogue, checks the timeline and reply formats, and fills quiet seconds with `[silence]`.

Use `pipeline/build.py` to create `train.jsonl` and `validation.jsonl` in `data/dialogues`. The three included task cards require 1,575 distinct passages at the settings below. To match the paper’s 36,000 training and 1,800 validation dialogues, supply the original 72-card catalog and 37,800 passages.

```bash
python -m pipeline.build --model "$AUTHOR_MODEL" --cards pipeline/task_cards.json \
  --corpus data/passages.jsonl --out data/dialogues \
  --train-per-task 500 --validation-per-task 25 --seed 42
```

See the [data pipeline guide](pipeline/README.md) for text model setup and single-dialogue generation.

### 2.2 Training

<p align="center">
  <a href="assets/figure-3-training-and-inference.svg"><img src="assets/figure-3-training-and-inference.png" width="96%" alt="The training turn describes a timer beep and a scale reading in text. At inference, the encoders process the frames and audio, and the model replies “185 g”."></a>
</p>

<p align="center"><em>A ChatML turn during text-only training and audio-visual inference.</em></p>

Place a Qwen3-Omni Thinker checkpoint and processor in `checkpoints/base`. Set `REPLY_WEIGHT` to the loss weight λ for non-silent replies (recommended range **10–30**). The weight for `[silence]` stays at 1.

```bash
torchrun --nproc-per-node=8 -m training.sft \
  --model checkpoints/base --data data/dialogues --output checkpoints/imagining \
  --steps 500 --accumulation 16 --reply-weight "$REPLY_WEIGHT" \
  --deepspeed training/zero3.json
```

`training/sft.py` updates the language model while keeping both encoders frozen. It checks validation loss every 50 steps and saves the checkpoint with the lowest loss alongside its processor in `checkpoints/imagining`.

See the [training guide](training/README.md) for checkpoint setup and training options.

### 2.3 Inference

<p align="center">
  <a href="assets/figure-2-streaming-interaction.svg"><img src="assets/figure-2-streaming-interaction.png" width="79%" alt="The scale reads 183 g, 185 g and 187 g over three seconds. The assistant reports 185 g when the timer beeps in the second interval and stays silent in the other two."></a>
</p>

<p align="center"><em>Streaming interaction over three seconds.</em></p>

We represent each stream as a single ChatML conversation. After the initial `system` message, each second of video, its optional synchronized audio, and any user text for that interval form one `user` turn. We then open an `assistant` turn with `<|im_start|>assistant`. The model sees the conversation so far and generates either a reply or `[silence]`. We append that output to the history, close the turn with `<|im_end|>`, and process the next chunk.

Set `VIDEO` to a local video path and `QUESTION` to your request. `inference/stream.py` prints each reply with the end time of its chunk. Omit `--audio` for video-only input.

```bash
python -m inference.stream --model checkpoints/imagining \
  --video "$VIDEO" --audio --question "$QUESTION"
```

See the [inference guide](inference/README.md) for local video replay and other inference modes.

### 2.4 Evaluation

Prepare benchmark cases in `data/cases.jsonl` and keep the reference annotations in `data/references.jsonl`. Run `inference/batch.py` to generate predictions, then use `evaluation/score.py` to match them to references by benchmark and question ID.

```bash
python -m inference.batch --model checkpoints/imagining \
  --cases data/cases.jsonl > data/predictions.jsonl
python -m evaluation.score --references data/references.jsonl \
  --predictions data/predictions.jsonl
```

The scorer reports task scores and a question-weighted score for each benchmark. The [evaluation guide](evaluation/README.md) lists all six benchmarks and their scoring protocols. ProactiveVideoQA and OmniPro also require official metric code and judge settings for open-ended responses.

The paper’s appendix details the evaluation protocol for each benchmark and model, including input sampling, prompts, response timing and scoring criteria.

## 3 Citation

```bibtex
@misc{he2026imaginingtextonlytrainingstreaming,
  title = {Imagining: Text-Only Training for Streaming Omni-Modal Interaction},
  author = {Haolin He and Zheqi Dai and Yuan Feng and Kexin Huang and Yudi Shi and Qi Chen and Dongchao Yang and Ziyue Jiang and Qize Yang and Hangrui Hu and Yunfei Chu and Qiuqiang Kong},
  year = {2026},
  eprint = {2612.38500},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.38500},
}
```

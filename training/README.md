# Training

Fine-tune the language component of Qwen3-Omni while keeping the vision and audio encoders frozen. The [training prompt](../prompts/training.txt) asks the model to imagine the stream from text.

## Setup

Run commands from the repository root with Python 3.11+. Install matching builds of PyTorch and torchvision for your hardware, then install the dependencies. The distributed example also uses DeepSpeed.

```bash
python -m pip install -r requirements.txt
python -m pip install deepspeed
```

Use a compatible Qwen3-Omni Thinker checkpoint and processor at `checkpoints/base`. The [loader](../model_io.py) uses local files or the existing cache by default. To load from a model hub, set `HF_ENDPOINT` before starting Python and pass the model ID to `--model`.

## Fine-tune

Use the [data pipeline](../pipeline/) to write `data/dialogues/train.jsonl` and `data/dialogues/validation.jsonl`. Each row needs `messages` with a system message followed by user and assistant pairs.

Set `REPLY_WEIGHT` to your choice of λ in the recommended range **10–30**. Keep it fixed for training and checkpoint selection. The trainer weights tokens in non-silent replies by λ and tokens in `[silence]` turns by 1. Omitting `--reply-weight` gives all supervised tokens equal weight.

```bash
torchrun --nproc-per-node=8 -m training.sft \
  --model checkpoints/base --data data/dialogues --output checkpoints/imagining \
  --steps 500 --accumulation 16 --reply-weight "$REPLY_WEIGHT" \
  --deepspeed training/zero3.json
```

This example uses one dialogue per GPU per microbatch, giving 128 dialogues per update. Every 50 steps the trainer evaluates and saves a checkpoint. It writes the model with the lowest validation loss and its processor to `checkpoints/imagining` for [inference](../inference/).

The loss covers assistant replies, their end markers and the following newlines. The trainer divides each dialogue’s weighted loss by its original supervised token count, then averages across dialogues. System and user tokens carry no loss.

# Streaming inference

Use an Imagining checkpoint and processor, such as the output of [training](../training/). The [inference prompt](../prompts/inference.txt) drops the instruction to imagine the stream. The model now receives frames and, optionally, synchronized audio.

## Replay a local video

Run from the repository root with Python 3.11+, matching PyTorch and torchvision builds, and `ffmpeg` and `ffprobe` on your `PATH`. Set `VIDEO` to the path of a local video and `QUESTION` to your request.

```bash
python -m pip install -r requirements.txt
python -m inference.stream --model checkpoints/imagining \
  --video "$VIDEO" --audio --question "$QUESTION"
```

Omit `--audio` for video-only input. `--fps` controls the number of frames per second and defaults to 2. The [checkpoint loader](../model_io.py) uses local files or the existing cache unless you set `HF_ENDPOINT` before starting Python.

Each output line gives the end time of one interval in seconds and the model’s `reply`, including `[silence]` when it waits. Each step re-encodes the observations and model replies so far. Long clips can take substantially longer to process.

For benchmark runs, use [`inference.batch`](batch.py) with the [case formats and scoring commands](../evaluation/).

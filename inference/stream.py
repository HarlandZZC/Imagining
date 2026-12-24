"""Replay local video in causal one-second turns with optional synchronized audio."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from prompts import INFERENCE


def media_info(path):
    result = subprocess.check_output(['ffprobe', '-v', 'error', '-show_format', '-show_streams',
                                      '-of', 'json', str(path)])
    info = json.loads(result)
    video = next(s for s in info['streams'] if s['codec_type'] == 'video')
    return float(video.get('duration') or info['format']['duration']), any(
        s['codec_type'] == 'audio' for s in info['streams'])


def chunks(path, *, audio, fps=2, start=0., end=None):
    """Decode one interval at a time. No later frames or audio enter earlier turns."""
    import av
    duration, has_audio = media_info(path)
    if end is None:
        end = duration
    if not 0 <= start < end <= duration + 1e-4 or fps < 1:
        raise ValueError(f'Invalid media interval {start}..{end} for {duration} seconds')
    if audio and not has_audio:
        raise ValueError('Audio was requested for a video with no audio stream')
    for i in range(math.ceil(end - start)):
        left, right = start + i, min(start + i + 1, end)
        seek = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-ss', str(left), '-i', str(path), '-t', str(right-left)]
        # Retain source timestamps when picking frames, including short tail intervals.
        with tempfile.TemporaryDirectory() as temp:
            clip = Path(temp) / 'clip.mkv'
            subprocess.run(seek + ['-map', '0:v:0', '-an', '-c:v', 'ffv1', '-threads', '1', str(clip)], check=True)
            with av.open(str(clip)) as media:
                frames = list(media.decode(video=0))
                if not frames:
                    raise ValueError(f'No video frames in interval {left}..{right}')
                sampled = [frames[min(len(frames)-1, int(k*len(frames)/fps))].to_ndarray(format='rgb24')
                           for k in range(fps)]
        waveform = None
        if audio:
            raw = subprocess.check_output(seek + ['-map', '0:a:0', '-ar', '16000', '-ac', '1', '-f', 'f32le', '-'])
            waveform = np.frombuffer(raw, dtype='<f4').copy()
            if not len(waveform):
                raise ValueError(f'No audio samples in interval {left}..{right}')
        yield right, np.stack(sampled), waveform


def message(role, text):
    return f'<|im_start|>{role}\n{text}<|im_end|>\n'


class StreamModel:
    def __init__(self, checkpoint):
        import torch
        from model_io import load_processor, load_thinker
        self.processor = load_processor(checkpoint)
        self.model = load_thinker(checkpoint, device_map='auto', dtype=torch.bfloat16).eval()

    def respond(self, history, videos, sounds, fps, max_new_tokens):
        import torch
        processor = self.processor
        prompt = history + '<|im_start|>assistant\n'
        inputs = processor(text=prompt, videos=videos or None, audio=sounds or None,
            fps=fps, do_sample_frames=False, use_audio_in_video=bool(sounds), return_tensors='pt')
        inputs = inputs.to(self.model.device, self.model.dtype)
        with torch.inference_mode():
            result = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                         use_audio_in_video=bool(sounds))
        return processor.tokenizer.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def replay(self, source, question, *, audio=False, fps=2, max_new_tokens=64,
               start=0., end=None, events=(), question_time=None):
        processor = self.processor
        history = message('system', INFERENCE)
        videos, sounds = [], []
        marker = processor.tokenizer.vision_bos_token + processor.tokenizer.video_token + processor.tokenizer.vision_eos_token
        previous = start
        asked = False
        for time, frames, waveform in chunks(source, audio=audio, fps=fps, start=start, end=end):
            videos.append(frames)
            if audio:
                sounds.append(waveform)
            text = marker
            if not asked and (question_time is None or question_time <= time):
                text += question
                asked = True
            for event in events:
                if previous < event['time'] <= time or previous == start == event['time']:
                    text += '\n' + event['text']
            history += message('user', text)
            reply = self.respond(history, videos, sounds, fps, max_new_tokens)
            history += message('assistant', reply)
            previous = time
            yield {'time': time, 'reply': reply}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--question', required=True)
    parser.add_argument('--audio', action='store_true')
    parser.add_argument('--fps', type=int, default=2)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    args = parser.parse_args()
    for reply in StreamModel(args.model).replay(args.video, args.question, audio=args.audio,
            fps=args.fps, max_new_tokens=args.max_new_tokens):
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

"""Native sampling and decision windows for the four scheduled-query benchmarks."""
from bisect import bisect_left, bisect_right
import math
import subprocess

import av
import numpy as np

from prompts import INFERENCE
from .stream import media_info, message


class Source:
    def __init__(self, path):
        self.path = path
        self.duration, self.audio = media_info(path)
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            self.fps = float(stream.average_rate)
            origin = (stream.start_time or 0) * stream.time_base
            self.times = [float(frame.pts * frame.time_base - origin) for frame in container.decode(stream)]
        if not self.times or self.times != sorted(self.times):
            raise ValueError('Expected presentation-ordered video frames')

    def fetch(self, indices):
        needed = set(indices)
        rgb = {}
        if needed:
            with av.open(str(self.path)) as container:
                for i, frame in enumerate(container.decode(video=0)):
                    if i in needed:
                        rgb[i] = frame.to_ndarray(format='rgb24')
                        if len(rgb) == len(needed):
                            break
        if rgb.keys() != needed:
            raise ValueError('Could not decode requested frames')
        return rgb

    def sound(self, left, right):
        if not self.audio:
            raise ValueError('This audiovisual question requires a source audio stream')
        data = subprocess.check_output(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(left),
            '-i', str(self.path), '-t', str(right-left), '-map', '0:a:0', '-ac', '1',
            '-ar', '16000', '-f', 'f32le', '-'])
        samples = np.frombuffer(data, dtype='<f4').copy()
        if not len(samples):
            raise ValueError('The requested audio interval is empty')
        return samples


def prefix_indices(bench, source, start, end):
    times, fps = source.times, source.fps
    if end <= start and bench != 'ovbench':
        return []
    if bench == 'ovbench':
        left = bisect_left(times, max(start, end-32)-1e-7)
        right = bisect_right(times, end+1e-7)-1
        indices = list(reversed(range(right, left-1, -max(1, round(fps/2)))))
        if len(indices) > 64:
            indices = [indices[k] for k in np.linspace(0, len(indices)-1, 64).astype(int)]
        return indices
    if bench == 'odv_bench':
        length = int((min(end, len(times)/fps-.1)-start)*fps)
        if length <= 0:
            return []
        n = min(length, 2048, max(4, int(length/fps+1)))
        cuts = np.linspace(0, length, n+1).astype(int)
        return [int(start*fps) + int((a+b-1)//2) for a, b in zip(cuts, cuts[1:])]
    phase = .9 if bench == 'streamingbench' else 0.
    targets = np.arange(start+phase, end-1e-8, 1.)
    return [j for t in targets if 0 <= (j := bisect_right(times, t+1e-7)-1) < len(times)]


def continuation(bench, source, left, right):
    times = source.times
    lo, hi = bisect_right(times, left+1e-7), bisect_right(times, right+1e-7)-1
    if hi < lo:
        return []
    if bench == 'ovbench':
        return list(reversed(list(range(hi, lo-1, -max(1, round(source.fps/2))))[:2]))
    if bench == 'odv_bench':
        return [(lo+hi)//2]
    if bench == 'streamingbench':
        return prefix_indices(bench, source, left, min(right, source.duration))
    return [lo]


def window(model, source, bench, question, at, start, audio, cap, follow):
    if not 0 <= start <= at:
        raise ValueError('Invalid public query interval')
    left = max(start, at-32) if bench == 'ovbench' else start
    end = min(at, source.duration)
    first = prefix_indices(bench, source, left, end) if left <= end else []
    later = [continuation(bench, source, at+i-1, at+i) for i in range(1, follow+1)]
    frames = source.fetch([*first, *(i for group in later for i in group)])
    history = message('system', INFERENCE)
    tok = model.processor.tokenizer
    marker = tok.vision_bos_token + tok.video_token + tok.vision_eos_token
    videos, sounds, replies = [], [], []
    counter = 0

    def turn(indices, l, r, text, generate):
        nonlocal history, counter
        if indices:
            videos.append(np.stack([frames[k] for k in indices]))
            if audio:
                sounds.append(source.sound(l, r))
            labels = ''.join(f'Frame{counter+j+1} at {source.times[k]:.3f}s:\n'
                             for j,k in enumerate(indices)) if bench == 'ovbench' else ''
            text = marker + labels + text
            counter += len(indices)
        history += message('user', text)
        reply = model.respond(history, videos, sounds, 2 if bench=='ovbench' else 1, cap) if generate else '[silence]'
        history += message('assistant', reply)
        return reply

    # Bind each frame to a one-second observation, and ask at T even at EOF.
    n = max(1, math.ceil(max(0., end-left)-1e-8))
    groups = [[] for _ in range(n)]
    for i in first:
        groups[max(0, min(n-1, int(source.times[i]-left)))].append(i)
    for j, group in enumerate(groups):
        if group or j == n-1:
            last = j == n-1 and at <= source.duration
            if not group and not last:
                continue
            reply = turn(group, left+j, min(left+j+1, end), question if last else '', last)
    if at > source.duration:
        reply = turn([], at, at, question, True)
    replies.append({'time': at, 'reply': reply})
    for i, ids in enumerate(later, 1):
        if bench != 'ovo_bench' and replies[-1]['reply'].strip() not in ('', '[silence]'):
            break
        if ids:
            reply = turn(ids, at+i-1, min(at+i, source.duration), '', True)
            replies.append({'time': at+i, 'reply': reply})
    return replies


def run(model, case, root, cap):
    bench = case['benchmark']
    source = Source(root / case['video'])
    start = float(case.get('start', 0))
    if bench == 'ovo_bench' and 'probes' in case:
        return [window(model, source, bench, p['question'], p['time'], 0., False, cap, 0)[0]
                for p in case['probes']]
    if bench == 'streamingbench' and 'polls' in case:
        if not case['polls']:
            raise ValueError('Expected at least one public poll')
        for poll in case['polls']:
            result = window(model, source, bench, poll['question'], poll['time'], start, False, cap, 0)
            if 'yes' in result[0]['reply'].lower():
                return window(model, source, bench, case['question'], poll['time'], start, False, cap, 0)
        return result
    if bench not in ('ovbench', 'odv_bench', 'ovo_bench', 'streamingbench'):
        raise ValueError('Use a continuous session for this benchmark')
    return window(model, source, bench, case['question'], case['query_time'], start,
                  bool(case.get('audio', False)), cap, 2)

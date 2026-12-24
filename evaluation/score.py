"""Score matched native question IDs, then weight task metrics by original question count."""
import argparse
from collections import defaultdict
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import re
import tempfile

from service import complete
from .counts import parse_count
from .pauc import judge_annotation


# OmniPro's content rubric for matched free-text responses.
OMNIPRO_RUBRIC = """You are evaluating the quality of a streaming video assistant's response.

Task context: The user is watching a video stream and asked the assistant to monitor for specific events/conditions. When triggered, the assistant should provide an accurate and relevant response.

User's original question: {question}

Ground truth (what actually happened): {gt_response}

Model's prediction: {pred_response}

Rate the model's response on a scale of 1-5:
- 5: Perfect match — captures the same event/information accurately
- 4: Good — mostly correct, minor differences in detail
- 3: Acceptable — captures the right event but with notable inaccuracies
- 2: Poor — partially relevant but significantly wrong or vague
- 1: Wrong — completely irrelevant or describes wrong event

Respond with ONLY a JSON object: {{"score": <int>, "explanation": "<brief reason>"}}"""


def load_rows(path):
    result = {}
    with path.open() as src:
        for line in src:
            row = json.loads(line)
            key = (row['benchmark'], str(row['id']))
            if key in result:
                raise ValueError(f'Duplicate question {key}')
            result[key] = row
    if not result:
        raise ValueError('Empty input file')
    return result


@lru_cache(maxsize=None)
def official(root, source):
    if root is None:
        raise ValueError(f'Supply the upstream checkout containing {source}')
    path = root / source
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def spoken(turn):
    text = turn['reply'].strip()
    return '' if text == '[silence]' else text


@lru_cache(maxsize=None)
def pauc_metric(source):
    if source is None:
        raise ValueError('Supply --pva-source with the benchmark checkout or its PAUC metric file')
    if source.is_dir():
        # The pinned checkout ships one metric script. A standalone metric file is also supported.
        files = [p for p in (source / 'pauc').glob('*.py') if not p.name.startswith('_')]
        if len(files) != 1:
            raise ValueError('Supply the Python file that defines stat_metric with --pva-source')
        source = files[0]
    return official(source.parent, source.name).stat_metric


def pva(case, turns, args):
    metric = pauc_metric(args.pva_source)
    emissions = [(turn['time'], text) for turn in turns if (text := spoken(turn))]

    def judge(messages):
        return complete(messages, args.pva_judge, 16)

    annotation = judge_annotation(case['annotation'], emissions, judge)
    with tempfile.TemporaryDirectory() as folder:
        scored = Path(folder) / 'scores.json'
        scored.write_text(json.dumps([annotation]), encoding='utf-8')
        result = metric(scored, omega=args.omega)
    return result['mean_auc'] * result['num_turns'], result['num_turns']


def omnipro(case, turns, args):
    source = official(args.omnipro_source, 'scripts/compute_online_metrics.py')
    annotation = case['annotation']
    emissions = []
    last = None
    for t in turns:
        text = spoken(t)
        if text:
            if last is not None and t['time'] - last <= 2:
                emissions[-1]['raw'] += ' ' + text
            else:
                emissions.append({'t_sec': t['time'], 'raw': text})
            last = t['time']
    if annotation['task'] in ('snapshot_counting', 'dedup_counting', 'cumulative_counting'):
        for event in emissions:
            value = parse_count(event['raw'])
            event['parsed'] = {'count': value, 'valid': value is not None}

    def judge(question, reference, predicted):
        text = OMNIPRO_RUBRIC.format(question=question, gt_response=reference, pred_response=predicted)
        value = json.loads(complete([{'role': 'user', 'content': text}], args.omnipro_judge, 256))
        if type(value.get('score')) is not int or not 1 <= value['score'] <= 5:
            raise ValueError('Invalid OmniPro judgment')
        return value

    result = source.score_sample(dict(annotation, predictions=emissions), 3., judge)
    hits = sum(t['label'] == 'TP' for t in result['predictions'])
    return 2 * hits, len(emissions) + len(annotation['ground_truth'])


def components(case, pred, args):
    bench, task = case['benchmark'], case['task']
    turns = pred['turns']
    forward = bench == 'ovo_bench' and task.upper() in ('REC', 'SSR', 'CRR')
    if any(t['time'] < 0 for t in turns):
        raise ValueError('Decision times must be nonnegative')
    if not forward and any(a['time'] > b['time'] for a, b in zip(turns, turns[1:])):
        raise ValueError('A continuous session must be chronological')
    if bench == 'proactivevideoqa':
        return pva(case, turns, args)
    if bench == 'omnipro':
        return omnipro(case, turns, args)
    if forward:
        points = case['points']
        if not points or len(points) != len(turns):
            raise ValueError('One reply (including silence) required per forward test point')
        hits = 0
        for point, turn in zip(points, turns):
            if turn['time'] != point['time']:
                raise ValueError('Forward test point time mismatch')
            reply, target = spoken(turn), str(point['answer'])
            if task.upper() == 'REC':
                hits += ''.join(re.findall(r'\d+', reply)) == target
            else:
                hits += target in reply or reply == target[0]
        return hits, len(points)
    if bench == 'streamingbench' and 'target_phrase' in case:
        if not turns:
            return 0, 1
        last = turns[-1]
        return int(abs(last['time'] - case['reference_time']) <= 2 and case['target_phrase'] in spoken(last)), 1
    if bench not in ('streamingbench', 'ovbench', 'odv_bench', 'ovo_bench'):
        raise ValueError(f'Unknown benchmark {bench}')
    allowed = {case['query_time'] + i for i in range(3)}
    replies = [spoken(t) for t in turns if t['time'] in allowed and spoken(t)]
    candidates = replies if bench == 'ovo_bench' else replies[:1]
    hit = any(text[0] in case['letters'] and text[0] == case['answer'] for text in candidates)
    return int(hit), int(bool(replies)) if bench == 'odv_bench' else 1


def summarize(refs, preds, args):
    if refs.keys() != preds.keys():
        raise ValueError(f'Question membership differs: missing {len(refs.keys()-preds.keys())}, unexpected {len(preds.keys()-refs.keys())}')
    groups = defaultdict(lambda: defaultdict(list))
    for key, case in refs.items():
        groups[key[0]][case['task']].append(components(case, preds[key], args))
    result = {}
    for bench, groups_by_task in groups.items():
        tasks = {}
        for task, values in groups_by_task.items():
            den = sum(d for _, d in values)
            value = sum(n for n, _ in values) / den if den else 0.
            if bench == 'omnipro':
                value = round(value, 4)
            tasks[task] = {'questions': len(values), 'denominator': den, 'score': value}
        total = sum(v['questions'] for v in tasks.values())
        result[bench] = {'questions': total, 'tasks': tasks, 'score_100':
            100 * sum(v['questions'] * v['score'] for v in tasks.values()) / total}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--references', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--pva-source', type=Path)
    p.add_argument('--omnipro-source', type=Path)
    p.add_argument('--pva-judge', help='Model for ProactiveVideoQA content judgments')
    p.add_argument('--omnipro-judge', help='Model for OmniPro content judgments')
    p.add_argument('--omega', choices=(0., .5, 1.), type=float, default=.5)
    args = p.parse_args()
    print(json.dumps(summarize(load_rows(args.references), load_rows(args.predictions), args), indent=2))


if __name__ == '__main__':
    main()

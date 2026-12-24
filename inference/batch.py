"""Run independent local media sessions and serialize predictions for the scorer."""
import argparse
import json
from pathlib import Path
from .stream import StreamModel
from .scheduled import run as scheduled_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--cases', required=True, type=Path)
    p.add_argument('--max-new-tokens', type=int, default=64)
    args = p.parse_args()
    model = StreamModel(args.model)
    with args.cases.open() as src:
        for line in src:
            case = json.loads(line)
            turns = [] if 'sessions' in case else scheduled_run(model, case, args.cases.parent, args.max_new_tokens)
            for session in case.get('sessions', []):
                media = args.cases.parent / session['video']
                ticks = model.replay(media, session['question'], audio=session.get('audio', False),
                    fps=session.get('fps', 2), start=session.get('start', 0), end=session.get('end'),
                    events=session.get('events', ()), question_time=session.get('question_time'),
                    max_new_tokens=args.max_new_tokens)
                retain = session.get('keep_times')
                selected = [t for t in ticks if retain is None or t['time'] in retain]
                if retain is not None and len(selected) != len(set(retain)):
                    raise ValueError(f'Unobserved decision time in {case["id"]}')
                turns.extend(selected)
            print(json.dumps({'benchmark': case['benchmark'], 'id': case['id'], 'turns': turns},
                             ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

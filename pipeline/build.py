"""Generate training and validation dialogues with a text model and a task catalog."""
import argparse
import filecmp
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

from service import author_backend_fingerprint
from .generate import CARDS, generate_dialogue, load_cards
from .full_record.common import digest
from .full_record.isolation import corpus_allowed


def write_once(path, chunks):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.writelines(chunks)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if not filecmp.cmp(tmp.name, path, shallow=False):
                raise ValueError(f'Conflicting output at {path}')


def build(args):
    if not args.model or not args.model.strip():
        raise ValueError('Supply a nonempty author model with --model')
    documents, doc_ids, passages = [], set(), set()
    with args.corpus.open() as src:
        for line in src:
            doc = json.loads(line)
            identifier, text = doc['id'], doc['text'].strip()
            if identifier is None or identifier == '' or identifier in doc_ids or text in passages:
                raise ValueError('Expected unique document IDs and passages')
            if not corpus_allowed(text):
                raise ValueError('Expected an independent plain-text passage')
            documents.append(text)
            doc_ids.add(identifier)
            passages.add(text)
    catalog = getattr(args, 'cards', None)
    cards = load_cards(catalog) if catalog is not None else CARDS
    tasks = sorted(set(args.task or cards))
    unknown = set(tasks) - cards.keys()
    if unknown:
        raise ValueError(f'Unknown task card IDs: {", ".join(sorted(unknown))}')
    sizes = {'train': args.train_per_task, 'validation': args.validation_per_task}
    if min(sizes.values()) < 0 or not sum(sizes.values()):
        raise ValueError('Specify a positive total number of records')
    if len(documents) < len(tasks) * sum(sizes.values()):
        raise ValueError('Provide a distinct source document for each requested dialogue')
    random.Random(args.seed).shuffle(documents)
    with args.corpus.open('rb') as src:
        corpus_hash = hashlib.file_digest(src, 'sha256').hexdigest()
    plan = {'corpus_sha256': corpus_hash, 'seed': args.seed, 'tasks': tasks, 'sizes': sizes,
            'task_cards_sha256': digest([cards[task] for task in tasks]),
            'author_backend_sha256': author_backend_fingerprint(),
            'model': args.model, 'max_tokens': args.max_tokens}
    write_once(args.out / 'plan.json', [json.dumps(plan, sort_keys=True).encode()])
    ordinal = 0
    for split, size in sizes.items():
        paths = []
        for task in tasks:
            card = cards[task]
            for _ in range(size):
                target = args.out / 'records' / split / f'{ordinal:07d}.json'
                if not target.exists():
                    row = generate_dialogue(card, documents[ordinal], model=args.model,
                                            seed=args.seed, ordinal=ordinal, max_tokens=args.max_tokens)
                    write_once(target, [(json.dumps(row, ensure_ascii=False) + '\n').encode()])
                paths.append(target)
                ordinal += 1
        write_once(args.out / f'{split}.jsonl', (path.read_bytes() for path in paths))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True, help='JSONL with one unique id and English text per document')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', required=True, help='Text model used to generate each dialogue')
    p.add_argument('--cards', type=Path, help='Use your own JSON task card catalog')
    p.add_argument('--task', action='append', help='ID in the catalog. Repeat to select multiple tasks.')
    p.add_argument('--train-per-task', type=int, default=500)
    p.add_argument('--validation-per-task', type=int, default=25)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-tokens', type=int, default=32768)
    build(p.parse_args())


if __name__ == '__main__':
    main()

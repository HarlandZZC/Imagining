"""Ask a text model for one complete dialogue and export a validated training row."""
import argparse
import json
from pathlib import Path

from prompts import TRAINING
from service import complete_author
from .full_record.choice_shuffle import shuffle, validate_shuffled
from .full_record.common import digest
from .full_record.compact import expand_compact, validate_compact
from .full_record.export import render_dialogue
from .full_record.prompts import assemble_prompt
from .full_record.validate import parse_record

FORMAT_CARDS = Path(__file__).with_name('task_cards.json')


def load_cards(path):
    cards = {}
    for card in json.loads(path.read_text(encoding='utf-8')):
        identifier = card['id']
        if identifier in cards:
            raise ValueError(f'Duplicate task card ID: {identifier}')
        cards[identifier] = card
    if not cards:
        raise ValueError('The task card catalog is empty')
    return cards


CARDS = load_cards(FORMAT_CARDS)


def target_kind(turn, card, assignment):
    family = turn['format']
    simple = {'silence': 'silence', 'choice': 'choice_letter', 'yes_no': 'binary', 'integer': 'integer'}
    if family in simple:
        return simple[family]
    params = assignment['values']['format_parameters']
    if 'vocabulary' in params:
        return 'enum'
    if 'exact_text' in params:
        return 'exact_text'
    if 'Position' in card['response_formats'].get(family, {}).get('pattern', ''):
        return 'position'
    return 'open_text'


def export(record, card, assignment):
    result = validate_compact(record, card, assignment)
    if not result['passed']:
        raise ValueError(result['errors'])
    if any('options' in t for b in record['blocks'] for t in b.get('turns', [])):
        record, receipt = shuffle(record)
        result = validate_shuffled(record, card, assignment, receipt)
        if not result['passed']:
            raise ValueError(result['errors'])
    expanded, errors = expand_compact(record, card, assignment)
    if errors:
        raise ValueError(errors)
    return {'id': digest([card['id'], record]), 'task': card['id'],
            'messages': render_dialogue(expanded, card, TRAINING),
            'targets': [{'second': b['second'], 'kind': target_kind(t, card, assignment)}
                        for b in expanded['blocks'] for t in b['turns']]}


def generate_dialogue(card, passage, *, model, seed, ordinal, max_tokens):
    compiled = assemble_prompt(card, seed=seed, ordinal=ordinal, corpus_sampler=lambda: {
        'language_bucket': 'en', 'excerpt': passage})
    prompt = compiled['prompt']
    messages = [
        {'role': 'system', 'content': prompt['system']},
        {'role': 'user', 'content': prompt['user_text']},
    ]
    response = complete_author(messages, model, max_tokens)
    return export(parse_record(response), card, compiled['assignment'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cards', type=Path, help='Use your own JSON task card catalog')
    parser.add_argument('--task', required=True, help='ID in the task card catalog')
    parser.add_argument('--passage', required=True, help='Independent English inspiration text')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ordinal', type=int, default=0)
    parser.add_argument('--model', required=True, help='Text model used to generate the dialogue')
    parser.add_argument('--max-tokens', type=int, default=32768)
    args = parser.parse_args()
    cards = load_cards(args.cards) if args.cards is not None else CARDS
    if args.task not in cards:
        parser.error(f'Unknown task {args.task!r}. Available IDs: {", ".join(sorted(cards))}')
    row = generate_dialogue(cards[args.task], args.passage, model=args.model, seed=args.seed,
                            ordinal=args.ordinal, max_tokens=args.max_tokens)
    print(json.dumps(row, ensure_ascii=False))


if __name__ == '__main__':
    main()

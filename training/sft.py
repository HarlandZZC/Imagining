"""Run supervised fine-tuning on every assistant reply and its turn terminator."""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from prompts import TRAINING


def encode(messages, tokenizer, reply_weight=None):
    if (len(messages) < 3 or len(messages) % 2 != 1 or messages[0]['role'] != 'system'):
        raise ValueError('Expected a system message followed by complete user/assistant pairs')
    if reply_weight is not None and (not math.isfinite(reply_weight) or reply_weight <= 0):
        raise ValueError('The non-silent reply weight must be finite and positive')
    ids, weights = [], []
    for i, message in enumerate(messages):
        role = ('system' if i == 0 else 'user' if i % 2 else 'assistant')
        if message['role'] != role:
            raise ValueError(f'Unexpected role at message {i}')
        content = TRAINING if i == 0 else message['content']
        prefix = tokenizer.encode(f'<|im_start|>{role}\n', add_special_tokens=False)
        body = tokenizer.encode(content + '<|im_end|>\n', add_special_tokens=False)
        ids.extend(prefix + body)
        weight = 0 if role != 'assistant' else 1
        if role == 'assistant' and content != '[silence]' and reply_weight is not None:
            weight = reply_weight
        weights.extend([0] * len(prefix) + [weight] * len(body))
    return ids, weights


class Collator:
    def __init__(self, tokenizer, reply_weight=None):
        self.tokenizer = tokenizer
        self.reply_weight = reply_weight

    def __call__(self, rows):
        encoded = [encode(row['messages'], self.tokenizer, self.reply_weight) for row in rows]
        length = max(len(ids) for ids, _ in encoded)
        ids = torch.full((len(rows), length), self.tokenizer.pad_token_id, dtype=torch.long)
        weights = torch.zeros_like(ids, dtype=torch.float32)
        mask = torch.zeros_like(ids)
        for i, (tokens, targets) in enumerate(encoded):
            end = len(tokens)
            ids[i, :end] = torch.tensor(tokens)
            weights[i, :end] = torch.tensor(targets)
            mask[i, :end] = 1
        return {'input_ids': ids, 'attention_mask': mask, 'labels': weights}


def rehearsal_loss(logits, tokens, weights):
    # Shift within each dialogue. Restrict the expensive fp32 softmax to targets.
    losses = []
    for scores, ids, values in zip(logits[:, :-1], tokens[:, 1:], weights[:, 1:]):
        active = values > 0
        ce = F.cross_entropy(scores[active].float(), ids[active], reduction='none')
        losses.append((ce * values[active]).mean())
    return torch.stack(losses).mean()


def data_files(directory):
    files = {}
    for split in ('train', 'validation'):
        merged = directory / f'{split}.jsonl'
        if merged.is_file():
            files[split] = str(merged)
        else:
            shards = sorted((directory / split).glob('*.jsonl.gz'))
            if not shards:
                raise FileNotFoundError(f'Missing {merged} or {split}/*.jsonl.gz in {directory}')
            files[split] = [str(path) for path in shards]
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', type=Path, default=Path('data'), help='Directory containing your train and validation splits')
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--accumulation', type=int, default=16, help='Per-worker gradient accumulation')
    # For non-silent replies, the recommended range for --reply-weight is 10 to 30.
    parser.add_argument('--reply-weight', type=float, default=None,
                        help='Optional loss multiplier for non-silent replies. Omit for equal token weights.')
    parser.add_argument('--deepspeed', help='Optional ZeRO configuration file')
    args = parser.parse_args()
    if args.reply_weight is not None and (not math.isfinite(args.reply_weight) or args.reply_weight <= 0):
        parser.error('--reply-weight must be finite and positive')
    files = data_files(args.data)
    from datasets import load_dataset
    from transformers import Trainer, TrainingArguments
    from model_io import load_processor, load_thinker

    class RehearsalTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            weights = inputs.pop('labels')
            outputs = model(**inputs, use_cache=False)
            loss = rehearsal_loss(outputs.logits, inputs['input_ids'], weights)
            return (loss, outputs) if return_outputs else loss

    config = TrainingArguments(output_dir=args.output, max_steps=args.steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, use_cpu=not torch.cuda.is_available(),
        gradient_accumulation_steps=args.accumulation, learning_rate=1e-5,
        weight_decay=0.01, warmup_steps=min(50, args.steps), lr_scheduler_type='cosine_with_min_lr',
        lr_scheduler_kwargs={'min_lr': 1e-6}, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}, eval_strategy='steps',
        eval_steps=50, save_steps=50, load_best_model_at_end=args.steps >= 50,
        metric_for_best_model='eval_loss', greater_is_better=False, prediction_loss_only=True,
        remove_unused_columns=False, report_to=[], deepspeed=args.deepspeed, label_names=['labels'])
    processor = load_processor(args.model)
    model = load_thinker(args.model, dtype=torch.bfloat16)
    model.audio_tower.requires_grad_(False)
    model.visual.requires_grad_(False)
    data = load_dataset('json', data_files=files)
    trainer = RehearsalTrainer(model=model, args=config, train_dataset=data['train'],
        eval_dataset=data['validation'], data_collator=Collator(processor.tokenizer, args.reply_weight))
    trainer.model_accepts_loss_kwargs = False
    trainer.train()
    trainer.save_model(args.output)
    if trainer.is_world_process_zero():
        processor.save_pretrained(args.output)


if __name__ == '__main__':
    main()

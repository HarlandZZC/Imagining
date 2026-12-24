# Data pipeline

Each text model call generates one complete dialogue. A task card sets the goal, input modality, timing and reply format. An independent English passage supplies a topic. The model writes the observations, requests and replies together so they share a timeline.

## Configure a text model

Run from the repository root with Python 3.11+. Set `AUTHOR_ENDPOINT` to the full chat completions URL of your text model server and `AUTHOR_MODEL` to the model name it serves. If the server requires bearer authentication, supply `AUTHOR_API_KEY` through your environment.

The built-in [client](../service.py) sends `model`, `messages` and `max_tokens`. It reads `choices[0].message.content` and requires `finish_reason` to be `stop`. Each request includes the passage. Choose a server appropriate for your corpus.

## Generate one dialogue

Set `PASSAGE` to an English passage. Choose a task from the [sample catalog](task_cards.json) for final counts, repeated yes/no questions or continuous descriptions.

```bash
python -m pipeline.generate --model "$AUTHOR_MODEL" \
  --task formats/continuous_description --passage "$PASSAGE"
```

[`generate.py`](generate.py) checks that every second is present in order and that the number and format of replies match the task card. It labels quiet seconds with `[silence]` and prints a JSONL row. The `messages` field contains the [system prompt](../prompts/training.txt) followed by user and assistant pairs. `targets[i]` gives the second and reply type for `messages[2*i+2]`.

## Build training and validation splits

Prepare `data/passages.jsonl` with a unique `id` and a distinct English `text` per line. Supply one passage per dialogue, independent of the benchmark annotations. Set `CARDS` to the path of a JSON catalog in the [task card format](task_cards.json).

| Catalog | Training dialogues | Validation dialogues | Passages required |
| :--- | ---: | ---: | ---: |
| 3 sample cards included here | 1,500 | 75 | 1,575 |
| 72 cards used in the paper | 36,000 | 1,800 | 37,800 |

The paper selected 25 validation dialogues per card from a larger held-out set. The builder generates the two splits used by the trainer directly. Matching the original experiment requires the full task catalog, source corpus and generation model. The sample catalog illustrates the interfaces.

```bash
python -m pipeline.build --model "$AUTHOR_MODEL" --cards "$CARDS" \
  --corpus data/passages.jsonl --out data/dialogues \
  --train-per-task 500 --validation-per-task 25 --seed 42
```

[`build.py`](build.py) writes `train.jsonl` and `validation.jsonl` for [training](../training/). Use `--task` to select individual cards. To resume, repeat the same command with the same inputs. The builder checks `plan.json` before reusing completed records. The seed controls passage order and task parameters. Model responses can still vary.

## Model adapters

For another text model API, set `AUTHOR_BACKEND` for generation or `JUDGE_BACKEND` for [evaluation](../evaluation/) to the name of an importable Python module. Its `complete` function receives `messages`, `model`, `max_tokens` and `endpoint` as keyword arguments. Each message has a `role` and `content`.

Return a dictionary with nonempty `text` and `complete` set to `True` when generation finishes. The [caller](../service.py) passes `AUTHOR_ENDPOINT` or `JUDGE_ENDPOINT` if set, otherwise `None`. The adapter handles authentication.

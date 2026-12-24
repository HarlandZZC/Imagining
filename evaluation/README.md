# Imagining evaluation

The paper evaluates 23,705 questions across six benchmarks. Follow the [inference setup](../inference/) to run an Imagining checkpoint, or [score existing predictions](#score-predictions). Obtain the annotations and media from the publishers and follow their usage terms. Keep the original question IDs and store scoring references separately from model inputs.

The paper’s appendix details the evaluation protocol for each benchmark and model, including input sampling, prompts, response timing and scoring criteria.

| Dataset and `benchmark` ID | Questions | Sampling and scoring |
| :--- | ---: | :--- |
| [StreamingBench](https://huggingface.co/datasets/mjuicem/StreamingBench) <br> `streamingbench` | 4,500 | Start at 0.9 s and sample at 1 fps. Use audio for audiovisual and sequential tasks. Include earlier questions and reference replies for sequential questions. Score the first nonempty choice, or check the phrase and time for proactive output. |
| [ProactiveVideoQA](https://huggingface.co/datasets/wangyueqian/ProactiveVideoQA) <br> `proactivevideoqa` | 1,427 | Ask once and decide every second. Sample WEB at 2 fps and EGO, TV and VAD at 1 fps. Show TV subtitles at their timestamps. Compute PAUC over answer windows and weight subsets by question count. |
| [OmniPro Online](https://huggingface.co/datasets/RuixiangZhao/OmniPro) <br> `omnipro` | 2,700 | Use 1 fps and available audio from the question to the end. Merge consecutive replies within 2 s and match events within ±3 s. Pool event counts within each task for joint F1. |
| [OVBench](https://huggingface.co/datasets/MCG-NJU/OVBench) <br> `ovbench` | 7,090 | Sample backwards at 2 fps over the last 32 s, up to 64 frames. Present them in chronological order with indices and times. Score the first nonempty choice. |
| [ODV-Bench](https://huggingface.co/datasets/MCG-NJU/ODV-Bench) <br> `odv_bench` | 6,348 | Use the official driving interval, leave 0.1 s at file end and sample the middle of evenly spaced bins at about 1 fps (4–2,048 frames when available). Score accuracy over answered questions in each task. An all-silent task scores zero. |
| [OVO-Bench](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench) <br> `ovo_bench` | 1,640 | Past and current questions accept any correct choice in the response window. Start a fresh session for each forward test point. Pool points within a task and count each original question once for weighting. |

## Run a local session

Set `CHECKPOINT` to the trained model directory, `CASES` to your case file and `PREDICTIONS` to the output path. Each line in the case file is a JSON object with the `benchmark` ID above and the original question `id`. Resolve `video` paths relative to this file. Use seconds on the source media clock.

```bash
python -m inference.batch --model "$CHECKPOINT" --cases "$CASES" > "$PREDICTIONS"
```

**Continuous sessions** (ProactiveVideoQA and OmniPro). Supply a `sessions` list. Each session starts a fresh history and includes `video`, `question`, `fps` and `audio`. Use `start` and `end` to delimit the clip. Each decision is timestamped at the end of its observation. Use `events` with `{time, text}` for public subtitles, `question_time` to delay the request and `keep_times` to select outputs.

**Scheduled queries** (the other four benchmarks). Omit `sessions` and provide `video`, `question` with the original instruction and options, `query_time` and optionally `start` and `audio`. Use the published clip start, including the 900-second floor for OVBench AVA_RAW where applicable. The [reader](../inference/scheduled.py) fills earlier turns with silence and allows up to two additional one-second decisions when new observations arrive.

- For OVO-Bench forward questions, provide `video` and `probes` with one `{time, question}` per test point.
- For StreamingBench proactive output, provide `video`, the original `question`, `start` and ordered `polls` with `{time, question}`. Each poll replays a fresh prefix. The first affirmative poll triggers the content question at that time.

## Score predictions

Set `REFERENCES` to your reference JSONL. Provide one reference and one prediction for every `(benchmark, id)`. Each reference identifies its `task`. Each prediction contains `turns` with a `time` in seconds and a decoded `reply`. Preserve `[silence]` or an empty reply on silent ticks. For choices, the scorer checks the query second and the next two seconds. It reports coverage by original question count.

```bash
python -m evaluation.score --references "$REFERENCES" --predictions "$PREDICTIONS"
```

| Reference type | Additional fields |
| --- | --- |
| MCQ | `query_time`, `letters`, `answer`. Use the benchmark's native option order. |
| StreamingBench proactive output | `target_phrase`, `reference_time`. Supply the final query reply and its time (or the final poll when no query fired). |
| OVO forward | `task` is `REC`, `SSR` or `CRR`. `points` contains one `{time, answer}` per official test point in annotation order. Each point starts a fresh session, so timestamps can repeat or decrease. `turns` must contain exactly one output per point in that order, including silence. |
| ProactiveVideoQA | `task` is the subset. `annotation` is the original record with `question_id`, `conversation` and `answer`. Pass `--pva-source PATH` and `--pva-judge MODEL` for content grading. Use `--omega 0`, `0.5`, or `1` (paper main score uses `0.5`). |
| OmniPro Online | `task` is the native task name. `annotation` contains `task`, `question` and original `ground_truth`. Pass `--omnipro-source PATH`. Free-text matches use the model supplied with `--omnipro-judge MODEL`. |

Use ProactiveVideoQA revision `6fe9a3338b3dd02d15a657d293c02986afb91bf1` for PAUC and OmniPro revision `7c72e8117f180bf9a22320c1dc2c005bbe4c4a0f` for temporal matching. `--pva-source` accepts the pinned checkout or a Python metric file defining `stat_metric`. [ProactiveVideoQA code](https://github.com/yellow-binary-tree/ProactiveVideoQA) · [OmniPro code](https://github.com/RuixiangZhao/OmniPro)

For content judgments, set `JUDGE_ENDPOINT` to a full chat completions URL and provide `JUDGE_API_KEY` through your environment if needed. The judge receives the question, reference content and model reply. You can also use a [custom text model adapter](../pipeline/README.md#model-adapters) via `JUDGE_BACKEND`. Failed or malformed judgments interrupt scoring. Rule-based scoring runs locally.

"""Lossless decoding of the user's compact scene format; never invent content."""
from .common import digest
from .sampling import check_assignment
from .validate import validate as validate_expanded
from .state_labels import fields as state_fields


class RejectedCompactOutput(ValueError):
    def __init__(self, report):
        super().__init__("Rejected compact output cannot be exported")
        self.report = report


def expand_compact(record, card, assignment):
    values = check_assignment(assignment, card)
    mode = card["input"]["question_mode"]
    persistent = mode in {"continuous", "poll_then_content"}
    errors = []

    def reject(path, message):
        errors.append({"code": "compact_serialization", "path": path, "message": message})

    raw = record if isinstance(record, dict) else {}
    expected = {"blocks", "task_text"} if persistent else {"blocks"}
    expected |= state_fields(card)
    if not isinstance(record, dict) or set(raw) != expected:
        reject("$", "Only blocks and, for a persistent task, task_text belong in the model output")
    blocks = raw.get("blocks")
    if not isinstance(blocks, list):
        reject("blocks", "Expected the complete ordered list of observation blocks")
        blocks = []
    expanded = {
        "task_id": card["id"], "duration_s": values["duration_s"], "input_modality": values["input_modality"],
        "format_variant": values["format_variant"],
        "format_parameters": values["format_parameters"],
        "task_text": raw.get("task_text", ""), "blocks": [],
    }
    for field in state_fields(card):
        expanded[field] = raw.get(field)
    for index, block in enumerate(blocks):
        location = f"blocks[{index}]"
        if not isinstance(block, dict):
            reject(location, "An observation block must be an object")
            expanded["blocks"].append({})
            continue
        if not {"second", "observation"} <= set(block) or set(block) - {
                "second", "observation", "public_subtitle", "turns"}:
            reject(location, "Blocks require second/observation; only nonempty subtitle/turns may be added")
        if "public_subtitle" in block and not block["public_subtitle"]:
            reject(location + ".public_subtitle", "Omit an empty subtitle")
        actual_turns = block.get("turns")
        turns = []
        if "turns" not in block:
            # Absence is explicitly defined by the user as silence. This only
            # decodes the declared format; it does not repair missing evidence.
            turns = [{"question": "", "options": [], "format": "silence", "reply": "[silence]"}]
        else:
            if not isinstance(actual_turns, list) or not actual_turns:
                reject(location + ".turns", "Omit turns on a silent second; supplied turns must be nonempty")
                actual_turns = []
            for ordinal, turn in enumerate(actual_turns):
                point = location + f".turns[{ordinal}]"
                if mode == "poll_then_content":
                    family = (values["required_formats"][-1]
                              if block.get("second") == values["duration_s"] - 1 and ordinal == 1
                              else "yes_no")
                else:
                    if len(values["required_formats"]) != 1:
                        raise ValueError("Only the registered PO interaction can mix compact reply formats")
                    family = values["required_formats"][0]
                allowed = {"reply"}
                if family == "choice":
                    allowed.add("options")
                if mode in {"query_at_time", "multi_query"}:
                    allowed.add("question")
                if not isinstance(turn, dict):
                    reject(point, "A non-silent turn must be an object")
                    turn = {}
                if "reply" not in turn or set(turn) - allowed:
                    reject(point, "Write only the non-silent reply and the question/options needed for this task")
                if turn.get("reply") == "[silence]":
                    reject(point + ".reply", "Do not write silence outputs; omit the whole turns field")
                if "question" in turn and not turn["question"]:
                    reject(point + ".question", "Omit an inherited empty question")
                turns.append({"question": turn.get("question", ""), "options": turn.get("options", []),
                              "format": family, "reply": turn.get("reply")})
        expanded["blocks"].append({
            "second": block.get("second"), "observation": block.get("observation"),
            "public_subtitle": block.get("public_subtitle", ""), "turns": turns,
        })
    return expanded, errors


def validate_compact(record, card, assignment):
    expanded, errors = expand_compact(record, card, assignment)
    report = validate_expanded(expanded, card, assignment)
    report["checks"]["compact_serialization"] = not errors
    report["errors"].extend(errors)
    report["passed"] = not report["errors"]
    raw_blocks = record.get("blocks", []) if isinstance(record, dict) else []
    raw_blocks = raw_blocks if isinstance(raw_blocks, list) else []
    report["observed"]["implicit_silence_seconds"] = sum(
        isinstance(block, dict) and "turns" not in block for block in raw_blocks)
    report["model_output_metadata_fields"] = 0
    report["serialization"] = "all observations; non-silent turns only"
    report["metadata_bound_by_code"] = True
    report["semantic_repair"] = False
    return report


def scene_record(record, card, system, *, identifier, provenance, demonstration=False, assignment=None,
                 postprocessing=None):
    if postprocessing is None:
        report = validate_compact(record, card, assignment)
    else:
        from .choice_shuffle import validate_shuffled
        report = validate_shuffled(record, card, assignment, postprocessing)
    if not report["passed"]:
        raise RejectedCompactOutput(report)
    values = assignment["values"]
    return {
        "schema": "imagining.compact_complete_scene.v1", "id": identifier,
        "scene": record, "system": system, "task_card": card, "sampling": assignment,
        "checks": report, "provenance": provenance,
        **({"postprocessing": postprocessing} if postprocessing is not None else {}),
        "metadata": {
            "task_id": card["id"], "duration_s": values["duration_s"], "input_modality": values["input_modality"],
            "format_variant": values["format_variant"], "format_parameters": values["format_parameters"],
            "input_parameters": values.get("input_parameters", {}),
            "reply_count": values["reply_count"], "records_per_scene": 1,
            "select_keypoints": False, "split_scene_into_rows": False,
            "retain_all_source_seconds": True, "retain_all_reference_replies": True,
            "silence_encoding": "an observation block without turns means no reply",
            "sft_exported": False, "demonstration_only": demonstration,
            "semantic_acceptance_claimed": False, "task_card_sha256": digest(card),
        },
    }

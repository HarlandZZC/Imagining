"""Shuffle synthetic alternatives without changing any answer's semantic content."""
from copy import deepcopy
import random
import re

from .common import digest

VERSION = "imagining.compact_choice_shuffle.v1"
# V1 used its original ASCII namespace as a hash salt. Freeze those bytes to
# reproduce published option orders and validate receipts issued before the rename.
_V1_SEED_VERSION = bytes.fromhex("6f6d6e697265686561727365").decode("ascii") + ".compact_choice_shuffle.v1"
ORDER_DEPENDENT = re.compile(
    r"\b(?:all|none|both|any)\s+(?:of\s+)?(?:the\s+)?(?:above|below|previous|following)\b"
    r"|\b(?:option|choice|answer)\s+[A-Z]\b|\b[A-Z]\s+(?:and|or)\s+[A-Z]\b"
    r"|\b(?:first|second|third|fourth|fifth|last|previous)\s+(?:option|choice|answer)\b"
    r"|\b[A-Z]\s*/\s*[A-Z]\b|以上|上述选项|以下选项", re.I)


def semantic_projection(record):
    """Replace each choice answer by its actual option text; ignore only option order."""
    value = deepcopy(record)
    for block in value["blocks"]:
        for turn in block.get("turns", []):
            if "options" not in turn:
                continue
            options, reply = turn["options"], turn["reply"]
            if (not isinstance(reply, str) or len(reply) != 1
                    or not "A" <= reply <= chr(64 + len(options))):
                raise ValueError("A shuffle input must have a valid original option letter")
            turn["reply"] = options[ord(reply) - 65]
            turn["options"] = sorted(options)
    return value


def shuffle(record):
    value = deepcopy(record)
    before = digest(semantic_projection(record))
    choices = [turn for block in record["blocks"] for turn in block.get("turns", [])
               if "options" in turn]
    # A later question can refer to an earlier option letter. Preserve the whole
    # dialogue in that case rather than changing a cross-turn referent.
    dependent = any(ORDER_DEPENDENT.search(turn.get("question", "") + "\n" +
                                         "\n".join(turn["options"])) for turn in choices)
    mappings, last_question = [], ""
    for block in value["blocks"]:
        for ordinal, turn in enumerate(block.get("turns", [])):
            if turn.get("question"):
                last_question = turn["question"]
            if "options" not in turn:
                continue
            original = list(turn["options"])
            key = digest({"version": _V1_SEED_VERSION, "question": last_question, "options": original})
            permutation = list(range(len(original)))
            if not dependent:
                random.Random(int(key, 16)).shuffle(permutation)
            mapping = {chr(65 + old): chr(65 + new) for new, old in enumerate(permutation)}
            original_reply = turn["reply"]
            turn["options"] = [original[i] for i in permutation]
            turn["reply"] = mapping[original_reply]
            mappings.append({
                "second": block["second"], "turn": ordinal, "question_content_key": key,
                "old_to_new": mapping, "new_order_old_indices": permutation,
                "original_reply": original_reply, "reply": turn["reply"],
                "identity": permutation == list(range(len(original))),
                "reason": "order_dependent_dialogue_preserved" if dependent else "seeded_uniform_permutation",
            })
    after = digest(semantic_projection(value))
    if before != after:
        raise ValueError("Choice shuffle changed observations, questions or answer semantics")
    return value, {
        "version": VERSION, "source_scene_sha256": digest(record), "result_scene_sha256": digest(value),
        "semantic_projection_sha256": before, "semantic_projection_unchanged": True,
        "choice_turns": len(mappings), "order_dependent_dialogue_preserved": dependent,
        "mappings": mappings, "model_calls": 0,
    }


def validate_shuffled(record, card, assignment, receipt):
    """Validate raw sampling first, then the user's separately authorized permutation.

    Some native synthetic interfaces sample a Yes/No *option order*. Keep that
    original draw immutable in the author receipt; a later verified permutation
    is allowed to change its display order and corresponding answer letter.
    """
    from .compact import validate_compact
    version = receipt.get("version")
    if version not in (VERSION, _V1_SEED_VERSION) or digest(record) != receipt.get("result_scene_sha256"):
        raise ValueError("The shuffled scene no longer matches its permutation receipt")
    source = deepcopy(record)
    references = {(m["second"], m["turn"]): m for m in receipt["mappings"]}
    seen = set()
    for block in source["blocks"]:
        for ordinal, turn in enumerate(block.get("turns", [])):
            if "options" not in turn:
                continue
            key = (block["second"], ordinal)
            entry = references[key]
            permutation = entry["new_order_old_indices"]
            if sorted(permutation) != list(range(len(turn["options"]))):
                raise ValueError("A permutation added or removed alternatives")
            options = [None] * len(permutation)
            for new, old in enumerate(permutation):
                options[old] = turn["options"][new]
            index = ord(turn["reply"]) - 65
            if not 0 <= index < len(permutation):
                raise ValueError("Invalid shuffled answer")
            turn["reply"] = chr(65 + permutation[index])
            turn["options"] = options
            seen.add(key)
    if seen != set(references) or digest(source) != receipt.get("source_scene_sha256"):
        raise ValueError("The exact original author output cannot be reconstructed")
    expected, expected_receipt = shuffle(source)
    expected_receipt["version"] = version
    if record != expected or receipt != expected_receipt:
        raise ValueError("A choice permutation does not replay deterministically")
    report = validate_compact(source, card, assignment)
    if not report["passed"]:
        return report
    report["checks"]["choice_semantics_preserved"] = True
    report["choice_postprocessing"] = {
        "original_sampling_revalidated": True, "exact_original_scene_reconstructed": True,
        "same_options_and_correct_option_text": True, "all_nonchoice_content_unchanged": True,
        "user_authorized_display_permutation": True, "receipt_sha256": digest(receipt),
    }
    return report

"""Registered abstract interfaces only; never benchmark instance content."""
import json
import re

COUNT_TRIGGERS = {"new_completed_occurrence", "new_distinct_identity"}
BOX_TEXT = re.compile(r"\[\s*(?:0(?:\.\d+)?|1(?:\.0+)?)\s*,\s*(?:0(?:\.\d+)?|1(?:\.0+)?)\s*,\s*(?:0(?:\.\d+)?|1(?:\.0+)?)\s*,\s*(?:0(?:\.\d+)?|1(?:\.0+)?)\s*\]")


def valid_box(text):
    if not isinstance(text, str) or not BOX_TEXT.fullmatch(text.strip()):
        return False
    x1, y1, x2, y2 = json.loads(text)
    return 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1


def has_box(text):
    return any(valid_box(match.group()) for match in BOX_TEXT.finditer(text))


def target_styles(card):
    if card["input"].get("requires_target_box"):
        return ["normalized_bbox"]
    return list(card["input"].get("target_reference_probabilities", {}))


def option_content(card):
    return card["response_formats"].get("choice", {}).get("option_content", "text")


def defers_count_to_end(text):
    """Reject an explicit end-only public contract, without inferring scene semantics."""
    sentences = re.split(r"[.!?]", text.casefold())
    report = re.compile(r"\b(?:give|report|output|reply|respond)\b")
    update = re.compile(r"\b(?:whenever|each|every|as soon|when the count increases)\b")
    end = re.compile(r"\bat the end\b|\bwhen (?:the )?(?:view|scene|video|clip|recording) (?:ends|is over)\b")
    running = any(report.search(sentence) and update.search(sentence) for sentence in sentences)
    end_report = any(report.search(sentence) and end.search(sentence)
                     and not re.search(r"\b(?:do not|never|don't)\b", sentence) for sentence in sentences)
    return bool(end_report and not running)


# Numeric four-tuples in box interfaces must have valid geometry.
NUMERIC_BOX = re.compile(r"\[\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*\]")

def invalid_boxes(text):
    return [m.group() for m in NUMERIC_BOX.finditer(text) if not valid_box(m.group())]

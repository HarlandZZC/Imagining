"""Allowlisted author inputs; no benchmark-instance reader or network client."""
import re

FORBIDDEN_CUE = re.compile(
    r"streaming[\s_-]*bench|proactive[\s_-]*video[\s_-]*qa|omni[\s_-]*pro|"
    r"\b(?:ov|odv|ovo|sov)[\s_-]*bench\b|ground[\s_-]*truth|"
    r"\b(?:correct|reference)\s+answer\b|\b(?:evaluation\s+results?|test\s+set)\b|"
    r"\b(?:question|options|choices|assistant|system|user)\s*:|"
    r"/(?:mnt|root)/|\bsk-[A-Za-z0-9_-]{12,}", re.IGNORECASE)


def corpus_allowed(text):
    return isinstance(text, str) and bool(text.strip()) and not FORBIDDEN_CUE.search(text)


def check_registered_card(card, registered):
    """Only narrow admitted sampling choices; never smuggle instance text in a card."""
    if set(card) != set(registered):
        raise ValueError("The task card fields must match the registered abstract card")
    for key in ("id", "task", "description", "response_formats", "last_assessment"):
        if card.get(key) != registered.get(key):
            raise ValueError("Unregistered task text or output rules cannot enter an author request: " + key)
    for key in ("duration_seconds", "reply_count"):
        low, high = card[key]
        if not registered[key][0] <= low <= high <= registered[key][1]:
            raise ValueError("Inspection ranges must stay inside the registered card")
    if set(card["input"]) != set(registered["input"]):
        raise ValueError("Unregistered input fields cannot enter an author request")
    for key, value in card["input"].items():
        expected = registered["input"][key]
        if value != expected:
            raise ValueError("Unregistered input instructions cannot enter an author request")
    if "format_combinations" in card and any(v not in registered["format_combinations"] for v in card["format_combinations"]):
        raise ValueError("Only registered format combinations are allowed")
    return True


def source_manifest():
    return {
        "allowed_sources": ["registered_abstract_task_card", "code_sampled_parameters",
                            "independent_corpus_cue", "prewritten_rules_and_output_illustration"],
        "benchmark_questions_answers_media_or_predictions_in_author_input": False,
        "sealed_test_body_read": False,
        "model_judge_calls": 0,
    }

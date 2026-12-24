"""Sample scene controls, never vocabulary, question types or answer polarity."""
import random

from .common import digest, now
from .schema import expand_card
from .probabilities import draw


def draw_duration(card, rng):
    return rng.randint(*card["duration_seconds"])


def sample(card, *, seed, ordinal=0):
    expanded = expand_card(card)
    seed_material = {"seed": seed, "ordinal": ordinal, "task_card_sha256": digest(card)}
    rng = random.Random(digest(seed_material))
    low, high = card["reply_count"]
    variant = expanded["format_variants"][0]  # fixed by card, never sampled
    if max(low, len(variant["formats"])) >= card["duration_seconds"][1]:
        raise ValueError("No draw can satisfy reply_count < duration_s within this task card")
    rejected = []
    for attempt in range(1, 100001):
        duration = draw_duration(card, rng)
        count = rng.randint(low, high)
        if count < duration:
            break
        rejected.append({"duration_s": duration, "reply_count": count})
    else:
        raise ValueError("No legal duration/reply draw within the finite sampling budget")
    modality = draw(card["input"]["modality_probabilities"], rng)
    inputs = {}
    references = card["input"].get("target_reference_probabilities")
    if references:
        inputs["target_reference"] = draw(references, rng)
    choices = ([int(draw(card["response_formats"]["choice"]["option_count_probabilities"], rng))
                for _ in range(count)] if "choice" in variant["formats"] else [])
    values = {
        "duration_s": duration, "reply_count": count, "input_modality": modality,
        "format_variant": variant["id"], "required_formats": variant["formats"],
        "format_parameters": {}, "choice_counts": choices,
        "last_assessment_second": duration - 1,
    }
    if inputs:
        values["input_parameters"] = inputs
    return {
        "at": now(), **seed_material,
        "sampling_algorithm": "uniform whole-second duration inside the legacy-aligned five-minute interval and reply count with feasibility rejection; explicit weighted option counts, input modality and legacy ODV target reference; no content or polarity sampling",
        "sampling_attempts": attempt, "rejected_draws": rejected,
        "sampled_by": "python_code_before_model_request", "values": values,
    }


def check_assignment(assignment, card):
    if (not isinstance(assignment, dict) or assignment.get("task_card_sha256") != digest(card)
            or assignment.get("sampled_by") != "python_code_before_model_request"):
        raise ValueError("A code-sampled assignment bound to this exact task card is required")
    expected = sample(card, seed=assignment["seed"], ordinal=assignment["ordinal"])
    if assignment.get("values") != expected["values"]:
        raise ValueError("The saved assignment does not replay from its recorded seed and task card")
    if any(assignment.get(key) != expected[key]
           for key in ("sampling_algorithm", "sampling_attempts", "rejected_draws")):
        raise ValueError("The saved sampling trace does not replay from its recorded seed and task card")
    return assignment["values"]

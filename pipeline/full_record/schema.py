"""Validate broad task definitions and the small explicit sampling interface."""
from .definitions import BENCHMARKS
from .native_interfaces import target_styles, option_content
from .probabilities import validate_distribution
from .state_labels import enabled as state_labels_enabled

CHECKS = ["structure", "task_identity", "duration", "consecutive_seconds", "reply_count",
          "last_second_assessment", "per_turn_format", "required_format_coverage",
          "public_question_interface", "sampled_values", "replies_less_than_duration"]
MARKERS = {"video": "[Video-Only]", "audio_video": "[Audio-Visual]"}


def expand_card(card, modality=None):
    if not isinstance(card, dict) or set(card) - {
            "id", "task", "input", "response_formats", "duration_seconds",
            "reply_count", "last_assessment", "format_combinations", "description"}:
        raise ValueError("Unexpected task card fields")
    for name in ("duration_seconds", "reply_count"):
        bounds = card[name]
        if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(n) is not int for n in bounds)
                or not (0 if name == "duration_seconds" else 1) <= bounds[0] <= bounds[1]):
            raise ValueError(name + " must contain valid inclusive integer bounds")
    incoming = card["input"]
    permitted_input = {
        "modality_probabilities", "chunk_seconds", "observation_formats", "question_format",
        "question_mode", "question_scope", "response_trigger", "allow_inherited_question",
        "target_reference_probabilities", "requires_target_box", "allow_initial_options_only",
    }
    if set(incoming) - permitted_input:
        raise ValueError("Removed vocabulary, question-type or evidence-channel controls cannot be reintroduced")
    modes = validate_distribution(incoming["modality_probabilities"], allowed=MARKERS)
    modality = modality or next(iter(modes))
    if modality not in modes:
        raise ValueError("Record modality is not admitted by this task card")
    if incoming["observation_formats"] != {k: MARKERS[k] + "{description}" for k in modes}:
        raise ValueError("Input markers must match admitted video/audiovisual modalities")
    if incoming["question_format"] != "[Text]{question}":
        raise ValueError("The public question channel must remain text")
    if incoming["chunk_seconds"] != 1 or card["last_assessment"] != "last_second":
        raise ValueError("Keep one-second observations and a final-second assessment")
    if card["duration_seconds"][1] > 1800:
        raise ValueError("The user maximum is 1800 seconds")
    question_scope = incoming.get("question_scope", "direct")
    if question_scope not in {"direct", "answerability"}:
        raise ValueError("Unsupported public question scope")
    if "requires_target_box" in incoming and type(incoming["requires_target_box"]) is not bool:
        raise ValueError("A native target-box requirement is a fixed boolean, never a distribution")
    if "allow_initial_options_only" in incoming:
        if type(incoming["allow_initial_options_only"]) is not bool or incoming["question_mode"] != "multi_query":
            raise ValueError("An options-only opening requires a multiple-query card")
    if incoming.get("target_reference_probabilities"):
        validate_distribution(incoming["target_reference_probabilities"], allowed={"natural", "normalized_bbox"})
    if option_content(card) not in {"text", "normalized_bbox", "distance_trend", "elapsed_seconds", "count_or_box"}:
        raise ValueError("Unsupported native option interface")
    if "response_trigger" in incoming and not (
            isinstance(incoming["response_trigger"], str) and incoming["response_trigger"].strip()
            and incoming["question_mode"] == "continuous"):
        raise ValueError("A response trigger describes when a continuous task should reply")
    specs = card["response_formats"]
    if specs.get("silence") != {"value": "[silence]"}:
        raise ValueError("Silence is exactly [silence]")
    names = set(specs) - {"silence"}
    if not names or not names <= {"choice", "yes_no", "integer", "natural_language"}:
        raise ValueError("Unsupported reply format")
    formats, constraints = {}, {}
    for name in sorted(names):
        spec = specs[name]
        if set(spec) & {"sampling", "vocabulary_sets", "exact_text_options", "exact_values"}:
            raise ValueError("No predefined vocabulary, requested-content pool or Yes/No probabilities")
        if name == "choice":
            counts = spec["option_counts"]
            if (not counts or len(set(counts)) != len(counts) or spec["pattern"] != "[A-Z]"
                    or not all(type(n) is int and 2 <= n <= 26 for n in counts)):
                raise ValueError("Choice counts must be distinct integers between 2 and 26")
            probabilities = validate_distribution(spec["option_count_probabilities"])
            if set(probabilities) != {str(n) for n in counts}:
                raise ValueError("Each admitted option count needs an explicit probability")
            formats[name] = {"checker": "choice_letter", "pattern": spec["pattern"]}
        elif name == "yes_no":
            if spec != {"values": ["Yes", "No"]}:
                raise ValueError("Yes/No has canonical syntax only, without a sampling policy")
            formats[name] = {"checker": "one_of", "values": spec["values"],
                             "instruction": "Answer with exactly Yes or No."}
        elif name == "integer":
            if spec["pattern"] != "0|[1-9][0-9]*":
                raise ValueError("Counts use the canonical nonnegative integer format")
            formats[name] = {"checker": "regex", "pattern": spec["pattern"],
                             "instruction": "When a count response is required, output only one non-negative integer."}
        else:
            if "state_labels" in spec:
                if incoming["question_mode"] != "continuous" or spec["state_labels"] != "scene_authored" or spec.get("exact_match") is not True:
                    raise ValueError("State monitoring uses exact, scene-authored state labels")
                formats[name] = {"checker": "state_label", "max_words": spec.get("max_words", 120)}
            else:
                formats[name] = {"checker": "natural_text", "max_words": spec.get("max_words", 120)}
            if "pattern" in spec:
                constraints[name] = {"checker": "regex", "pattern": spec["pattern"]}
    combinations = card.get("format_combinations", [sorted(names)])
    if len(combinations) != 1 or set(combinations[0]) != names or len(combinations[0]) != len(names):
        raise ValueError("Each card declares one fixed reply interface, never sampled format combinations")
    if card["reply_count"][0] < len(names):
        raise ValueError("Every required reply format needs an actual response")
    if "yes_no" in names and card["reply_count"][0] < (3 if len(names) > 1 else 2):
        raise ValueError("A binary scene needs enough selected replies to include both Yes and No")
    benchmark = card["id"].split("/", 1)[0]
    return {
        "id": card["id"], "benchmark": benchmark, "benchmark_title": BENCHMARKS.get(benchmark, benchmark),
        "subclass": card["id"].split("/", 1)[1],
        "task_definition": card.get("description", card["task"]), "modality": modality,
        "mode": incoming["question_mode"], "question_scope": question_scope, "reply_formats": formats,
        "target_reference_styles": target_styles(card), "option_content": option_content(card),
        "response_trigger": incoming.get("response_trigger"),
        "scene_defined_states": state_labels_enabled(card),
        "format_variants": [{"id": "+".join(combinations[0]), "formats": combinations[0],
                             "constraints": constraints, "parameter_space": {}}],
        "choice_count_distribution": specs.get("choice", {}).get("option_count_probabilities", {}),
        "input_format": {
            "observation": {"modality": modality, "marker": MARKERS[modality], "chunk_seconds": 1},
            "question": {"channel": "text", "marker": "[Text]",
                         "allow_inherited_stem": incoming.get("allow_inherited_question", False),
                         "allow_initial_options_only": incoming.get("allow_initial_options_only", False)},
            "subtitle": {"marker": "[Text]", "prefix": "Public subtitle: "},
            "observation_single_paragraph": True,
        },
        "duration_range": {"min_s": card["duration_seconds"][0], "max_s": card["duration_seconds"][1]},
        "reply_count_range": {"min": card["reply_count"][0], "max": card["reply_count"][1]},
        "mixed_formats": {"allowed": len(names) > 1}, "checks": CHECKS,
    }

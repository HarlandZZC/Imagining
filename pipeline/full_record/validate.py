"""Pure standard-library checks. No provider, network, judge or generated code."""
from collections import Counter
import json
import re

from .common import digest
from .schema import expand_card
from .sampling import check_assignment
from .interfaces import ANSWERABILITY_PREFIX
from .native_interfaces import COUNT_TRIGGERS, has_box, valid_box, defers_count_to_end, invalid_boxes
from .state_labels import fields as state_fields, errors as state_errors, enabled as state_labels_enabled

SILENCE = "[silence]"
CHANNELS = ("[Video-Only]", "[Audio-Visual]", "[Audio-only]", "[Text]")
RESERVED_REPLY = re.compile(r"\((?:Person|Object)\d+\)|(?:^|\n)(?:Assistant|User|System)\s*:|<\|im_|</?think>",
                            re.IGNORECASE)


def parse_record(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError("Non-finite JSON number: " + value)

    result = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    if not isinstance(result, dict):
        raise ValueError("One complete JSON object is required, not a list or JSONL batch")
    return result


def check_format(text, definition, *, options=(), parameters=None):
    """Dispatch only to prewritten checkers; never eval/exec a card or model string."""
    parameters = parameters or {}
    if not isinstance(text, str) or not text or text != text.strip():
        return False
    checker = definition.get("checker")
    if checker == "state_label":
        return text in parameters.get("state_labels", []) and len(text.split()) <= definition.get("max_words", 120)
    if checker == "choice_letter":
        return bool(re.fullmatch(definition["pattern"], text)) and ord(text) - ord("A") in range(len(options))
    if checker == "one_of":
        return text in definition["values"]
    if checker == "regex":
        return bool(re.fullmatch(definition["pattern"], text))
    if checker == "natural_text":
        if (not any(c.isalpha() for c in text) or re.fullmatch("[A-Z]", text)
                or text.casefold() in {"yes", "no", "y", "n", "true", "false"}
                or SILENCE in text):
            return False
        return len(text.split()) <= definition.get("max_words", 120)
    raise ValueError("Unregistered code checker: " + str(checker))


def _validate_expanded(record, card):
    errors = []

    def error(code, path, message):
        if len(errors) < 200:
            errors.append({"code": code, "path": path, "message": message})

    counts = Counter()
    observed_formats = set()
    answer_seconds = []
    checks = {name: True for name in card["checks"]}
    if not isinstance(record, dict):
        error("structure", "$", "Expected exactly one complete record object")
        record = {}
    expected_keys = {"task_id", "duration_s", "input_modality", "format_variant", "format_parameters", "task_text", "blocks"}
    expected_keys |= state_fields(card)
    if set(record) != expected_keys:
        error("structure", "$", "Unexpected or missing record fields")
    if state_labels_enabled(card):
        for path, message in state_errors(record):
            error("public_question_interface", path, message)
    if record.get("task_id") != card["id"]:
        error("task_identity", "task_id", "Generated task does not match the input task card")
    if record.get("input_modality") != card["modality"]:
        error("public_question_interface", "input_modality", "Input modality must be an admitted video/audiovisual value")
    duration = record.get("duration_s")
    duration_ok = type(duration) is int and card["duration_range"]["min_s"] <= duration <= card["duration_range"]["max_s"]
    final_second = duration - 1 if type(duration) is int else -1
    if not duration_ok:
        error("duration", "duration_s", "Duration must be an integer inside the card's inclusive range")
    variants = {item["id"]: item for item in card["format_variants"]}
    variant_id = record.get("format_variant")
    variant = variants.get(variant_id) if isinstance(variant_id, str) else None
    if variant is None:
        error("required_format_coverage", "format_variant", "This format combination is not permitted by this card")
        variant = {"formats": [], "constraints": {}, "parameter_space": {}}
    required = set(variant["formats"])
    if len(required) > 1 and not card["mixed_formats"]["allowed"]:
        error("required_format_coverage", "format_variant", "The task card forbids mixed formats")
    parameters = record.get("format_parameters")
    if not isinstance(parameters, dict):
        parameters = {}
        error("per_turn_format", "format_parameters", "Parameters must be an object")
    space = variant.get("parameter_space", {})
    if set(parameters) != set(space) or any(parameters.get(k) not in choices for k, choices in space.items()):
        error("per_turn_format", "format_parameters", "Format parameters differ from the card's permitted values")
    task_text = record.get("task_text")
    if not isinstance(task_text, str) or task_text != task_text.strip():
        error("public_question_interface", "task_text", "Task text must be an unpadded string")
        task_text = ""
    mode = card["mode"]
    if mode in {"continuous", "poll_then_content"} and not task_text:
        error("public_question_interface", "task_text", "This interaction needs one public persistent instruction")
    if mode in {"query_at_time", "multi_query"} and task_text:
        error("public_question_interface", "task_text", "This interaction delivers the question at its actual query time")
    if card.get("response_trigger") in COUNT_TRIGGERS and defers_count_to_end(task_text):
        error("public_question_interface", "task_text", "A running-count task cannot replace event-driven updates with an explicit end-only report")
    if any("Position" in item.get("pattern", "") for item in variant.get("constraints", {}).values()):
        if "Position:" not in task_text:
            error("public_question_interface", "task_text", "The public task must declare the Position interface")
        regions = ("top-left", "top-center", "top-right", "center-left", "center",
                   "center-right", "bottom-left", "bottom-center", "bottom-right")
        if any(not re.search(r"(?<![\w-])" + re.escape(region) + r"(?![\w-])", task_text) for region in regions):
            error("public_question_interface", "task_text", "The public Position interface must name all nine permitted regions")
    blocks = record.get("blocks")
    if not isinstance(blocks, list):
        error("structure", "blocks", "A list of explicit one-second blocks is required")
        blocks = []
    if not duration_ok or len(blocks) != duration:
        error("duration", "blocks", "Observed block count must equal the declared duration")
    non_silence = 0
    total_turns = 0
    last_stem = ""
    last_reply = None
    previous_count = "0"
    binary_replies = []
    for second, block in enumerate(blocks):
        location = f"blocks[{second}]"
        if not isinstance(block, dict):
            error("structure", location, "Block must be an object")
            continue
        if set(block) != {"second", "observation", "public_subtitle", "turns"}:
            error("structure", location, "Missing or unexpected block fields")
        if type(block.get("second")) is not int or block["second"] != second:
            error("consecutive_seconds", location + ".second", "Seconds must be exactly 0,1,...,T-1 with no gaps or duplicates")
        observation = block.get("observation")
        if not isinstance(observation, str) or not observation.strip():
            error("structure", location + ".observation", "Each second needs an explicit observation")
        elif (any(marker.casefold() in observation.casefold() for marker in CHANNELS)
              or (card["input_format"].get("observation_single_paragraph") and "\n" in observation)):
            error("public_question_interface", location + ".observation", "Use one unmarked paragraph; code inserts modality markers")
        subtitle = block.get("public_subtitle", "")
        if not isinstance(subtitle, str) or any(marker in subtitle for marker in CHANNELS):
            error("public_question_interface", location + ".public_subtitle", "Subtitle must be plain public source text")
        turns = block.get("turns")
        allowed_turns = 2 if mode == "poll_then_content" and second == final_second else 1
        if not isinstance(turns, list) or len(turns) != allowed_turns:
            error("structure", location + ".turns", f"This block requires {allowed_turns} turn(s)")
            if not isinstance(turns, list):
                continue
        for turn_index, turn in enumerate(turns):
            point = location + f".turns[{turn_index}]"
            total_turns += 1
            if not isinstance(turn, dict) or set(turn) != {"question", "options", "format", "reply"}:
                error("structure", point, "Turn fields are question, options, format and reply")
                continue
            reply, family, question, options = (turn.get(key) for key in ("reply", "format", "question", "options"))
            if not isinstance(question, str) or question != question.strip():
                error("public_question_interface", point + ".question", "Question must be an unpadded string")
                question = ""
            if any(marker in question for marker in CHANNELS):
                error("public_question_interface", point + ".question", "Question markers are added by code")
            options_ok = (isinstance(options, list) and all(isinstance(o, str) and o.strip() == o and o
                                                          for o in options))
            if not options_ok:
                error("public_question_interface", point + ".options", "Options must be nonempty plain strings")
                options = []
            if second == len(blocks) - 1 and turn_index == len(turns) - 1:
                last_reply = reply
            if reply == SILENCE:
                counts["silence"] += 1
                if family != "silence" or question or options:
                    error("per_turn_format", point, "Silence must use the silence format without a new task question")
                continue
            non_silence += 1
            answer_seconds.append(second)
            if not isinstance(family, str) or family not in required:
                error("per_turn_format", point + ".format", "Non-silence format is not allowed by the selected task variant")
                continue
            counts[family] += 1
            reply_parameters = ({**parameters, "state_labels": record.get("state_labels", [])}
                                if state_labels_enabled(card) else parameters)
            valid = check_format(reply, card["reply_formats"][family], options=options, parameters=reply_parameters)
            constraint = variant.get("constraints", {}).get(family)
            if constraint:
                valid = valid and check_format(reply, constraint, options=options, parameters=parameters)
            if isinstance(reply, str) and (RESERVED_REPLY.search(reply) or any(m in reply for m in CHANNELS)):
                valid = False
            if not valid:
                error("per_turn_format", point + ".reply", "Reply bytes do not satisfy this task card's code-defined format")
            else:
                observed_formats.add(family)
                if card.get("response_trigger") in COUNT_TRIGGERS:
                    if family != "integer" or (len(reply), reply) <= (len(previous_count), previous_count):
                        error("public_question_interface", point + ".reply", "Each reported running count must strictly increase")
                    previous_count = reply
                if family == "yes_no":
                    binary_replies.append(reply)
            if family == "choice":
                if card["benchmark"] in {"ovbench", "odv_bench"} and any(invalid_boxes(t) for t in [question, *options]):
                    error("public_question_interface", point, "Normalized boxes must be within0..1 with positive width and height")
                permitted = {int(n) for n in card["choice_count_distribution"]}
                if len(options) not in permitted or len(set(options)) != len(options):
                    error("public_question_interface", point + ".options", "Use a permitted count of distinct alternatives")
                if any(re.match(r"^[A-Z][.)]\s", option) for option in options):
                    error("public_question_interface", point + ".options", "Code supplies option letters; do not duplicate them")
                if card.get("option_content") == "normalized_bbox" and not all(valid_box(option) for option in options):
                    error("public_question_interface", point + ".options", "This native task requires normalized bounding-box options")
                if card.get("option_content") == "distance_trend" and set(options) != {"Getting closer", "Getting farther"}:
                    error("public_question_interface", point + ".options", "This native task requires the two relative-distance alternatives")
                if card.get("option_content") == "count_or_box":
                    integers = all(re.fullmatch(r"0|[1-9][0-9]*", x) for x in options)
                    boxes = all(valid_box(x) for x in options)
                    if not integers and not boxes:
                        error("public_question_interface", point + ".options", "Original Action Retrieval alternatives are bare counts or normalized boxes")
                if card.get("option_content") == "elapsed_seconds":
                    matches = [re.fullmatch(r"(0|[1-9][0-9]*)-(0|[1-9][0-9]*)s", x) for x in options]
                    if len(options) != 4 or any(not m or int(m[2]) != int(m[1]) + 1 for m in matches):
                        error("public_question_interface", point + ".options", "Current-step elapsed options must be four adjacent-integer second ranges, such as6-7s")
            elif options:
                error("public_question_interface", point + ".options", "Do not attach MCQ options to another output format")
            if mode == "query_at_time" and (second != final_second or not question):
                error("public_question_interface", point, "The single task question and reply belong to the last second")
            if card.get("question_scope") == "answerability":
                if not question.startswith(ANSWERABILITY_PREFIX) or not question[len(ANSWERABILITY_PREFIX):].strip():
                    error("public_question_interface", point + ".question",
                          "The public question must explicitly ask answerability, using the required prefix followed by the underlying question")
            if card.get("target_reference_styles") == ["normalized_bbox"] and not has_box(question):
                error("public_question_interface", point + ".question", "The native public question must identify its target by a valid normalized box")
            if mode == "multi_query":
                inherited = card["input_format"]["question"].get("allow_inherited_stem", False)
                initial_options_only = card["input_format"]["question"].get("allow_initial_options_only", False)
                if not question and not ((inherited and last_stem) or (initial_options_only and not last_stem)):
                    error("public_question_interface", point + ".question", "An answered turn needs a current or permitted inherited question")
                if not question and not last_stem and initial_options_only and non_silence == 1 and len(options) != 4:
                    error("public_question_interface", point + ".options", "The original initial options-only SOV turn has four options")
                if question:
                    last_stem = question
            if mode in {"continuous", "poll_then_content"} and question:
                error("public_question_interface", point + ".question", "No extra question is permitted in this interaction")
            if mode == "poll_then_content":
                if second == final_second:
                    expected = "yes_no" if turn_index == 0 else variant["formats"][-1]
                    if family != expected or (turn_index == 0 and reply != "Yes"):
                        error("public_question_interface", point, "Final PO stage is Yes followed by the requested content")
                    if turn_index == 1 and (not isinstance(reply, str) or '"' + reply + '"' not in task_text):
                        error("public_question_interface", point, "The independently authored content must exactly match a double-quoted request in task_text")
                elif family != "yes_no" or reply != "No":
                    error("public_question_interface", point, "Earlier PO polls must be No, before the final trigger")
    if "yes_no" in required and set(binary_replies) != {"Yes", "No"}:
        error("public_question_interface", "blocks", "Selected binary questions must include both Yes and No; no ratio or sequence is prescribed")
    interval = card["reply_count_range"]
    if not interval["min"] <= non_silence <= interval["max"]:
        error("reply_count", "blocks", "Actual non-silence reply count is outside the task card's range")
    if not duration_ok or non_silence >= duration:
        error("replies_less_than_duration", "blocks", "Non-silence reply count must be strictly less than duration in seconds")
    if observed_formats != required:
        error("required_format_coverage", "blocks", "Every required format must occur with a valid actual reply")
    if (not duration_ok or not answer_seconds or answer_seconds[-1] != final_second
            or not isinstance(last_reply, str) or last_reply == SILENCE):
        error("last_second_assessment", "blocks[-1]", "A non-silence assessment/reply must occur in the final second; no trailing silence padding")
    for item in errors:
        checks[item["code"] if item["code"] in checks else "public_question_interface"] = False
    return {
        "passed": not errors, "validation": "pure_python_code", "model_calls": 0,
        "semantic_correctness_checked": False, "task_card_sha256": digest(card),
        "checks": checks, "errors": errors,
        "observed": {"duration_s": duration, "blocks": len(blocks), "assistant_turns": total_turns,
                     "non_silence_replies": non_silence, "format_counts": dict(counts),
                     "valid_formats_present": sorted(observed_formats),
                     "last_assessment_second": answer_seconds[-1] if answer_seconds else None},
    }


def validate(record, card, assignment=None):
    modality = record.get("input_modality") if isinstance(record, dict) else None
    admitted = card["input"]["modality_probabilities"]
    report = _validate_expanded(record, expand_card(card, modality if modality in admitted else None))
    report["task_card_sha256"] = digest(card)
    report["assignment_checked"] = assignment is not None
    report["checks"]["sampled_values"] = None if assignment is None else True
    if assignment is not None:
        values = check_assignment(assignment, card)
        record = record if isinstance(record, dict) else {}
        errors = []
        observed = report["observed"]
        comparisons = {
            "duration_s": (record.get("duration_s"), values["duration_s"]),
            "input_modality": (record.get("input_modality"), values["input_modality"]),
            "reply_count": (observed["non_silence_replies"], values["reply_count"]),
            "format_variant": (record.get("format_variant"), values["format_variant"]),
            "format_parameters": (record.get("format_parameters"), values["format_parameters"]),
        }
        for key, (actual, expected) in comparisons.items():
            if actual != expected:
                errors.append({"code": "sampled_values", "path": key,
                               "message": f"Actual {key} must equal the value sampled by code before generation"})
        raw_blocks = record.get("blocks", [])
        raw_blocks = raw_blocks if isinstance(raw_blocks, list) else []
        selected_target = values.get("input_parameters", {}).get("target_reference")
        if selected_target:
            for block in raw_blocks:
                if not isinstance(block, dict) or not isinstance(block.get("turns"), list):
                    continue
                for turn in block["turns"]:
                    if isinstance(turn, dict) and turn.get("reply") != SILENCE:
                        question = turn.get("question", "")
                        if not isinstance(question, str) or has_box(question) != (selected_target == "normalized_bbox"):
                            errors.append({"code": "sampled_values", "path": "blocks.turns.question",
                                           "message": "Target reference must match the code-sampled input style"})
        actual_choices = [len(turn.get("options", [])) for block in raw_blocks
                          if isinstance(block, dict) and isinstance(block.get("turns"), list)
                          for turn in block["turns"] if isinstance(turn, dict) and turn.get("format") == "choice"
                          and isinstance(turn.get("options"), list)]
        if actual_choices != values["choice_counts"]:
            errors.append({"code": "sampled_values", "path": "blocks",
                           "message": "Each choice turn must use its code-sampled option count"})
        if errors:
            report["errors"].extend(errors)
            report["checks"]["sampled_values"] = False
            report["passed"] = False
    return report

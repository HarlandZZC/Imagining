"""Complete-scene output, plus an optional explicitly invoked SFT conversion."""
from .common import digest
from .validate import SILENCE, validate
from .schema import expand_card
from .state_labels import enabled as state_labels_enabled, public_instruction


def scene_record(record, card, system, *, identifier, provenance, demonstration=False, assignment=None):
    report = validate(record, card, assignment)
    if not report["passed"]:
        raise ValueError("Rejected record cannot be exported as a complete scene")
    return {
        "schema": "imagining.complete_scene.v1", "id": identifier,
        "scene": record, "system": system, "task_card": card,
        "dialogue": render_dialogue(record, card, system),
        "sampling": assignment,
        "checks": report, "provenance": provenance,
        "metadata": {
            "records_per_scene": 1, "select_keypoints": False, "split_scene_into_rows": False,
            "retain_all_source_seconds": True, "retain_all_reference_replies": True,
            "sft_exported": False, "demonstration_only": demonstration,
            "semantic_acceptance_claimed": False, "task_card_sha256": digest(card),
        },
    }


def render_dialogue(record, card, system):
    """Serialize the complete public conversation, with no loss masks or slices."""
    report = validate(record, card)
    if not report["passed"]:
        raise ValueError("Rejected record cannot be exported: " + str(report["errors"][:3]))
    card = expand_card(card, record["input_modality"])
    messages = [{"role": "system", "content": system}]
    mode = card["mode"]
    input_format = card["input_format"]

    def instruction(family):
        return card["reply_formats"][family].get("instruction", "")

    for block in record["blocks"]:
        second = block["second"]
        incoming = input_format["observation"]["marker"] + block["observation"]
        if block.get("public_subtitle"):
            incoming += "\n" + input_format["subtitle"]["marker"] + input_format["subtitle"]["prefix"] + block["public_subtitle"]
        if mode in {"continuous", "poll_then_content"} and second == 0:
            opening = public_instruction(record) if state_labels_enabled(card) else record["task_text"]
            for family in card["reply_formats"] if mode == "continuous" else ():
                directive = instruction(family)
                if directive and directive not in opening:
                    opening += "\n" + directive
            incoming += "\n" + input_format["question"]["marker"] + opening
        for index, turn in enumerate(block["turns"]):
            content = incoming if index == 0 else ""
            family = turn["format"]
            if turn["reply"] != SILENCE and mode in {"query_at_time", "multi_query"}:
                # An omitted SOV continuation stem stays in the prior history.
                # Repeating it here changes the native options-only interface.
                query = "Question: " + turn["question"] if turn["question"] else ""
                if family == "choice":
                    options = "\n".join(chr(65 + i) + ". " + text for i, text in enumerate(turn["options"]))
                    query += ("\n\n" if query else "") + "Options:\n" + options + "\n\nReply with only the option letter."
                elif instruction(family) and instruction(family) not in query:
                    query += "\n" + instruction(family)
                content += ("\n" if content else "") + input_format["question"]["marker"] + query
            elif turn["reply"] != SILENCE and mode == "poll_then_content":
                query = "Question: " + record["task_text"]
                if family == "yes_no":
                    query += ("\nIs the requested condition newly satisfied now, so that it is time to respond? "
                              + instruction("yes_no"))
                query += "\n\nThe answer is:"
                content += ("\n" if content else "") + input_format["question"]["marker"] + query
            messages.append({"role": "user", "content": content})
            messages.append({"role": "assistant", "content": turn["reply"]})
    return messages


def export_record(record, card, training_system, *, identifier, provenance, assignment=None):
    report = validate(record, card, assignment)
    messages = [{**message, "learn": message["role"] == "assistant"}
                for message in render_dialogue(record, card, training_system)]
    benchmark, subclass = card["id"].split("/", 1)
    return {
        "messages": messages,
        "metadata": {
            "id": identifier, "task_id": card["id"], "benchmark": benchmark,
            "subclass": subclass, "duration_s": record["duration_s"],
            "one_scene_one_record": True, "prefixes_created": 0,
            "supervision": "all assistant reference tokens and end markers; System/user masked",
            "loss_weighting": "training configuration defines scene/token averaging; this export marks every assistant turn",
            "assistant_turns": report["observed"]["assistant_turns"],
            "reply_count": report["observed"]["non_silence_replies"],
            "task_card_sha256": digest(card), "generation_record_sha256": digest(record),
            "code_validation": report, "source": provenance,
            "judge_model_calls": 0, "semantic_acceptance_claimed": False,
        },
    }

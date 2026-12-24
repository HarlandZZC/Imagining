"""Scene-authored state names, with a deterministic public response interface."""
import re

RESERVED = re.compile(r"<\|[^>]*\|>|</?think>|\[(?:silence|Video-Only|Audio-Visual|Text)\]", re.I)


def enabled(card):
    return bool(card.get("scene_defined_states") or
                card.get("response_formats", {}).get("natural_language", {}).get("state_labels") == "scene_authored")


def fields(card):
    return {"state_labels", "initial_state"} if enabled(card) else set()


def errors(record):
    """These checks establish syntax/transition consistency, not visual truth."""
    result = []
    labels = record.get("state_labels")
    valid = (isinstance(labels, list) and len(labels) >= 2 and
             all(isinstance(x, str) and x and x == x.strip() and "\n" not in x
                 and any(c.isalpha() for c in x) and not RESERVED.search(x) for x in labels))
    if not valid:
        return [("state_labels", "Provide at least two nonempty plain state names authored for this scene.")]
    if len({x.casefold() for x in labels}) != len(labels):
        result.append(("state_labels", "State names must be distinct, including after case folding."))
    previous = record.get("initial_state")
    if previous not in labels:
        result.append(("initial_state", "The private initial-state annotation must equal a listed state."))
    if "Possible states:" in record.get("task_text", ""):
        result.append(("task_text", "Code renders Possible states from state_labels; do not duplicate it."))
    blocks = record.get("blocks")
    if not isinstance(blocks, list):
        return result
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        turns = block.get("turns", [])
        if not isinstance(turns, list):
            continue
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            reply = turn.get("reply")
            if reply == "[silence]":
                continue
            if index == 0:
                result.append(("blocks[0].turns", "The first observation establishes a silent baseline."))
            if reply not in labels:
                result.append((f"blocks[{index}].turns", "Reply must equal one listed state name, without extra text."))
            elif reply == previous:
                result.append((f"blocks[{index}].turns", "Only a change from the last established state can be reported."))
            previous = reply
    return result


def public_instruction(record):
    """Expose the interface but never the private initial-state answer."""
    return (record["task_text"] + "\n\nPossible states:\n"
            + "\n".join("- " + label for label in record["state_labels"])
            + "\n\nUse the first observation as a silent baseline. "
              "When the monitored state changes, output ONLY the new state name from this list. "
              "Do not add explanations or repeat an unchanged state. Otherwise, remain silent.")

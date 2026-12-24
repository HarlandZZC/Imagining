"""Prepare scored answer windows for the ProactiveVideoQA PAUC metric."""

# Rating text from the benchmark's pinned scoring protocol.
RUBRIC = (
    "You are an evaluator for a video question answering system. Your task is to rate the whether "
    "the predicted answer covers the key points of the ground truth answer. Use the following scale to assign a score:\n"
    "- 3: Mostly covered; the predicted answer covers all key information in the ground truth answer, "
    "though it may have minor inaccuracies or rephrases.\n"
    "- 2: Partially covered; the predicted answer has some correct information, but also contains "
    "significant inaccuracies or missing key points.\n"
    "- 1: Incorrect; the predicted answer may be related to the ground truth answer, but most of the "
    "information is missing, or the predicted answer is not relevant to the question or in very poor quality."
    "Output the score only, do not add more explanations."
)


def judge_annotation(annotation, emissions, judge):
    answers = []
    for answer in annotation['answer']:
        start, end = answer['reply_timespan']
        predictions = [(time, text) for time, text in emissions if start <= time <= end]
        prefix = []
        scores = {}
        for time, text in predictions:
            if text in prefix:
                continue
            prefix.append(text)
            prompt = (f"Question: {annotation['conversation'][0]['content']}\n"
                      f"Ground Truth Answer: {answer['content']}\n"
                      f"Predicted Answer: {' '.join(prefix)}")
            grade = judge([{'role': 'system', 'content': RUBRIC}, {'role': 'user', 'content': prompt}]).strip()
            if grade not in ('1', '2', '3'):
                raise ValueError('Invalid PAUC judgment')
            scores[float(time)] = int(grade) - 1

        # Discard a late downgrade relative to the last grade in the related interval.
        if len(scores) > 1:
            last_related_score = 0
            for time, grade in sorted(scores.items()):
                if time <= answer['related_timespan'][1]:
                    last_related_score = grade
                elif grade < last_related_score:
                    del scores[time]
        answers.append(dict(answer, preds=predictions, judge_scores=scores))
    return dict(annotation, answer=answers)

"""Offline, reviewed lesson content and simple learner knowledge checks."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

CONTENT = Path(__file__).resolve().parent.parent / 'content' / 'lessons.json'


@lru_cache(maxsize=1)
def lessons() -> list[dict]:
    data = json.loads(CONTENT.read_text(encoding='utf-8'))
    if not isinstance(data, list) or not data:
        raise ValueError('Lesson content is missing.')
    keys = set()
    for lesson in data:
        if not all(k in lesson for k in ('id', 'title', 'goal', 'sections', 'quiz')):
            raise ValueError('Incomplete lesson content.')
        if lesson['id'] in keys:
            raise ValueError('Duplicate lesson ID.')
        keys.add(lesson['id'])
        for question in lesson['quiz']:
            if question['answer'] not in question['options']:
                raise ValueError('Quiz answer missing from options.')
    return data


def grade(lesson_id: str, answers: list[str]) -> tuple[int, int, list[bool]]:
    lesson = next((x for x in lessons() if x['id'] == lesson_id), None)
    if lesson is None:
        raise ValueError('Unknown lesson.')
    questions = lesson['quiz']
    if len(answers) != len(questions):
        raise ValueError('Answer every question before grading.')
    correctness = [given == q['answer'] for given, q in zip(answers, questions)]
    return sum(correctness), len(questions), correctness


GLOSSARY = {
    'Feature': 'An input value used by an ML model to make a prediction.',
    'Target': 'The outcome the model learns to predict.',
    'Classification': 'Predicting a category such as yes/no or a flower species.',
    'Regression': 'Predicting a continuous number such as price or temperature.',
    'Imputation': 'Filling missing inputs, ideally with values learned from training data only.',
    'Encoding': 'Converting categorical inputs into numeric representations.',
    'Scaling': 'Adjusting numerical feature ranges for algorithms that depend on distance or optimization.',
    'Training set': 'Observations used to fit model parameters.',
    'Validation': 'Evaluating candidate choices on development data without touching the final test set.',
    'Test set': 'Held-out examples used for a final unbiased evaluation after model choice.',
    'Cross-validation': 'Repeatedly fitting on different training folds to estimate validation performance.',
    'Data leakage': 'When information unavailable at prediction time influences training or model selection.',
    'Overfitting': 'When a model captures training-specific noise and generalizes poorly.',
    'Accuracy': 'Fraction of all predictions that match the true labels.',
    'Precision': 'Among predicted positives, the fraction that are actually positive.',
    'Recall': 'Among actual positives, the fraction the model finds.',
    'F1-score': 'Harmonic mean of precision and recall; macro F1 averages classes equally.',
    'MAE': 'Mean absolute error; average absolute difference between prediction and truth.',
    'RMSE': 'Square root of mean squared error; large mistakes receive more weight.',
    'R²': 'Regression score relative to always predicting the target mean; it can be negative.',
    'Feature importance': 'A measure of model reliance on input features, not proof of causation.',
}

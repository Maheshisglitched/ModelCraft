"""Educational, non-causal decision support for demonstrator workflows."""
from __future__ import annotations


def churn_insights(metric_values: dict, class_values: dict | None = None) -> list[dict]:
    """Return cautious, rule-based next questions for a churn classification demo.

    This does not infer causal drivers from a predictive model or prescribe
    interventions; synthetic data cannot establish a real-world benefit.
    """
    insights = [
        {'finding': 'Prediction is not the same as intervention',
         'action': 'Investigate whether customers flagged as high risk are actually reachable, and evaluate retention actions with a controlled experiment.'},
        {'finding': 'Check false negatives',
         'action': 'Inspect the confusion matrix and recall for the churn class; missing a customer who leaves could matter more than a false alert.'},
        {'finding': 'Watch for data drift',
         'action': 'Monitor how feature distributions and error rates change after deployment. Revalidate before relying on new populations.'},
    ]
    if metric_values.get('f1_macro') is not None and metric_values['f1_macro'] < .5:
        insights.insert(0, {'finding': 'Macro F1 is low on this test split',
                            'action': 'Review class balance, leakage, features and baselines. Do not deploy this model for business decisions.'})
    return insights

"""
metrics.py
----------
Evaluation metrics for NER using seqeval.
Reports Precision, Recall, and F1 score.
"""

import numpy as np
from seqeval.metrics import (
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)


def compute_metrics(eval_preds, label_list):
    """
    Compute NER metrics from model predictions.
    Called automatically by HuggingFace Trainer.
    """
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1)

    # Remove -100 (ignored tokens) and convert IDs to label strings
    true_labels = [
        [label_list[l] for l in label if l != -100]
        for label in labels
    ]
    true_preds = [
        [label_list[p] for p, l in zip(pred, label) if l != -100]
        for pred, label in zip(predictions, labels)
    ]

    return {
        "precision": precision_score(true_labels, true_preds),
        "recall"   : recall_score(true_labels, true_preds),
        "f1"       : f1_score(true_labels, true_preds),
    }


def print_classification_report(true_labels, true_preds):
    """Print detailed per-entity-type classification report."""
    print("\n📊 Detailed Classification Report:")
    print(classification_report(true_labels, true_preds))

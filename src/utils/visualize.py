"""
visualize.py
------------
Visualization utilities:
- Highlight NER entities in text (terminal output)
- Plot F1 scores per entity type
- Plot training loss curves
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

from src.utils.config import PLOTS_DIR


# Color map for entity types
ENTITY_COLORS = {
    "ORG"     : "#4A90D9",
    "PERSON"  : "#7ED321",
    "MONEY"   : "#F5A623",
    "PERCENT" : "#9B59B6",
    "DATE"    : "#E74C3C",
    "GPE"     : "#1ABC9C",
    "PRODUCT" : "#F39C12",
    "EVENT"   : "#E91E63",
    "O"       : "#CCCCCC",
}


def highlight_entities(tokens, labels):
    """Print tokens with entity labels in terminal."""
    print("\n📝 Entity Highlighting:")
    print("-" * 60)
    for token, label in zip(tokens, labels):
        if label != "O":
            print(f"  [{token}] → {label}")
    print("-" * 60)


def plot_entity_f1(report_dict, top_n=20):
    """
    Plot F1 scores for top N entity types.

    Args:
        report_dict : Output from seqeval classification_report(output_dict=True)
        top_n       : Number of top entities to display
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Filter entity rows (exclude overall metrics)
    entity_scores = {
        k: v["f1-score"]
        for k, v in report_dict.items()
        if k not in ["micro avg", "macro avg", "weighted avg"]
    }

    # Sort by F1 score descending
    sorted_entities = sorted(entity_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    entities, scores = zip(*sorted_entities)

    plt.figure(figsize=(12, 6))
    bars = plt.bar(entities, scores, color="#4A90D9", edgecolor="white", linewidth=0.8)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.ylabel("F1 Score", fontsize=12)
    plt.title(f"Top {top_n} Entity Types by F1 Score\n(SEC-BERT fine-tuned on FiNER-139)", fontsize=13)
    plt.ylim(0, 1.05)
    plt.axhline(y=0.8, color="red", linestyle="--", alpha=0.5, label="F1 = 0.80")
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(PLOTS_DIR, "entity_f1_scores.png")
    plt.savefig(save_path, dpi=150)
    print(f"✅ Plot saved to: {save_path}")
    plt.show()


def plot_training_loss(log_history):
    """
    Plot training and validation loss curves from trainer log history.

    Args:
        log_history : trainer.state.log_history
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)

    train_loss = [(x["epoch"], x["loss"]) for x in log_history if "loss" in x]
    eval_loss  = [(x["epoch"], x["eval_loss"]) for x in log_history if "eval_loss" in x]

    plt.figure(figsize=(10, 5))

    if train_loss:
        epochs, losses = zip(*train_loss)
        plt.plot(epochs, losses, label="Train Loss", color="#4A90D9", linewidth=2)

    if eval_loss:
        epochs, losses = zip(*eval_loss)
        plt.plot(epochs, losses, label="Val Loss", color="#E74C3C", linewidth=2, linestyle="--")

    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title("Training & Validation Loss Curves", fontsize=13)
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(PLOTS_DIR, "training_loss.png")
    plt.savefig(save_path, dpi=150)
    print(f"✅ Plot saved to: {save_path}")
    plt.show()

"""
evaluate.py
-----------
Evaluates the trained NER model on the test set.
Prints per-entity F1 scores and overall metrics.
"""

import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer
from transformers import DataCollatorForTokenClassification

from src.data.dataset_loader  import load_finer139, get_label_list
from src.data.preprocessing   import preprocess_dataset
from src.models.metrics       import compute_metrics, print_classification_report
from src.utils.config         import FINAL_MODEL_DIR, BATCH_SIZE
from transformers import TrainingArguments


def evaluate():
    print("\n" + "=" * 55)
    print("   📊 Financial NER — Evaluation on Test Set")
    print("=" * 55 + "\n")

    # ── Load Dataset ──────────────────────────────────────────
    dataset    = load_finer139()
    label_list = get_label_list(dataset)

    # ── Load Saved Model & Tokenizer ──────────────────────────
    print(f"⏳ Loading model from: {FINAL_MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(FINAL_MODEL_DIR)
    model     = AutoModelForTokenClassification.from_pretrained(FINAL_MODEL_DIR)
    print("✅ Model loaded!\n")

    # ── Tokenize Test Set ─────────────────────────────────────
    tokenized_dataset = preprocess_dataset(dataset, tokenizer)
    data_collator     = DataCollatorForTokenClassification(tokenizer)

    # ── Run Evaluation ────────────────────────────────────────
    eval_args = TrainingArguments(
        output_dir                 = "./tmp_eval",
        per_device_eval_batch_size = BATCH_SIZE,
        report_to                  = "none",
    )

    trainer = Trainer(
        model           = model,
        args            = eval_args,
        eval_dataset    = tokenized_dataset["test"],
        tokenizer       = tokenizer,
        data_collator   = data_collator,
        compute_metrics = lambda p: compute_metrics(p, label_list),
    )

    # ── Predict ───────────────────────────────────────────────
    predictions, labels, _ = trainer.predict(tokenized_dataset["test"])
    preds = np.argmax(predictions, axis=-1)

    true_labels = [
        [label_list[l] for l in label if l != -100]
        for label in labels
    ]
    true_preds = [
        [label_list[p] for p, l in zip(pred, label) if l != -100]
        for pred, label in zip(preds, labels)
    ]

    # ── Print Results ─────────────────────────────────────────
    results = compute_metrics((predictions, labels), label_list)
    print("=" * 40)
    print("   ✅ Test Set Results")
    print("=" * 40)
    print(f"  Precision : {results['precision']:.4f}")
    print(f"  Recall    : {results['recall']:.4f}")
    print(f"  F1 Score  : {results['f1']:.4f}")
    print("=" * 40)

    print_classification_report(true_labels, true_preds)


if __name__ == "__main__":
    evaluate()

"""
train.py
--------
Main training script for Financial NER.
Fine-tunes SEC-BERT on the FiNER-139 dataset.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)

from src.data.dataset_loader  import load_finer139, get_label_list
from src.data.preprocessing   import get_tokenizer, preprocess_dataset
from src.models.ner_model     import load_model
from src.models.metrics       import compute_metrics
from src.utils.config         import (
    MODEL_NAME, CHECKPOINTS_DIR, FINAL_MODEL_DIR,
    LEARNING_RATE, BATCH_SIZE, NUM_EPOCHS,
    WEIGHT_DECAY, WARMUP_STEPS, WANDB_PROJECT, RUN_NAME,
)


def train():
    print("\n" + "=" * 55)
    print("   🚀 Financial NER — Training Pipeline")
    print("=" * 55 + "\n")

    # ── Step 1: Load Dataset ──────────────────────────────────
    dataset    = load_finer139()
    label_list = get_label_list(dataset)

    # ── Step 2: Tokenize ──────────────────────────────────────
    tokenizer        = get_tokenizer(MODEL_NAME)
    tokenized_dataset = preprocess_dataset(dataset, tokenizer)

    # ── Step 3: Load Model ────────────────────────────────────
    model        = load_model(MODEL_NAME, label_list)
    data_collator = DataCollatorForTokenClassification(tokenizer)

    # ── Step 4: Training Arguments ───────────────────────────
    training_args = TrainingArguments(
        output_dir                  = CHECKPOINTS_DIR,
        evaluation_strategy         = "epoch",
        save_strategy               = "epoch",
        learning_rate               = LEARNING_RATE,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
        num_train_epochs            = NUM_EPOCHS,
        weight_decay                = WEIGHT_DECAY,
        warmup_steps                = WARMUP_STEPS,
        load_best_model_at_end      = True,
        metric_for_best_model       = "f1",
        save_total_limit            = 2,
        logging_dir                 = os.path.join(CHECKPOINTS_DIR, "logs"),
        logging_steps               = 100,
        report_to                   = "none",   # Change to "wandb" when ready
        run_name                    = RUN_NAME,
    )

    # ── Step 5: Trainer ───────────────────────────────────────
    trainer = Trainer(
        model           = model,
        args            = training_args,
        train_dataset   = tokenized_dataset["train"],
        eval_dataset    = tokenized_dataset["validation"],
        tokenizer       = tokenizer,
        data_collator   = data_collator,
        compute_metrics = lambda p: compute_metrics(p, label_list),
    )

    # ── Step 6: Train ─────────────────────────────────────────
    print("⏳ Starting training...\n")
    trainer.train()

    # ── Step 7: Save Final Model ──────────────────────────────
    print(f"\n💾 Saving final model to: {FINAL_MODEL_DIR}")
    trainer.save_model(FINAL_MODEL_DIR)
    tokenizer.save_pretrained(FINAL_MODEL_DIR)
    print("✅ Model saved!\n")

    return trainer


if __name__ == "__main__":
    trainer = train()

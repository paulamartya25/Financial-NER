"""
config.py
---------
Central configuration for the Financial NER project.
All hyperparameters and paths are defined here.
"""

import os

# ─── Model ────────────────────────────────────────────────────
MODEL_NAME   = "nlpaueb/sec-bert-base"   # Base model (SEC-BERT)
DATASET_NAME = "nlpaueb/finer-139"       # FiNER-139 dataset

# ─── Training Hyperparameters ─────────────────────────────────
LEARNING_RATE    = 2e-5
BATCH_SIZE       = 16
NUM_EPOCHS       = 5
WEIGHT_DECAY     = 0.01
WARMUP_STEPS     = 500
MAX_LENGTH       = 512

# ─── Paths ────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_DIR         = os.path.join(BASE_DIR, "data")
MODELS_DIR       = os.path.join(BASE_DIR, "models")
CHECKPOINTS_DIR  = os.path.join(MODELS_DIR, "checkpoints")
FINAL_MODEL_DIR  = os.path.join(MODELS_DIR, "final")
RESULTS_DIR      = os.path.join(BASE_DIR, "results")
PLOTS_DIR        = os.path.join(RESULTS_DIR, "plots")
PREDICTIONS_DIR  = os.path.join(RESULTS_DIR, "predictions")

# ─── Experiment Tracking ──────────────────────────────────────
WANDB_PROJECT    = "financial-ner"
RUN_NAME         = "sec-bert-finer139"

# ─── Device ───────────────────────────────────────────────────
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if __name__ == "__main__":
    print("=" * 40)
    print("     Project Configuration")
    print("=" * 40)
    print(f"  Model      : {MODEL_NAME}")
    print(f"  Dataset    : {DATASET_NAME}")
    print(f"  Device     : {DEVICE}")
    print(f"  Epochs     : {NUM_EPOCHS}")
    print(f"  Batch Size : {BATCH_SIZE}")
    print(f"  LR         : {LEARNING_RATE}")
    print(f"  Base Dir   : {BASE_DIR}")
    print("=" * 40)

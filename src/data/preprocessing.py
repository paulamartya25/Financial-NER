"""
preprocessing.py
----------------
Tokenizes the FiNER-139 dataset and aligns NER labels
with subword tokens produced by the BERT tokenizer.
"""

import datasets as ds
from transformers import AutoTokenizer

# Default model — can be swapped with FinBERT or SEC-BERT
DEFAULT_MODEL = "nlpaueb/sec-bert-base"
MAX_LENGTH    = 512


def get_tokenizer(model_name: str = DEFAULT_MODEL):
    """Load and return the tokenizer."""
    print(f"⏳ Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print("✅ Tokenizer loaded!\n")
    return tokenizer


def tokenize_and_align_labels(examples, tokenizer, label_all_tokens=False):
    """
    Tokenize inputs and align NER labels with subword tokens.

    - First subword of a word gets the original label.
    - Subsequent subwords get -100 (ignored in loss).
    """
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

    all_labels = []
    for i, labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(labels[word_idx])
            else:
                label_ids.append(labels[word_idx] if label_all_tokens else -100)
            previous_word_idx = word_idx

        all_labels.append(label_ids)

    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs


def preprocess_dataset(dataset, tokenizer, use_subset=True, subset_size=5000):
    """
    Apply tokenization to all dataset splits.

    Args:
        use_subset  : If True, use a small subset (saves disk space)
        subset_size : Number of samples per split when use_subset=True
    """
    # ── Disable cache to avoid filling disk ───────────────────
    ds.disable_caching()
    print("ℹ️  Cache disabled (saves disk space)\n")

    # ── Use small subset during development ───────────────────
    if use_subset:
        print(f"ℹ️  Using subset: {subset_size} samples per split\n")
        dataset = ds.DatasetDict({
            "train"     : dataset["train"].select(range(subset_size)),
            "validation": dataset["validation"].select(range(min(500, len(dataset["validation"])))),
            "test"      : dataset["test"].select(range(min(500, len(dataset["test"])))),
        })

    print("⏳ Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        lambda examples: tokenize_and_align_labels(examples, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    print("✅ Tokenization complete!\n")
    return tokenized_dataset


if __name__ == "__main__":
    from dataset_loader import load_finer139

    dataset = load_finer139()
    tokenizer = get_tokenizer()
    tokenized = preprocess_dataset(dataset, tokenizer)
    print("Tokenized dataset:")
    print(tokenized)

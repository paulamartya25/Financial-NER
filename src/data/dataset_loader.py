"""
dataset_loader.py
-----------------
Loads FiNER-139 dataset from HuggingFace and provides
utility functions to inspect it.
"""

from datasets import load_dataset


def load_finer139():
    """Load FiNER-139 dataset from HuggingFace Hub."""
    print("⏳ Loading FiNER-139 dataset...")
    dataset = load_dataset("nlpaueb/finer-139", trust_remote_code=True)
    print("✅ Dataset loaded successfully!\n")
    return dataset


def get_label_list(dataset):
    """Return the list of NER label names."""
    label_list = dataset["train"].features["ner_tags"].feature.names
    return label_list


def print_dataset_info(dataset):
    """Print a summary of the dataset."""
    label_list = get_label_list(dataset)

    print("=" * 50)
    print("       FiNER-139 Dataset Summary")
    print("=" * 50)
    print(f"  Train samples      : {len(dataset['train'])}")
    print(f"  Validation samples : {len(dataset['validation'])}")
    print(f"  Test samples       : {len(dataset['test'])}")
    print(f"  Total entity types : {len(label_list)}")
    print("=" * 50)

    print("\n📋 Sample from training set:")
    sample = dataset["train"][0]
    print(f"  Tokens   : {sample['tokens']}")
    print(f"  NER Tags : {sample['ner_tags']}")
    print(f"  Labels   : {[label_list[t] for t in sample['ner_tags']]}")


if __name__ == "__main__":
    dataset = load_finer139()
    print_dataset_info(dataset)

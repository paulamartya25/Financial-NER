"""
ner_model.py
------------
Loads a pre-trained BERT-based model for token classification
(Named Entity Recognition) using HuggingFace Transformers.
"""

from transformers import AutoModelForTokenClassification, AutoTokenizer


def load_model(model_name: str, label_list: list):
    """
    Load a token classification model.

    Args:
        model_name  : HuggingFace model name or local path
        label_list  : List of NER label strings (e.g. ['O','B-ORG',...])

    Returns:
        model       : The token classification model
    """
    num_labels = len(label_list)
    id2label   = {i: label for i, label in enumerate(label_list)}
    label2id   = {label: i for i, label in enumerate(label_list)}

    print(f"⏳ Loading model: {model_name}")
    print(f"   → Number of labels: {num_labels}")

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,   # Needed when replacing classifier head
    )

    print("✅ Model loaded successfully!\n")
    return model


def get_model_info(model):
    """Print model parameter count."""
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 40)
    print("       Model Info")
    print("=" * 40)
    print(f"  Total params     : {total_params:,}")
    print(f"  Trainable params : {trainable_params:,}")
    print("=" * 40)


if __name__ == "__main__":
    from src.data.dataset_loader import load_finer139, get_label_list

    dataset   = load_finer139()
    labels    = get_label_list(dataset)
    model     = load_model("nlpaueb/sec-bert-base", labels)
    get_model_info(model)

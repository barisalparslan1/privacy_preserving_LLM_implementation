"""
Dataset loading utilities for DP-ICL experiments.
Supports AG News (text classification) and DocVQA (document QA).
"""

from datasets import load_dataset
from config import CONFIG

def load_ag_news():
    """
    Load and sample the AG News dataset for text classification.

    Returns:
        train_data: Sampled training split
        test_data:  Sampled test split
        label_names: List of class label strings
    """
    print("Loading AG News dataset...")
    dataset = load_dataset('ag_news')

    label_names = ['World', 'Sports', 'Business', 'Sci/Tech']

    print(f"\nDataset loaded:")
    print(f"  Train samples: {len(dataset['train'])}")
    print(f"  Test samples:  {len(dataset['test'])}")
    print(f"  Classes:       {label_names}")

    train_data = dataset['train'].shuffle(seed=42).select(range(CONFIG['num_train_samples']))
    test_data  = dataset['test'].shuffle(seed=42).select(range(CONFIG['num_test_samples']))

    print(f"\nUsing {len(train_data)} train samples and {len(test_data)} test samples")

    example = train_data[0]
    print("\nExample from dataset:")
    print(f"  Text:  {example['text'][:100]}...")
    print(f"  Label: {label_names[example['label']]}")

    return train_data, test_data, label_names


def load_docvqa():
    """
    Load and sample the DocVQA dataset for document question answering.

    Returns:
        train_data: Sampled training split
        test_data:  Sampled validation split (used as test)
        label_names: Empty list (DocVQA is generative, not classification)
    """
    print("Loading DocVQA dataset...")
    dataset = load_dataset('pixparse/docvqa-single-page-questions')

    print(f"\nDataset loaded:")
    print(f"  Train samples:      {len(dataset['train'])}")
    print(f"  Validation samples: {len(dataset['validation'])}")

    train_data = dataset['train'].shuffle(seed=42).select(range(CONFIG['num_train_samples']))
    test_data  = dataset['validation'].shuffle(seed=42).select(range(CONFIG['num_test_samples']))

    print(f"\nUsing {len(train_data)} train samples and {len(test_data)} test samples")

    example = train_data[0]
    print("\nExample from dataset:")
    print(f"  Question: {example['question']}")
    print(f"  Answer:   {example['answers'][0]}")

    return train_data, test_data, []


def load_data(dataset_name: str = None):
    """
    Load dataset by name.

    Args:
        dataset_name: 'ag_news' or 'docvqa'. Defaults to CONFIG['dataset_name'].

    Returns:
        train_data, test_data, label_names
    """
    name = dataset_name or CONFIG['dataset_name']

    if name == 'ag_news':
        return load_ag_news()
    elif name == 'docvqa':
        return load_docvqa()
    else:
        raise ValueError(f"Unknown dataset: '{name}'. Choose 'ag_news' or 'docvqa'.")

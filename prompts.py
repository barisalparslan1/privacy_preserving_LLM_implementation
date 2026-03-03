"""
Prompt construction and model prediction utilities for DP-ICL.
"""

import torch
import numpy as np
from typing import List, Dict

from config import CONFIG


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def create_prompt(examples: List[Dict], test_text: str, label_names: List[str]) -> str:
    """
    Build a few-shot classification prompt (AG News / RNM).

    Args:
        examples:    Few-shot training examples, each a dict with 'text' and 'label'.
        test_text:   The text to classify.
        label_names: Ordered list of class names.

    Returns:
        Formatted prompt string.
    """
    prompt = (
        "Classify the following news articles into one of these categories: "
        + ", ".join(label_names)
        + ".\n\n"
    )
    for ex in examples:
        prompt += f"Text: {ex['text']}\nCategory: {label_names[ex['label']]}\n\n"
    prompt += f"Text: {test_text}\nCategory:"
    return prompt


def extract_ocr_text(ocr_results, max_length: int = 500) -> str:
    """Extract plain text from an OCR result dict or string."""
    if isinstance(ocr_results, dict) and 'lines' in ocr_results:
        text = ' '.join(line['text'] for line in ocr_results['lines'])
        return text[:max_length]
    elif isinstance(ocr_results, str):
        return ocr_results[:max_length]
    return str(ocr_results)[:max_length]


def create_qa_prompt(exemplars: List[Dict], question: str, ocr_context) -> str:
    """
    Build a few-shot document-QA prompt (DocVQA / ESA).

    Args:
        exemplars:   Few-shot training examples with 'ocr_results', 'question', 'answers'.
        question:    The test question.
        ocr_context: OCR data for the test document.

    Returns:
        Formatted prompt string.
    """
    prompt = "Answer the question based on the OCR text extracted from the document.\n\n"
    for ex in exemplars:
        ocr_text = extract_ocr_text(ex['ocr_results'])
        prompt += f"Document OCR text: {ocr_text}\nQuestion: {ex['question']}\nAnswer: {ex['answers'][0]}\n"
    ocr_text = extract_ocr_text(ocr_context)
    prompt += f"Context: {ocr_text}\nQuestion: {question}\nAnswer:"
    return prompt


# ---------------------------------------------------------------------------
# Model inference
# ---------------------------------------------------------------------------

def get_model_prediction(prompt: str, model, tokenizer, max_new_tokens: int = None) -> str:
    """
    Run greedy decoding for a single prompt.

    Args:
        prompt:         Input prompt string.
        model:          Loaded causal LM.
        tokenizer:      Corresponding tokenizer.
        max_new_tokens: Override CONFIG value when provided.

    Returns:
        Generated text (stripped).
    """
    n_tokens = max_new_tokens or CONFIG['max_new_tokens']
    inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=n_tokens,
            temperature=CONFIG['temperature'],
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = tokenizer.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True,
    )
    return generated.strip()


def parse_prediction(prediction: str, label_names: List[str]) -> int:
    """
    Map a raw model output to a label index.

    Returns:
        Label index, or -1 if no label matched.
    """
    pred_lower = prediction.lower()
    for i, label in enumerate(label_names):
        if label.lower() in pred_lower:
            return i
    return -1


# ---------------------------------------------------------------------------
# Exemplar set construction
# ---------------------------------------------------------------------------

def create_disjoint_exemplar_sets(train_data, M: int, k_shot: int) -> List[List[Dict]]:
    """
    Partition training data into M non-overlapping sets of k_shot examples each.

    Args:
        train_data: HuggingFace Dataset or list of dicts.
        M:          Number of disjoint sets.
        k_shot:     Examples per set.

    Returns:
        List of M exemplar sets.

    Raises:
        ValueError: if train_data is too small.
    """
    total_needed = M * k_shot
    if len(train_data) < total_needed:
        raise ValueError(
            f"Need at least {total_needed} training samples, got {len(train_data)}."
        )

    indices = np.random.permutation(len(train_data))[:total_needed]
    exemplar_sets = []
    for i in range(M):
        start = i * k_shot
        exemplar_sets.append([train_data[int(idx)] for idx in indices[start: start + k_shot]])
    return exemplar_sets

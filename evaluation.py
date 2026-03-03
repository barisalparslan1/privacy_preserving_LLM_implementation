"""
Evaluation loop for DP-ICL experiments.
Supports RNM (classification accuracy) and ESA (ROUGE-1 F1).
"""

import numpy as np
from typing import List, Dict, Optional
from tqdm.auto import tqdm
from rouge_score import rouge_scorer

from config import CONFIG
from prompts import create_disjoint_exemplar_sets
from dp_mechanisms import dp_icl_predict_rnm, dp_icl_predict_esa


def evaluate_rnm(
    test_data,
    train_data,
    epsilon: float,
    delta: float,
    M: int,
    k_shot: int,
    model,
    tokenizer,
    label_names: List[str],
) -> Dict:
    """
    Evaluate RNM on the test set and return accuracy metrics.

    Returns:
        dict with keys: epsilon, accuracy, correct, total, predictions, true_labels
    """
    print(f"\nEvaluating RNM with epsilon = {epsilon}...")

    correct, total = 0, 0
    predictions, true_labels = [], []

    for test_sample in tqdm(test_data, desc=f"RNM ε={epsilon}"):
        exemplar_sets = create_disjoint_exemplar_sets(train_data, M, k_shot)
        predicted_label = dp_icl_predict_rnm(
            test_sample['text'], exemplar_sets, epsilon, delta, model, tokenizer, label_names
        )
        predictions.append(predicted_label)
        true_labels.append(test_sample['label'])
        if predicted_label == test_sample['label']:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0.0
    print(f"Accuracy for ε={epsilon}: {accuracy:.4f} ({correct}/{total})")

    return {
        'epsilon': epsilon,
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'predictions': predictions,
        'true_labels': true_labels,
    }


def evaluate_esa(
    test_data,
    train_data,
    epsilon: float,
    delta: float,
    M: int,
    k_shot: int,
    model,
    tokenizer,
    embedding_model,
) -> Dict:
    """
    Evaluate ESA on the test set and return ROUGE-1 F1 metrics.

    Returns:
        dict with keys: epsilon, method, rouge1_f1, rouge_scores, predictions, references
    """
    print(f"\nEvaluating ESA with epsilon = {epsilon}...")

    scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
    rouge_scores, predicted_sentences, reference_sentences = [], [], []

    for test_sample in tqdm(test_data, desc=f"ESA ε={epsilon}"):
        exemplar_sets = create_disjoint_exemplar_sets(train_data, M, k_shot)
        predicted_response = dp_icl_predict_esa(
            test_sample['question'],
            exemplar_sets,
            epsilon,
            delta,
            model,
            tokenizer,
            embedding_model,
            ocr_context=test_sample['ocr_results'],
        )
        reference = test_sample['answers'][0]
        score = scorer.score(reference, predicted_response)
        predicted_sentences.append(predicted_response)
        reference_sentences.append(reference)
        rouge_scores.append(score['rouge1'].fmeasure)

    mean_rouge = np.mean(rouge_scores) if rouge_scores else 0.0
    print(f"ROUGE-1 F1 for ε={epsilon}: {mean_rouge:.4f}")

    return {
        'epsilon': epsilon,
        'method': 'ESA',
        'rouge1_f1': mean_rouge,
        'rouge_scores': rouge_scores,
        'predictions': predicted_sentences,
        'references': reference_sentences,
    }


def run_experiments(
    test_data,
    train_data,
    method: str,
    epsilon_values: Optional[List] = None,
    delta: Optional[float] = None,
    M: Optional[int] = None,
    k_shot: Optional[int] = None,
    model=None,
    tokenizer=None,
    embedding_model=None,
    label_names: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Run the full DP-ICL evaluation loop across all epsilon values.

    Args:
        test_data:       Test split.
        train_data:      Training split.
        method:          'RNM' or 'ESA'.
        epsilon_values:  List of ε to evaluate. Defaults to CONFIG['epsilon_values'].
        delta:           Privacy δ. Defaults to CONFIG['delta'].
        M:               Ensemble size. Defaults to CONFIG['M'].
        k_shot:          Shots per exemplar set. Defaults to CONFIG['k_shot'].
        model:           Loaded causal LM.
        tokenizer:       Corresponding tokenizer.
        embedding_model: SentenceTransformer (required for ESA).
        label_names:     Class names (required for RNM).

    Returns:
        List of per-epsilon result dicts.
    """
    eps_vals  = epsilon_values if epsilon_values is not None else CONFIG['epsilon_values']
    delta     = delta     if delta     is not None else CONFIG['delta']
    M         = M         if M         is not None else CONFIG['M']
    k_shot    = k_shot    if k_shot    is not None else CONFIG['k_shot']

    print("=" * 60)
    print(f"Starting DP-ICL Experiments — method: {method}")
    print("=" * 60)
    print(f"  Epsilon values: {eps_vals}")
    print(f"  Delta:          {delta}")
    print(f"  M (ensemble):   {M}")
    print(f"  k-shot:         {k_shot}")
    print(f"  Test samples:   {len(test_data)}")
    print("=" * 60)

    results = []
    for epsilon in eps_vals:
        if method == 'RNM':
            result = evaluate_rnm(
                test_data, train_data, epsilon, delta, M, k_shot,
                model, tokenizer, label_names,
            )
        elif method == 'ESA':
            result = evaluate_esa(
                test_data, train_data, epsilon, delta, M, k_shot,
                model, tokenizer, embedding_model,
            )
        else:
            raise ValueError(f"Unknown method: '{method}'. Choose 'RNM' or 'ESA'.")
        results.append(result)

    print("\n" + "=" * 60)
    print("Experiments completed!")
    print("=" * 60)
    return results

"""
Differentially private prediction mechanisms for DP-ICL.

Implements two algorithms:
  - RNM  (Report Noisy Max) with Gaussian noise — for classification.
  - ESA  (Embedding Space Aggregation)           — for generative QA.
"""

import numpy as np
from typing import List, Dict, Optional

from config import CONFIG
from prompts import (
    create_prompt,
    create_qa_prompt,
    get_model_prediction,
    parse_prediction,
    create_disjoint_exemplar_sets,
)


# ---------------------------------------------------------------------------
# Noise mechanisms
# ---------------------------------------------------------------------------

def add_gaussian_noise(
    counts: np.ndarray,
    epsilon: float,
    delta: float,
    sensitivity: float = 1.0,
) -> np.ndarray:
    """
    Add Gaussian noise calibrated to (epsilon, delta)-DP.

    Args:
        counts:      Vote counts per class.
        epsilon:     Privacy budget ε.
        delta:       Privacy failure probability δ.
        sensitivity: L2 sensitivity of the voting function.

    Returns:
        Noisy count array (same shape as counts).
    """
    if epsilon == float('inf'):
        return counts

    scale = 2 * np.log(1.25 / delta) * sensitivity ** 2 / epsilon ** 2
    noise = np.random.normal(0, np.sqrt(scale), size=counts.shape)
    return counts + noise


# ---------------------------------------------------------------------------
# RNM — classification
# ---------------------------------------------------------------------------

def dp_icl_predict_rnm(
    test_text: str,
    exemplar_sets: List[List[Dict]],
    epsilon: float,
    delta: float,
    model,
    tokenizer,
    label_names: List[str],
) -> int:
    """
    DP-ICL prediction using Report Noisy Max (RNM).

    When ε=0: returns a zero-shot prediction (no exemplars).
    Otherwise: aggregates M ensemble votes with Gaussian noise.

    Returns:
        Predicted label index.
    """
    if epsilon == 0:
        prompt = create_prompt([], test_text, label_names)
        prediction = get_model_prediction(prompt, model, tokenizer)
        return parse_prediction(prediction, label_names)

    votes = []
    for exemplar_set in exemplar_sets:
        prompt = create_prompt(exemplar_set, test_text, label_names)
        prediction = get_model_prediction(prompt, model, tokenizer)
        label = parse_prediction(prediction, label_names)
        if label != -1:
            votes.append(label)

    vote_counts = np.zeros(len(label_names))
    for v in votes:
        vote_counts[v] += 1

    noisy_counts = add_gaussian_noise(vote_counts, epsilon, delta, sensitivity=np.sqrt(2))
    return int(np.argmax(noisy_counts))


# ---------------------------------------------------------------------------
# ESA — generative QA
# ---------------------------------------------------------------------------

def dp_icl_predict_esa(
    test_text: str,
    exemplar_sets: List[List[Dict]],
    epsilon: float,
    delta: float,
    model,
    tokenizer,
    embedding_model,
    ocr_context=None,
    sensitivity: float = np.sqrt(2),
) -> str:
    """
    DP-ICL prediction using Embedding Space Aggregation (ESA).

    When ε=0: returns a zero-shot prediction (no exemplars).
    Otherwise: averages M prediction embeddings, optionally adds noise,
               then returns the prediction closest to the noisy mean.

    Returns:
        Predicted answer string.
    """

    candidate_set = []
    for _ in range(M):
      prompt = create_qa_prompt([], test_text, ocr_context)  # zero-shot
      candidate = get_model_prediction(prompt, model, tokenizer)
      candidate_set.append(candidate)

    # Embed candidates
    candidate_embeddings = np.array([embedding_model.encode(c) for c in candidate_set])
  
    if epsilon == 0:
        prompt = create_qa_prompt([], test_text, ocr_context)
        return get_model_prediction(prompt, model, tokenizer)

    predictions = []
    embeddings = []
    for exemplar_set in exemplar_sets:
        prompt = create_qa_prompt(exemplar_set, test_text, ocr_context)
        prediction = get_model_prediction(prompt, model, tokenizer)
        embedding_vec = embedding_model.encode(prediction, convert_to_numpy=True)
        embeddings.append(embedding_vec)
        predictions.append(prediction)

    embeddings = np.array(embeddings)                 # (M, d)
    mean_embedding = embeddings.mean(axis=0)          # (d,)
    d = mean_embedding.shape[0]

    if epsilon != float('inf'):
        sigma2 = 2 * np.log(1.25 / delta) * sensitivity ** 2 / epsilon ** 2
        noise = np.random.multivariate_normal(np.zeros(d), np.diag(np.full(d, sigma2)))
        noisy_embedding = mean_embedding + noise
    else:
        noisy_embedding = mean_embedding

    # Select the prediction whose embedding is closest to the noisy mean
    noisy_norm = noisy_embedding / (np.linalg.norm(noisy_embedding) + 1e-9)
    cosine_sims = candidate_embeddings @ noisy_norm
    selected_idx = int(np.argmax(cosine_sims))
    return predictions[selected_idx]

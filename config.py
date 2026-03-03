"""
Configuration for DP-ICL experiments.
Edit this file to change model, dataset, and privacy settings.
"""

import torch

CONFIG = {
    # Model settings
    'model_name': 'google/gemma-2b-it',  # Or: 'meta-llama/Llama-3.2-3B-Instruct'
    'max_new_tokens': 10,
    'temperature': 0.5,

    # DP-ICL settings
    'M': 10,                              # Number of disjoint exemplar sets (ensemble size)
    'k_shot': 4,                          # Number of examples per prompt (4-shot learning)
    'epsilon_values': [0, 1, float('inf')],  # Privacy parameters to test
    'delta': 1e-4,

    # Dataset settings
    'dataset_name': 'ag_news',
    'num_test_samples': 1500,
    'num_train_samples': 1000,            # Must be >= M * k_shot = 40

    # Device
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

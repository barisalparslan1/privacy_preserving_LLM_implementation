"""
Model and tokenizer loading utilities for DP-ICL experiments.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

from config import CONFIG


def load_llm(model_name: str = None):
    """
    Load a causal language model and its tokenizer.

    Args:
        model_name: HuggingFace model ID. Defaults to CONFIG['model_name'].

    Returns:
        model:     AutoModelForCausalLM (FP16, device_map='auto')
        tokenizer: AutoTokenizer
    """
    name = model_name or CONFIG['model_name']
    print(f"Loading model: {name}...")

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        device_map='auto',
        torch_dtype=torch.float16,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Model loaded successfully!")
    print(f"Model parameters: {model.num_parameters() / 1e9:.2f}B")

    return model, tokenizer


def load_embedding_model(model_name: str = 'all-MiniLM-L6-v2'):
    """
    Load a SentenceTransformer embedding model.

    Args:
        model_name: SentenceTransformer model name.

    Returns:
        SentenceTransformer model instance
    """
    print(f"Loading embedding model: {model_name}...")
    embedding_model = SentenceTransformer(model_name)
    print("Embedding model loaded.")
    return embedding_model

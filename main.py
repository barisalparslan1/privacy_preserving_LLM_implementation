"""
main.py 

Usage
-----
# Run RNM on AG News (default):
    python main.py

# Run ESA on DocVQA:
    python main.py --method ESA --dataset docvqa
"""

import argparse
import sys
import warnings
import numpy as np
import torch

warnings.filterwarnings('ignore')

# Reproducibility
np.random.seed(42)
torch.manual_seed(42)

from config import CONFIG
from data_loader import load_data
from model_loader import load_llm, load_embedding_model
from evaluation import run_experiments
from visualization import (
    build_rnm_dataframe,
    build_esa_dataframe,
    plot_rnm_results,
    plot_esa_results,
    print_privacy_utility_analysis,
)


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='DP-ICL experiment runner',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--method', choices=['RNM', 'ESA'], default='RNM',
        help='Algorithm: RNM (classification) or ESA (generative QA)',
    )
    parser.add_argument(
        '--dataset', default=None,
        help="Dataset name ('ag_news' for RNM, 'docvqa' for ESA). "
             "Auto-selected based on method when omitted.",
    )
    parser.add_argument(
        '--epsilons', nargs='+', type=str, default=None,
        help="Privacy budgets to sweep, e.g. --epsilons 0 1 8 inf",
    )
    parser.add_argument(
        '--delta', type=float, default=None,
        help=f"Privacy delta (default: {CONFIG['delta']})",
    )
    parser.add_argument(
        '--M', type=int, default=None,
        help=f"Ensemble size (default: {CONFIG['M']})",
    )
    parser.add_argument(
        '--k_shot', type=int, default=None,
        help=f"Examples per exemplar set (default: {CONFIG['k_shot']})",
    )
    parser.add_argument(
        '--num_test', type=int, default=None,
        help=f"Number of test samples (default: {CONFIG['num_test_samples']})",
    )
    parser.add_argument(
        '--num_train', type=int, default=None,
        help=f"Number of training samples (default: {CONFIG['num_train_samples']})",
    )
    parser.add_argument(
        '--model_name', type=str, default=None,
        help=f"HuggingFace model ID (default: {CONFIG['model_name']})",
    )
    parser.add_argument(
        '--show_examples', action='store_true',
        help='Print example predictions after experiments',
    )
    parser.add_argument(
        '--no_plot', action='store_true',
        help='Skip matplotlib plots',
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Optional: show example predictions
# ---------------------------------------------------------------------------

def show_example_predictions(results, test_data, label_names, method, n=5):
    print("\n" + "=" * 60)
    print("Example Predictions")
    print("=" * 60)

    for i in range(min(n, len(test_data))):
        sample = test_data[i]
        print(f"\nExample {i + 1}:")

        if method == 'RNM':
            print(f"  Text:       {sample['text'][:100]}...")
            print(f"  True label: {label_names[sample['label']]}")
            print("  Predictions:")
            for r in results:
                pred = r['predictions'][i]
                correct = '✓' if pred == sample['label'] else '✗'
                pred_name = label_names[pred] if pred != -1 else '<invalid>'
                print(f"    ε={r['epsilon']:>4}: {pred_name} {correct}")
        else:
            print(f"  Question:  {sample['question']}")
            print(f"  Reference: {sample['answers'][0]}")
            print("  Predictions:")
            for r in results:
                print(f"    ε={r['epsilon']:>4}: {r['predictions'][i]}")

        print("-" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ---- apply CLI overrides to CONFIG ----
    if args.num_test  is not None: CONFIG['num_test_samples']  = args.num_test
    if args.num_train is not None: CONFIG['num_train_samples'] = args.num_train
    if args.model_name is not None: CONFIG['model_name']       = args.model_name

    epsilon_values = None
    if args.epsilons:
        epsilon_values = [float('inf') if e == 'inf' else float(e) for e in args.epsilons]

    # Auto-select dataset
    dataset_name = args.dataset
    if dataset_name is None:
        dataset_name = 'docvqa' if args.method == 'ESA' else 'ag_news'

    # ---- print startup info ----
    print("=" * 60)
    print("DP-ICL Experiment Configuration")
    print("=" * 60)
    print(f"  Method:    {args.method}")
    print(f"  Dataset:   {dataset_name}")
    print(f"  Model:     {CONFIG['model_name']}")
    print(f"  Device:    {CONFIG['device']}")
    print("=" * 60)

    # ---- load data ----
    train_data, test_data, label_names = load_data(dataset_name)

    # ---- load models ----
    model, tokenizer = load_llm()
    embedding_model = load_embedding_model() if args.method == 'ESA' else None

    # ---- run experiments ----
    results = run_experiments(
        test_data       = test_data,
        train_data      = train_data,
        method          = args.method,
        epsilon_values  = epsilon_values,
        delta           = args.delta,
        M               = args.M,
        k_shot          = args.k_shot,
        model           = model,
        tokenizer       = tokenizer,
        embedding_model = embedding_model,
        label_names     = label_names,
    )

    # ---- summarise & visualise ----
    if args.method == 'RNM':
        results_df = build_rnm_dataframe(results)
        print("\nResults Summary:")
        print(results_df.to_string(index=False))
        print_privacy_utility_analysis(results_df, metric='accuracy')
        if not args.no_plot:
            plot_rnm_results(results_df)

    else:  # ESA
        results_df = build_esa_dataframe(results)
        print("\nResults Summary:")
        print(results_df.to_string(index=False))
        print_privacy_utility_analysis(results_df, metric='mean_rouge1_f1')
        if not args.no_plot:
            plot_esa_results(results_df)

    # ---- optional examples ----
    if args.show_examples:
        show_example_predictions(results, test_data, label_names, args.method)

    print("\nDone.")


if __name__ == '__main__':
    main()

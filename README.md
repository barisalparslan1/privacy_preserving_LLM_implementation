# DP-ICL: Differentially Private In-Context Learning

Modular Python implementation of DP-ICL for text classification (RNM) and
document question answering (ESA).

## Project structure

```
dp_icl/
├── main.py            # Entry point — run experiments from here
├── config.py          # All hyperparameters in one place
├── data_loader.py     # AG News & DocVQA loading
├── model_loader.py    # LLM + SentenceTransformer loading
├── prompts.py         # Prompt builders, inference, exemplar-set splitting
├── dp_mechanisms.py   # Gaussian noise, RNM, ESA
├── evaluation.py      # Evaluation loops + run_experiments()
├── visualization.py   # DataFrames, plots, trade-off analysis
└── save_results.py    # CSV export helpers
```

## Quick start

```bash
pip install transformers accelerate datasets torch bitsandbytes \
            sentence-transformers rouge-score tqdm matplotlib seaborn

# RNM on AG News (default)
python main.py

# ESA on DocVQA
python main.py --method ESA --dataset docvqa

# Custom epsilon sweep
python main.py --method RNM --epsilons 0 1 4 8 inf

# Quick smoke test
python main.py --num_test 50 --num_train 200 --no_plot

# Show example predictions
python main.py --show_examples
```

## Key CLI arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--method` | `RNM` | `RNM` (classification) or `ESA` (generative QA) |
| `--dataset` | auto | `ag_news` or `docvqa` |
| `--epsilons` | from config | Space-separated ε values; use `inf` for ∞ |
| `--delta` | `1e-4` | Privacy failure probability |
| `--M` | `10` | Ensemble size |
| `--k_shot` | `4` | Examples per exemplar set |
| `--num_test` | `1500` | Test samples |
| `--num_train` | `1000` | Train samples (must be ≥ M×k) |
| `--model_name` | gemma-2b-it | Any HuggingFace causal LM |
| `--output_dir` | `/mnt/user-data/outputs` | CSV + plot destination |
| `--show_examples` | off | Print sample predictions |
| `--no_plot` | off | Skip matplotlib figures |

## Algorithms

**RNM (Report Noisy Max)** — classification  
Each of the M exemplar sets casts a vote. Gaussian noise scaled to
(ε, δ)-DP is added to the vote histogram; the class with the highest
noisy count is returned.

**ESA (Embedding Space Aggregation)** — generative QA  
M free-text predictions are embedded via `all-MiniLM-L6-v2`. The
mean embedding is perturbed with Gaussian noise; the prediction whose
embedding is closest (cosine similarity) to the noisy mean is returned.

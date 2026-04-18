# Momentum-Guided Test-Time Search

This repository implements four GSM8K inference baselines and search strategies:

- `direct_solver.py`: a vanilla no-search baseline that asks the model for an answer in one pass.
- `baseline_tot.py`: a Tree-of-Thoughts beam-search baseline.
- `momentum_search.py`: a momentum-guided search variant that adapts branching based on a discrete velocity signal derived from lookahead confidence.
- `mcts_search.py`: a Monte Carlo Tree Search baseline using UCT selection and the same entropy-based value function.

## Files

- `model_utils.py`: shared Transformers / MLX model loading and text generation utilities.
- `direct_solver.py`: direct no-search baseline for comparison.
- `entropy_scorer.py`: lookahead entropy scorer using 3 one-step rollouts and Jaccard divergence.
- `mcts_search.py`: Monte Carlo Tree Search baseline.
- `search_utils.py`: shared prompt formatting, answer extraction, and result structures.
- `evaluate.py`: GSM8K experiment runner with CSV logging and console summaries for ToT, momentum search, and MCTS.
- `requirements.txt`: Python dependencies.

## Setup

```bash
python3 -m venv momemtum_search
source momemtum_search/bin/activate
pip install -r requirements.txt
```

## Quick Checks

Verify the divergence scorer math without loading a model:

```bash
python3 entropy_scorer.py
```

Inspect the evaluation CLI:

```bash
python3 evaluate.py --help
```

Test an OpenAI-compatible endpoint:

```bash
export OPENAI_API_KEY="<your_api_key>"
export OPENAI_BASE_URL="http://192.154.241.225:3000/v1"
python3 test.py --model gpt-4o-mini
```

## Run An Experiment

The default model is a smaller instruct-tuned Qwen checkpoint to keep MacBook experimentation practical.

```bash
python3 evaluate.py \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --subset-size 50 \
  --branch-factor 3 \
  --beam-size 3 \
  --max-steps 8 \
  --mcts-num-simulations 24 \
  --output-csv results/gsm8k_comparison.csv
```

Useful knobs:

- `--alpha`: scales entropy into the value function `V(state_t) = 1 - alpha * H`.
- `--vanilla-temperature`: sampling temperature for the direct no-search baseline.
- `--vanilla-max-new-tokens`: output budget for the direct no-search baseline.
- `--gamma`: momentum decay.
- `--eta`: gradient step size for the velocity update.
- `--velocity-threshold`: switches momentum search into exploitation mode when exceeded.
- `--exploration-branch-factor`: explicit branching factor used when velocity becomes negative.
- `--mcts-num-simulations`: number of MCTS tree search iterations per problem.
- `--mcts-exploration-constant`: UCT exploration strength for MCTS.

## Notes

- The runtime prioritizes `mps` on Apple Silicon and falls back to `cpu` if unavailable.
- 4-bit / 8-bit bitsandbytes loading is only attempted when compatible; on MPS the loader falls back to non-quantized weights.
- `mlx-community/...` model names are auto-routed through `mlx-lm`, which is the correct backend for MLX-format 4-bit model repos such as `mlx-community/Qwen2.5-1.5B-Instruct-4bit`.
- `evaluate.py` writes per-problem metrics and a comparative console summary for `vanilla`, `baseline_tot`, `momentum_search`, and `mcts`.
- Output CSV paths are timestamped automatically using `YYYYMMDD_HHMMSS`.

## MLX Example

On Apple Silicon, you can run the 4-bit MLX conversion directly:

```bash
python3 evaluate.py \
  --model-name mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --subset-size 10 \
  --output-csv results/gsm8k_mlx_qwen_1_5b.csv
```

# Gradcodes

Install the runtime dependencies with:

```bash
pip install -r requirements.txt
```

## Repository layout

- `src/`: Gradcodes core implementation and the unified training entry point.
- `eval/`: evaluation programs for GSM8K, AlpacaEval, and MASSIVE.
- `baselines/`: unified QLoRA baseline and its local configuration module.
- `deploy/`: 4-bit weight-only deployment exporters (bitsandbytes NF4+DQ direct packing, vLLM GPTQ-Marlin INT4) and single-GPU inference benchmarks.

## Gradcodes training

`src/train_gradcodes.py` trains on GSM8K, Alpaca, or MASSIVE using a common
search, quantization, checkpointing, and resume workflow. The `--dataset`
profile selects the preprocessing function and default dataset source.

```bash
# Replace gsm8k with alpaca or massive for the other training profiles.
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
  src/train_gradcodes.py --dataset gsm8k
```

Use `--dataset_name`, `--dataset_config_name`, `--dataset_split`, and
`--output_dir` to override profile defaults. Checkpoints are saved as
`gradcodes_state.pt`; resume a run with
`--resume_from_checkpoint <checkpoint-directory-or-state-file>`.

## Evaluation

```bash
# GSM8K with lm-eval
python eval/eval_lm.py \
  --base_model meta-llama/Llama-3.2-1B-Instruct \
  --gradcodes_artifact outputs/llama-3.2-1b-gradcodes-gsm8k-nf4/epoch_0002 \
  --tasks gsm8k_cot_zeroshot --batch_size 8

# MASSIVE en-US test set
python eval/eval_massive.py \
  --base_model meta-llama/Llama-3.2-1B-Instruct \
  --gradcodes_artifact outputs/llama-3.2-1b-gradcodes-massive/epoch_0005
```

## baselines

`baselines/train_qlora.py` uses the same dataset profiles and preprocessing
formats as the main training entry point.

```bash
# Replace gsm8k with alpaca or massive for the other profiles.
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
  baselines/train_qlora.py --dataset gsm8k
```

Use `--model_name_or_path`, `--dataset_name`, `--dataset_config_name`,
`--dataset_split`, and `--output_dir` to override the defaults.

## Inference deployment & benchmarking

`deploy/` is decoupled from training and evaluation and reproduces single-GPU
4-bit weight-only inference benchmarks (`batch_size=1`, `prompt=128`,
`decode=256`) across HF Eager (`BF16`, `bitsandbytes` NF4+DQ direct packing)
and `vLLM + CUDA Graph` (`gptq_marlin` INT4 `{-8..7}`, `group_size=64`).

### One-click benchmark reproduction

```bash
# Optional: create an isolated venv for vLLM if its transformers constraint
# differs from your training environment.
python -m venv .venv-vllm
.venv-vllm/bin/pip install -r deploy/requirements_vllm.txt

# Run the full 1B & 3B benchmark suite and generate summary_report.md.
CUDA_VISIBLE_DEVICES=0 \
  VLLM_PYTHON=.venv-vllm/bin/python \
  bash deploy/run_benchmark.sh
```

Useful environment overrides: `MODELS="1b"` (run a single size),
`RUN_VLLM=0` (HF Eager / `bitsandbytes` only), `RUN_HF=0` (vLLM Marlin only),
`RUN_VLLM_CROSSCHECK=1` (also run the `gpu_memory_utilization=0.90`
KV-pool-deducted cross-check), `OUT_DIR=outputs/deploy_benchmark`, and
`MODEL_1B` / `MODEL_3B` (local snapshot paths).

### Deploying a trained Gradcodes checkpoint

```bash
# Export a trained INT4 (group_size=64) Gradcodes checkpoint to vLLM GPTQ-Marlin
python deploy/export_int4_marlin.py \
  --model 1b \
  --gradcodes-state outputs/llama-3.2-1b-gradcodes-gsm8k-int4/epoch_0002 \
  --output-dir outputs/exported_marlin_1b

# Benchmark a trained NF4 Gradcodes checkpoint via direct bitsandbytes NF4+DQ packing
CUDA_VISIBLE_DEVICES=0 python deploy/bench_hf_eager.py \
  --model 1b \
  --method gradcodes_nf4 \
  --gradcodes-state outputs/llama-3.2-1b-gradcodes-gsm8k-nf4/epoch_0002 \
  --output-json outputs/deploy_benchmark/hf_1b_gradcodes_nf4.json
```

#!/usr/bin/env bash
set -euo pipefail

# One-click reproducible 4-bit weight-only inference deployment benchmark.
# Runs each (model, method) pair in a clean process for isolated NVML VRAM measurement.
#
# Common overrides (via environment variables):
#   CUDA_VISIBLE_DEVICES=0                Single GPU index (default: 0)
#   MODELS="1b 3b"                        Space-separated subset of {1b, 3b}
#   OUT_DIR=outputs/deploy_benchmark      Output directory for JSON logs & summary_report.md
#   HF_PYTHON=python                      Python with torch, transformers, bitsandbytes, peft
#   VLLM_PYTHON=<path/to/vllm/python>     Python with vllm (defaults to $HF_PYTHON)
#   RUN_HF=1                              Set 0 to skip HF Eager & bnb benchmarks
#   RUN_VLLM=1                            Set 0 to skip Marlin export & vLLM benchmarks
#   RUN_VLLM_CROSSCHECK=0                 Set 1 to also run 0.90-util KV-deducted cross-check
#   MODEL_1B=<hf-id-or-local-dir>         Optional override for 1B base model
#   MODEL_3B=<hf-id-or-local-dir>         Optional override for 3B base model
#   GPU_BANDWIDTH_GBS=936.2               GPU HBM bandwidth in GB/s (default: RTX 3090)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODELS="${MODELS:-1b 3b}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/deploy_benchmark}"
EXPORT_DIR="${EXPORT_DIR:-${OUT_DIR}/exported_marlin}"
HF_PYTHON="${HF_PYTHON:-python}"
VLLM_PYTHON="${VLLM_PYTHON:-${HF_PYTHON}}"
RUN_HF="${RUN_HF:-1}"
RUN_VLLM="${RUN_VLLM:-1}"
RUN_VLLM_CROSSCHECK="${RUN_VLLM_CROSSCHECK:-0}"
GPU_BANDWIDTH_GBS="${GPU_BANDWIDTH_GBS:-936.2}"

mkdir -p "${OUT_DIR}"

set_model_args() {
  local key="$1"
  MODEL_ARGS=()
  if [[ "${key}" == "1b" && -n "${MODEL_1B:-}" ]]; then
    MODEL_ARGS=(--model-path "${MODEL_1B}")
  elif [[ "${key}" == "3b" && -n "${MODEL_3B:-}" ]]; then
    MODEL_ARGS=(--model-path "${MODEL_3B}")
  fi
}

if [[ "${RUN_HF}" == "1" ]]; then
  for m in ${MODELS}; do
    set_model_args "${m}"
    for method in bf16 qlora_16a qlora_4merge pv_tuning gradcodes_nf4; do
      echo "=== [HF] model=${m} method=${method} ==="
      "${HF_PYTHON}" "${SCRIPT_DIR}/bench_hf_eager.py" \
        --model "${m}" \
        ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
        --method "${method}" \
        --gpu-bandwidth-gbs "${GPU_BANDWIDTH_GBS}" \
        --output-json "${OUT_DIR}/hf_${m}_${method}.json"
    done
  done
fi

if [[ "${RUN_VLLM}" == "1" ]]; then
  if ! "${VLLM_PYTHON}" -c "import vllm" >/dev/null 2>&1; then
    echo "[ERROR] vLLM is not installed in VLLM_PYTHON=${VLLM_PYTHON}." >&2
    echo "        Install via: python -m venv .venv-vllm && .venv-vllm/bin/pip install -r deploy/requirements_vllm.txt" >&2
    echo "        Then rerun with: VLLM_PYTHON=.venv-vllm/bin/python bash deploy/run_benchmark.sh" >&2
    exit 1
  fi

  for m in ${MODELS}; do
    set_model_args "${m}"
    marlin_dir="${EXPORT_DIR}/gradcodes_int4_marlin_${m}"

    echo "=== [Export] model=${m} -> ${marlin_dir} ==="
    "${HF_PYTHON}" "${SCRIPT_DIR}/export_int4_marlin.py" \
      --model "${m}" \
      ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
      --output-dir "${marlin_dir}"

    echo "=== [vLLM min-KV] model=${m} method=bf16 ==="
    VLLM_USE_V1=0 "${VLLM_PYTHON}" "${SCRIPT_DIR}/bench_vllm_marlin.py" \
      --model "${m}" \
      ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
      --method bf16 \
      --max-model-len 400 \
      --num-gpu-blocks-override 25 \
      --gpu-bandwidth-gbs "${GPU_BANDWIDTH_GBS}" \
      --output-json "${OUT_DIR}/vllm_${m}_bf16_minkv.json"

    echo "=== [vLLM min-KV] model=${m} method=gradcodes_marlin ==="
    VLLM_USE_V1=0 "${VLLM_PYTHON}" "${SCRIPT_DIR}/bench_vllm_marlin.py" \
      --model "${m}" \
      --model-path "${marlin_dir}" \
      --method gradcodes_marlin \
      --max-model-len 400 \
      --num-gpu-blocks-override 25 \
      --gpu-bandwidth-gbs "${GPU_BANDWIDTH_GBS}" \
      --output-json "${OUT_DIR}/vllm_${m}_gradcodes_marlin_minkv.json"

    if [[ "${RUN_VLLM_CROSSCHECK}" == "1" ]]; then
      echo "=== [vLLM 0.90-util] model=${m} method=bf16 ==="
      VLLM_USE_V1=0 "${VLLM_PYTHON}" "${SCRIPT_DIR}/bench_vllm_marlin.py" \
        --model "${m}" \
        ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
        --method bf16 \
        --max-model-len 1024 \
        --num-gpu-blocks-override 0 \
        --gpu-memory-utilization 0.90 \
        --gpu-bandwidth-gbs "${GPU_BANDWIDTH_GBS}" \
        --output-json "${OUT_DIR}/vllm_${m}_bf16.json"

      echo "=== [vLLM 0.90-util] model=${m} method=gradcodes_marlin ==="
      VLLM_USE_V1=0 "${VLLM_PYTHON}" "${SCRIPT_DIR}/bench_vllm_marlin.py" \
        --model "${m}" \
        --model-path "${marlin_dir}" \
        --method gradcodes_marlin \
        --max-model-len 1024 \
        --num-gpu-blocks-override 0 \
        --gpu-memory-utilization 0.90 \
        --gpu-bandwidth-gbs "${GPU_BANDWIDTH_GBS}" \
        --output-json "${OUT_DIR}/vllm_${m}_gradcodes_marlin.json"
    fi
  done
fi

# shellcheck disable=SC2086
"${HF_PYTHON}" "${SCRIPT_DIR}/summarize_results.py" \
  --results-dir "${OUT_DIR}" \
  --models ${MODELS} \
  --output-md "${OUT_DIR}/summary_report.md"

echo "=== Summary written to ${OUT_DIR}/summary_report.md ==="

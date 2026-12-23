#!/usr/bin/env python3
"""
Single-GPU vLLM + CUDA Graph (bs=1) Inference Benchmark.

Benchmarks:
  - bf16            : vLLM + CUDA Graph BF16 baseline
  - gradcodes_marlin: vLLM + CUDA Graph Gradcodes INT4 ({-8..7}, g=64) via gptq_marlin

Protocol:
  - batch_size = 1, prompt = 128 tokens, greedy decode = 256 tokens
  - enforce_eager = False, single bs=1 CUDA Graph capture
  - Effective VRAM = peak physical per-process VRAM during bs=1 inference
                     MINUS unused pre-allocated KV cache pool
                     (retaining weights + CUDA context + bs=1 CUDA Graph buffer +
                     Marlin workspace + single-request 384-token KV cache)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as stats
import sys
import time
from pathlib import Path
from typing import Optional

DEPLOY_DIR = Path(__file__).resolve().parent
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

import common  # noqa: E402


def inspect_kv_blocks(llm) -> tuple[Optional[int], int]:
    """Extract (num_gpu_blocks, block_size) from vLLM V0 or V1 engine."""
    block_size = 16
    num_gpu_blocks = None
    eng = llm.llm_engine
    if hasattr(eng, "cache_config") and eng.cache_config is not None:
        block_size = getattr(eng.cache_config, "block_size", 16) or 16
        num_gpu_blocks = getattr(eng.cache_config, "num_gpu_blocks", None)
    if num_gpu_blocks is None and hasattr(eng, "vllm_config"):
        cc = getattr(eng.vllm_config, "cache_config", None)
        if cc is not None:
            block_size = getattr(cc, "block_size", 16) or 16
            num_gpu_blocks = getattr(cc, "num_gpu_blocks", None)
    return num_gpu_blocks, block_size


def main() -> None:
    parser = argparse.ArgumentParser(description="vLLM + CUDA Graph (bs=1) inference benchmark.")
    parser.add_argument(
        "--model",
        type=str,
        default="1b",
        help="Model shorthand ('1b', '3b') or label recorded in the JSON output.",
    )
    parser.add_argument(
        "--method",
        choices=["bf16", "gradcodes_marlin"],
        required=True,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help=(
            "HF model ID or local path. Required for gradcodes_marlin (pointing to the "
            "directory exported by deploy/export_int4_marlin.py); optional for bf16."
        ),
    )
    parser.add_argument(
        "--physical-gpu",
        type=int,
        default=None,
        help="Physical GPU index for fallback nvidia-smi memory queries (default: inferred from CUDA_VISIBLE_DEVICES).",
    )
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--measured-runs", type=int, default=10)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=400)
    parser.add_argument(
        "--num-gpu-blocks-override",
        type=int,
        default=25,
        help="Override KV block count (25 x 16 = 400 tokens for minimal single-request KV; set <=0 to disable).",
    )
    parser.add_argument("--gpu-bandwidth-gbs", type=float, default=common.DEFAULT_GPU_BANDWIDTH_GBS)
    parser.add_argument("--output-json", type=str, required=True)
    args = parser.parse_args()

    if args.method == "gradcodes_marlin" and not args.model_path:
        raise ValueError("--model-path is required for method='gradcodes_marlin'.")

    model_path = common.resolve_model_path(args.model, args.model_path)
    physical_gpu = common.resolve_physical_gpu(args.physical_gpu)

    # Default to vLLM V0 for deterministic bs=1 CUDA Graph capture and direct per-request timing metrics.
    vllm_use_v1 = os.environ.setdefault("VLLM_USE_V1", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    baseline_vram_mib = common.get_gpu_mem_used_mib(physical_gpu)
    cfg = common.load_model_config_dict(model_path)

    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    prompt_ids = common.make_prompt_ids(tokenizer, args.prompt_tokens)
    prompt = TokensPrompt(prompt_token_ids=prompt_ids)

    dtype = "bfloat16" if args.method == "bf16" else "float16"
    quantization = None if args.method == "bf16" else "gptq_marlin"

    llm_kwargs = dict(
        model=model_path,
        dtype=dtype,
        quantization=quantization,
        tensor_parallel_size=1,
        enforce_eager=False,
        max_num_seqs=1,
        max_model_len=args.max_model_len,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        disable_log_stats=True,
    )
    if args.num_gpu_blocks_override is not None and args.num_gpu_blocks_override > 0:
        llm_kwargs["num_gpu_blocks_override"] = args.num_gpu_blocks_override

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t0

    num_gpu_blocks, block_size = inspect_kv_blocks(llm)
    kv_bytes_per_tok = common.compute_kv_bytes_per_token(cfg, kv_dtype_bytes=2)
    req_tokens = args.prompt_tokens + args.decode_tokens
    req_blocks = math.ceil(req_tokens / block_size)
    req_kv_mib = (req_blocks * block_size * kv_bytes_per_tok) / (1024**2)
    total_kv_pool_mib = (
        (num_gpu_blocks * block_size * kv_bytes_per_tok) / (1024**2)
        if num_gpu_blocks is not None
        else None
    )

    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, min_tokens=1, ignore_eos=True)
    sp_n = SamplingParams(
        temperature=0.0,
        max_tokens=args.decode_tokens + 1,
        min_tokens=args.decode_tokens + 1,
        ignore_eos=True,
    )
    sp_dec = SamplingParams(
        temperature=0.0,
        max_tokens=args.decode_tokens,
        min_tokens=args.decode_tokens,
        ignore_eos=True,
    )

    for _ in range(args.warmup_runs):
        llm.generate([prompt], sp_dec, use_tqdm=False)
        llm.generate([prompt], sp_1, use_tqdm=False)
    torch.cuda.synchronize()

    root_pid = os.getpid()
    vram_samples: list[float] = []
    p_mem = common.get_process_nvml_mib(root_pid, include_descendants=True)
    if p_mem is not None:
        vram_samples.append(p_mem)

    t1_list: list[float] = []
    t_n_list: list[float] = []
    metrics_decode_ms_per_tok: list[float] = []
    metrics_prefill_ms: list[float] = []
    sample_output_text = ""

    for i in range(args.measured_runs):
        torch.cuda.synchronize()
        a0 = time.perf_counter()
        llm.generate([prompt], sp_1, use_tqdm=False)
        torch.cuda.synchronize()
        t1_list.append((time.perf_counter() - a0) * 1000.0)

        torch.cuda.synchronize()
        b0 = time.perf_counter()
        outs = llm.generate([prompt], sp_n, use_tqdm=False)
        torch.cuda.synchronize()
        t_n_list.append((time.perf_counter() - b0) * 1000.0)

        p_mem = common.get_process_nvml_mib(root_pid, include_descendants=True)
        if p_mem is not None:
            vram_samples.append(p_mem)

        out0 = outs[0]
        if i == 0:
            sample_output_text = out0.outputs[0].text[:160]
            if len(out0.outputs[0].token_ids) != args.decode_tokens + 1:
                raise RuntimeError(
                    f"Expected {args.decode_tokens + 1} tokens, got {len(out0.outputs[0].token_ids)}"
                )
        m = getattr(out0, "metrics", None)
        if m is not None and m.first_token_time is not None and m.finished_time is not None:
            dec_s = m.finished_time - m.first_token_time
            if dec_s > 0:
                metrics_decode_ms_per_tok.append(dec_s * 1000.0 / args.decode_tokens)
            if m.first_scheduled_time is not None:
                metrics_prefill_ms.append((m.first_token_time - m.first_scheduled_time) * 1000.0)

    if vram_samples:
        peak_total_vram_mib = max(vram_samples)
    else:
        cur_used = common.get_gpu_mem_used_mib(physical_gpu) or 0.0
        peak_total_vram_mib = max(0.0, cur_used - (baseline_vram_mib or 0.0))

    unused_kv_pool_mib = (
        max(0.0, total_kv_pool_mib - req_kv_mib) if total_kv_pool_mib is not None else None
    )
    effective_vram_mib = (
        peak_total_vram_mib - unused_kv_pool_mib
        if unused_kv_pool_mib is not None
        else peak_total_vram_mib
    )

    diff_decode_ms_per_tok = [
        (t_n - t_1) / args.decode_tokens for t_n, t_1 in zip(t_n_list, t1_list)
    ]
    diff_tok_s = [1000.0 / x for x in diff_decode_ms_per_tok]

    if metrics_decode_ms_per_tok:
        primary_ms_per_tok = stats.mean(metrics_decode_ms_per_tok)
        primary_tok_s_list = [1000.0 / x for x in metrics_decode_ms_per_tok]
    else:
        primary_ms_per_tok = stats.mean(diff_decode_ms_per_tok)
        primary_tok_s_list = diff_tok_s

    decode_tok_s = 1000.0 / primary_ms_per_tok
    checkpoint_mib = common.compute_theoretical_checkpoint_mib(cfg, args.method)
    bw_util_pct = (
        (checkpoint_mib * (1024**2) * decode_tok_s) / (args.gpu_bandwidth_gbs * 1e9) * 100.0
    )

    result = {
        "engine_group": "vLLM + CG (bs=1, ded. KV pool)",
        "vllm_version": vllm.__version__,
        "vllm_use_v1": vllm_use_v1,
        "model": args.model,
        "model_path": model_path,
        "method": args.method,
        "dtype": dtype,
        "quantization": quantization,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_bandwidth_gbs": args.gpu_bandwidth_gbs,
        "batch_size": 1,
        "prompt_tokens": args.prompt_tokens,
        "decode_tokens": args.decode_tokens,
        "warmup_runs": args.warmup_runs,
        "measured_runs": args.measured_runs,
        "load_seconds": round(load_s, 3),
        "checkpoint_mib": round(checkpoint_mib, 2),
        "baseline_gpu_mib": round(baseline_vram_mib, 1) if baseline_vram_mib is not None else None,
        "peak_total_process_vram_mib": round(peak_total_vram_mib, 1),
        "num_gpu_blocks": num_gpu_blocks,
        "block_size": block_size,
        "total_kv_pool_mib": round(total_kv_pool_mib, 2) if total_kv_pool_mib is not None else None,
        "req_kv_mib": round(req_kv_mib, 2),
        "unused_kv_pool_mib": round(unused_kv_pool_mib, 2) if unused_kv_pool_mib is not None else None,
        "effective_vram_mib": round(effective_vram_mib, 1),
        "non_weight_overhead_mib": round(effective_vram_mib - checkpoint_mib, 1),
        "decode_tok_s": round(decode_tok_s, 2),
        "decode_tok_s_std": round(stats.stdev(primary_tok_s_list), 2) if len(primary_tok_s_list) > 1 else 0.0,
        "decode_ms_per_token": round(primary_ms_per_tok, 3),
        "diff_method_decode_tok_s": round(1000.0 / stats.mean(diff_decode_ms_per_tok), 2),
        "diff_method_ms_per_token": round(stats.mean(diff_decode_ms_per_tok), 3),
        "metrics_prefill_mean_ms": round(stats.mean(metrics_prefill_ms), 2) if metrics_prefill_ms else None,
        "t1_mean_ms": round(stats.mean(t1_list), 2),
        "effective_weight_bw_util_pct": round(bw_util_pct, 2),
        "sample_output_preview": sample_output_text,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print("[RESULT] " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

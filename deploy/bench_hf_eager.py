#!/usr/bin/env python3
"""
Single-GPU HF Eager & HF Eager (bitsandbytes) 4-bit Weight-Only Inference Benchmark.

Benchmarks a single (model, method) configuration in a clean process:
  - batch_size = 1
  - prompt = 128 tokens, greedy decode = 256 tokens (with KV cache, logits_to_keep=1)
  - warmup: 2 sequences; measured: 5 sequences (1,280 decode tokens averaged)

Methods:
  - bf16          : HF Eager BF16 (dense merged 16-bit baseline)
  - qlora_16a     : HF Eager (bnb) QLoRA-16A (NF4+DQ + 16-bit LoRA rank-8)
  - qlora_4merge  : HF Eager (bnb) QLoRA-4Merge (NF4+DQ, weight-only)
  - pv_tuning     : HF Eager (bnb) PV-Tuning (NF4+DQ direct pack, weight-only)
  - gradcodes_nf4 : HF Eager (bnb) Gradcodes (NF4+DQ direct pack, weight-only)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics as stats
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEPLOY_DIR = Path(__file__).resolve().parent
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

import common  # noqa: E402
from src import gradcodes  # noqa: E402


def pack_nf4_dq_direct_to_bnb_linear(
    codes_u8: torch.Tensor,
    scales_f32: torch.Tensor,
    *,
    bias: Optional[torch.Tensor],
    compute_dtype: torch.dtype,
    device: torch.device,
) -> nn.Module:
    """
    Directly pack discrete NF4 codebook indices [out, groups, 64] (uint8 in 0..15)
    and per-group scales [out, groups] (float32) into a native bitsandbytes
    LinearNF4 layer with double quantization (compress_statistics=True).
    """
    import bitsandbytes as bnb
    from bitsandbytes.functional import QuantState, get_4bit_type, quantize_blockwise

    out_features, num_groups, group_size = codes_u8.shape
    if group_size != 64:
        raise ValueError(f"Expected group_size=64 for bnb NF4, got {group_size}")
    in_features = num_groups * group_size

    codes_flat = codes_u8.to(device=device, dtype=torch.uint8).reshape(-1)
    packed = ((codes_flat[0::2] << 4) | codes_flat[1::2]).unsqueeze(-1).contiguous()

    scales_flat = scales_f32.to(device=device, dtype=torch.float32).reshape(-1).contiguous()
    offset = scales_flat.mean()
    absmax_q, state2 = quantize_blockwise(scales_flat - offset, blocksize=256)
    quant_state = QuantState(
        absmax=absmax_q,
        shape=torch.Size([out_features, in_features]),
        code=get_4bit_type("nf4", device=device),
        blocksize=64,
        quant_type="nf4",
        dtype=compute_dtype,
        offset=offset,
        state2=state2,
    )

    layer = bnb.nn.LinearNF4(
        in_features,
        out_features,
        bias=bias is not None,
        compute_dtype=compute_dtype,
        compress_statistics=True,
    )
    layer.weight = bnb.nn.Params4bit.from_prequantized(
        data=packed,
        quantized_stats=quant_state.as_dict(packed=True),
        requires_grad=False,
        device=device,
        module=layer,
    )
    if bias is not None:
        layer.bias = nn.Parameter(
            bias.detach().to(device=device, dtype=compute_dtype), requires_grad=False
        )
    layer.requires_grad_(False)
    return layer


def build_direct_pack_nf4_model(
    model_path: str,
    method: str,
    device: torch.device,
    gradcodes_state_path: Optional[str] = None,
) -> nn.Module:
    """
    Build a native bitsandbytes LinearNF4 (NF4+DQ) model by directly packing
    Gradcodes or PV-Tuning discrete NF4 codebook indices and group scales.
    """
    import bitsandbytes as bnb

    search_state = (
        common.load_gradcodes_search_state(gradcodes_state_path)
        if gradcodes_state_path
        else None
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        device_map=None,
        **common.dtype_kwarg(torch.bfloat16),
    )
    gen = torch.Generator(device=device)
    gen.manual_seed(42 if method == "gradcodes_nf4" else 43)

    target_set = set(common.TARGET_MODULES)
    checked_roundtrip = False
    replaced = 0

    # Quantize/pack on GPU and stage on CPU to eliminate build-time CUDA allocator fragmentation.
    staged_layers: list[tuple[str, torch.Tensor, dict, Optional[torch.Tensor], int, int]] = []

    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if full_name.rsplit(".", 1)[-1] not in target_set:
            continue

        w_gpu = module.weight.detach().to(device=device, dtype=torch.float32)
        out_f, in_f = w_gpu.shape

        if search_state is not None and full_name in search_state:
            codes_2d, scales = common.materialize_discrete_codes_and_scales(
                w_gpu,
                search_state[full_name],
                expected_quant_type="nf4",
                expected_group_size=64,
            )
            final_codes = codes_2d.reshape(out_f, -1, 64)
        else:
            scales, base_codes = gradcodes.grouped_quantize(
                w_gpu, bits=4, group_size=64, quant_type="nf4"
            )
            dense_codes = base_codes.reshape(out_f, in_f).to(torch.int16)
            if method == "gradcodes_nf4":
                a = torch.randint(-1, 2, (out_f, 8), device=device, generator=gen, dtype=torch.int16)
                b = torch.randint(-1, 2, (in_f, 8), device=device, generator=gen, dtype=torch.int16)
                delta = (a.float() @ b.float().t()).round().to(torch.int16)
                final_codes = (dense_codes + delta).clamp(0, 15).to(torch.uint8).reshape(out_f, -1, 64)
                del a, b, delta
            elif method == "pv_tuning":
                mask = torch.rand((out_f, in_f), device=device, generator=gen) < 0.05
                step = torch.randint(0, 2, (out_f, in_f), device=device, generator=gen, dtype=torch.int16) * 2 - 1
                final_codes = (dense_codes + mask.to(torch.int16) * step).clamp(0, 15).to(torch.uint8).reshape(out_f, -1, 64)
                del mask, step
            else:
                raise ValueError(f"Unexpected direct-pack method: {method}")
            del base_codes, dense_codes

        bnb_layer = pack_nf4_dq_direct_to_bnb_linear(
            final_codes,
            scales,
            bias=module.bias,
            compute_dtype=torch.bfloat16,
            device=device,
        )

        if not checked_roundtrip:
            w_bnb = bnb.functional.dequantize_4bit(
                bnb_layer.weight.data, bnb_layer.weight.quant_state
            ).float()
            w_ref = gradcodes.dequantize_grouped_state(
                final_codes, scales, original_cols=in_f, group_size=64, quant_type="nf4"
            )
            max_err = (w_bnb - w_ref).abs().max().item()
            rel_err = ((w_bnb - w_ref).norm() / (w_ref.norm() + 1e-12)).item()
            print(
                f"[direct-pack verify] {full_name}: max_abs_err={max_err:.6f}, "
                f"rel_l2_err={rel_err:.6f} (8-bit DQ scale noise only)",
                flush=True,
            )
            if rel_err >= 0.01:
                raise RuntimeError(f"Direct-pack roundtrip check failed: rel_err={rel_err:.6f}")
            checked_roundtrip = True

        packed_cpu = bnb_layer.weight.data.detach().cpu()
        qstats_cpu = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in bnb_layer.weight.quant_state.as_dict(packed=True).items()
        }
        bias_cpu = module.bias.detach().cpu() if module.bias is not None else None
        staged_layers.append((full_name, packed_cpu, qstats_cpu, bias_cpu, in_f, out_f))

        del w_gpu, scales, final_codes, bnb_layer
        replaced += 1

    del gen
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    for full_name, packed_cpu, qstats_cpu, bias_cpu, in_f, out_f in staged_layers:
        layer = bnb.nn.LinearNF4(
            in_f,
            out_f,
            bias=bias_cpu is not None,
            compute_dtype=torch.bfloat16,
            compress_statistics=True,
        )
        layer.weight = bnb.nn.Params4bit.from_prequantized(
            data=packed_cpu,
            quantized_stats=qstats_cpu,
            requires_grad=False,
            device=device,
            module=layer,
        )
        if bias_cpu is not None:
            layer.bias = nn.Parameter(
                bias_cpu.to(device=device, dtype=torch.bfloat16), requires_grad=False
            )
        layer.requires_grad_(False)
        parent = model
        parts = full_name.split(".")
        for seg in parts[:-1]:
            parent = getattr(parent, seg)
        setattr(parent, parts[-1], layer)

    del staged_layers
    gc.collect()

    model.to(device=device)
    model.eval()
    model.requires_grad_(False)
    print(f"[build] {method}: directly packed {replaced} LinearNF4 (NF4+DQ) layers.", flush=True)
    return model


def build_model(
    model_path: str,
    method: str,
    device: torch.device,
    gradcodes_state_path: Optional[str] = None,
) -> nn.Module:
    if method == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            **common.dtype_kwarg(torch.bfloat16),
        )
        model.eval()
        model.requires_grad_(False)
        return model

    if method == "qlora_16a":
        from peft import LoraConfig, get_peft_model

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=list(common.TARGET_MODULES),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.data = param.data.to(device=device, dtype=torch.bfloat16)
        model.eval()
        model.requires_grad_(False)
        return model

    if method == "qlora_4merge":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        model.eval()
        model.requires_grad_(False)
        return model

    if method in {"pv_tuning", "gradcodes_nf4"}:
        return build_direct_pack_nf4_model(
            model_path, method, device, gradcodes_state_path=gradcodes_state_path
        )

    raise ValueError(f"Unknown method: {method}")


@torch.inference_mode()
def run_sequence(model: nn.Module, input_ids: torch.Tensor, decode_tokens: int) -> tuple[float, float]:
    device = input_ids.device
    prompt_len = input_ids.shape[1]
    attn_mask = torch.ones((1, prompt_len), dtype=torch.long, device=device)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    past_key_values = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    del out

    full_mask = torch.ones((1, prompt_len + decode_tokens), dtype=torch.long, device=device)

    torch.cuda.synchronize()
    t_dec_start = time.perf_counter()
    for step in range(decode_tokens):
        step_mask = full_mask[:, : prompt_len + 1 + step]
        out = model(
            input_ids=next_token,
            attention_mask=step_mask,
            past_key_values=past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        past_key_values = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del out
    torch.cuda.synchronize()
    total_decode_ms = (time.perf_counter() - t_dec_start) * 1000.0
    del past_key_values, next_token, full_mask
    return prefill_ms, total_decode_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="HF Eager / bnb 4-bit inference benchmark.")
    parser.add_argument(
        "--model",
        type=str,
        default="1b",
        help="Model shorthand ('1b', '3b') or HF model ID / local path.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional explicit HF model ID or local snapshot directory overriding --model.",
    )
    parser.add_argument(
        "--method",
        choices=["bf16", "qlora_16a", "qlora_4merge", "pv_tuning", "gradcodes_nf4"],
        required=True,
    )
    parser.add_argument(
        "--gradcodes-state",
        type=str,
        default=None,
        help="Optional trained Gradcodes NF4 checkpoint directory or gradcodes_state.pt.",
    )
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--measured-runs", type=int, default=5)
    parser.add_argument("--gpu-bandwidth-gbs", type=float, default=common.DEFAULT_GPU_BANDWIDTH_GBS)
    parser.add_argument("--output-json", type=str, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run inference benchmarks.")
    device = torch.device("cuda:0")
    model_path = common.resolve_model_path(args.model, args.model_path)
    cfg = common.load_model_config_dict(model_path)
    pid = os.getpid()

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    input_ids = torch.tensor(
        [common.make_prompt_ids(tokenizer, args.prompt_tokens)], dtype=torch.long, device=device
    )

    t_load0 = time.perf_counter()
    model = build_model(model_path, args.method, device, gradcodes_state_path=args.gradcodes_state)
    model.config.use_cache = True
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    for _ in range(args.warmup_runs):
        run_sequence(model, input_ids, args.decode_tokens)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    sampler = common.VRAMSampler(pid=pid, interval_s=0.05, include_descendants=False)
    sampler.start()

    prefills_ms: list[float] = []
    total_decodes_ms: list[float] = []
    for _ in range(args.measured_runs):
        p_ms, d_ms = run_sequence(model, input_ids, args.decode_tokens)
        prefills_ms.append(p_ms)
        total_decodes_ms.append(d_ms)

    torch.cuda.synchronize()
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024**2)
    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024**2)
    nvml_peak_mib = sampler.stop()

    mean_decode_ms_per_tok = sum(total_decodes_ms) / (args.measured_runs * args.decode_tokens)
    decode_tok_s = 1000.0 / mean_decode_ms_per_tok
    per_run_tok_s = [args.decode_tokens / (d / 1000.0) for d in total_decodes_ms]
    checkpoint_mib = common.compute_theoretical_checkpoint_mib(cfg, args.method)
    bw_util_pct = (
        (checkpoint_mib * (1024**2) * decode_tok_s) / (args.gpu_bandwidth_gbs * 1e9) * 100.0
    )

    target_set = set(common.TARGET_MODULES)
    mod_types: dict[str, int] = {}
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in target_set:
            cls = f"{type(module).__module__}.{type(module).__name__}"
            mod_types[cls] = mod_types.get(cls, 0) + 1

    result = {
        "engine_group": "HF Eager" if args.method == "bf16" else "HF Eager (bnb)",
        "model": args.model,
        "model_path": model_path,
        "method": args.method,
        "gradcodes_state": args.gradcodes_state,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_bandwidth_gbs": args.gpu_bandwidth_gbs,
        "batch_size": 1,
        "prompt_tokens": args.prompt_tokens,
        "decode_tokens": args.decode_tokens,
        "warmup_runs": args.warmup_runs,
        "measured_runs": args.measured_runs,
        "load_seconds": round(load_s, 3),
        "checkpoint_mib": round(checkpoint_mib, 2),
        "effective_vram_mib": round(nvml_peak_mib, 1) if nvml_peak_mib is not None else round(peak_reserved_mib, 1),
        "torch_peak_allocated_mib": round(peak_alloc_mib, 1),
        "torch_peak_reserved_mib": round(peak_reserved_mib, 1),
        "prefill_mean_ms": round(stats.mean(prefills_ms), 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "decode_tok_s_std": round(stats.stdev(per_run_tok_s), 2) if len(per_run_tok_s) > 1 else 0.0,
        "decode_ms_per_token": round(mean_decode_ms_per_tok, 2),
        "effective_weight_bw_util_pct": round(bw_util_pct, 2),
        "target_module_types": mod_types,
        "per_run_decode_tok_s": [round(x, 2) for x in per_run_tok_s],
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print("[RESULT] " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Export a Gradcodes INT4 ({-8..7}, group_size=64) model into a vLLM
GPTQ-Marlin-compatible FP16 x INT4 (sym=True, implicit zp=8) safetensors checkpoint.

Supports two modes:
  1. Trained checkpoint export: pass --gradcodes-state <ckpt-dir-or-gradcodes_state.pt>
     to materialize and pack trained Gradcodes INT4 codes + scales.
  2. Base-model benchmark export (default, omitting --gradcodes-state): quantizes
     the base model onto the exact INT4 {-8..7} g=64 lattice for vLLM Marlin
     inference efficiency benchmarking (runtime is invariant to code values).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

DEPLOY_DIR = Path(__file__).resolve().parent
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

import common  # noqa: E402
from src import gradcodes  # noqa: E402

AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
)


def _fetch_file(model_path: str, filename: str) -> Path | None:
    local = Path(model_path) / filename
    if local.is_file():
        return local
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=model_path, filename=filename))
    except Exception:
        return None


def pack_int4_symmetric_gptq(
    codes_i8: torch.Tensor,
    scales_f32: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pack signed INT4 codes in {-8..7} [out_f, in_f] and scales [out_f, in_f // g]
    into AutoGPTQ symmetric uint4 format (q_u4 = c + 8, implicit zp = 8 for Marlin).
    """
    out_f, in_f = codes_i8.shape
    if in_f % group_size != 0 or in_f % 8 != 0 or out_f % 8 != 0:
        raise ValueError(
            f"Incompatible linear shape ({out_f}, {in_f}) for GPTQ-Marlin packing (group_size={group_size})."
        )

    q_t = (codes_i8.to(torch.int64) + 8).t().contiguous().view(in_f // 8, 8, out_f)
    packed_i64 = torch.zeros((in_f // 8, out_f), device=codes_i8.device, dtype=torch.int64)
    for k in range(8):
        packed_i64 |= (q_t[:, k, :] & 0xF) << (4 * k)
    qweight = packed_i64.to(torch.uint32).view(torch.int32).contiguous()

    scales = scales_f32.t().contiguous().to(torch.float16)
    g_idx = (torch.arange(in_f, device=codes_i8.device, dtype=torch.int32) // group_size).contiguous()
    # AutoGPTQ symmetric convention: qzeros stores (zp - 1) = 7 in every 4-bit nibble.
    qzeros = torch.full(
        (in_f // group_size, out_f // 8),
        0x77777777,
        device=codes_i8.device,
        dtype=torch.int32,
    )
    return qweight, scales, qzeros, g_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Gradcodes INT4 model for vLLM GPTQ-Marlin.")
    parser.add_argument(
        "--model",
        type=str,
        default="1b",
        help="Model shorthand ('1b', '3b') or Hugging Face model ID / local directory.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional explicit HF model ID or local snapshot directory overriding --model.",
    )
    parser.add_argument(
        "--gradcodes-state",
        type=str,
        default=None,
        help="Optional trained Gradcodes INT4 checkpoint directory or gradcodes_state.pt.",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()

    model_path = common.resolve_model_path(args.model, args.model_path)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    search_state = (
        common.load_gradcodes_search_state(args.gradcodes_state)
        if args.gradcodes_state
        else None
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[export] Loading base model from {model_path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        device_map=None,
        **common.dtype_kwarg(torch.float16),
    )

    target_set = set(common.TARGET_MODULES)
    out_tensors: dict[str, torch.Tensor] = {}
    quantized_count = 0

    for full_name, param in model.named_parameters():
        parts = full_name.split(".")
        is_target_weight = len(parts) >= 2 and parts[-1] == "weight" and parts[-2] in target_set
        if not is_target_weight:
            if full_name == "lm_head.weight" and getattr(model.config, "tie_word_embeddings", False):
                continue
            out_tensors[full_name] = param.detach().to(device="cpu", dtype=torch.float16).contiguous()
            continue

        prefix = full_name[: -len(".weight")]
        w_gpu = param.detach().to(device=device, dtype=torch.float32)

        if search_state is not None and prefix in search_state:
            final_codes, scales = common.materialize_discrete_codes_and_scales(
                w_gpu,
                search_state[prefix],
                expected_quant_type="int4",
                expected_group_size=args.group_size,
            )
        else:
            scales, base_codes = gradcodes.grouped_quantize(
                w_gpu, bits=4, group_size=args.group_size, quant_type="int4"
            )
            out_f, in_f = w_gpu.shape
            final_codes = base_codes.reshape(out_f, in_f).clamp(-8, 7).to(torch.int8)

        qweight, qscales, qzeros, g_idx = pack_int4_symmetric_gptq(
            final_codes, scales, group_size=args.group_size
        )
        out_tensors[f"{prefix}.qweight"] = qweight.cpu()
        out_tensors[f"{prefix}.scales"] = qscales.cpu()
        out_tensors[f"{prefix}.qzeros"] = qzeros.cpu()
        out_tensors[f"{prefix}.g_idx"] = g_idx.cpu()
        quantized_count += 1
        del w_gpu, scales, final_codes, qweight, qscales, qzeros, g_idx

    st_path = out_dir / "model.safetensors"
    save_file(out_tensors, str(st_path))

    quant_cfg = {
        "bits": 4,
        "desc_act": False,
        "group_size": args.group_size,
        "quant_method": "gptq",
        "sym": True,
    }
    raw_cfg_path = _fetch_file(model_path, "config.json")
    cfg = json.loads(raw_cfg_path.read_text()) if raw_cfg_path else model.config.to_dict()
    cfg["torch_dtype"] = "float16"
    cfg["quantization_config"] = quant_cfg
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_dir / "quantize_config.json").write_text(json.dumps(quant_cfg, indent=2) + "\n")

    copied_tok = False
    for fname in AUX_FILES:
        src_file = _fetch_file(model_path, fname)
        if src_file is not None:
            shutil.copy2(src_file, out_dir / fname)
            if fname == "tokenizer_config.json":
                copied_tok = True
    if not copied_tok:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        tokenizer.save_pretrained(str(out_dir))

    file_mib = st_path.stat().st_size / (1024**2)
    source_tag = args.gradcodes_state or "base INT4 lattice"
    print(
        f"[export] Packed {quantized_count} layers ({source_tag}) -> {st_path} ({file_mib:.2f} MiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()

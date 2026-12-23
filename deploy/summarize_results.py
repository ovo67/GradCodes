#!/usr/bin/env python3
"""Aggregate Gradcodes deployment benchmark JSON results into a Markdown summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

MODEL_TITLES = {
    "1b": "Llama-3.2-1B-Instruct",
    "3b": "Llama-3.2-3B-Instruct",
}


def load_optional(results_dir: Path, filename: str) -> Optional[dict]:
    path = results_dir / filename
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def fmt_pct_delta(val: float, ref: float) -> str:
    delta = (val - ref) / ref * 100.0
    sign = "+" if delta >= 0 else "-"
    return f"{sign}{abs(delta):.1f}%"


def build_table(results_dir: Path, model_key: str, vllm_suffix: str = "_minkv") -> Optional[str]:
    hf_bf16 = load_optional(results_dir, f"hf_{model_key}_bf16.json")
    hf_16a = load_optional(results_dir, f"hf_{model_key}_qlora_16a.json")
    hf_4m = load_optional(results_dir, f"hf_{model_key}_qlora_4merge.json")
    hf_pv = load_optional(results_dir, f"hf_{model_key}_pv_tuning.json")
    hf_gc = load_optional(results_dir, f"hf_{model_key}_gradcodes_nf4.json")
    vl_bf16 = load_optional(results_dir, f"vllm_{model_key}_bf16{vllm_suffix}.json")
    vl_gc = load_optional(results_dir, f"vllm_{model_key}_gradcodes_marlin{vllm_suffix}.json")

    specs = [
        ("HF Eager", "BF16 (16-bit LoRA merged)", hf_bf16, False, None, None),
        ("HF Eager (`bnb`)", "QLoRA-16A (NF4+DQ + 16-bit LoRA)", hf_16a, False, None, None),
        (
            "HF Eager (`bnb`)",
            "**QLoRA-4Merge** (NF4+DQ, weight-only)",
            hf_4m,
            True,
            None,
            ("16A", hf_16a["decode_tok_s"]) if hf_16a else None,
        ),
        ("HF Eager (`bnb`)", "PV-Tuning (NF4+DQ direct pack)", hf_pv, False, None, None),
        (
            "HF Eager (`bnb`)",
            "**Gradcodes (NF4+DQ direct pack)**",
            hf_gc,
            True,
            ("VRAM", hf_bf16["effective_vram_mib"]) if hf_bf16 else None,
            ("16A", hf_16a["decode_tok_s"]) if hf_16a else None,
        ),
        ("vLLM + CG (bs=1)", "BF16 (16-bit LoRA merged)", vl_bf16, False, None, None),
        (
            "vLLM + CG (bs=1)",
            "**Gradcodes (INT4 {-8..7} g=64, Marlin)**",
            vl_gc,
            True,
            ("VRAM", vl_bf16["effective_vram_mib"]) if vl_bf16 else None,
            ("BF16", vl_bf16["decode_tok_s"]) if vl_bf16 else None,
        ),
    ]

    available = [row for row in specs if row[2] is not None]
    if not available:
        return None

    lines = [
        "| Engine | Method | Checkpoint (MiB) | Effective VRAM (MiB) | Decode (tok/s) | Latency (ms/tok) | Weight BW Util. |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for eng, label, d, bold, vram_ref, tok_ref in available:
        ckpt = d["checkpoint_mib"]
        vram = round(d["effective_vram_mib"])
        toks = d["decode_tok_s"]
        ms = 1000.0 / toks
        bw = d["effective_weight_bw_util_pct"]

        ckpt_s = f"**{ckpt:,.2f}**" if bold else f"{ckpt:,.2f}"
        vram_base = f"**{vram:,}**" if bold else f"{vram:,}"
        vram_s = (
            f"{vram_base} (`{fmt_pct_delta(vram, vram_ref[1])}` {vram_ref[0]})"
            if vram_ref is not None
            else vram_base
        )

        tok_base = f"**{toks:.1f}**" if bold else f"{toks:.1f}"
        tok_s = (
            f"{tok_base} (`{fmt_pct_delta(toks, tok_ref[1])}` vs {tok_ref[0]})"
            if tok_ref is not None
            else tok_base
        )

        ms_s = f"**{ms:.2f}**" if (bold and "Gradcodes" in label) else f"{ms:.2f}"
        lines.append(f"| {eng} | {label} | {ckpt_s} | {vram_s} | {tok_s} | {ms_s} | {bw:.1f}% |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize deployment benchmark JSON files.")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--models", nargs="+", default=["1b", "3b"])
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_md = Path(args.output_md) if args.output_md else (results_dir / "summary_report.md")

    sections: list[str] = ["# Gradcodes 4-bit Weight-Only Inference Benchmark Results"]

    primary_tables: list[str] = []
    for m in args.models:
        tbl = build_table(results_dir, m, vllm_suffix="_minkv")
        if tbl:
            title = MODEL_TITLES.get(m, m)
            primary_tables.append(f"### `{title}`\n\n{tbl}")
    if primary_tables:
        sections.append(
            "## Primary Results (bs=1, prompt=128, decode=256; vLLM min-KV `num_gpu_blocks_override=25`)\n\n"
            + "\n\n".join(primary_tables)
        )

    crosscheck_tables: list[str] = []
    for m in args.models:
        has_90 = (
            (results_dir / f"vllm_{m}_bf16.json").is_file()
            or (results_dir / f"vllm_{m}_gradcodes_marlin.json").is_file()
        )
        if not has_90:
            continue
        tbl = build_table(results_dir, m, vllm_suffix="")
        if tbl:
            title = MODEL_TITLES.get(m, m)
            crosscheck_tables.append(f"### `{title}` (0.90 util KV-pool deducted)\n\n{tbl}")
    if crosscheck_tables:
        sections.append(
            "## Cross-Check (vLLM default `gpu_memory_utilization=0.90` minus unused KV pool)\n\n"
            + "\n\n".join(crosscheck_tables)
        )

    report = "\n\n".join(sections) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report)
    print(report)


if __name__ == "__main__":
    main()

"""Shared helpers for Gradcodes inference deployment and benchmarking."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
import transformers
from transformers import AutoConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import gradcodes  # noqa: E402

DEFAULT_MODELS: Dict[str, str] = {
    "1b": "meta-llama/Llama-3.2-1B-Instruct",
    "3b": "meta-llama/Llama-3.2-3B-Instruct",
}

TARGET_MODULES: Sequence[str] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

DEFAULT_GPU_BANDWIDTH_GBS = 936.2  # RTX 3090 theoretical HBM bandwidth (GB/s)

DEFAULT_PROMPT_TEXT = (
    "Q: Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
    "and bakes muffins for her friends every day with four. She sells the remainder at "
    "the farmers' market daily for $2 per fresh duck egg. How much in dollars does she "
    "make every day at the farmers' market?\nA: Let's solve this step by step. "
)


def resolve_model_path(model: str, model_path: Optional[str] = None) -> str:
    """Resolve a model shorthand ('1b', '3b') or explicit Hub ID / local path."""
    if model_path:
        return model_path
    if model in DEFAULT_MODELS:
        return DEFAULT_MODELS[model]
    return model


def dtype_kwarg(dtype: torch.dtype) -> Dict[str, torch.dtype]:
    """Return the version-appropriate dtype keyword argument for transformers."""
    major = int(transformers.__version__.split(".", 1)[0])
    key = "dtype" if major >= 5 else "torch_dtype"
    return {key: dtype}


def load_model_config_dict(model_path: str) -> dict:
    """Load model config as a dict from either a local directory or HF Hub ID."""
    return AutoConfig.from_pretrained(model_path).to_dict()


def _linear_layer_shapes(cfg: dict) -> list[tuple[int, int]]:
    h = int(cfg["hidden_size"])
    f = int(cfg["intermediate_size"])
    head_dim = int(cfg.get("head_dim") or (h // int(cfg["num_attention_heads"])))
    kv = int(cfg["num_key_value_heads"]) * head_dim
    num_layers = int(cfg["num_hidden_layers"])
    per_layer = (
        (h, h),   # q_proj
        (kv, h),  # k_proj
        (kv, h),  # v_proj
        (h, h),   # o_proj
        (f, h),   # gate_proj
        (f, h),   # up_proj
        (h, f),   # down_proj
    )
    return [shape for _ in range(num_layers) for shape in per_layer]


def compute_theoretical_checkpoint_mib(cfg: dict, method: str, group_size: int = 64) -> float:
    """Compute theoretical checkpoint footprint (MiB) for a Llama-family config."""
    h = int(cfg["hidden_size"])
    num_layers = int(cfg["num_hidden_layers"])
    shapes = _linear_layer_shapes(cfg)
    target_w = sum(r * k for r, k in shapes)
    emb_w = int(cfg["vocab_size"]) * h
    if not cfg.get("tie_word_embeddings", True):
        emb_w *= 2
    norm_w = (2 * num_layers + 1) * h

    if method == "bf16":
        return (target_w + emb_w + norm_w) * 16 / 8 / (1024**2)

    emb_norm_bits = (emb_w + norm_w) * 16
    if method == "gradcodes_marlin":
        marlin_bits = sum(r * k * 4 + r * math.ceil(k / group_size) * 16 for r, k in shapes)
        return (marlin_bits + emb_norm_bits) / 8 / (1024**2)

    # NF4 + double quantization (blocksize=64, nested absmax blocksize=256)
    dq_bits = 0
    for r, k in shapes:
        ng = r * math.ceil(k / 64)
        n2 = math.ceil(ng / 256)
        dq_bits += r * k * 4 + ng * 8 + n2 * 32 + 32
    if method == "qlora_16a":
        lora_w = sum(8 * (r + k) for r, k in shapes)
        return (dq_bits + lora_w * 16 + emb_norm_bits) / 8 / (1024**2)
    return (dq_bits + emb_norm_bits) / 8 / (1024**2)


def compute_kv_bytes_per_token(cfg: dict, kv_dtype_bytes: int = 2) -> int:
    """Compute total K+V cache bytes per token across all transformer layers."""
    num_layers = int(cfg["num_hidden_layers"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or (int(cfg["hidden_size"]) // int(cfg["num_attention_heads"])))
    return 2 * num_layers * n_kv * head_dim * kv_dtype_bytes


def make_prompt_ids(tokenizer, prompt_len: int = 128) -> list[int]:
    """Create a deterministic prompt of exact length `prompt_len` tokens."""
    ids = tokenizer.encode(DEFAULT_PROMPT_TEXT, add_special_tokens=True)
    while len(ids) < prompt_len:
        ids = ids + ids[1:]
    return ids[:prompt_len]


def resolve_physical_gpu(physical_gpu: Optional[int] = None) -> int:
    """Infer the physical GPU index from --physical-gpu or CUDA_VISIBLE_DEVICES."""
    if physical_gpu is not None:
        return physical_gpu
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        first = vis.split(",")[0].strip()
        if first.isdigit():
            return int(first)
    return 0


def _get_process_tree_pids(root_pid: int) -> set[int]:
    pids = {root_pid}
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True)
        children: dict[int, list[int]] = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                p, pp = int(parts[0]), int(parts[1])
                children.setdefault(pp, []).append(p)
        stack = [root_pid]
        while stack:
            cur = stack.pop()
            for child in children.get(cur, []):
                if child not in pids:
                    pids.add(child)
                    stack.append(child)
    except Exception:
        pass
    return pids


def get_process_nvml_mib(root_pid: int, include_descendants: bool = True) -> Optional[float]:
    """Query exact GPU memory (MiB) allocated by `root_pid` (and optionally children)."""
    pids = _get_process_tree_pids(root_pid) if include_descendants else {root_pid}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        total = 0.0
        found = False
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
                total += float(parts[1])
                found = True
        return total if found else None
    except Exception:
        return None


def get_gpu_mem_used_mib(physical_gpu: int) -> Optional[float]:
    """Query total GPU memory used (MiB) on one physical device via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(physical_gpu),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return None


class VRAMSampler:
    """Background NVML memory sampler for peak per-process VRAM tracking."""

    def __init__(self, pid: int, interval_s: float = 0.05, include_descendants: bool = False):
        self.pid = pid
        self.interval_s = interval_s
        self.include_descendants = include_descendants
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            val = get_process_nvml_mib(self.pid, include_descendants=self.include_descendants)
            if val is not None:
                self.samples.append(val)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        val = get_process_nvml_mib(self.pid, include_descendants=self.include_descendants)
        if val is not None:
            self.samples.append(val)
        self._thread.start()

    def stop(self) -> Optional[float]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        val = get_process_nvml_mib(self.pid, include_descendants=self.include_descendants)
        if val is not None:
            self.samples.append(val)
        return max(self.samples) if self.samples else None


def load_gradcodes_search_state(path: str) -> dict:
    """Load `search_state` dict from a Gradcodes checkpoint directory or `gradcodes_state.pt`."""
    candidate = Path(path)
    state_file = candidate / "gradcodes_state.pt" if candidate.is_dir() else candidate
    if not state_file.is_file():
        raise FileNotFoundError(f"Gradcodes state file not found: {state_file}")
    payload = torch.load(state_file, map_location="cpu")
    if isinstance(payload, dict) and "search_state" in payload:
        return payload["search_state"]
    raise ValueError(f"Invalid Gradcodes checkpoint format (missing 'search_state'): {state_file}")


def materialize_discrete_codes_and_scales(
    base_weight: torch.Tensor,
    module_state: dict,
    *,
    expected_quant_type: str,
    expected_group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Reconstruct final clamped discrete codes [out, in] and group scales [out, groups]
    from a base weight tensor and one module's saved Gradcodes search state.
    """
    bits = int(module_state["bits"])
    group_size = int(module_state["group_size"])
    quant_type = str(module_state["quant_type"])
    if bits != 4 or quant_type != expected_quant_type or group_size != expected_group_size:
        raise ValueError(
            f"Incompatible checkpoint quantization: bits={bits}, quant_type={quant_type!r}, "
            f"group_size={group_size}; expected bits=4, quant_type={expected_quant_type!r}, "
            f"group_size={expected_group_size}."
        )

    qmin, qmax = gradcodes.qrange_from_bits(bits, quant_type=quant_type)
    base_scales, base_codes = gradcodes.grouped_quantize(
        base_weight,
        bits=bits,
        group_size=group_size,
        quant_type=quant_type,
    )
    saved_scales = module_state.get("grouped_scales")
    scales = (
        saved_scales.to(base_weight.device, dtype=torch.float32)
        if saved_scales is not None
        else base_scales
    )
    rows, cols = base_weight.shape
    merged = base_codes.reshape(rows, -1)[:, :cols].to(torch.float32)

    saved_res = module_state.get("residual_codes")
    if saved_res is not None and saved_res.numel() > 0:
        merged = merged + saved_res.to(base_weight.device, dtype=torch.float32)

    res_a = module_state.get("residual_a")
    res_b = module_state.get("residual_b")
    if res_a is not None and res_b is not None and res_a.shape[1] > 0:
        merged = merged + (
            res_a.to(base_weight.device, dtype=torch.float32)
            @ res_b.to(base_weight.device, dtype=torch.float32).t()
        )

    active_rank = int(module_state.get("active_stage_rank_count", 0))
    if active_rank > 0:
        if bool(int(module_state.get("full_matrix_mode", 0))):
            active_codes = module_state["active_codes"].to(base_weight.device, dtype=torch.float32)
            merged = merged + active_codes
        else:
            active_a = module_state["active_a"][:, :active_rank].to(base_weight.device, dtype=torch.float32)
            active_b = module_state["active_b"][:, :active_rank].to(base_weight.device, dtype=torch.float32)
            merged = merged + (active_a @ active_b.t())

    clamped = torch.clamp(merged, qmin, qmax).round()
    code_dtype = torch.uint8 if quant_type == "nf4" else torch.int8
    return clamped.to(code_dtype).contiguous(), scales.contiguous()

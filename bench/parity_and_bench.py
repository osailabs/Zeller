#!/usr/bin/env python3
"""PyTorch numerical parity & head-to-head MFU benchmark suite for Zeller.

Matches Zeller's exact architecture, math, safetensors layout, and JSON reporting
from `zeller/src/{config,transformer,safetensors,main}.zig` and
`zeller/src/cuda/osai_kernels.cu`.

Modes:
  - export-parity: generate deterministic BF16 weights + U32 tokens, write pure-Python
    `.safetensors`, compute FP32 & BF16 reference loss/grad_norm/checksums + 1 AdamW step,
    and optionally execute `--zeller-bin` and assert tight numerical parity.
  - bench-pytorch: run a matched PyTorch BF16 (eager or `torch.compile`) training loop
    using `AdamW(fused=True)` and `F.scaled_dot_product_attention(is_causal=True,
    enable_gqa=...)`, timed with CUDA events and emitting Zeller-compatible JSON.
  - self-test: fast CPU-only roundtrip verification of all preset math, `.safetensors`
    key names, dtypes, exact byte lengths, and (when PyTorch is installed) CPU parity.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional in CPU-only safetensors self-test
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_SAFETENSORS_DTYPE_NBYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "U32": 4,
    "I32": 4,
    "I64": 8,
    "U64": 8,
    "U8": 1,
}


@dataclass(frozen=True)
class ModelConfig:
    """Exact mirror of `ModelConfig` in `zeller/src/config.zig`."""

    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_passes: int = 1
    core_start: int = 0
    core_end: int = 0
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    d_ff: int = 0
    rms_eps: float = 1e-6
    rope_theta: float = 10000.0
    logit_softcap: float = 30.0
    use_soft_swiglu: bool = True

    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    def effective_layers(self) -> int:
        if self.n_passes <= 1 or self.core_end <= self.core_start:
            return self.n_layers
        core = self.core_end - self.core_start
        return self.n_layers + (self.n_passes - 1) * core

    def _per_layer_params(self) -> int:
        d = self.d_model
        qd = self.q_dim()
        kvd = self.kv_dim()
        ff = self.d_ff
        return (
            d  # attn_norm
            + d * (qd + 2 * kvd)  # wqkv
            + qd * d  # wo
            + d  # mlp_norm
            + d * (2 * ff)  # w_gu
            + ff * d  # w_down
        )

    def total_params(self) -> int:
        d = self.d_model
        v = self.vocab_size
        embed = v * d
        head = d + v * d  # final_norm + untied lm_head
        return embed + self.n_layers * self._per_layer_params() + head

    def active_non_embed_params(self) -> int:
        d = self.d_model
        v = self.vocab_size
        return self.effective_layers() * self._per_layer_params() + d + v * d

    def train_flops_per_token(self, seq_len: int) -> float:
        """Standard 6N + 12*L_eff*H*d_h*S training FLOPs per token (matches config.zig)."""
        return (
            6.0 * float(self.active_non_embed_params())
            + 12.0 * float(self.effective_layers()) * float(self.q_dim()) * float(seq_len)
        )

    def build_schedule(self) -> list[int]:
        """Exact physical layer execution order matching `ZellerTrainer.buildSchedule`."""
        if self.n_passes <= 1 or self.core_end <= self.core_start:
            return list(range(self.n_layers))
        schedule = list(range(self.core_start))
        for _ in range(self.n_passes):
            schedule.extend(range(self.core_start, self.core_end))
        schedule.extend(range(self.core_end, self.n_layers))
        return schedule

    def expected_safetensors_spec(
        self, batch: int, seq: int
    ) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Exact keys, dtypes, and shapes expected by `ZellerTrainer.loadParitySafetensors`."""
        d = self.d_model
        v = self.vocab_size
        qd = self.q_dim()
        qkv_dim = qd + 2 * self.kv_dim()
        ff = self.d_ff

        spec: dict[str, tuple[str, tuple[int, ...]]] = {
            "w_emb": ("BF16", (v, d)),
        }
        for li in range(self.n_layers):
            spec[f"layers.{li}.attn_norm"] = ("BF16", (d,))
            spec[f"layers.{li}.wqkv"] = ("BF16", (qkv_dim, d))
            spec[f"layers.{li}.wo"] = ("BF16", (d, qd))
            spec[f"layers.{li}.mlp_norm"] = ("BF16", (d,))
            spec[f"layers.{li}.w_gu"] = ("BF16", (2 * ff, d))
            spec[f"layers.{li}.w_down"] = ("BF16", (d, ff))
        spec["w_final_norm"] = ("BF16", (d,))
        spec["w_head"] = ("BF16", (v, d))
        spec["input_ids"] = ("U32", (batch, seq))
        spec["target_ids"] = ("U32", (batch, seq))
        return spec

    @classmethod
    def from_preset(cls, name: str) -> ModelConfig:
        if name not in PRESETS:
            valid = ", ".join(sorted(PRESETS))
            raise ValueError(f"Unknown preset {name!r}; expected one of: {valid}")
        return PRESETS[name]


PRESETS: dict[str, ModelConfig] = {
    "tiny_parity": ModelConfig(
        name="tiny_parity",
        vocab_size=1024,
        d_model=256,
        n_layers=4,
        n_passes=2,
        core_start=1,
        core_end=3,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        d_ff=512,
        rms_eps=1e-6,
        rope_theta=10000.0,
        logit_softcap=30.0,
        use_soft_swiglu=True,
    ),
    "rung0": ModelConfig(
        name="rung0",
        vocab_size=32768,
        d_model=768,
        n_layers=12,
        n_passes=2,
        core_start=3,
        core_end=9,
        n_heads=12,
        n_kv_heads=4,
        head_dim=64,
        d_ff=2048,
        rms_eps=1e-6,
        rope_theta=10000.0,
        logit_softcap=30.0,
        use_soft_swiglu=True,
    ),
    "frontier350m": ModelConfig(
        name="frontier350m",
        vocab_size=65536,
        d_model=1024,
        n_layers=24,
        n_passes=1,
        core_start=0,
        core_end=0,
        n_heads=16,
        n_kv_heads=4,
        head_dim=64,
        d_ff=2816,
        rms_eps=1e-6,
        rope_theta=10000.0,
        logit_softcap=30.0,
        use_soft_swiglu=True,
    ),
    "frontier350m_loop3": ModelConfig(
        name="frontier350m_loop3",
        vocab_size=65536,
        d_model=1024,
        n_layers=16,
        n_passes=3,
        core_start=4,
        core_end=12,
        n_heads=16,
        n_kv_heads=4,
        head_dim=64,
        d_ff=2816,
        rms_eps=1e-6,
        rope_theta=10000.0,
        logit_softcap=30.0,
        use_soft_swiglu=True,
    ),
    "frontier1b": ModelConfig(
        name="frontier1b",
        vocab_size=65536,
        d_model=2048,
        n_layers=24,
        n_passes=1,
        core_start=0,
        core_end=0,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        d_ff=5632,
        rms_eps=1e-6,
        rope_theta=10000.0,
        logit_softcap=30.0,
        use_soft_swiglu=True,
    ),
    "frontier1b_loop3": ModelConfig(
        name="frontier1b_loop3",
        vocab_size=65536,
        d_model=2048,
        n_layers=16,
        n_passes=3,
        core_start=4,
        core_end=12,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        d_ff=5632,
        rms_eps=1e-6,
        rope_theta=10000.0,
        logit_softcap=30.0,
        use_soft_swiglu=True,
    ),
}


def peak_tflops_for_gpu(name: str, precision: str = "bf16") -> float:
    """Exact mirror of `peakTflopsForGpu` in `zeller/src/main.zig`."""
    is_fp8 = precision == "fp8"
    if "B200" in name:
        return 4500.0 if is_fp8 else 2250.0
    if "H200" in name or "H100" in name:
        return 1979.0 if is_fp8 else 989.0
    if "RTX PRO 6000" in name:
        return 1008.0 if is_fp8 else 504.0
    if "5090" in name:
        return 838.0 if is_fp8 else 419.0
    if "5070" in name:
        return 246.0 if is_fp8 else 123.0
    return 1000.0 if is_fp8 else 500.0


def fp32_to_bf16_bits_rn(arr: np.ndarray) -> np.ndarray:
    """Convert FP32 numpy array to little-endian BF16 uint16 bits (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nonfinite = ~np.isfinite(f32)
    if np.any(nonfinite):
        is_nan = np.isnan(f32)
        hi = (bits >> np.uint32(16)).astype(np.uint16)
        special = np.where(is_nan, (hi | np.uint16(0x0040)).astype(np.uint16), hi)
        rounded = np.where(nonfinite, special, rounded)
    return np.ascontiguousarray(rounded, dtype="<u2")


def bf16_bits_to_fp32(raw_u16: np.ndarray) -> np.ndarray:
    """Losslessly widen BF16 uint16 bit patterns to FP32 numpy array."""
    return (np.asarray(raw_u16, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def save_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a HuggingFace-compatible `.safetensors` file using pure Python `struct` + `json`."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        if dtype not in _SAFETENSORS_DTYPE_NBYTES:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {name!r}")
        expected_bytes = math.prod(shape) * _SAFETENSORS_DTYPE_NBYTES[dtype]
        if len(raw) != expected_bytes:
            raise ValueError(
                f"Byte length mismatch for {name!r}: got {len(raw)}, expected {expected_bytes}"
            )
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": [int(s) for s in shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def load_safetensors(path: Path) -> tuple[dict[str, tuple[str, list[int], bytes]], dict[str, str]]:
    """Read and validate a `.safetensors` file using pure Python (mirrors `safetensors.zig`)."""
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {path}")
    (hdr_len,) = struct.unpack("<Q", data[:8])
    data_start = 8 + hdr_len
    if data_start > len(data):
        raise ValueError(f"Invalid safetensors header length {hdr_len} > file size {len(data)}")

    header = json.loads(data[8:data_start].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header JSON must be an object")

    metadata: dict[str, str] = {}
    out: dict[str, tuple[str, list[int], bytes]] = {}
    for key, val in header.items():
        if key == "__metadata__":
            metadata = {str(k): str(v) for k, v in val.items()}
            continue
        dtype = str(val["dtype"])
        shape = [int(s) for s in val["shape"]]
        ds, de = int(val["data_offsets"][0]), int(val["data_offsets"][1])
        if ds < 0 or de < ds or data_start + de > len(data):
            raise ValueError(f"Out-of-bounds data_offsets [{ds}, {de}] for tensor {key!r}")
        raw = data[data_start + ds : data_start + de]
        expected = math.prod(shape) * _SAFETENSORS_DTYPE_NBYTES[dtype]
        if len(raw) != expected:
            raise ValueError(
                f"Tensor {key!r} byte length {len(raw)} != expected {expected} for {dtype} {shape}"
            )
        out[key] = (dtype, shape, raw)
    return out, metadata


def generate_parity_bundle(
    cfg: ModelConfig, batch: int, seq: int, seed: int
) -> tuple[dict[str, tuple[str, list[int], bytes]], dict[str, np.ndarray]]:
    """Generate deterministic BF16 weights + U32 tokens matching Zeller's init scales."""
    rng = np.random.default_rng(seed)
    std_w = 1.0 / math.sqrt(float(cfg.d_model))
    std_out = std_w / math.sqrt(float(2 * cfg.effective_layers()))

    spec = cfg.expected_safetensors_spec(batch, seq)
    raw_arrays: dict[str, np.ndarray] = {}
    st_tensors: dict[str, tuple[str, list[int], bytes]] = {}

    for key, (dtype, shape) in spec.items():
        if dtype == "U32":
            arr_u32 = rng.integers(0, cfg.vocab_size, size=shape, dtype=np.uint32).astype("<u4")
            raw_arrays[key] = arr_u32
            st_tensors[key] = (dtype, list(shape), arr_u32.tobytes())
        elif dtype == "BF16":
            if key.endswith("_norm"):
                fp32 = np.ones(shape, dtype=np.float32)
            elif key.endswith((".wo", ".w_down")):
                fp32 = rng.standard_normal(shape, dtype=np.float32) * np.float32(std_out)
            else:
                fp32 = rng.standard_normal(shape, dtype=np.float32) * np.float32(std_w)
            u16_bits = fp32_to_bf16_bits_rn(fp32)
            raw_arrays[key] = u16_bits
            st_tensors[key] = (dtype, list(shape), u16_bits.tobytes())
        else:
            raise ValueError(f"Unexpected dtype {dtype!r} for {key!r}")

    return st_tensors, raw_arrays


def _require_torch() -> None:
    if torch is None or nn is None or F is None:
        raise RuntimeError(
            "PyTorch is required for this mode. Install PyTorch or run via an environment "
            "with torch (e.g., `~/venv_5070/bin/python` or `uv sync --extra torch`)."
        )


def _detect_sdpa_enable_gqa() -> bool:
    if torch is None or F is None:
        return False
    try:
        q = torch.zeros((1, 2, 1, 8), dtype=torch.float32)
        k = torch.zeros((1, 1, 1, 8), dtype=torch.float32)
        v = torch.zeros((1, 1, 1, 8), dtype=torch.float32)
        F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return True
    except TypeError:
        return False


def _bf16_bits_to_torch(raw_u16: np.ndarray, dtype: Any, device: Any) -> Any:
    # View via int16 for broad PyTorch version compatibility with `torch.from_numpy`.
    i16 = np.ascontiguousarray(raw_u16, dtype="<u2").view(np.int16)
    t_bf16 = torch.from_numpy(i16.copy()).view(torch.bfloat16)
    return t_bf16.to(device=device, dtype=dtype)


def _build_zeller_torch_model(
    cfg: ModelConfig,
    *,
    dtype: Any,
    device: Any,
    seq_len: int,
    use_sdpa_enable_gqa: bool,
) -> Any:
    """Construct the exact PyTorch equivalent of Zeller's Looped/Standard GQA Transformer."""
    _require_torch()

    class ZellerLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d = cfg.d_model
            qd = cfg.q_dim()
            qkv_dim = qd + 2 * cfg.kv_dim()
            ff = cfg.d_ff
            self.attn_norm = nn.Parameter(torch.ones(d, dtype=dtype, device=device))
            self.wqkv = nn.Parameter(torch.empty((qkv_dim, d), dtype=dtype, device=device))
            self.wo = nn.Parameter(torch.empty((d, qd), dtype=dtype, device=device))
            self.mlp_norm = nn.Parameter(torch.ones(d, dtype=dtype, device=device))
            self.w_gu = nn.Parameter(torch.empty((2 * ff, d), dtype=dtype, device=device))
            self.w_down = nn.Parameter(torch.empty((d, ff), dtype=dtype, device=device))

    class ZellerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.schedule = cfg.build_schedule()
            self.use_sdpa_enable_gqa = use_sdpa_enable_gqa
            self.gqa_repeat = cfg.n_heads // cfg.n_kv_heads
            self.has_gqa = cfg.n_heads != cfg.n_kv_heads

            self.w_emb = nn.Parameter(
                torch.empty((cfg.vocab_size, cfg.d_model), dtype=dtype, device=device)
            )
            self.layers = nn.ModuleList([ZellerLayer() for _ in range(cfg.n_layers)])
            self.w_final_norm = nn.Parameter(
                torch.ones(cfg.d_model, dtype=dtype, device=device)
            )
            self.w_head = nn.Parameter(
                torch.empty((cfg.vocab_size, cfg.d_model), dtype=dtype, device=device)
            )

            cos, sin = self._compute_rope_tables(seq_len, device)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        @staticmethod
        def _compute_rope_tables(t_len: int, dev: Any) -> tuple[Any, Any]:
            dh = cfg.head_dim
            half = dh // 2
            d_idx = torch.arange(half, dtype=torch.float32, device=dev)
            inv_freq = torch.pow(
                torch.tensor(cfg.rope_theta, dtype=torch.float32, device=dev),
                -2.0 * d_idx / float(dh),
            )
            pos = torch.arange(t_len, dtype=torch.float32, device=dev)
            angles = torch.outer(pos, inv_freq)  # [T, Dh/2]
            cos = torch.cos(angles).view(1, t_len, 1, half)
            sin = torch.sin(angles).view(1, t_len, 1, half)
            return cos, sin

        def _get_rope(self, t_len: int, dev: Any) -> tuple[Any, Any]:
            if self.rope_cos.shape[1] >= t_len and self.rope_cos.device == dev:
                return self.rope_cos[:, :t_len], self.rope_sin[:, :t_len]
            return self._compute_rope_tables(t_len, dev)

        @staticmethod
        def _rmsnorm(x: Any, w: Any, eps: float) -> Any:
            x_f = x.float()
            rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
            return (x_f * rstd * w.float()).to(x.dtype)

        @staticmethod
        def _apply_rope_half_split(x: Any, cos: Any, sin: Any) -> Any:
            half = x.shape[-1] // 2
            x_f = x.float()
            x0 = x_f[..., :half]
            x1 = x_f[..., half:]
            y0 = x0 * cos - x1 * sin
            y1 = x0 * sin + x1 * cos
            return torch.cat((y0, y1), dim=-1).to(x.dtype)

        @staticmethod
        def _soft_swiglu(gu: Any, use_soft_swiglu: bool) -> Any:
            ff = gu.shape[-1] // 2
            g = gu[..., :ff].float()
            u = gu[..., ff:].float()
            sig = torch.sigmoid(g)
            if use_soft_swiglu:
                y = ((4.0 * torch.tanh(g * 0.25)) * sig) * (25.0 * torch.tanh(u * 0.04))
            else:
                y = (g * sig) * u
            return y.to(gu.dtype)

        @staticmethod
        def _add_fp32_accum(a: Any, b: Any) -> Any:
            return (a.float() + b.float()).to(a.dtype)

        def forward_loss(self, input_ids: Any, target_ids: Any) -> Any:
            bsz, t_len = input_ids.shape
            h = F.embedding(input_ids.long(), self.w_emb)
            cos, sin = self._get_rope(t_len, h.device)
            q_dim = self.cfg.q_dim()
            kv_dim = self.cfg.kv_dim()
            nh = self.cfg.n_heads
            nkv = self.cfg.n_kv_heads
            dh = self.cfg.head_dim

            for phys_idx in self.schedule:
                layer = self.layers[phys_idx]

                # Attention sub-block
                xnorm = self._rmsnorm(h, layer.attn_norm, self.cfg.rms_eps)
                qkv = F.linear(xnorm, layer.wqkv)
                q_raw = qkv[..., :q_dim].view(bsz, t_len, nh, dh)
                k_raw = qkv[..., q_dim : q_dim + kv_dim].view(bsz, t_len, nkv, dh)
                v_raw = qkv[..., q_dim + kv_dim :].view(bsz, t_len, nkv, dh)

                q = self._apply_rope_half_split(q_raw, cos, sin).transpose(1, 2)
                k = self._apply_rope_half_split(k_raw, cos, sin).transpose(1, 2)
                v = v_raw.transpose(1, 2)

                if self.has_gqa:
                    if self.use_sdpa_enable_gqa:
                        attn = F.scaled_dot_product_attention(
                            q, k, v, is_causal=True, enable_gqa=True
                        )
                    else:
                        k_rep = k.repeat_interleave(self.gqa_repeat, dim=1)
                        v_rep = v.repeat_interleave(self.gqa_repeat, dim=1)
                        attn = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
                else:
                    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)

                attn_out = attn.transpose(1, 2).reshape(bsz, t_len, q_dim)
                oproj = F.linear(attn_out, layer.wo)
                h_mid = self._add_fp32_accum(h, oproj)

                # MLP sub-block
                mnorm = self._rmsnorm(h_mid, layer.mlp_norm, self.cfg.rms_eps)
                gu = F.linear(mnorm, layer.w_gu)
                ffn_act = self._soft_swiglu(gu, self.cfg.use_soft_swiglu)
                down = F.linear(ffn_act, layer.w_down)
                h = self._add_fp32_accum(h_mid, down)

            h_final = self._rmsnorm(h, self.w_final_norm, self.cfg.rms_eps)
            logits = F.linear(h_final, self.w_head).float()
            if self.cfg.logit_softcap > 0.0:
                sc = self.cfg.logit_softcap
                logits = sc * torch.tanh(logits / sc)
            return F.cross_entropy(
                logits.reshape(-1, self.cfg.vocab_size),
                target_ids.reshape(-1).long(),
                reduction="mean",
            )

        def forward(self, input_ids: Any, target_ids: Any) -> Any:
            return self.forward_loss(input_ids, target_ids)

    return ZellerModel()


def _load_bundle_into_model(model: Any, raw_arrays: dict[str, np.ndarray], device: Any) -> None:
    dtype = model.w_emb.dtype
    with torch.no_grad():
        model.w_emb.copy_(_bf16_bits_to_torch(raw_arrays["w_emb"], dtype, device))
        for li, layer in enumerate(model.layers):
            layer.attn_norm.copy_(
                _bf16_bits_to_torch(raw_arrays[f"layers.{li}.attn_norm"], dtype, device)
            )
            layer.wqkv.copy_(_bf16_bits_to_torch(raw_arrays[f"layers.{li}.wqkv"], dtype, device))
            layer.wo.copy_(_bf16_bits_to_torch(raw_arrays[f"layers.{li}.wo"], dtype, device))
            layer.mlp_norm.copy_(
                _bf16_bits_to_torch(raw_arrays[f"layers.{li}.mlp_norm"], dtype, device)
            )
            layer.w_gu.copy_(_bf16_bits_to_torch(raw_arrays[f"layers.{li}.w_gu"], dtype, device))
            layer.w_down.copy_(
                _bf16_bits_to_torch(raw_arrays[f"layers.{li}.w_down"], dtype, device)
            )
        model.w_final_norm.copy_(_bf16_bits_to_torch(raw_arrays["w_final_norm"], dtype, device))
        model.w_head.copy_(_bf16_bits_to_torch(raw_arrays["w_head"], dtype, device))


def _init_random_model_weights(model: Any, cfg: ModelConfig, seed: int) -> None:
    std_w = 1.0 / math.sqrt(float(cfg.d_model))
    std_out = std_w / math.sqrt(float(2 * cfg.effective_layers()))
    gen = torch.Generator(device=model.w_emb.device)
    gen.manual_seed(seed)
    with torch.no_grad():
        nn.init.normal_(model.w_emb, mean=0.0, std=std_w, generator=gen)
        for layer in model.layers:
            nn.init.ones_(layer.attn_norm)
            nn.init.normal_(layer.wqkv, mean=0.0, std=std_w, generator=gen)
            nn.init.normal_(layer.wo, mean=0.0, std=std_out, generator=gen)
            nn.init.ones_(layer.mlp_norm)
            nn.init.normal_(layer.w_gu, mean=0.0, std=std_w, generator=gen)
            nn.init.normal_(layer.w_down, mean=0.0, std=std_out, generator=gen)
        nn.init.ones_(model.w_final_norm)
        nn.init.normal_(model.w_head, mean=0.0, std=std_w, generator=gen)


def _global_grad_norm_f32(model: Any) -> float:
    norm_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            norm_sq += float(torch.sum(g * g).item())
    return math.sqrt(max(norm_sq, 0.0))


def _run_reference_eval(
    cfg: ModelConfig,
    raw_arrays: dict[str, np.ndarray],
    *,
    dtype: Any,
    device: Any,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
    grad_clip: float,
    use_sdpa_enable_gqa: bool,
) -> dict[str, float]:
    model = _build_zeller_torch_model(
        cfg,
        dtype=dtype,
        device=device,
        seq_len=int(raw_arrays["input_ids"].shape[1]),
        use_sdpa_enable_gqa=use_sdpa_enable_gqa,
    )
    _load_bundle_into_model(model, raw_arrays, device)

    input_ids = torch.from_numpy(
        np.ascontiguousarray(raw_arrays["input_ids"], dtype="<u4").astype(np.int64)
    ).to(device=device)
    target_ids = torch.from_numpy(
        np.ascontiguousarray(raw_arrays["target_ids"], dtype="<u4").astype(np.int64)
    ).to(device=device)

    w0_l2_sq_before = float(torch.sum(model.layers[0].wqkv.detach().float().pow(2)).item())
    model.zero_grad(set_to_none=True)
    loss = model(input_ids, target_ids)
    loss_val = float(loss.detach().float().item())
    loss.backward()
    grad_norm = _global_grad_norm_f32(model)

    # Run 1 AdamW step with Zeller's default optimizer hyperparameters.
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        weight_decay=wd,
        fused=False,
    )
    opt.step()
    w0_l2_sq_after = float(torch.sum(model.layers[0].wqkv.detach().float().pow(2)).item())

    return {
        "loss": loss_val,
        "grad_norm": grad_norm,
        "w0_l2_sq_before": w0_l2_sq_before,
        "w0_l2_sq_after": w0_l2_sq_after,
    }


def _parse_last_json_line(stdout_text: str) -> dict[str, Any]:
    for line in reversed(stdout_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
    raise ValueError(f"No JSON object found in Zeller stdout:\n{stdout_text}")


def _verify_safetensors_against_config(
    path: Path, cfg: ModelConfig, batch: int, seq: int, expected_raw: dict[str, np.ndarray] | None
) -> dict[str, Any]:
    loaded, metadata = load_safetensors(path)
    spec = cfg.expected_safetensors_spec(batch, seq)

    missing = sorted(set(spec) - set(loaded))
    extra = sorted(set(loaded) - set(spec))
    if missing or extra:
        raise AssertionError(f"Safetensors key mismatch: missing={missing}, extra={extra}")

    total_bytes = 0
    for key, (exp_dtype, exp_shape) in spec.items():
        got_dtype, got_shape, got_raw = loaded[key]
        if got_dtype != exp_dtype:
            raise AssertionError(f"Key {key!r}: dtype {got_dtype!r} != expected {exp_dtype!r}")
        if tuple(got_shape) != exp_shape:
            raise AssertionError(f"Key {key!r}: shape {got_shape} != expected {list(exp_shape)}")
        exp_bytes = math.prod(exp_shape) * _SAFETENSORS_DTYPE_NBYTES[exp_dtype]
        if len(got_raw) != exp_bytes:
            raise AssertionError(f"Key {key!r}: nbytes {len(got_raw)} != expected {exp_bytes}")
        if expected_raw is not None and got_raw != expected_raw[key].tobytes():
            raise AssertionError(f"Key {key!r}: roundtrip bytes do not match source array")
        total_bytes += len(got_raw)

    return {
        "n_tensors": len(loaded),
        "total_tensor_bytes": total_bytes,
        "metadata": metadata,
    }


def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def _print_parity_table(
    fp32_ref: dict[str, float],
    bf16_ref: dict[str, float],
    zeller_out: dict[str, Any] | None,
) -> None:
    cols = ["metric", "fp32_ref", "bf16_ref"]
    if zeller_out is not None:
        cols.extend(["zeller_bf16", "abs_diff_vs_fp32", "rel_diff_vs_fp32"])
    rows: list[list[str]] = []
    for metric in ("loss", "grad_norm", "w0_l2_sq_before", "w0_l2_sq_after"):
        f_val = fp32_ref[metric]
        b_val = bf16_ref[metric]
        row = [metric, f"{f_val:.6f}", f"{b_val:.6f}"]
        if zeller_out is not None:
            z_val = float(zeller_out[metric])
            abs_d = abs(z_val - f_val)
            rel_d = abs_d / max(abs(f_val), 1e-8)
            row.extend([f"{z_val:.6f}", f"{abs_d:.6e}", f"{rel_d:.6e}"])
        rows.append(row)

    widths = [max(len(cols[i]), *(len(r[i]) for r in rows)) for i in range(len(cols))]
    sep = " | ".join("-" * w for w in widths)
    print(" | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)))
    print(sep)
    for r in rows:
        print(" | ".join(r[i].ljust(widths[i]) for i in range(len(cols))))


def mode_export_parity(args: argparse.Namespace) -> None:
    _require_torch()
    cfg = ModelConfig.from_preset(args.preset)
    out_path = Path(args.out)
    device = _resolve_device(args.device)
    use_gqa = _detect_sdpa_enable_gqa()

    st_tensors, raw_arrays = generate_parity_bundle(cfg, args.batch, args.seq, args.seed)
    save_safetensors(
        out_path,
        st_tensors,
        metadata={
            "preset": cfg.name,
            "batch": str(args.batch),
            "seq": str(args.seq),
            "seed": str(args.seed),
        },
    )
    st_info = _verify_safetensors_against_config(out_path, cfg, args.batch, args.seq, raw_arrays)

    fp32_ref = _run_reference_eval(
        cfg,
        raw_arrays,
        dtype=torch.float32,
        device=device,
        lr=args.lr,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        wd=0.01,
        grad_clip=1.0,
        use_sdpa_enable_gqa=use_gqa,
    )
    bf16_ref = _run_reference_eval(
        cfg,
        raw_arrays,
        dtype=torch.bfloat16,
        device=device,
        lr=args.lr,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        wd=0.01,
        grad_clip=1.0,
        use_sdpa_enable_gqa=use_gqa,
    )

    zeller_out: dict[str, Any] | None = None
    parity_checks: dict[str, Any] | None = None
    if args.zeller_bin:
        cmd = [
            args.zeller_bin,
            "--preset",
            cfg.name,
            "--batch",
            str(args.batch),
            "--seq",
            str(args.seq),
            "--parity-file",
            str(out_path),
            "--precision",
            "bf16",
        ]
        if args.lr != 3e-4:
            cmd.extend(["--lr", str(args.lr)])
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        zeller_out = _parse_last_json_line(proc.stdout)

        loss_diff = abs(float(zeller_out["loss"]) - fp32_ref["loss"])
        grad_norm_rel_diff = abs(
            float(zeller_out["grad_norm"]) - fp32_ref["grad_norm"]
        ) / max(fp32_ref["grad_norm"], 1e-8)
        w0_before_rel_diff = abs(
            float(zeller_out["w0_l2_sq_before"]) - fp32_ref["w0_l2_sq_before"]
        ) / max(abs(fp32_ref["w0_l2_sq_before"]), 1e-8)
        loss_tol = 5e-3
        gn_tol = 2.5e-2
        parity_checks = {
            "loss_abs_diff": loss_diff,
            "loss_tol": loss_tol,
            "loss_pass": loss_diff < loss_tol,
            "grad_norm_rel_diff": grad_norm_rel_diff,
            "grad_norm_rel_tol": gn_tol,
            "grad_norm_pass": grad_norm_rel_diff < gn_tol,
            "w0_l2_sq_before_rel_diff": w0_before_rel_diff,
        }

    _print_parity_table(fp32_ref, bf16_ref, zeller_out)
    report: dict[str, Any] = {
        "mode": "export-parity",
        "preset": cfg.name,
        "batch": args.batch,
        "seq": args.seq,
        "seed": args.seed,
        "device": device,
        "out": str(out_path),
        "effective_layers": cfg.effective_layers(),
        "total_params": cfg.total_params(),
        "active_params": cfg.active_non_embed_params(),
        "safetensors": st_info,
        "fp32_ref": fp32_ref,
        "bf16_ref": bf16_ref,
    }
    if zeller_out is not None:
        report["zeller"] = zeller_out
    if parity_checks is not None:
        report["parity_checks"] = parity_checks

    print(json.dumps(report, indent=2))

    if parity_checks is not None:
        if not parity_checks["loss_pass"]:
            raise AssertionError(
                f"Parity loss check failed: |diff|={parity_checks['loss_abs_diff']:.6e} "
                f">= {parity_checks['loss_tol']:.6e}"
            )
        if not parity_checks["grad_norm_pass"]:
            raise AssertionError(
                f"Parity grad_norm check failed: rel_diff={parity_checks['grad_norm_rel_diff']:.6e} "
                f">= {parity_checks['grad_norm_rel_tol']:.6e}"
            )


def mode_bench_pytorch(args: argparse.Namespace) -> None:
    _require_torch()
    cfg = ModelConfig.from_preset(args.preset)
    device = _resolve_device(args.device)
    is_cuda = device.startswith("cuda")
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if args.steps <= 0:
        raise ValueError(f"--steps must be > 0, got {args.steps}")

    use_compile = bool(args.compile)
    use_gqa = _detect_sdpa_enable_gqa()

    model = _build_zeller_torch_model(
        cfg,
        dtype=torch.bfloat16,
        device=device,
        seq_len=args.seq,
        use_sdpa_enable_gqa=use_gqa,
    )
    _init_random_model_weights(model, cfg, args.seed)

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 1000)
    input_ids = torch.randint(
        0, cfg.vocab_size, (args.batch, args.seq), dtype=torch.int64, device=device, generator=gen
    )
    target_ids = torch.randint(
        0, cfg.vocab_size, (args.batch, args.seq), dtype=torch.int64, device=device, generator=gen
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        fused=is_cuda,
    )

    forward_fn = torch.compile(model) if use_compile else model

    def train_step() -> Any:
        opt.zero_grad(set_to_none=True)
        loss = forward_fn(input_ids, target_ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss.detach()

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    last_warmup_loss = None
    for _ in range(args.warmup):
        last_warmup_loss = train_step()

    if is_cuda:
        torch.cuda.synchronize(device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        loss_start_t = last_warmup_loss
        loss_end_t = last_warmup_loss
        for step_idx in range(args.steps):
            loss_t = train_step()
            if step_idx == 0:
                loss_start_t = loss_t
            loss_end_t = loss_t
        end_ev.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start_ev.elapsed_time(end_ev))
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        prop = torch.cuda.get_device_properties(device)
        gpu_name = str(prop.name)
        sm_str = f"sm_{prop.major}{prop.minor}"
    else:
        t0 = time.perf_counter()
        loss_start_t = last_warmup_loss
        loss_end_t = last_warmup_loss
        for step_idx in range(args.steps):
            loss_t = train_step()
            if step_idx == 0:
                loss_start_t = loss_t
            loss_end_t = loss_t
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram_mb = 0.0
        gpu_name = "cpu"
        sm_str = "cpu"

    loss_start = float(loss_start_t.float().item()) if loss_start_t is not None else float("nan")
    loss_end = float(loss_end_t.float().item()) if loss_end_t is not None else float("nan")

    step_ms = elapsed_ms / float(args.steps)
    toks_per_step = float(args.batch * args.seq)
    tok_per_s = toks_per_step / (step_ms / 1000.0)
    flops_per_step = cfg.train_flops_per_token(args.seq) * toks_per_step
    achieved_tflops = flops_per_step / (step_ms * 1e9)
    peak_bf16 = peak_tflops_for_gpu(gpu_name, "bf16")
    mfu_vs_bf16_pct = 100.0 * achieved_tflops / peak_bf16

    result = {
        "engine": "pytorch-compile" if use_compile else "pytorch-eager",
        "gpu": gpu_name,
        "sm": sm_str,
        "preset": cfg.name,
        "total_params": cfg.total_params(),
        "active_params": cfg.active_non_embed_params(),
        "effective_layers": cfg.effective_layers(),
        "batch": args.batch,
        "seq": args.seq,
        "precision": "bf16",
        "compiled": use_compile,
        "steps": args.steps,
        "step_ms": round(step_ms, 3),
        "tok_per_s": round(tok_per_s, 1),
        "achieved_tflops": round(achieved_tflops, 2),
        "mfu_vs_bf16_pct": round(mfu_vs_bf16_pct, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "loss_start": round(loss_start, 4),
        "loss_end": round(loss_end, 4),
    }
    print(json.dumps(result))


def mode_self_test() -> None:
    # 1. Verify preset accounting matches `zeller/src/config.zig` tests & invariants.
    for name, cfg in PRESETS.items():
        sched = cfg.build_schedule()
        if len(sched) != cfg.effective_layers():
            raise AssertionError(
                f"Preset {name}: schedule len {len(sched)} != effective_layers {cfg.effective_layers()}"
            )
        if cfg.train_flops_per_token(1024) <= 0.0:
            raise AssertionError(f"Preset {name}: non-positive FLOPs/token")
    loop3 = ModelConfig.from_preset("frontier350m_loop3")
    if loop3.effective_layers() != 32:
        raise AssertionError(f"Expected 32 effective layers, got {loop3.effective_layers()}")
    if loop3.active_non_embed_params() <= loop3.total_params():
        raise AssertionError("Expected frontier350m_loop3 active params > total params")

    tiny = ModelConfig.from_preset("tiny_parity")
    if tiny.build_schedule() != [0, 1, 2, 1, 2, 3]:
        raise AssertionError(f"Unexpected tiny_parity schedule: {tiny.build_schedule()}")

    # 2. Verify safetensors pure-Python roundtrip & exact byte lengths against ModelConfig.
    batch, seq = 1, 8
    st_tensors, raw_arrays = generate_parity_bundle(tiny, batch, seq, seed=42)
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "tiny_parity_selftest.safetensors"
        save_safetensors(out_path, st_tensors, metadata={"preset": tiny.name})
        st_info = _verify_safetensors_against_config(out_path, tiny, batch, seq, raw_arrays)

    # 3. Verify BF16 round-to-nearest-even edge cases.
    edge_fp32 = np.array([0.0, -0.0, 1.0, -2.5, float("inf"), float("-inf"), float("nan")], dtype=np.float32)
    edge_bits = fp32_to_bf16_bits_rn(edge_fp32)
    edge_back = bf16_bits_to_fp32(edge_bits)
    if not (
        edge_back[2] == 1.0
        and edge_back[3] == -2.5
        and np.isposinf(edge_back[4])
        and np.isneginf(edge_back[5])
        and np.isnan(edge_back[6])
    ):
        raise AssertionError(f"BF16 conversion edge-case failure: {edge_back}")

    report: dict[str, Any] = {
        "mode": "self-test",
        "status": "ok",
        "preset": tiny.name,
        "batch": batch,
        "seq": seq,
        "effective_layers": tiny.effective_layers(),
        "schedule": tiny.build_schedule(),
        "safetensors": st_info,
        "torch_available": torch is not None,
    }

    # 4. If PyTorch is installed, also run CPU FP32/BF16 forward+backward+AdamW parity check.
    if torch is not None:
        use_gqa = _detect_sdpa_enable_gqa()
        fp32_ref = _run_reference_eval(
            tiny,
            raw_arrays,
            dtype=torch.float32,
            device="cpu",
            lr=3e-4,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            wd=0.01,
            grad_clip=1.0,
            use_sdpa_enable_gqa=use_gqa,
        )
        bf16_ref = _run_reference_eval(
            tiny,
            raw_arrays,
            dtype=torch.bfloat16,
            device="cpu",
            lr=3e-4,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            wd=0.01,
            grad_clip=1.0,
            use_sdpa_enable_gqa=use_gqa,
        )
        loss_diff = abs(bf16_ref["loss"] - fp32_ref["loss"])
        gn_rel_diff = abs(bf16_ref["grad_norm"] - fp32_ref["grad_norm"]) / max(
            fp32_ref["grad_norm"], 1e-8
        )
        if not (math.isfinite(fp32_ref["loss"]) and math.isfinite(bf16_ref["loss"])):
            raise AssertionError("Non-finite loss in self-test")
        if loss_diff >= 5e-2:
            raise AssertionError(f"CPU FP32 vs BF16 loss diff unexpectedly large: {loss_diff}")
        if gn_rel_diff >= 5e-2:
            raise AssertionError(
                f"CPU FP32 vs BF16 grad_norm rel diff unexpectedly large: {gn_rel_diff}"
            )
        report["torch_version"] = torch.__version__
        report["fp32_ref"] = fp32_ref
        report["bf16_ref"] = bf16_ref
        report["cpu_bf16_vs_fp32_loss_diff"] = loss_diff
        report["cpu_bf16_vs_fp32_grad_norm_rel_diff"] = gn_rel_diff

    print(json.dumps(report, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PyTorch numerical parity & MFU benchmark suite for Zeller."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["export-parity", "bench-pytorch", "self-test"],
        help="Execution mode.",
    )
    parser.add_argument(
        "--preset",
        default="tiny_parity",
        choices=sorted(PRESETS),
        help="ModelConfig preset name.",
    )
    parser.add_argument("--batch", type=int, default=2, help="Micro-batch size.")
    parser.add_argument("--seq", type=int, default=64, help="Sequence length.")
    parser.add_argument(
        "--out",
        default="/tmp/zeller_parity.safetensors",
        help="Output `.safetensors` path (export-parity mode).",
    )
    parser.add_argument(
        "--zeller-bin",
        default=None,
        help="Optional path to compiled `zeller` binary for live parity assertion.",
    )
    parser.add_argument("--steps", type=int, default=20, help="Timed steps (bench-pytorch).")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup steps (bench-pytorch).")
    parser.add_argument(
        "--compile",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable `torch.compile` in bench-pytorch mode (0 or 1).",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="PyTorch device override (default: auto).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "export-parity":
        mode_export_parity(args)
    elif args.mode == "bench-pytorch":
        mode_bench_pytorch(args)
    elif args.mode == "self-test":
        mode_self_test()
    else:  # pragma: no cover
        raise ValueError(f"Unhandled mode: {args.mode}")


if __name__ == "__main__":
    main()

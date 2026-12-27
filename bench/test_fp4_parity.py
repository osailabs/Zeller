#!/usr/bin/env python3
"""Pure-NumPy FP4 reference quantizers, SQNR/outlier analyzer, and Zeller CLI parity verifier.

Covers:
  - E2M1 (FP4) grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6} x {+1, -1}` with exact Round-to-Nearest-Even
    (RTNE, ties to even index) and unbiased Stochastic Rounding (SR).
  - BlockFP4 (`1x32` FP32 scales, clamped `>= 1e-12`).
  - MXFP4 (OCP MX v1.0, `1x32` `UE8M0` power-of-2 scales, bias=127, codes `0..254`, `0xFF`=NaN).
  - NVFP4 (NVIDIA `1x16` `UE4M3` block scales + global FP32 tensor scale, optional 2D `16x16`
    transpose-invariant weight scaling).
  - `16x16` Random Hadamard Transform (`RHT`: `Q = D @ (H_16 / 4.0)` with Rademacher signs).
  - FP8 E4M3FN per-tensor and `1x128` blockwise references for apples-to-apples SQNR comparison.
  - BF16 round-to-nearest-even baseline reference.

PyTorch is imported lazily only in `--mode parity-zeller`, so `--mode self-test` and
`--mode sqnr-report` run purely in NumPy on CPU-only environments.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

# ---------------------------------------------------------------------------
# Format Constants & Lookup Tables
# ---------------------------------------------------------------------------

E2M1_MAX: float = 6.0
E4M3_MAX: float = 448.0
MIN_SCALE: float = 1e-12
UE8M0_BIAS: int = 127
UE8M0_MAX_FINITE_CODE: int = 254  # 255 (0xFF) is NaN in OCP MX v1.0
UE4M3_MAX_FINITE_CODE: int = 126  # 127 (0x7F) is NaN in E4M3FN

# Exact unsigned E2M1 magnitudes (code = (sign << 3) | idx).
E2M1_POS_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# Exact dyadic midpoints between adjacent E2M1 magnitudes.
E2M1_MIDPOINTS = (0.5 * (E2M1_POS_GRID[:-1] + E2M1_POS_GRID[1:])).astype(np.float32)

ScaleRule = Literal["ocp_floor", "ceil_div6"]


def _build_ue4m3_table() -> np.ndarray:
    """Build all 127 finite unsigned E4M3FN values (codes `0..126`; `127` is NaN)."""
    vals = np.empty(UE4M3_MAX_FINITE_CODE + 1, dtype=np.float32)
    for code in range(UE4M3_MAX_FINITE_CODE + 1):
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            vals[code] = np.float32((mant / 8.0) * (2.0**-6))
        else:
            vals[code] = np.float32((1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return vals


UE4M3_TABLE = _build_ue4m3_table()
UE4M3_MIDPOINTS = (0.5 * (UE4M3_TABLE[:-1] + UE4M3_TABLE[1:])).astype(np.float32)


# ---------------------------------------------------------------------------
# Scalar Format Encoders / Decoders (Pure NumPy)
# ---------------------------------------------------------------------------


def _rtne_table_index(abs_x_f32: np.ndarray, midpoints_f32: np.ndarray) -> np.ndarray:
    """Map non-negative FP32 values to nearest table index with ties-to-even index."""
    idx = np.searchsorted(midpoints_f32, abs_x_f32, side="right")
    n_mid = len(midpoints_f32)
    prev = np.maximum(idx - 1, 0)
    is_tie = (idx > 0) & (idx <= n_mid) & (abs_x_f32 == midpoints_f32[prev])
    # Exact tie between index (idx - 1) and idx: pick the even index.
    return np.where(is_tie & ((idx & 1) == 1), idx - 1, idx).astype(np.uint8)


def bf16_round_f32(x: np.ndarray) -> np.ndarray:
    """Round FP32 array to BF16 (round-to-nearest-even) and widen back to FP32."""
    f32 = np.ascontiguousarray(x, dtype=np.float32)
    bits = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded_hi = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nonfinite = ~np.isfinite(f32)
    if np.any(nonfinite):
        is_nan = np.isnan(f32)
        hi = (bits >> np.uint32(16)).astype(np.uint16)
        special = np.where(is_nan, (hi | np.uint16(0x0040)).astype(np.uint16), hi)
        rounded_hi = np.where(nonfinite, special, rounded_hi)
    return (rounded_hi.astype(np.uint32) << np.uint32(16)).view(np.float32)


def e2m1_encode_codes(
    x: np.ndarray,
    *,
    sr: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Encode float array into E2M1 4-bit codes (`uint8` in `0..15`, bit 3 = sign).

    Preserves signed zero (`+0.0 -> 0x0`, `-0.0 -> 0x8`), saturates `±inf` / out-of-range
    values to `±6.0` (`0x7` / `0xF`), and maps NaN to signed zero.
    """
    f32 = np.asarray(x, dtype=np.float32)
    sign_bit = np.signbit(f32).astype(np.uint8) << np.uint8(3)
    abs_x = np.abs(f32)
    abs_x = np.where(np.isnan(abs_x), np.float32(0.0), abs_x)
    abs_x = np.minimum(abs_x, np.float32(E2M1_MAX))

    if sr:
        if rng is None:
            rng = np.random.default_rng(0)
        lo = np.searchsorted(E2M1_POS_GRID, abs_x, side="right") - 1
        lo = np.clip(lo, 0, len(E2M1_POS_GRID) - 2)
        hi = lo + 1
        g_lo = E2M1_POS_GRID[lo]
        g_hi = E2M1_POS_GRID[hi]
        span = g_hi - g_lo
        prob_hi = (abs_x.astype(np.float64) - g_lo.astype(np.float64)) / span.astype(np.float64)
        u = rng.random(size=abs_x.shape, dtype=np.float64)
        mag_idx = np.where(u < prob_hi, hi, lo).astype(np.uint8)
    else:
        mag_idx = _rtne_table_index(abs_x, E2M1_MIDPOINTS)

    return (sign_bit | mag_idx).astype(np.uint8)


def e2m1_decode_codes(codes: np.ndarray) -> np.ndarray:
    """Decode E2M1 4-bit codes (`0..15`) into exact FP32 values (preserving signed zero)."""
    c = np.asarray(codes, dtype=np.uint8) & np.uint8(0xF)
    mag = E2M1_POS_GRID[c & np.uint8(0x7)]
    neg = (c & np.uint8(0x8)) != 0
    return np.where(neg, -mag, mag).astype(np.float32)


def quant_e2m1(
    x: np.ndarray,
    *,
    sr: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Quantize and dequantize directly on the E2M1 grid `[-6.0, 6.0]`."""
    return e2m1_decode_codes(e2m1_encode_codes(x, sr=sr, rng=rng))


def ue8m0_encode_exponent(unbiased_exp: np.ndarray) -> np.ndarray:
    """Encode integer unbiased base-2 exponent as OCP MX v1.0 `UE8M0` (`0..254`, bias=127)."""
    return np.clip(np.asarray(unbiased_exp, dtype=np.int32) + UE8M0_BIAS, 0, UE8M0_MAX_FINITE_CODE).astype(
        np.uint8
    )


def ue8m0_encode_floor(scale: np.ndarray) -> np.ndarray:
    """Encode positive scale using exact `floor(log2(scale))` via `frexp` (zero rounding error)."""
    s = np.asarray(scale, dtype=np.float64)
    codes = np.zeros(s.shape, dtype=np.uint8)
    is_nan = np.isnan(s)
    pos = np.isfinite(s) & (s > 0.0)
    if np.any(pos):
        _, exp2 = np.frexp(s[pos])
        codes[pos] = ue8m0_encode_exponent(exp2 - 1)
    if np.any(is_nan):
        codes[is_nan] = np.uint8(0xFF)
    if np.any(np.isposinf(s)):
        codes[np.isposinf(s)] = np.uint8(UE8M0_MAX_FINITE_CODE)
    return codes


def ue8m0_encode_ceil(scale: np.ndarray) -> np.ndarray:
    """Encode positive scale using exact `ceil(log2(scale))` via `frexp` (zero rounding error)."""
    s = np.asarray(scale, dtype=np.float64)
    codes = np.zeros(s.shape, dtype=np.uint8)
    is_nan = np.isnan(s)
    pos = np.isfinite(s) & (s > 0.0)
    if np.any(pos):
        mant, exp2 = np.frexp(s[pos])
        # `frexp` yields mant in [0.5, 1.0): exact power of 2 iff mant == 0.5.
        unbiased = np.where(mant == 0.5, exp2 - 1, exp2)
        codes[pos] = ue8m0_encode_exponent(unbiased)
    if np.any(is_nan):
        codes[is_nan] = np.uint8(0xFF)
    if np.any(np.isposinf(s)):
        codes[np.isposinf(s)] = np.uint8(UE8M0_MAX_FINITE_CODE)
    return codes


def ue8m0_decode(codes: np.ndarray) -> np.ndarray:
    """Decode OCP MX v1.0 `UE8M0` codes (`0..254 -> 2^(e-127)`, `255 -> NaN`) to FP32."""
    c = np.asarray(codes, dtype=np.uint8)
    safe_c = np.minimum(c, np.uint8(UE8M0_MAX_FINITE_CODE))
    exp = safe_c.astype(np.int32) - UE8M0_BIAS
    vals = np.ldexp(np.ones(c.shape, dtype=np.float64), exp).astype(np.float32)
    return np.where(c == 0xFF, np.float32(np.nan), vals)


def mxfp4_scale_from_amax(amax: np.ndarray, scale_rule: ScaleRule = "ocp_floor") -> np.ndarray:
    """Compute `UE8M0` scale code for a block absmax.

    - `ocp_floor` (exact OCP MX v1.0 Sec. 6.3): `shared_exp = floor(log2(amax)) - emax_elem`
      where `emax_elem = 2` for E2M1 (`max = 6.0`), so `scale = 2^(floor(log2(amax)) - 2)`.
      Values in `[6.0, 8.0) * scale` saturate to `6.0 * scale`, preserving resolution on the
      other 31 elements in the block.
    - `ceil_div6`: `shared_exp = ceil(log2(amax / 6.0))`, guaranteeing `amax / scale <= 6.0`
      (zero clipping of the block maximum).
    """
    a = np.asarray(amax, dtype=np.float64)
    codes = np.zeros(a.shape, dtype=np.uint8)
    pos = np.isfinite(a) & (a > 0.0)
    if np.any(pos):
        if scale_rule == "ocp_floor":
            _, exp2 = np.frexp(a[pos])
            unbiased = (exp2 - 1) - 2
            codes[pos] = ue8m0_encode_exponent(unbiased)
        elif scale_rule == "ceil_div6":
            mant, exp2 = np.frexp(a[pos] / E2M1_MAX)
            unbiased = np.where(mant == 0.5, exp2 - 1, exp2)
            codes[pos] = ue8m0_encode_exponent(unbiased)
        else:
            raise ValueError(f"Unknown MXFP4 scale_rule: {scale_rule!r}")
    if np.any(np.isnan(a)):
        codes[np.isnan(a)] = np.uint8(0xFF)
    if np.any(np.isposinf(a)):
        codes[np.isposinf(a)] = np.uint8(UE8M0_MAX_FINITE_CODE)
    return codes


def ue4m3_encode_rtne(x: np.ndarray) -> np.ndarray:
    """Encode non-negative values into unsigned E4M3FN codes (`0..126`, max `448.0`, RTNE)."""
    f32 = np.asarray(x, dtype=np.float32)
    f32 = np.where(np.isnan(f32), np.float32(0.0), f32)
    clamped = np.clip(f32, np.float32(0.0), np.float32(E4M3_MAX))
    return _rtne_table_index(clamped, UE4M3_MIDPOINTS)


def ue4m3_decode(codes: np.ndarray) -> np.ndarray:
    """Decode unsigned E4M3FN codes (`0..126 -> finite FP32`, `127 -> NaN`)."""
    c = np.asarray(codes, dtype=np.uint8)
    is_nan = (c & np.uint8(0x7F)) == np.uint8(0x7F)
    safe = np.minimum(c & np.uint8(0x7F), np.uint8(UE4M3_MAX_FINITE_CODE))
    vals = UE4M3_TABLE[safe]
    return np.where(is_nan, np.float32(np.nan), vals)


def fp8_e4m3_encode_codes(x: np.ndarray) -> np.ndarray:
    """Encode float array into signed E4M3FN codes (`uint8`, bit 7 = sign, sat at `±448.0`)."""
    f32 = np.asarray(x, dtype=np.float32)
    sign_bit = np.signbit(f32).astype(np.uint8) << np.uint8(7)
    mag_code = ue4m3_encode_rtne(np.abs(f32))
    return (sign_bit | mag_code).astype(np.uint8)


def fp8_e4m3_decode_codes(codes: np.ndarray) -> np.ndarray:
    """Decode signed E4M3FN codes to FP32."""
    c = np.asarray(codes, dtype=np.uint8)
    mag = ue4m3_decode(c & np.uint8(0x7F))
    neg = (c & np.uint8(0x80)) != 0
    return np.where(neg, -mag, mag).astype(np.float32)


# ---------------------------------------------------------------------------
# Block Padding Helpers & 16x16 Random Hadamard Transform
# ---------------------------------------------------------------------------


def _pad_last_dim(x: np.ndarray, block: int) -> tuple[np.ndarray, int]:
    k = x.shape[-1]
    rem = k % block
    if rem == 0:
        return x, 0
    pad = block - rem
    pad_width = [(0, 0)] * (x.ndim - 1) + [(0, pad)]
    return np.pad(x, pad_width, mode="constant", constant_values=0.0), pad


def _pad_2d(x: np.ndarray, block: int) -> tuple[np.ndarray, int, int]:
    r, c = x.shape
    pr = (-r) % block
    pc = (-c) % block
    if pr == 0 and pc == 0:
        return x, 0, 0
    return np.pad(x, [(0, pr), (0, pc)], mode="constant", constant_values=0.0), pr, pc


def make_rht_matrix_16(seed: int = 1337) -> np.ndarray:
    """Build exact normalized 16x16 Random Hadamard Transform `Q = D @ (H_16 / 4.0)`."""
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(4):
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    h_norm = h * np.float32(0.25)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=16)
    return (signs[:, None] * h_norm).astype(np.float32)


def apply_rht_last_dim(x: np.ndarray, q16: np.ndarray) -> np.ndarray:
    """Apply `x @ Q` in 16-element groups along the last dimension (pads with zeros if needed)."""
    f32 = np.asarray(x, dtype=np.float32)
    padded, pad = _pad_last_dim(f32, 16)
    orig_shape = padded.shape
    grouped = padded.reshape(*orig_shape[:-1], orig_shape[-1] // 16, 16)
    rotated = grouped @ q16
    out = rotated.reshape(orig_shape)
    return out[..., :-pad] if pad else out


# ---------------------------------------------------------------------------
# Blockwise Quantize-Dequantize References
# ---------------------------------------------------------------------------


def quant_fp8_e4m3_tensor(x: np.ndarray) -> np.ndarray:
    """Per-tensor signed FP8 E4M3FN fake-quantization (`scale = max(amax, 1e-12) / 448.0`)."""
    f32 = np.asarray(x, dtype=np.float32)
    amax = max(float(np.max(np.abs(f32))) if f32.size else 0.0, MIN_SCALE)
    scale = np.float32(amax / E4M3_MAX)
    q = fp8_e4m3_decode_codes(fp8_e4m3_encode_codes(f32 / scale))
    return (q * scale).astype(np.float32)


def quant_fp8_e4m3_block128(x: np.ndarray) -> np.ndarray:
    """`1x128` blockwise signed FP8 E4M3FN fake-quantization along the last dimension."""
    f32 = np.asarray(x, dtype=np.float32)
    padded, pad = _pad_last_dim(f32, 128)
    orig_shape = padded.shape
    blocks = padded.reshape(*orig_shape[:-1], orig_shape[-1] // 128, 128)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scale = np.maximum(amax / np.float32(E4M3_MAX), np.float32(MIN_SCALE))
    q = fp8_e4m3_decode_codes(fp8_e4m3_encode_codes(blocks / scale))
    out = (q * scale).reshape(orig_shape).astype(np.float32)
    return out[..., :-pad] if pad else out


def quant_blockfp4(
    x: np.ndarray,
    *,
    sr: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """BlockFP4 (`1x32` exact FP32 scales, clamped `>= 1e-12`) fake-quantization."""
    f32 = np.asarray(x, dtype=np.float32)
    padded, pad = _pad_last_dim(f32, 32)
    orig_shape = padded.shape
    blocks = padded.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scale = np.maximum(amax / np.float32(E2M1_MAX), np.float32(MIN_SCALE))
    q = quant_e2m1(blocks / scale, sr=sr, rng=rng)
    out = (q * scale).reshape(orig_shape).astype(np.float32)
    return out[..., :-pad] if pad else out


def quant_mxfp4(
    x: np.ndarray,
    *,
    scale_rule: ScaleRule = "ocp_floor",
    sr: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """MXFP4 (OCP MX v1.0, `1x32` `UE8M0` scales) fake-quantization."""
    f32 = np.asarray(x, dtype=np.float32)
    padded, pad = _pad_last_dim(f32, 32)
    orig_shape = padded.shape
    blocks = padded.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    scale_codes = mxfp4_scale_from_amax(amax, scale_rule=scale_rule)
    scale = ue8m0_decode(scale_codes)
    safe_scale = np.where(scale > 0.0, scale, np.float32(1.0))
    scaled = np.where(amax > 0.0, blocks / safe_scale, np.float32(0.0))
    q = quant_e2m1(scaled, sr=sr, rng=rng)
    out = (q * scale).reshape(orig_shape).astype(np.float32)
    return out[..., :-pad] if pad else out


def quant_nvfp4(
    x: np.ndarray,
    *,
    block_2d: bool = False,
    sr: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """NVFP4 (`1x16` or `16x16` `UE4M3` block scales + global FP32 tensor scale).

    Global scale: `S_global = max(global_amax / (6.0 * 448.0), 1e-12)`.
    Block scale: `s_b = UE4M3_RTNE(block_amax / (6.0 * S_global))`, `s_eff = s_b * S_global`.
    When `block_2d=True`, `x` must be 2D `[R, C]` and block absmax is taken over `16x16`
    tiles, guaranteeing exact transpose invariance `quant(W).T == quant(W.T)` under RTNE.
    """
    f32 = np.asarray(x, dtype=np.float32)
    global_amax = float(np.max(np.abs(f32))) if f32.size else 0.0
    s_global = np.float32(max(global_amax / (E2M1_MAX * E4M3_MAX), MIN_SCALE))

    if block_2d:
        if f32.ndim != 2:
            raise ValueError(f"block_2d=True requires a 2D array, got shape {f32.shape}")
        padded, pad_r, pad_c = _pad_2d(f32, 16)
        pr_dim, pc_dim = padded.shape
        tiles = padded.reshape(pr_dim // 16, 16, pc_dim // 16, 16)
        tile_amax = np.max(np.abs(tiles), axis=(1, 3), keepdims=True)
        raw_sb = tile_amax / (np.float32(E2M1_MAX) * s_global)
        s_b = ue4m3_decode(ue4m3_encode_rtne(raw_sb))
        s_eff = s_b * s_global
        safe_s_eff = np.where(s_eff > 0.0, s_eff, np.float32(1.0))
        scaled = np.where(s_eff > 0.0, tiles / safe_s_eff, np.float32(0.0))
        q = quant_e2m1(scaled, sr=sr, rng=rng)
        out = (q * s_eff).reshape(pr_dim, pc_dim).astype(np.float32)
        if pad_r:
            out = out[:-pad_r, :]
        if pad_c:
            out = out[:, :-pad_c]
        return out

    padded, pad = _pad_last_dim(f32, 16)
    orig_shape = padded.shape
    blocks = padded.reshape(*orig_shape[:-1], orig_shape[-1] // 16, 16)
    block_amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    raw_sb = block_amax / (np.float32(E2M1_MAX) * s_global)
    s_b = ue4m3_decode(ue4m3_encode_rtne(raw_sb))
    s_eff = s_b * s_global
    safe_s_eff = np.where(s_eff > 0.0, s_eff, np.float32(1.0))
    scaled = np.where(s_eff > 0.0, blocks / safe_s_eff, np.float32(0.0))
    q = quant_e2m1(scaled, sr=sr, rng=rng)
    out = (q * s_eff).reshape(orig_shape).astype(np.float32)
    return out[..., :-pad] if pad else out


# ---------------------------------------------------------------------------
# Metrics & Synthetic Distribution Generators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatmulMetrics:
    scheme: str
    distribution: str
    sqnr_db: float
    cosine: float
    rel_rmse: float
    max_abs_err: float


def compute_error_metrics(
    scheme: str,
    distribution: str,
    ref: np.ndarray,
    cand: np.ndarray,
) -> MatmulMetrics:
    """Compute SQNR (dB), cosine similarity, relative RMSE, and max abs error vs FP64 ref."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    c = np.asarray(cand, dtype=np.float64).ravel()
    diff = c - r
    sig_sq = float(np.dot(r, r))
    err_sq = float(np.dot(diff, diff))
    cand_sq = float(np.dot(c, c))
    sqnr_db = 10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30))
    denom = math.sqrt(max(sig_sq, 1e-30) * max(cand_sq, 1e-30))
    cosine = float(np.dot(r, c) / denom)
    rel_rmse = math.sqrt(max(err_sq, 0.0) / max(sig_sq, 1e-30))
    max_abs_err = float(np.max(np.abs(diff))) if diff.size else 0.0
    return MatmulMetrics(
        scheme=scheme,
        distribution=distribution,
        sqnr_db=sqnr_db,
        cosine=cosine,
        rel_rmse=rel_rmse,
        max_abs_err=max_abs_err,
    )


def make_matmul_inputs(
    m: int,
    k: int,
    n: int,
    *,
    distribution: Literal["gaussian", "outlier"],
    seed: int = 42,
    outlier_frac: float = 0.02,
    outlier_min: float = 15.0,
    outlier_max: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `(A [M, K], W [N, K])` operands for `C = A @ W.T`."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((n, k), dtype=np.float32)
    if distribution == "outlier":
        n_out = max(1, math.ceil(outlier_frac * k))
        outlier_cols = rng.choice(k, size=n_out, replace=False)
        spikes = rng.uniform(outlier_min, outlier_max, size=n_out).astype(np.float32)
        a[:, outlier_cols] *= spikes[None, :]
    elif distribution != "gaussian":
        raise ValueError(f"Unknown distribution: {distribution!r}")
    return a, w


def eval_matmul_scheme(
    a: np.ndarray,
    w: np.ndarray,
    *,
    scheme: str,
    q16: np.ndarray,
    sr_seed: int = 2025,
    mxfp4_scale_rule: ScaleRule = "ocp_floor",
) -> np.ndarray:
    """Simulate `A @ W.T` in the specified precision scheme, returning FP32 output."""
    rng_a = np.random.default_rng(sr_seed)
    rng_w = np.random.default_rng(sr_seed + 1)

    if scheme == "BF16":
        aq = bf16_round_f32(a)
        wq = bf16_round_f32(w)
    elif scheme == "FP8 E4M3":
        aq = quant_fp8_e4m3_tensor(a)
        wq = quant_fp8_e4m3_tensor(w)
    elif scheme == "FP8 1x128":
        aq = quant_fp8_e4m3_block128(a)
        wq = quant_fp8_e4m3_block128(w)
    elif scheme == "BlockFP4":
        aq = quant_blockfp4(a)
        wq = quant_blockfp4(w)
    elif scheme == "MXFP4":
        aq = quant_mxfp4(a, scale_rule=mxfp4_scale_rule)
        wq = quant_mxfp4(w, scale_rule=mxfp4_scale_rule)
    elif scheme == "MXFP4 + RHT":
        aq = quant_mxfp4(apply_rht_last_dim(a, q16), scale_rule=mxfp4_scale_rule)
        wq = quant_mxfp4(apply_rht_last_dim(w, q16), scale_rule=mxfp4_scale_rule)
    elif scheme == "NVFP4":
        aq = quant_nvfp4(a)
        wq = quant_nvfp4(w)
    elif scheme == "NVFP4 + RHT":
        aq = quant_nvfp4(apply_rht_last_dim(a, q16))
        wq = quant_nvfp4(apply_rht_last_dim(w, q16))
    elif scheme == "NVFP4 + 2D-W + RHT + SR":
        aq = quant_nvfp4(apply_rht_last_dim(a, q16), block_2d=False, sr=True, rng=rng_a)
        wq = quant_nvfp4(apply_rht_last_dim(w, q16), block_2d=True, sr=True, rng=rng_w)
    else:
        raise ValueError(f"Unknown scheme: {scheme!r}")

    return (aq.astype(np.float32) @ wq.astype(np.float32).T).astype(np.float32)


SQNR_SCHEMES: tuple[str, ...] = (
    "BF16",
    "FP8 E4M3",
    "FP8 1x128",
    "BlockFP4",
    "MXFP4",
    "MXFP4 + RHT",
    "NVFP4",
    "NVFP4 + RHT",
    "NVFP4 + 2D-W + RHT + SR",
)


# ---------------------------------------------------------------------------
# Mode: self-test (Pure NumPy, Zero PyTorch)
# ---------------------------------------------------------------------------


def mode_self_test() -> None:
    checks: dict[str, Any] = {}

    # 1. E2M1 full 16-code round-trip + signed zero.
    all_codes = np.arange(16, dtype=np.uint8)
    decoded_all = e2m1_decode_codes(all_codes)
    reencoded_all = e2m1_encode_codes(decoded_all)
    if not np.array_equal(all_codes, reencoded_all):
        raise AssertionError(f"E2M1 16-code round-trip mismatch: {all_codes} != {reencoded_all}")
    if np.signbit(decoded_all[0]) or not np.signbit(decoded_all[8]):
        raise AssertionError("E2M1 signed zero signbit check failed")

    # E2M1 RTNE edge cases: exact midpoints (ties-to-even), just-above midpoints, saturation.
    rtne_cases = [
        (0.0, 0.0),
        (0.25, 0.0),
        (0.2501, 0.5),
        (0.75, 1.0),
        (0.7501, 1.0),
        (1.25, 1.0),
        (1.2501, 1.5),
        (1.75, 2.0),
        (2.5, 2.0),
        (2.5001, 3.0),
        (3.5, 4.0),
        (3.5001, 4.0),
        (5.0, 4.0),
        (5.0001, 6.0),
        (6.0, 6.0),
        (100.0, 6.0),
        (float("inf"), 6.0),
        (-0.25, -0.0),
        (-0.75, -1.0),
        (-1.25, -1.0),
        (-1.75, -2.0),
        (-2.5, -2.0),
        (-3.5, -4.0),
        (-5.0, -4.0),
        (-5.0001, -6.0),
        (-100.0, -6.0),
        (float("-inf"), -6.0),
    ]
    inp = np.array([c[0] for c in rtne_cases], dtype=np.float32)
    exp = np.array([c[1] for c in rtne_cases], dtype=np.float32)
    got = quant_e2m1(inp, sr=False)
    if not (np.array_equal(got, exp) and np.array_equal(np.signbit(got), np.signbit(exp))):
        raise AssertionError(f"E2M1 RTNE edge case mismatch:\n  inp={inp}\n  exp={exp}\n  got={got}")
    nan_code = e2m1_encode_codes(np.array([float("nan")], dtype=np.float32))
    if nan_code[0] & 0x7 != 0:
        raise AssertionError(f"Expected NaN to map to zero magnitude, got code {nan_code[0]}")
    checks["e2m1_rtne"] = "pass"

    # 2. UE8M0 encode/decode round-trip (all 255 finite codes 0..254 + NaN sentinel 255).
    ue8_codes = np.arange(UE8M0_MAX_FINITE_CODE + 1, dtype=np.uint8)
    ue8_vals = ue8m0_decode(ue8_codes)
    if not np.all(np.isfinite(ue8_vals) & (ue8_vals > 0.0)):
        raise AssertionError("UE8M0 finite codes must decode to positive finite FP32")
    if not (
        np.array_equal(ue8m0_encode_floor(ue8_vals), ue8_codes)
        and np.array_equal(ue8m0_encode_ceil(ue8_vals), ue8_codes)
    ):
        raise AssertionError("UE8M0 round-trip mismatch across codes 0..254")
    if not np.isnan(ue8m0_decode(np.array([0xFF], dtype=np.uint8))[0]):
        raise AssertionError("UE8M0 code 0xFF must decode to NaN")
    # Check both MXFP4 shared-exponent rules explicitly.
    if float(ue8m0_decode(mxfp4_scale_from_amax(np.array([6.0]), "ocp_floor"))[0]) != 1.0:
        raise AssertionError("MXFP4 ocp_floor scale(6.0) != 1.0")
    if float(ue8m0_decode(mxfp4_scale_from_amax(np.array([7.0]), "ocp_floor"))[0]) != 1.0:
        raise AssertionError("MXFP4 ocp_floor scale(7.0) != 1.0")
    if float(ue8m0_decode(mxfp4_scale_from_amax(np.array([8.0]), "ocp_floor"))[0]) != 2.0:
        raise AssertionError("MXFP4 ocp_floor scale(8.0) != 2.0")
    if float(ue8m0_decode(mxfp4_scale_from_amax(np.array([6.0]), "ceil_div6"))[0]) != 1.0:
        raise AssertionError("MXFP4 ceil_div6 scale(6.0) != 1.0")
    if float(ue8m0_decode(mxfp4_scale_from_amax(np.array([7.0]), "ceil_div6"))[0]) != 2.0:
        raise AssertionError("MXFP4 ceil_div6 scale(7.0) != 2.0")
    if int(mxfp4_scale_from_amax(np.array([0.0]), "ocp_floor")[0]) != 0:
        raise AssertionError("MXFP4 scale code for amax=0.0 must be 0")
    checks["ue8m0_roundtrip"] = "pass"

    # 3. UE4M3 encode/decode round-trip (all 127 finite codes 0..126 + NaN sentinel 127 + ties).
    ue4_codes = np.arange(UE4M3_MAX_FINITE_CODE + 1, dtype=np.uint8)
    ue4_vals = ue4m3_decode(ue4_codes)
    if float(ue4_vals[0]) != 0.0 or float(ue4_vals[-1]) != E4M3_MAX:
        raise AssertionError(f"UE4M3 endpoints wrong: {ue4_vals[0]}, {ue4_vals[-1]}")
    if not np.all(np.diff(ue4_vals) > 0.0):
        raise AssertionError("UE4M3 table must be strictly increasing")
    if not np.array_equal(ue4m3_encode_rtne(ue4_vals), ue4_codes):
        raise AssertionError("UE4M3 encode/decode round-trip failed")
    ue4_tie_codes = ue4m3_encode_rtne(UE4M3_MIDPOINTS)
    expected_tie_codes = np.array(
        [i if (i % 2 == 0) else i + 1 for i in range(len(UE4M3_MIDPOINTS))],
        dtype=np.uint8,
    )
    if not np.array_equal(ue4_tie_codes, expected_tie_codes):
        raise AssertionError("UE4M3 midpoint RTNE ties-to-even check failed")
    if not np.isnan(ue4m3_decode(np.array([0x7F], dtype=np.uint8))[0]):
        raise AssertionError("UE4M3 code 0x7F must decode to NaN")
    if int(ue4m3_encode_rtne(np.array([1000.0], dtype=np.float32))[0]) != UE4M3_MAX_FINITE_CODE:
        raise AssertionError("UE4M3 saturation above 448.0 failed")
    checks["ue4m3_roundtrip"] = "pass"

    # 4. RHT orthogonality and matmul invariance.
    q16 = make_rht_matrix_16(seed=1337)
    ortho_err = float(np.max(np.abs(q16 @ q16.T - np.eye(16, dtype=np.float32))))
    if ortho_err >= 1e-6:
        raise AssertionError(f"RHT orthogonality error {ortho_err:.3e} >= 1e-6")
    rng = np.random.default_rng(7)
    a_small = (rng.standard_normal((64, 128), dtype=np.float32) * 0.25).astype(np.float32)
    b_small = (rng.standard_normal((64, 128), dtype=np.float32) * 0.25).astype(np.float32)
    ref_mm = a_small @ b_small.T
    rot_mm = apply_rht_last_dim(a_small, q16) @ apply_rht_last_dim(b_small, q16).T
    mm_inv_err = float(np.max(np.abs(rot_mm - ref_mm)))
    if mm_inv_err >= 1e-5:
        raise AssertionError(f"RHT matmul invariance error {mm_inv_err:.3e} >= 1e-5")
    checks["rht_ortho_max_err"] = ortho_err
    checks["rht_matmul_max_err"] = mm_inv_err

    # 5. 2D 16x16 NVFP4 weight transpose invariance (both aligned and unaligned shapes).
    for shape in ((64, 128), (53, 71)):
        w_test = rng.standard_normal(shape, dtype=np.float32)
        q_w = quant_nvfp4(w_test, block_2d=True, sr=False)
        q_wt_t = quant_nvfp4(w_test.T, block_2d=True, sr=False).T
        if not np.array_equal(q_w, q_wt_t):
            max_d = float(np.max(np.abs(q_w - q_wt_t)))
            raise AssertionError(f"2D NVFP4 transpose invariance failed for {shape}: max_diff={max_d}")
    # Also verify all-zero blocks never yield NaN for any FP4 format.
    zeros = np.zeros((32, 64), dtype=np.float32)
    for name, arr in (
        ("blockfp4", quant_blockfp4(zeros)),
        ("mxfp4", quant_mxfp4(zeros)),
        ("nvfp4_1d", quant_nvfp4(zeros, block_2d=False)),
        ("nvfp4_2d", quant_nvfp4(zeros, block_2d=True)),
    ):
        if not (np.all(np.isfinite(arr)) and np.all(arr == 0.0)):
            raise AssertionError(f"All-zero handling failed for {name}")
    checks["nvfp4_2d_transpose_invariance"] = "pass"

    # 6. Stochastic rounding unbiasedness over 256 trials on small sub-grid gradients.
    n_trials = 256
    sr_rng = np.random.default_rng(1234)
    small_grads = sr_rng.uniform(-0.24, 0.24, size=2048).astype(np.float32)
    # Every value has |x| < 0.25, so RTNE maps 100% of elements to 0.0.
    rtne_bias = float(np.mean(np.abs(quant_e2m1(small_grads, sr=False) - small_grads)))
    sr_accum = np.zeros_like(small_grads, dtype=np.float64)
    for _ in range(n_trials):
        sr_accum += quant_e2m1(small_grads, sr=True, rng=sr_rng)
    sr_mean = sr_accum / float(n_trials)
    sr_bias = float(np.mean(np.abs(sr_mean - small_grads)))
    bias_reduction = rtne_bias / max(sr_bias, 1e-12)
    if bias_reduction <= 10.0:
        raise AssertionError(
            f"SR bias reduction {bias_reduction:.2f}x <= 10x (rtne={rtne_bias:.5f}, sr={sr_bias:.5f})"
        )
    # Verify SR unbiasedness inside scaled NVFP4 blocks (anchor=6.0 gives s_eff=1.0).
    scaled_blocks = np.full((64, 16), 0.12, dtype=np.float32)
    scaled_blocks[:, 0] = 6.0
    rtne_scaled_err = float(abs(float(np.mean(quant_nvfp4(scaled_blocks, sr=False)[:, 1:])) - 0.12))
    sr_scaled_sum = 0.0
    for _ in range(n_trials):
        sr_scaled_sum += float(np.mean(quant_nvfp4(scaled_blocks, sr=True, rng=sr_rng)[:, 1:]))
    sr_scaled_err = abs(sr_scaled_sum / float(n_trials) - 0.12)
    if rtne_scaled_err / max(sr_scaled_err, 1e-12) <= 10.0:
        raise AssertionError(
            f"NVFP4 SR bias reduction failed: rtne_err={rtne_scaled_err:.5f}, sr_err={sr_scaled_err:.5f}"
        )
    checks["nvfp4_sr_bias_reduction_x"] = round(rtne_scaled_err / max(sr_scaled_err, 1e-12), 2)
    checks["sr_bias_rtne"] = round(rtne_bias, 6)
    checks["sr_bias_256_trials"] = round(sr_bias, 6)
    checks["sr_bias_reduction_x"] = round(bias_reduction, 2)

    # 7. Matmul SQNR & cosine similarity checks (Gaussian + Heavy-Tailed Outlier).
    a_g, w_g = make_matmul_inputs(512, 1024, 512, distribution="gaussian", seed=42)
    ref_g = a_g.astype(np.float64) @ w_g.astype(np.float64).T
    gauss_results: dict[str, dict[str, float]] = {}
    for scheme in ("BlockFP4", "MXFP4", "NVFP4", "NVFP4 + RHT"):
        out = eval_matmul_scheme(a_g, w_g, scheme=scheme, q16=q16)
        met = compute_error_metrics(scheme, "gaussian", ref_g, out)
        gauss_results[scheme] = {
            "sqnr_db": round(met.sqnr_db, 3),
            "cosine": round(met.cosine, 5),
        }
        if met.cosine <= 0.985:
            raise AssertionError(f"Gaussian {scheme} cosine {met.cosine:.5f} <= 0.985")

    a_o, w_o = make_matmul_inputs(512, 1024, 512, distribution="outlier", seed=42)
    ref_o = a_o.astype(np.float64) @ w_o.astype(np.float64).T
    m_mx = compute_error_metrics("MXFP4", "outlier", ref_o, eval_matmul_scheme(a_o, w_o, scheme="MXFP4", q16=q16))
    m_mx_rht = compute_error_metrics(
        "MXFP4 + RHT", "outlier", ref_o, eval_matmul_scheme(a_o, w_o, scheme="MXFP4 + RHT", q16=q16)
    )
    m_nv = compute_error_metrics("NVFP4", "outlier", ref_o, eval_matmul_scheme(a_o, w_o, scheme="NVFP4", q16=q16))
    m_nv_rht = compute_error_metrics(
        "NVFP4 + RHT", "outlier", ref_o, eval_matmul_scheme(a_o, w_o, scheme="NVFP4 + RHT", q16=q16)
    )
    # Single-operand A quantization gain (no W noise dilution): MXFP4+RHT gains > +3.0 dB.
    a_mx = compute_error_metrics("MXFP4", "outlier_a", a_o, quant_mxfp4(a_o))
    a_mx_rht = compute_error_metrics(
        "MXFP4 + RHT",
        "outlier_a",
        a_o,
        apply_rht_last_dim(quant_mxfp4(apply_rht_last_dim(a_o, q16)), q16.T),
    )
    a_mx_gain_db = a_mx_rht.sqnr_db - a_mx.sqnr_db
    # Persistent massive-activation matmul (2% channels = 20.0): MXFP4+RHT gains > +3.0 dB.
    a_mass = rng.standard_normal((512, 1024), dtype=np.float32)
    w_mass = rng.standard_normal((512, 1024), dtype=np.float32)
    mass_cols = rng.choice(1024, size=math.ceil(0.02 * 1024), replace=False)
    a_mass[:, mass_cols] = 20.0
    ref_mass = a_mass.astype(np.float64) @ w_mass.astype(np.float64).T
    mass_mx = compute_error_metrics(
        "MXFP4", "massive", ref_mass, eval_matmul_scheme(a_mass, w_mass, scheme="MXFP4", q16=q16)
    )
    mass_mx_rht = compute_error_metrics(
        "MXFP4 + RHT",
        "massive",
        ref_mass,
        eval_matmul_scheme(a_mass, w_mass, scheme="MXFP4 + RHT", q16=q16),
    )
    mass_mx_gain_db = mass_mx_rht.sqnr_db - mass_mx.sqnr_db

    mx_gain_db = m_mx_rht.sqnr_db - m_mx.sqnr_db
    nv_gain_db = m_nv_rht.sqnr_db - m_nv.sqnr_db
    if a_mx_gain_db < 3.0:
        raise AssertionError(f"MXFP4 RHT outlier operand-A gain {a_mx_gain_db:.2f} dB < +3.0 dB")
    if mass_mx_gain_db < 3.0:
        raise AssertionError(
            f"MXFP4 RHT massive-activation matmul gain {mass_mx_gain_db:.2f} dB < +3.0 dB"
        )
    if mx_gain_db < 1.5:
        raise AssertionError(f"MXFP4 RHT outlier matmul gain {mx_gain_db:.2f} dB < +1.5 dB")
    if m_nv_rht.cosine <= 0.985:
        raise AssertionError(f"NVFP4 + RHT outlier cosine {m_nv_rht.cosine:.5f} <= 0.985")

    checks["gaussian_matmul"] = gauss_results
    checks["outlier_rht_gain_db"] = {
        "mxfp4_operand_a_base_db": round(a_mx.sqnr_db, 3),
        "mxfp4_operand_a_rht_db": round(a_mx_rht.sqnr_db, 3),
        "mxfp4_operand_a_gain_db": round(a_mx_gain_db, 3),
        "mxfp4_massive_act_matmul_base_db": round(mass_mx.sqnr_db, 3),
        "mxfp4_massive_act_matmul_rht_db": round(mass_mx_rht.sqnr_db, 3),
        "mxfp4_massive_act_matmul_gain_db": round(mass_mx_gain_db, 3),
        "mxfp4_matmul_base_db": round(m_mx.sqnr_db, 3),
        "mxfp4_matmul_rht_db": round(m_mx_rht.sqnr_db, 3),
        "mxfp4_matmul_gain_db": round(mx_gain_db, 3),
        "mxfp4_matmul_max_err_base": round(m_mx.max_abs_err, 3),
        "mxfp4_matmul_max_err_rht": round(m_mx_rht.max_abs_err, 3),
        "nvfp4_matmul_base_db": round(m_nv.sqnr_db, 3),
        "nvfp4_matmul_rht_db": round(m_nv_rht.sqnr_db, 3),
        "nvfp4_matmul_gain_db": round(nv_gain_db, 3),
        "nvfp4_rht_note": (
            "1x16 UE4M3 already maps an isolated single-channel spike near exact 6.0*s_eff; "
            "RHT smears it across 16 positions (preventing UE8M0 power-of-2 bias on MXFP4 "
            "and 2D 16x16 tile poisoning on weights)."
        ),
    }

    report = {
        "mode": "self-test",
        "status": "ok",
        "torch_imported": "torch" in sys.modules,
        "checks": checks,
    }
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# Mode: sqnr-report (Pure NumPy, Zero PyTorch)
# ---------------------------------------------------------------------------


def _format_markdown_table(rows: list[MatmulMetrics]) -> str:
    header = (
        "| Distribution | Scheme | SQNR (dB) | Cosine | Rel RMSE | Max Abs Err |"
    )
    sep = "| :--- | :--- | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for m in rows:
        lines.append(
            f"| {m.distribution} | {m.scheme} | {m.sqnr_db:.2f} | {m.cosine:.5f} | "
            f"{m.rel_rmse:.4f} | {m.max_abs_err:.3f} |"
        )
    return "\n".join(lines)


def mode_sqnr_report(args: argparse.Namespace) -> None:
    q16 = make_rht_matrix_16(seed=args.rht_seed)
    all_rows: list[MatmulMetrics] = []
    by_dist: dict[str, dict[str, dict[str, float]]] = {}

    for dist in ("gaussian", "outlier"):
        a, w = make_matmul_inputs(
            args.m,
            args.k,
            args.n,
            distribution=dist,
            seed=args.seed,
            outlier_frac=0.02,
            outlier_min=15.0,
            outlier_max=25.0,
        )
        ref = a.astype(np.float64) @ w.astype(np.float64).T
        dist_dict: dict[str, dict[str, float]] = {}
        for scheme in SQNR_SCHEMES:
            cand = eval_matmul_scheme(
                a,
                w,
                scheme=scheme,
                q16=q16,
                sr_seed=args.seed + 100,
                mxfp4_scale_rule=args.mxfp4_scale_rule,
            )
            met = compute_error_metrics(scheme, dist, ref, cand)
            all_rows.append(met)
            dist_dict[scheme] = {
                "sqnr_db": round(met.sqnr_db, 4),
                "cosine": round(met.cosine, 6),
                "rel_rmse": round(met.rel_rmse, 6),
                "max_abs_err": round(met.max_abs_err, 5),
            }
        by_dist[dist] = dist_dict

    print(
        f"### FP4 / FP8 Matmul SQNR Report (`{args.m} x {args.k} @ {args.k} x {args.n}`, "
        f"`mxfp4_scale_rule={args.mxfp4_scale_rule}`, `outlier=2% @ 15x-25x`)\n"
    )
    print(_format_markdown_table(all_rows))
    print()

    a_out, _ = make_matmul_inputs(
        args.m,
        args.k,
        args.n,
        distribution="outlier",
        seed=args.seed,
        outlier_frac=0.02,
        outlier_min=15.0,
        outlier_max=25.0,
    )
    a_mx_base = compute_error_metrics(
        "MXFP4",
        "outlier_a",
        a_out,
        quant_mxfp4(a_out, scale_rule=args.mxfp4_scale_rule),
    )
    a_mx_rht = compute_error_metrics(
        "MXFP4 + RHT",
        "outlier_a",
        a_out,
        apply_rht_last_dim(
            quant_mxfp4(apply_rht_last_dim(a_out, q16), scale_rule=args.mxfp4_scale_rule),
            q16.T,
        ),
    )
    a_nv_base = compute_error_metrics("NVFP4", "outlier_a", a_out, quant_nvfp4(a_out))
    a_nv_rht = compute_error_metrics(
        "NVFP4 + RHT",
        "outlier_a",
        a_out,
        apply_rht_last_dim(quant_nvfp4(apply_rht_last_dim(a_out, q16)), q16.T),
    )

    summary = {
        "mode": "sqnr-report",
        "shape": {"m": args.m, "k": args.k, "n": args.n},
        "seed": args.seed,
        "rht_seed": args.rht_seed,
        "mxfp4_scale_rule": args.mxfp4_scale_rule,
        "outlier_spec": {"channel_frac": 0.02, "scale_min": 15.0, "scale_max": 25.0},
        "torch_imported": "torch" in sys.modules,
        "outlier_rht_gains_db": {
            "mxfp4_matmul": round(
                by_dist["outlier"]["MXFP4 + RHT"]["sqnr_db"]
                - by_dist["outlier"]["MXFP4"]["sqnr_db"],
                3,
            ),
            "nvfp4_matmul": round(
                by_dist["outlier"]["NVFP4 + RHT"]["sqnr_db"]
                - by_dist["outlier"]["NVFP4"]["sqnr_db"],
                3,
            ),
            "mxfp4_operand_a": round(a_mx_rht.sqnr_db - a_mx_base.sqnr_db, 3),
            "nvfp4_operand_a": round(a_nv_rht.sqnr_db - a_nv_base.sqnr_db, 3),
        },
        "results": [asdict(r) for r in all_rows],
    }
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# Mode: parity-zeller (Lazy PyTorch + Reuses parity_and_bench.py Helpers)
# ---------------------------------------------------------------------------


def _load_parity_module() -> Any:
    """Dynamically load sibling `parity_and_bench.py` without top-level torch import."""
    sibling = Path(__file__).with_name("parity_and_bench.py")
    spec = importlib.util.spec_from_file_location("zeller_parity_and_bench", sibling)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {sibling}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_fp4_pytorch_reference(
    pb: Any,
    cfg: Any,
    raw_arrays: dict[str, np.ndarray],
    *,
    precision: str,
    use_rht: bool,
    use_sr: bool,
    block_2d_w: bool,
    mxfp4_scale_rule: ScaleRule,
    device: str,
    seed: int,
) -> dict[str, float]:
    """Compute simulated-FP4 forward loss & grad_norm using Zeller's exact architecture."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    e2m1_grid_t = torch.tensor(E2M1_POS_GRID, dtype=torch.float32, device=device)
    e2m1_mid_t = torch.tensor(E2M1_MIDPOINTS, dtype=torch.float32, device=device)
    ue4m3_tbl_t = torch.tensor(UE4M3_TABLE, dtype=torch.float32, device=device)
    ue4m3_mid_t = torch.tensor(UE4M3_MIDPOINTS, dtype=torch.float32, device=device)
    q16_t = torch.tensor(make_rht_matrix_16(seed=1337), dtype=torch.float32, device=device)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 777)

    def _torch_rtne_idx(abs_x: torch.Tensor, mid: torch.Tensor) -> torch.Tensor:
        idx = torch.bucketize(abs_x, mid, right=True)
        prev = torch.clamp(idx - 1, min=0)
        is_tie = (idx > 0) & (idx <= mid.numel()) & (abs_x == mid[prev])
        return torch.where(is_tie & ((idx & 1) == 1), idx - 1, idx)

    def _torch_quant_e2m1(x: torch.Tensor, sr_flag: bool) -> torch.Tensor:
        neg = torch.signbit(x)
        abs_x = torch.clamp(torch.nan_to_num(x.abs(), nan=0.0), max=E2M1_MAX)
        if sr_flag:
            lo = torch.clamp(torch.bucketize(abs_x, e2m1_grid_t, right=True) - 1, 0, 6)
            hi = lo + 1
            g_lo = e2m1_grid_t[lo]
            g_hi = e2m1_grid_t[hi]
            prob_hi = (abs_x - g_lo) / (g_hi - g_lo)
            u = torch.rand(abs_x.shape, generator=gen, device=device, dtype=torch.float32)
            idx = torch.where(u < prob_hi, hi, lo)
        else:
            idx = _torch_rtne_idx(abs_x, e2m1_mid_t)
        mag = e2m1_grid_t[idx]
        return torch.where(neg, -mag, mag)

    def _torch_rht_last_dim(x: torch.Tensor) -> torch.Tensor:
        k = x.shape[-1]
        pad = (-k) % 16
        xp = F.pad(x, (0, pad)) if pad else x
        grouped = xp.reshape(*xp.shape[:-1], xp.shape[-1] // 16, 16)
        out = (grouped @ q16_t).reshape(xp.shape)
        return out[..., :-pad] if pad else out

    def _torch_fake_quant_fp4(x: torch.Tensor, *, is_weight: bool, sr_flag: bool) -> torch.Tensor:
        xf = x.float()
        if precision == "blockfp4":
            pad = (-xf.shape[-1]) % 32
            xp = F.pad(xf, (0, pad)) if pad else xf
            blk = xp.reshape(*xp.shape[:-1], xp.shape[-1] // 32, 32)
            scale = torch.clamp(blk.abs().amax(dim=-1, keepdim=True) / E2M1_MAX, min=MIN_SCALE)
            out = (_torch_quant_e2m1(blk / scale, sr_flag) * scale).reshape(xp.shape)
            return out[..., :-pad] if pad else out

        if precision == "mxfp4":
            pad = (-xf.shape[-1]) % 32
            xp = F.pad(xf, (0, pad)) if pad else xf
            blk = xp.reshape(*xp.shape[:-1], xp.shape[-1] // 32, 32)
            amax = blk.abs().amax(dim=-1, keepdim=True)
            pos = amax > 0.0
            safe_amax = torch.where(pos, amax, torch.ones_like(amax))
            if mxfp4_scale_rule == "ocp_floor":
                unbiased = torch.floor(torch.log2(safe_amax)) - 2.0
            else:
                unbiased = torch.ceil(torch.log2(safe_amax / E2M1_MAX))
            codes = torch.clamp(unbiased + float(UE8M0_BIAS), 0.0, float(UE8M0_MAX_FINITE_CODE))
            scale = torch.where(pos, torch.exp2(codes - float(UE8M0_BIAS)), torch.zeros_like(amax))
            safe_scale = torch.where(pos, scale, torch.ones_like(scale))
            scaled = torch.where(pos, blk / safe_scale, torch.zeros_like(blk))
            out = (_torch_quant_e2m1(scaled, sr_flag) * scale).reshape(xp.shape)
            return out[..., :-pad] if pad else out

        if precision == "nvfp4":
            g_amax = float(xf.abs().max().item()) if xf.numel() else 0.0
            s_global = max(g_amax / (E2M1_MAX * E4M3_MAX), MIN_SCALE)
            if is_weight and block_2d_w and xf.ndim == 2:
                r, c = xf.shape
                pr, pc = (-r) % 16, (-c) % 16
                xp = F.pad(xf, (0, pc, 0, pr)) if (pr or pc) else xf
                tiles = xp.reshape(xp.shape[0] // 16, 16, xp.shape[1] // 16, 16)
                t_amax = tiles.abs().amax(dim=(1, 3), keepdim=True)
                raw_sb = torch.clamp(t_amax / (E2M1_MAX * s_global), 0.0, E4M3_MAX)
                s_b = ue4m3_tbl_t[_torch_rtne_idx(raw_sb, ue4m3_mid_t)]
                s_eff = s_b * s_global
                safe_s = torch.where(s_eff > 0.0, s_eff, torch.ones_like(s_eff))
                scaled = torch.where(s_eff > 0.0, tiles / safe_s, torch.zeros_like(tiles))
                out = (_torch_quant_e2m1(scaled, sr_flag) * s_eff).reshape(xp.shape)
                if pr:
                    out = out[:-pr, :]
                if pc:
                    out = out[:, :-pc]
                return out
            pad = (-xf.shape[-1]) % 16
            xp = F.pad(xf, (0, pad)) if pad else xf
            blk = xp.reshape(*xp.shape[:-1], xp.shape[-1] // 16, 16)
            b_amax = blk.abs().amax(dim=-1, keepdim=True)
            raw_sb = torch.clamp(b_amax / (E2M1_MAX * s_global), 0.0, E4M3_MAX)
            s_b = ue4m3_tbl_t[_torch_rtne_idx(raw_sb, ue4m3_mid_t)]
            s_eff = s_b * s_global
            safe_s = torch.where(s_eff > 0.0, s_eff, torch.ones_like(s_eff))
            scaled = torch.where(s_eff > 0.0, blk / safe_s, torch.zeros_like(blk))
            out = (_torch_quant_e2m1(scaled, sr_flag) * s_eff).reshape(xp.shape)
            return out[..., :-pad] if pad else out

        raise ValueError(f"Unsupported FP4 precision: {precision!r}")

    class _FP4LinearFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(x, w)
            x2 = x.reshape(-1, x.shape[-1])
            xr = _torch_rht_last_dim(x2.float()) if use_rht else x2.float()
            wr = _torch_rht_last_dim(w.float()) if use_rht else w.float()
            xq = _torch_fake_quant_fp4(xr, is_weight=False, sr_flag=False)
            wq = _torch_fake_quant_fp4(wr, is_weight=True, sr_flag=False)
            y = (xq @ wq.T).to(x.dtype)
            return y.reshape(*x.shape[:-1], w.shape[0])

        @staticmethod
        def backward(ctx: Any, grad_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x, w = ctx.saved_tensors
            gy2 = grad_y.reshape(-1, grad_y.shape[-1]).float()
            x2 = x.reshape(-1, x.shape[-1]).float()
            wf = w.float()

            # dX = dY @ W (contraction dim = N)
            gy_dx = _torch_rht_last_dim(gy2) if use_rht else gy2
            w_dx = _torch_rht_last_dim(wf.T.contiguous()) if use_rht else wf.T.contiguous()
            gy_dx_q = _torch_fake_quant_fp4(gy_dx, is_weight=False, sr_flag=use_sr)
            w_dx_q = _torch_fake_quant_fp4(w_dx, is_weight=True, sr_flag=use_sr)
            grad_x = (gy_dx_q @ w_dx_q.T).to(x.dtype).reshape(x.shape)

            # dW = dY^T @ X (contraction dim = M)
            gy_dw = _torch_rht_last_dim(gy2.T.contiguous()) if use_rht else gy2.T.contiguous()
            x_dw = _torch_rht_last_dim(x2.T.contiguous()) if use_rht else x2.T.contiguous()
            gy_dw_q = _torch_fake_quant_fp4(gy_dw, is_weight=False, sr_flag=use_sr)
            x_dw_q = _torch_fake_quant_fp4(x_dw, is_weight=False, sr_flag=use_sr)
            grad_w = (gy_dw_q @ x_dw_q.T).to(w.dtype)
            return grad_x, grad_w

    def fp4_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return _FP4LinearFn.apply(x, w)

    use_gqa = pb._detect_sdpa_enable_gqa()
    model = pb._build_zeller_torch_model(
        cfg,
        dtype=torch.bfloat16,
        device=device,
        seq_len=int(raw_arrays["input_ids"].shape[1]),
        use_sdpa_enable_gqa=use_gqa,
    )
    pb._load_bundle_into_model(model, raw_arrays, device)

    # Mirror ZellerModel.forward_loss exactly, substituting FP4 linear projections.
    def _forward_fp4(m: nn.Module, input_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        bsz, t_len = input_ids.shape
        h = F.embedding(input_ids.long(), m.w_emb)
        cos, sin = m._get_rope(t_len, h.device)
        q_dim = m.cfg.q_dim()
        kv_dim = m.cfg.kv_dim()
        nh = m.cfg.n_heads
        nkv = m.cfg.n_kv_heads
        dh = m.cfg.head_dim

        for phys_idx in m.schedule:
            layer = m.layers[phys_idx]
            xnorm = m._rmsnorm(h, layer.attn_norm, m.cfg.rms_eps)
            qkv = fp4_linear(xnorm, layer.wqkv)
            q_raw = qkv[..., :q_dim].view(bsz, t_len, nh, dh)
            k_raw = qkv[..., q_dim : q_dim + kv_dim].view(bsz, t_len, nkv, dh)
            v_raw = qkv[..., q_dim + kv_dim :].view(bsz, t_len, nkv, dh)

            q = m._apply_rope_half_split(q_raw, cos, sin).transpose(1, 2)
            k = m._apply_rope_half_split(k_raw, cos, sin).transpose(1, 2)
            v = v_raw.transpose(1, 2)
            if m.has_gqa:
                if m.use_sdpa_enable_gqa:
                    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                else:
                    attn = F.scaled_dot_product_attention(
                        q,
                        k.repeat_interleave(m.gqa_repeat, dim=1),
                        v.repeat_interleave(m.gqa_repeat, dim=1),
                        is_causal=True,
                    )
            else:
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)

            attn_out = attn.transpose(1, 2).reshape(bsz, t_len, q_dim)
            h_mid = m._add_fp32_accum(h, fp4_linear(attn_out, layer.wo))

            mnorm = m._rmsnorm(h_mid, layer.mlp_norm, m.cfg.rms_eps)
            gu = fp4_linear(mnorm, layer.w_gu)
            ffn_act = m._soft_swiglu(gu, m.cfg.use_soft_swiglu)
            h = m._add_fp32_accum(h_mid, fp4_linear(ffn_act, layer.w_down))

        h_final = m._rmsnorm(h, m.w_final_norm, m.cfg.rms_eps)
        logits = F.linear(h_final, m.w_head).float()
        if m.cfg.logit_softcap > 0.0:
            sc = m.cfg.logit_softcap
            logits = sc * torch.tanh(logits / sc)
        return F.cross_entropy(
            logits.reshape(-1, m.cfg.vocab_size),
            target_ids.reshape(-1).long(),
            reduction="mean",
        )

    input_ids = torch.from_numpy(
        np.ascontiguousarray(raw_arrays["input_ids"], dtype="<u4").astype(np.int64)
    ).to(device=device)
    target_ids = torch.from_numpy(
        np.ascontiguousarray(raw_arrays["target_ids"], dtype="<u4").astype(np.int64)
    ).to(device=device)

    w0_l2_sq_before = float(torch.sum(model.layers[0].wqkv.detach().float().pow(2)).item())
    model.zero_grad(set_to_none=True)
    loss = _forward_fp4(model, input_ids, target_ids)
    loss_val = float(loss.detach().float().item())
    loss.backward()
    grad_norm = pb._global_grad_norm_f32(model)

    return {
        "loss": loss_val,
        "grad_norm": grad_norm,
        "w0_l2_sq_before": w0_l2_sq_before,
    }


def mode_parity_zeller(args: argparse.Namespace) -> None:
    pb = _load_parity_module()
    pb._require_torch()
    import torch

    cfg = pb.ModelConfig.from_preset(args.preset)
    out_path = Path(args.out)
    device = pb._resolve_device(args.device)
    use_rht = bool(args.rht)
    use_sr = bool(args.sr)
    block_2d_w = bool(args.block_2d_w)

    st_tensors, raw_arrays = pb.generate_parity_bundle(cfg, args.batch, args.seq, args.seed)
    pb.save_safetensors(
        out_path,
        st_tensors,
        metadata={
            "preset": cfg.name,
            "batch": str(args.batch),
            "seq": str(args.seq),
            "seed": str(args.seed),
            "precision": args.precision,
            "rht": str(args.rht),
            "sr": str(args.sr),
            "block_2d_w": str(args.block_2d_w),
        },
    )
    st_info = pb._verify_safetensors_against_config(out_path, cfg, args.batch, args.seq, raw_arrays)

    bf16_ref = pb._run_reference_eval(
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
        use_sdpa_enable_gqa=pb._detect_sdpa_enable_gqa(),
    )
    fp4_ref = _run_fp4_pytorch_reference(
        pb,
        cfg,
        raw_arrays,
        precision=args.precision,
        use_rht=use_rht,
        use_sr=use_sr,
        block_2d_w=block_2d_w,
        mxfp4_scale_rule=args.mxfp4_scale_rule,
        device=device,
        seed=args.seed,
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
            args.precision,
            "--rht",
            str(args.rht),
            "--sr",
            str(args.sr),
        ]
        if block_2d_w:
            cmd.extend(["--block-2d-w", "1"])
        if args.lr != 3e-4:
            cmd.extend(["--lr", str(args.lr)])
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        zeller_out = pb._parse_last_json_line(proc.stdout)

        z_loss = float(zeller_out["loss"])
        z_gn = float(zeller_out["grad_norm"])
        loss_finite_pos = math.isfinite(z_loss) and z_loss > 0.0
        gn_finite_pos = math.isfinite(z_gn) and z_gn > 0.0
        loss_abs_diff = abs(z_loss - fp4_ref["loss"])
        gn_rel_diff = abs(z_gn - fp4_ref["grad_norm"]) / max(abs(fp4_ref["grad_norm"]), 1e-8)

        parity_checks = {
            "loss_finite_positive": loss_finite_pos,
            "grad_norm_finite_positive": gn_finite_pos,
            "loss_abs_diff_vs_fp4_ref": loss_abs_diff,
            "loss_tol": args.loss_tol,
            "loss_pass": loss_finite_pos and (loss_abs_diff < args.loss_tol),
            "grad_norm_rel_diff_vs_fp4_ref": gn_rel_diff,
            "grad_norm_rel_tol": args.grad_norm_tol,
            "grad_norm_pass": gn_finite_pos and (gn_rel_diff < args.grad_norm_tol),
        }

    report: dict[str, Any] = {
        "mode": "parity-zeller",
        "preset": cfg.name,
        "batch": args.batch,
        "seq": args.seq,
        "seed": args.seed,
        "device": device,
        "precision": args.precision,
        "rht": args.rht,
        "sr": args.sr,
        "block_2d_w": args.block_2d_w,
        "mxfp4_scale_rule": args.mxfp4_scale_rule,
        "out": str(out_path),
        "safetensors": st_info,
        "bf16_ref": bf16_ref,
        "fp4_ref": fp4_ref,
    }
    if zeller_out is not None:
        report["zeller"] = zeller_out
    if parity_checks is not None:
        report["parity_checks"] = parity_checks

    print(json.dumps(report, indent=2))

    if parity_checks is not None:
        if not parity_checks["loss_pass"]:
            raise AssertionError(
                f"Zeller FP4 loss parity failed: zeller={zeller_out['loss']}, "
                f"ref={fp4_ref['loss']}, |diff|={parity_checks['loss_abs_diff_vs_fp4_ref']:.6e}, "
                f"tol={args.loss_tol:.6e}"
            )
        if not parity_checks["grad_norm_pass"]:
            raise AssertionError(
                f"Zeller FP4 grad_norm parity failed: zeller={zeller_out['grad_norm']}, "
                f"ref={fp4_ref['grad_norm']}, "
                f"rel_diff={parity_checks['grad_norm_rel_diff_vs_fp4_ref']:.6e}, "
                f"tol={args.grad_norm_tol:.6e}"
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BlockFP4 / MXFP4 / NVFP4 reference, SQNR report, and Zeller parity verifier."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["self-test", "sqnr-report", "parity-zeller"],
        help="Execution mode.",
    )
    parser.add_argument("--preset", default="tiny_parity", help="Zeller ModelConfig preset name.")
    parser.add_argument("--batch", type=int, default=2, help="Micro-batch size (parity-zeller).")
    parser.add_argument("--seq", type=int, default=64, help="Sequence length (parity-zeller).")
    parser.add_argument(
        "--precision",
        default="nvfp4",
        choices=["blockfp4", "mxfp4", "nvfp4"],
        help="FP4 format for parity-zeller.",
    )
    parser.add_argument(
        "--rht",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable 16x16 Random Hadamard Transform (0 or 1).",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable Stochastic Rounding in backward/gradients (0 or 1).",
    )
    parser.add_argument(
        "--block-2d-w",
        type=int,
        default=0,
        choices=[0, 1],
        help="Use 2D 16x16 weight block scaling for NVFP4 in parity-zeller (0 or 1).",
    )
    parser.add_argument(
        "--mxfp4-scale-rule",
        default="ocp_floor",
        choices=["ocp_floor", "ceil_div6"],
        help="UE8M0 shared-exponent rule for MXFP4.",
    )
    parser.add_argument(
        "--zeller-bin",
        default=None,
        help="Path to compiled `zeller` binary for live FP4 parity verification.",
    )
    parser.add_argument(
        "--out",
        default=str(Path(tempfile.gettempdir()) / "zeller_fp4_parity.safetensors"),
        help="Output `.safetensors` path (parity-zeller mode).",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate.")
    parser.add_argument("--loss-tol", type=float, default=5e-2, help="Abs loss parity tolerance.")
    parser.add_argument(
        "--grad-norm-tol",
        type=float,
        default=1.5e-1,
        help="Rel grad_norm parity tolerance.",
    )
    parser.add_argument("--m", type=int, default=512, help="M dimension for sqnr-report.")
    parser.add_argument("--k", type=int, default=1024, help="K dimension for sqnr-report.")
    parser.add_argument("--n", type=int, default=512, help="N dimension for sqnr-report.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--rht-seed", type=int, default=1337, help="Deterministic RHT sign seed.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="PyTorch device override for parity-zeller.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    elif args.mode == "sqnr-report":
        mode_sqnr_report(args)
    elif args.mode == "parity-zeller":
        mode_parity_zeller(args)
    else:  # pragma: no cover
        raise ValueError(f"Unhandled mode: {args.mode}")


if __name__ == "__main__":
    main()

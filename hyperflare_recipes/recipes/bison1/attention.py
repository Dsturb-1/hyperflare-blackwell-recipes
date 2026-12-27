# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block-bidirectional PrefixLM full-attention helpers for Baselabs Bison-1.

Sliding-window layers (50/60) reuse standard causal Gemma 4 attention unchanged.
Full-attention layers (10/60: indices 5, 11, ..., 59) apply the trained PrefixLM
block-bidirectional mask driven strictly by Helios's generic atomic prefill-span
boundary input (`span_right`, from `PREFILL_SPAN_RIGHT`).

Mathematical equivalence:
For a two-block prompt with prefix `[0, p)` and suffix `[p, N)` passed as atomic
spans `[0..p, p..N]`:
  - Token `i in [0, p)` has `span_right[i] = p - 1 - i` -> `i + span_right[i] = p - 1`
    so `allow(i, j)` is `j <= p - 1` (bidirectional within `[0, p)`).
  - Token `i in [p, N)` has `span_right[i] = N - 1 - i` -> `i + span_right[i] = N - 1`
    so `allow(i, j)` is `j <= N - 1` (causal to `[0, p)` and bidirectional within `[p, N)`).
  - Warm prefix-cache reuse: when `[0, p)` is already cached and only `[p, N)` is
    prefilled, `positions = [p, ..., N-1]` and `span_right = [N-1-p, ..., 0]`, giving
    the exact same `j <= N - 1` visibility over cached `[0, p)` + new `[p, N)`.
  - Outside any span (`span_right[i] == 0`), `j <= positions[i]` is standard causal.
"""

from __future__ import annotations


def validate_prefill_spans(positions, span_right, total_kv_len: int) -> None:
    """Fail closed if span boundary metadata is missing or violates sequence bounds."""
    if span_right is None:
        raise ValueError(
            "Bison-1 full-attention prefill requires generic span_right boundary input "
            "(refusing silent causal degradation)"
        )
    if positions.ndim != 1 or span_right.ndim != 1 or positions.shape != span_right.shape:
        raise ValueError(
            f"positions {tuple(positions.shape)} and span_right {tuple(span_right.shape)} "
            "must be matching 1-D tensors"
        )
    if int(total_kv_len) <= 0:
        raise ValueError(f"total_kv_len must be positive, got {total_kv_len}")
    if positions.numel() > 0:
        if bool((span_right < 0).any()):
            raise ValueError("span_right must be nonnegative for all tokens")
        max_visible = positions.to(span_right.dtype) + span_right
        if bool((max_visible >= total_kv_len).any()):
            raise ValueError(
                f"span_right extends past total_kv_len={total_kv_len} "
                f"(max visible index={int(max_visible.max())})"
            )


def build_block_bidirectional_mask(positions, span_right, total_kv_len: int):
    """Build boolean attention mask `[q_len, total_kv_len]` (`True` = attend).

    Uses pure PyTorch tensor ops (no custom CUDA/PTX/Triton kernels) so the logic
    stays inside the recipe and Helios remains PrefixLM-agnostic.
    """
    import torch

    validate_prefill_spans(positions, span_right, total_kv_len)
    key_positions = torch.arange(total_kv_len, device=positions.device, dtype=positions.dtype)
    max_visible = positions + span_right.to(positions.dtype)
    return key_positions.unsqueeze(0) <= max_visible.unsqueeze(1)


def block_bidirectional_sdpa(
    query,
    key,
    value,
    *,
    positions,
    span_right,
    scale: float = 1.0,
):
    """Compute exact block-bidirectional GQA full-attention using PyTorch SDPA.

    Args:
        query: `[q_len, num_q_heads, head_dim]`
        key: `[kv_len, num_kv_heads, head_dim]` (cached prefix + current chunk)
        value: `[kv_len, num_kv_heads, head_dim]` (for Bison-1 full layers `value` comes from `k_proj` with `attention_k_eq_v=True`)
        positions: `[q_len]` absolute token positions
        span_right: `[q_len]` distance to end of enclosing atomic prefill span
        scale: softmax scale (defaults to `1.0`, matching Gemma 4 / Bison-1 QK-norm attention)
    Returns:
        `[q_len, num_q_heads, head_dim]` attended output in `query.dtype`.
    """
    import torch.nn.functional as F

    q_len, num_q_heads, head_dim = query.shape
    kv_len, num_kv_heads, _ = key.shape
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")

    mask = build_block_bidirectional_mask(positions, span_right, kv_len)
    # Transpose to [1, heads, seq, dim] for F.scaled_dot_product_attention.
    q = query.transpose(0, 1).unsqueeze(0)
    k = key.transpose(0, 1).unsqueeze(0)
    v = value.transpose(0, 1).unsqueeze(0)
    repeat = num_q_heads // num_kv_heads
    if repeat > 1:
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(0).unsqueeze(0), scale=float(scale))
    return out.squeeze(0).transpose(0, 1).contiguous()

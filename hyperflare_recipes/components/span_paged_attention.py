# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged GQA span-bounded prefill attention over split-value KV caches.

Reads paged KV caches (`key_cache`, `value_lo_cache`, `value_hi_cache`) directly
via `page_table` with GPU-side sequence-length early exit (`lengths[0]`) and
generic `PREFILL_SPAN_RIGHT` visibility (`key_pos <= q_pos + max(0, span_right)`).

On SM120 GPUs for long cold prefills (`dim == 512`, `max_query_tokens > 128`,
FP8 paged KV caches), dispatches to the zero-spill CuTe DSL paged span-prefill
kernel (`SpanPagedPrefillCuteDQ2Kernel` in `_span_paged_attention_cute.py`,
64 packed rows/CTA, 3-stage TMA FP8 KV pipeline, native register FP8->BF16
conversion, exact BF16 MMA) while keeping warm short suffixes (`<= 128` tokens)
and non-SM120/non-FP8 cases on the Triton `TILE_M=4` kernel via
`torch.library.wrap_triton` for full `torch.compile` and CUDA-graph capture.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.fx.experimental.proxy_tensor import get_proxy_mode

try:
    from . import _span_paged_attention_cute_dispatch as _CUTE_BACKEND
except ImportError:
    _CUTE_BACKEND = None

_DUMMY_QSL_CACHE: dict[torch.device, torch.Tensor] = {}


def _dummy_qsl(device: torch.device) -> torch.Tensor:
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        return torch.empty((2,), dtype=torch.int32, device=device)
    buf = _DUMMY_QSL_CACHE.get(device)
    if buf is None:
        buf = torch.zeros((2,), dtype=torch.int32, device=device)
        _DUMMY_QSL_CACHE[device] = buf
    return buf


@triton.jit
def _paged_span_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    v_lo_cache_ptr,
    v_hi_cache_ptr,
    page_table_ptr,
    lengths_ptr,
    query_start_loc_ptr,
    positions_ptr,
    span_right_ptr,
    out_ptr,
    stride_qm,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vlp,
    stride_vlt,
    stride_vlh,
    stride_vld,
    stride_vhp,
    stride_vht,
    stride_vhh,
    stride_vhd,
    stride_om,
    stride_oh,
    stride_od,
    stride_pt_b,
    SOFTMAX_SCALE: tl.constexpr,
    BATCH: tl.constexpr,
    TOKENS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    HEAD_GROUPS_PER_KV: tl.constexpr,
    TILE_M: tl.constexpr,
    HALF_DIM: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    kv_h = pid_g // HEAD_GROUPS_PER_KV
    sub_g = pid_g - kv_h * HEAD_GROUPS_PER_KV
    head_base = kv_h * GROUP_SIZE + sub_g * HEAD_BLOCK
    kv_h_i64 = kv_h.to(tl.int64)

    offs_r = tl.arange(0, BLOCK_M)
    local_t = offs_r // HEAD_BLOCK
    local_h = offs_r % HEAD_BLOCK
    head_idx = head_base + local_h
    head_idx_i64 = head_idx.to(tl.int64)

    if BATCH == 1:
        tok_idx = pid_m * TILE_M + local_t
        q_in_bounds = tok_idx < TOKENS
        pt_row_ptr = page_table_ptr
        seq_len = tl.load(lengths_ptr).to(tl.int32)
    else:
        pid_b = tl.program_id(2)
        q_start = tl.load(query_start_loc_ptr + pid_b).to(tl.int32)
        q_end = tl.load(query_start_loc_ptr + pid_b + 1).to(tl.int32)
        q_count = tl.maximum(q_end - q_start, 0)
        if pid_m * TILE_M >= q_count:
            return
        local_pos = pid_m * TILE_M + local_t
        tok_idx = q_start + local_pos
        q_in_bounds = (local_pos < q_count) & (tok_idx < TOKENS)
        pt_row_ptr = page_table_ptr + pid_b.to(tl.int64) * stride_pt_b
        seq_len = tl.load(lengths_ptr + pid_b).to(tl.int32)

    tok_idx_i64 = tok_idx.to(tl.int64)
    offs_d = tl.arange(0, HALF_DIM)
    offs_d_i64 = offs_d.to(tl.int64)

    q_pos = tl.load(positions_ptr + tok_idx, mask=q_in_bounds, other=-1).to(tl.int32)
    q_active = q_in_bounds & (q_pos >= 0)
    sr = tl.maximum(tl.load(span_right_ptr + tok_idx, mask=q_active, other=0).to(tl.int32), 0)
    q_max_vis = tl.where(q_active, q_pos + sr, -1)

    block_max_vis = tl.max(q_max_vis, axis=0)
    loop_end = tl.minimum(seq_len, block_max_vis + 1)

    out_row_base = out_ptr + tok_idx_i64[:, None] * stride_om + head_idx_i64[:, None] * stride_oh
    out_lo_ptrs = out_row_base + offs_d_i64[None, :] * stride_od
    out_hi_ptrs = out_row_base + (HALF_DIM + offs_d_i64[None, :]) * stride_od

    if loop_end <= 0:
        zeros = tl.zeros((BLOCK_M, HALF_DIM), dtype=tl.bfloat16)
        tl.store(out_lo_ptrs, zeros, mask=q_in_bounds[:, None])
        tl.store(out_hi_ptrs, zeros, mask=q_in_bounds[:, None])
        return

    q_row_base = q_ptr + tok_idx_i64[:, None] * stride_qm + head_idx_i64[:, None] * stride_qh
    q_lo_ptrs = q_row_base + offs_d_i64[None, :] * stride_qd
    q_hi_ptrs = q_row_base + (HALF_DIM + offs_d_i64[None, :]) * stride_qd
    q_lo = tl.load(q_lo_ptrs, mask=q_active[:, None], other=0.0).to(tl.bfloat16)
    q_hi = tl.load(q_hi_ptrs, mask=q_active[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_M, HALF_DIM), dtype=tl.float32)
    acc_hi = tl.zeros((BLOCK_M, HALF_DIM), dtype=tl.float32)

    q_vis_for_min = tl.where(q_active, q_max_vis, 2147483647)
    block_min_vis = tl.min(q_vis_for_min, axis=0)
    unmasked_limit = tl.minimum(seq_len, block_min_vis + 1)
    unmasked_end = (tl.maximum(unmasked_limit, 0) // BLOCK_N) * BLOCK_N

    offs_n_base = tl.arange(0, BLOCK_N)

    # Fast path for fully visible interior KV blocks: no per-element attention mask.
    for start_n in range(0, unmasked_end, BLOCK_N):
        page_idx = tl.minimum(start_n // PAGE_TOKENS, MAX_PAGES - 1)
        in_page = start_n - (start_n // PAGE_TOKENS) * PAGE_TOKENS
        # Use 64-bit page offsets so large paged KV caches (>2 GiB) never overflow int32.
        page_id = tl.maximum(tl.load(pt_row_ptr + page_idx).to(tl.int32), 0).to(tl.int64)

        kv_t_i64 = (in_page + offs_n_base).to(tl.int64)
        k_base = k_cache_ptr + page_id * stride_kp + kv_t_i64[:, None] * stride_kt + kv_h_i64 * stride_kh
        k_lo = tl.load(k_base + offs_d_i64[None, :] * stride_kd).to(tl.bfloat16)
        k_hi = tl.load(k_base + (HALF_DIM + offs_d_i64[None, :]) * stride_kd).to(tl.bfloat16)

        qk = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * SOFTMAX_SCALE
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
        p = tl.exp(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_lo = acc_lo * alpha[:, None]
        acc_hi = acc_hi * alpha[:, None]

        p_bf16 = p.to(tl.bfloat16)
        v_lo_ptrs = (
            v_lo_cache_ptr
            + page_id * stride_vlp
            + kv_t_i64[:, None] * stride_vlt
            + kv_h_i64 * stride_vlh
            + offs_d_i64[None, :] * stride_vld
        )
        v_hi_ptrs = (
            v_hi_cache_ptr
            + page_id * stride_vhp
            + kv_t_i64[:, None] * stride_vht
            + kv_h_i64 * stride_vhh
            + offs_d_i64[None, :] * stride_vhd
        )
        v_lo = tl.load(v_lo_ptrs).to(tl.bfloat16)
        v_hi = tl.load(v_hi_ptrs).to(tl.bfloat16)

        acc_lo += tl.dot(p_bf16, v_lo)
        acc_hi += tl.dot(p_bf16, v_hi)
        m_i = m_new

    # Masked tail for span-boundary and sequence-tail KV blocks.
    for start_n in range(unmasked_end, loop_end, BLOCK_N):
        page_idx = tl.minimum(start_n // PAGE_TOKENS, MAX_PAGES - 1)
        in_page = start_n - (start_n // PAGE_TOKENS) * PAGE_TOKENS
        page_id = tl.maximum(tl.load(pt_row_ptr + page_idx).to(tl.int32), 0).to(tl.int64)

        offs_n = start_n + offs_n_base
        kv_t = in_page + offs_n_base
        kv_t_i64 = kv_t.to(tl.int64)
        kv_in_bounds = (offs_n < seq_len) & (kv_t < PAGE_TOKENS)

        k_base = k_cache_ptr + page_id * stride_kp + kv_t_i64[:, None] * stride_kt + kv_h_i64 * stride_kh
        k_lo = tl.load(k_base + offs_d_i64[None, :] * stride_kd, mask=kv_in_bounds[:, None], other=0.0).to(tl.bfloat16)
        k_hi = tl.load(
            k_base + (HALF_DIM + offs_d_i64[None, :]) * stride_kd, mask=kv_in_bounds[:, None], other=0.0
        ).to(tl.bfloat16)

        qk = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * SOFTMAX_SCALE
        k_vis = (offs_n[None, :] <= q_max_vis[:, None]) & kv_in_bounds[None, :] & q_active[:, None]
        qk = tl.where(k_vis, qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        has_any = m_new > -1e30
        safe_m_new = tl.where(has_any, m_new, 0.0)
        alpha = tl.where(has_any & (m_i > -1e30), tl.exp(m_i - safe_m_new), 0.0)
        p = tl.where(k_vis, tl.exp(qk - safe_m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_lo = acc_lo * alpha[:, None]
        acc_hi = acc_hi * alpha[:, None]

        p_bf16 = p.to(tl.bfloat16)
        v_lo_ptrs = (
            v_lo_cache_ptr
            + page_id * stride_vlp
            + kv_t_i64[:, None] * stride_vlt
            + kv_h_i64 * stride_vlh
            + offs_d_i64[None, :] * stride_vld
        )
        v_hi_ptrs = (
            v_hi_cache_ptr
            + page_id * stride_vhp
            + kv_t_i64[:, None] * stride_vht
            + kv_h_i64 * stride_vhh
            + offs_d_i64[None, :] * stride_vhd
        )
        v_lo = tl.load(v_lo_ptrs, mask=kv_in_bounds[:, None], other=0.0).to(tl.bfloat16)
        v_hi = tl.load(v_hi_ptrs, mask=kv_in_bounds[:, None], other=0.0).to(tl.bfloat16)

        acc_lo += tl.dot(p_bf16, v_lo)
        acc_hi += tl.dot(p_bf16, v_hi)
        m_i = m_new

    inv_l = tl.where(q_active & (l_i > 0.0), 1.0 / l_i, 0.0)
    tl.store(out_lo_ptrs, (acc_lo * inv_l[:, None]).to(tl.bfloat16), mask=q_in_bounds[:, None])
    tl.store(out_hi_ptrs, (acc_hi * inv_l[:, None]).to(tl.bfloat16), mask=q_in_bounds[:, None])


def _resolve_gqa_head_block(group_size: int, block_m: int) -> int:
    head_block = 1
    while head_block * 2 <= block_m and group_size % (head_block * 2) == 0:
        head_block *= 2
    return head_block


def paged_span_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_lo_cache: torch.Tensor,
    value_hi_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    positions: torch.Tensor,
    prefill_span_right: torch.Tensor,
    *,
    softmax_scale: float = 1.0,
    query_start_loc: torch.Tensor | None = None,
    max_query_tokens: int | None = None,
    backend: str = "auto",
    plan_handle: int = -1,
) -> torch.Tensor:
    """Launch paged GQA span-bounded prefill attention over split-value KV caches.

    Supports both single-request (`page_table` 1D `[max_pages]` or `[1, max_pages]`) and
    packed multi-request (`page_table` 2D `[batch, max_pages]` with `query_start_loc`
    `[batch + 1]`) prefill graphs.
    """
    if query.ndim != 3:
        raise ValueError(f"paged_span_prefill requires 3D query [tokens, heads, dim], got {query.ndim}D")
    if key_cache.ndim != 4 or value_lo_cache.ndim != 4 or value_hi_cache.ndim != 4:
        raise ValueError("paged_span_prefill requires 4D key_cache, value_lo_cache, and value_hi_cache")
    if value_lo_cache.shape[:3] != key_cache.shape[:3] or value_hi_cache.shape[:3] != key_cache.shape[:3]:
        raise ValueError(
            "paged_span_prefill requires value_lo_cache and value_hi_cache leading shapes to match key_cache"
        )
    device = query.device
    for name, tensor in (
        ("key_cache", key_cache),
        ("value_lo_cache", value_lo_cache),
        ("value_hi_cache", value_hi_cache),
        ("page_table", page_table),
        ("lengths", lengths),
        ("positions", positions),
        ("prefill_span_right", prefill_span_right),
    ):
        if tensor.device != device:
            raise ValueError(f"paged_span_prefill requires {name} on {device}, got {tensor.device}")
    if query_start_loc is not None and query_start_loc.device != device:
        raise ValueError(f"paged_span_prefill requires query_start_loc on {device}, got {query_start_loc.device}")
    int_dtypes = (torch.int32, torch.int64)
    for name, tensor in (
        ("page_table", page_table),
        ("lengths", lengths),
        ("positions", positions),
        ("prefill_span_right", prefill_span_right),
    ):
        if tensor.dtype not in int_dtypes:
            raise ValueError(f"paged_span_prefill requires integer {name} (int32/int64), got {tensor.dtype}")
    if query_start_loc is not None and query_start_loc.dtype not in int_dtypes:
        raise ValueError(
            f"paged_span_prefill requires integer query_start_loc (int32/int64), got {query_start_loc.dtype}"
        )
    tokens, num_heads, dim = query.shape
    page_tokens = key_cache.shape[1]
    kv_heads = key_cache.shape[2]
    block_m = 32
    block_n = 32
    if backend not in ("auto", "cute", "triton"):
        raise ValueError(f"paged_span_prefill backend must be 'auto', 'cute', or 'triton', got {backend!r}")
    if dim % 2 != 0:
        raise ValueError(f"paged_span_prefill requires even head_dim, got {dim}")
    half_dim = dim // 2
    if half_dim <= 0 or (half_dim & (half_dim - 1)) != 0:
        raise ValueError(f"paged_span_prefill requires power-of-2 half_dim (dim // 2), got {half_dim}")
    if key_cache.shape[3] != dim:
        raise ValueError(f"key_cache head dim must equal query head dim ({dim}), got {key_cache.shape[3]}")
    if value_lo_cache.shape[3] != half_dim or value_hi_cache.shape[3] != half_dim:
        raise ValueError(f"split value cache head dims must equal dim // 2 ({half_dim})")
    if num_heads % kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by kv_heads ({kv_heads})")
    if page_tokens % block_n != 0:
        raise ValueError(f"page_tokens ({page_tokens}) must be a multiple of BLOCK_N ({block_n})")
    if positions.ndim != 1 or positions.numel() < tokens or positions.stride(-1) != 1:
        raise ValueError(f"paged_span_prefill requires contiguous 1D positions with >= {tokens} elements")
    if prefill_span_right.ndim != 1 or prefill_span_right.numel() < tokens or prefill_span_right.stride(-1) != 1:
        raise ValueError(f"paged_span_prefill requires contiguous 1D prefill_span_right with >= {tokens} elements")
    if page_table.ndim not in (1, 2) or page_table.stride(-1) != 1:
        raise ValueError(f"page_table must be 1D or 2D with unit inner stride, got {page_table.ndim}D")
    if lengths.ndim != 1 or lengths.stride(-1) != 1:
        raise ValueError("paged_span_prefill requires contiguous 1D lengths")

    if page_table.ndim == 1:
        batch = 1
        pt = page_table
        stride_pt_b = 0
        max_pages = page_table.shape[0]
    else:
        batch = page_table.shape[0]
        if batch <= 0:
            raise ValueError(f"page_table batch dimension must be positive, got {batch}")
        if batch == 1:
            pt = page_table[0]
            stride_pt_b = 0
        else:
            pt = page_table
            stride_pt_b = page_table.stride(0)
        max_pages = page_table.shape[1]

    if batch > 1:
        if (
            query_start_loc is None
            or query_start_loc.ndim != 1
            or query_start_loc.numel() != batch + 1
            or query_start_loc.stride(-1) != 1
        ):
            raise ValueError(
                f"packed paged_span_prefill (batch={batch}) requires contiguous 1D query_start_loc of length {batch + 1}"
            )
        if lengths.numel() != batch:
            raise ValueError(f"packed paged_span_prefill (batch={batch}) requires 1D lengths of length {batch}")
        qsl = query_start_loc
        max_req_tokens = tokens if max_query_tokens is None else int(max_query_tokens)
        if max_req_tokens <= 0:
            raise ValueError(f"max_query_tokens must be positive, got {max_req_tokens}")
        output = torch.zeros_like(query)
    else:
        if lengths.numel() < 1:
            raise ValueError("single-request paged_span_prefill requires 1D lengths with >= 1 element")
        qsl = _dummy_qsl(device)
        max_req_tokens = tokens if max_query_tokens is None else int(max_query_tokens)
        if max_req_tokens <= 0:
            raise ValueError(f"max_query_tokens must be positive, got {max_req_tokens}")
        output = torch.zeros_like(query) if max_req_tokens < tokens else torch.empty_like(query)

    if backend != "triton" and query.device.type == "cuda":
        cute_backend = _CUTE_BACKEND
        if cute_backend is not None and cute_backend.supports_span_paged_prefill_cute(
            query,
            key_cache,
            value_lo_cache,
            value_hi_cache,
            page_table,
            lengths,
            positions,
            prefill_span_right,
            max_req_tokens=max_req_tokens,
            query_start_loc=query_start_loc,
        ):
            return cute_backend.launch_span_paged_prefill_cute(
                query,
                key_cache,
                value_lo_cache,
                value_hi_cache,
                page_table,
                lengths,
                positions,
                prefill_span_right,
                output,
                softmax_scale=float(softmax_scale),
                query_start_loc=query_start_loc,
                max_req_tokens=max_req_tokens,
                batch=batch,
                plan_handle=plan_handle,
            )
        if backend == "cute":
            raise RuntimeError("SM120 CuTe span_paged_prefill backend requested but unsupported for these operands")

    half_dim = dim // 2
    group_size = num_heads // kv_heads
    head_block = _resolve_gqa_head_block(group_size, block_m)
    head_groups_per_kv = group_size // head_block
    tile_m = block_m // head_block

    grid = (triton.cdiv(max_req_tokens, tile_m), kv_heads * head_groups_per_kv, batch)
    torch.library.wrap_triton(_paged_span_prefill_kernel)[grid](
        query,
        key_cache,
        value_lo_cache,
        value_hi_cache,
        pt,
        lengths,
        qsl,
        positions,
        prefill_span_right,
        output,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.stride(3),
        value_lo_cache.stride(0),
        value_lo_cache.stride(1),
        value_lo_cache.stride(2),
        value_lo_cache.stride(3),
        value_hi_cache.stride(0),
        value_hi_cache.stride(1),
        value_hi_cache.stride(2),
        value_hi_cache.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        stride_pt_b,
        SOFTMAX_SCALE=float(softmax_scale),
        BATCH=batch,
        TOKENS=tokens,
        GROUP_SIZE=group_size,
        HEAD_BLOCK=head_block,
        HEAD_GROUPS_PER_KV=head_groups_per_kv,
        TILE_M=tile_m,
        HALF_DIM=half_dim,
        PAGE_TOKENS=page_tokens,
        MAX_PAGES=max_pages,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=1,
    )
    return output

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 CUDA unit tests for Bison-1 exact PrefixLM and tiled prefill."""

import os
import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes.bison1.staged import PREFILL_TILE_TOKENS, resolve_prefill_tile_size


def validate_prefill_spans(positions, span_right, total_kv_len: int) -> None:
    """Reference validator for span boundary metadata used by PrefixLM parity tests."""
    if span_right is None:
        raise ValueError("Bison-1 full-attention prefill requires generic span_right boundary input")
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
    """Pure-PyTorch reference mask `[q_len, total_kv_len]` (`True` = attend)."""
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
    """Pure-PyTorch reference block-bidirectional GQA full-attention using SDPA."""
    _, num_q_heads, _ = query.shape
    kv_len, num_kv_heads, _ = key.shape
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    mask = build_block_bidirectional_mask(positions, span_right, kv_len)
    q = query.transpose(0, 1).unsqueeze(0)
    k = key.transpose(0, 1).unsqueeze(0)
    v = value.transpose(0, 1).unsqueeze(0)
    repeat = num_q_heads // num_kv_heads
    if repeat > 1:
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(0).unsqueeze(0), scale=float(scale))
    return out.squeeze(0).transpose(0, 1).contiguous()


def _reference_prefix_lm_mask(prefix_len: int, total_len: int) -> torch.Tensor:
    idx = torch.arange(total_len)
    blk = (idx >= prefix_len).to(torch.int64)
    return (idx[None, :] <= idx[:, None]) | (blk[None, :] == blk[:, None])


def _span_right_for_two_blocks(prefix_len: int, total_len: int) -> torch.Tensor:
    prefix_right = torch.arange(prefix_len - 1, -1, -1, dtype=torch.int64)
    suffix_len = total_len - prefix_len
    suffix_right = torch.arange(suffix_len - 1, -1, -1, dtype=torch.int64)
    return torch.cat((prefix_right, suffix_right), dim=0)


@pytest.mark.parametrize(("prefix_len", "total_len"), [(1, 2), (4, 10), (16, 24), (33, 64)])
def test_mask_matches_trained_prefix_lm_formula_exactly(prefix_len: int, total_len: int):
    positions = torch.arange(total_len, dtype=torch.int64)
    span_right = _span_right_for_two_blocks(prefix_len, total_len)

    mask = build_block_bidirectional_mask(positions, span_right, total_len)
    ref = _reference_prefix_lm_mask(prefix_len, total_len)
    assert torch.equal(mask, ref)


def test_cold_vs_warm_prefix_cache_attention_invariance():
    torch.manual_seed(42)
    prefix_len, suffix_len = 12, 8
    total_len = prefix_len + suffix_len
    num_q_heads, num_kv_heads, head_dim = 8, 2, 32

    q = torch.randn(total_len, num_q_heads, head_dim, dtype=torch.float32)
    k = torch.randn(total_len, num_kv_heads, head_dim, dtype=torch.float32)
    v = torch.randn(total_len, num_kv_heads, head_dim, dtype=torch.float32)

    # Cold single-pass prefill over [0, total_len)
    cold_positions = torch.arange(total_len, dtype=torch.int64)
    cold_span_right = _span_right_for_two_blocks(prefix_len, total_len)
    cold_out = block_bidirectional_sdpa(q, k, v, positions=cold_positions, span_right=cold_span_right)

    # Warm prefix-cache pass: prefix [0, prefix_len) cached, suffix [prefix_len, total_len) prefilled
    warm_prefix_out = block_bidirectional_sdpa(
        q[:prefix_len],
        k[:prefix_len],
        v[:prefix_len],
        positions=torch.arange(prefix_len, dtype=torch.int64),
        span_right=torch.arange(prefix_len - 1, -1, -1, dtype=torch.int64),
    )
    warm_suffix_out = block_bidirectional_sdpa(
        q[prefix_len:],
        k,
        v,
        positions=torch.arange(prefix_len, total_len, dtype=torch.int64),
        span_right=torch.arange(suffix_len - 1, -1, -1, dtype=torch.int64),
    )

    assert torch.allclose(cold_out[:prefix_len], warm_prefix_out, atol=1e-6, rtol=1e-5)
    assert torch.allclose(cold_out[prefix_len:], warm_suffix_out, atol=1e-6, rtol=1e-5)


def test_missing_or_invalid_span_right_fails_closed():
    positions = torch.arange(8, dtype=torch.int64)
    with pytest.raises(ValueError, match="requires generic span_right boundary input"):
        build_block_bidirectional_mask(positions, None, 8)
    with pytest.raises(ValueError, match="nonnegative"):
        build_block_bidirectional_mask(positions, torch.tensor([0, -1, 0, 0, 0, 0, 0, 0]), 8)
    with pytest.raises(ValueError, match="extends past total_kv_len"):
        build_block_bidirectional_mask(positions, torch.tensor([8, 0, 0, 0, 0, 0, 0, 0]), 8)


def test_default_sdpa_scale_is_unit_for_qk_norm_attention():
    torch.manual_seed(7)
    q = torch.randn(4, 2, 16, dtype=torch.float32) * 0.25
    k = torch.randn(4, 2, 16, dtype=torch.float32) * 0.25
    v = torch.randn(4, 2, 16, dtype=torch.float32)
    positions = torch.arange(4, dtype=torch.int64)
    span_right = _span_right_for_two_blocks(2, 4)

    out_default = block_bidirectional_sdpa(q, k, v, positions=positions, span_right=span_right)
    out_unit = block_bidirectional_sdpa(q, k, v, positions=positions, span_right=span_right, scale=1.0)
    assert torch.allclose(out_default, out_unit, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (256, None),
        (4096, None),
        (8192, None),
        (12288, 4096),
        (16384, PREFILL_TILE_TOKENS),
        (32768, PREFILL_TILE_TOKENS),
        (65536, PREFILL_TILE_TOKENS),
        (98304, PREFILL_TILE_TOKENS),
        (131072, PREFILL_TILE_TOKENS),
    ],
)
def test_resolve_prefill_tile_size(tokens: int, expected: int | None):
    assert resolve_prefill_tile_size(tokens) == expected


@pytest.mark.parametrize(
    ("prefix_len", "suffix_len"),
    [
        (4095, 17),
        (4096, 17),
        (4097, 17),
        (8191, 64),
        (8192, 64),
        (8193, 4097),
    ],
)
def test_long_span_visibility_exact_across_4k_and_8k_boundaries(prefix_len: int, suffix_len: int):
    """Verify exact logical max_visible across 4,095/4,096/4,097 and >8,192 tile boundaries."""
    total_len = prefix_len + suffix_len
    positions = torch.arange(total_len, dtype=torch.int64)
    span_right = _span_right_for_two_blocks(prefix_len, total_len)
    max_vis = positions + span_right

    # Every prefix token sees the complete prefix [0..prefix_len-1], never cut at 4,096 or 8,192.
    assert bool((max_vis[:prefix_len] == prefix_len - 1).all())
    # Every suffix token sees the complete prompt [0..total_len-1], even when suffix > 4,096.
    assert bool((max_vis[prefix_len:] == total_len - 1).all())


_RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _pack_paged_kv_fp8(k: torch.Tensor, v: torch.Tensor, page_tokens: int = 128):
    """Pack `[seq, kv_heads, head_dim]` BF16 K/V into split-value FP8 paged caches."""
    seq_len, kv_heads, dim = k.shape
    half_dim = dim // 2
    num_pages = (seq_len + page_tokens - 1) // page_tokens + 2
    device = k.device
    k_cache = torch.full((num_pages, page_tokens, kv_heads, dim), float("nan"), dtype=torch.float8_e4m3fn, device=device)
    v_lo_cache = torch.full((num_pages, page_tokens, kv_heads, half_dim), float("nan"), dtype=torch.float8_e4m3fn, device=device)
    v_hi_cache = torch.full((num_pages, page_tokens, kv_heads, half_dim), float("nan"), dtype=torch.float8_e4m3fn, device=device)
    # Non-trivial reversed page table mapping to exercise indirect page addressing.
    page_table = torch.arange(num_pages - 1, -1, -1, dtype=torch.int32, device=device)
    for pos in range(seq_len):
        page_idx = pos // page_tokens
        in_page = pos % page_tokens
        pid = int(page_table[page_idx])
        k_cache[pid, in_page] = k[pos].to(torch.float8_e4m3fn)
        v_lo_cache[pid, in_page] = v[pos, :, :half_dim].to(torch.float8_e4m3fn)
        v_hi_cache[pid, in_page] = v[pos, :, half_dim:].to(torch.float8_e4m3fn)
    return k_cache, v_lo_cache, v_hi_cache, page_table


@pytest.mark.skipif(not _RUN_CUDA, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize(
    ("prefix_len", "suffix_len", "tile_size"),
    [
        (4095, 17, 4096),
        (4096, 17, 4096),
        (4097, 17, 4096),
        (8193, 4097, 8192),
        (16385, 8193, 8192),
    ],
)
def test_cuda_tiled_two_pass_paged_span_prefill_matches_unsplit_reference(
    prefix_len: int, suffix_len: int, tile_size: int
):
    """Prove tiled Pass-1 KV + Pass-2 paged_span_prefill equals unsplit trained PrefixLM."""
    from hyperflare_recipes.components.span_paged_attention import paged_span_prefill

    torch.manual_seed(123)
    device = torch.device("cuda")
    total_len = prefix_len + suffix_len
    padded = ((total_len + tile_size - 1) // tile_size) * tile_size
    num_heads, kv_heads, head_dim = 8, 2, 512

    q = (torch.randn(total_len, num_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25)
    k = (torch.randn(total_len, kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25)
    v = (torch.randn(total_len, kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25)

    k_cache, v_lo_cache, v_hi_cache, page_table = _pack_paged_kv_fp8(k, v)
    lengths = torch.tensor([total_len], dtype=torch.int32, device=device)

    # Pad query, positions, and span_right to exact tile multiple (mirroring tiled CUDA graph).
    q_pad = torch.zeros((padded, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    q_pad[:total_len] = q
    pos_pad = torch.full((padded,), -1, dtype=torch.int64, device=device)
    pos_pad[:total_len] = torch.arange(total_len, dtype=torch.int64, device=device)
    sr_pad = torch.zeros((padded,), dtype=torch.int32, device=device)
    sr_pad[:total_len] = _span_right_for_two_blocks(prefix_len, total_len).to(torch.int32)

    # Pass 2 tiled execution across tile boundaries (all K/V already in cache from Pass 1).
    out_tiles = []
    for start in range(0, padded, tile_size):
        end = start + tile_size
        out_tiles.append(
            paged_span_prefill(
                q_pad[start:end],
                k_cache,
                v_lo_cache,
                v_hi_cache,
                page_table,
                lengths,
                pos_pad[start:end],
                sr_pad[start:end],
                softmax_scale=1.0,
            )
        )
    tiled_out = torch.cat(out_tiles, dim=0)[:total_len]
    assert torch.isfinite(tiled_out).all()

    # Compare sampled boundary rows (start, 4095, 4096, 4097, prefix_len-1, prefix_len, tile_size-1, tile_size, total_len-1)
    # against exact unsplit float32 reference using the exact FP8-quantized K/V stored in cache.
    k_fp8_ref = k.to(torch.float8_e4m3fn).float()
    v_fp8_ref = v.to(torch.float8_e4m3fn).float()
    repeat = num_heads // kv_heads
    k_exp = k_fp8_ref.repeat_interleave(repeat, dim=1)
    v_exp = v_fp8_ref.repeat_interleave(repeat, dim=1)

    probe_rows = sorted(
        {
            0,
            1,
            min(4094, total_len - 1),
            min(4095, total_len - 1),
            min(4096, total_len - 1),
            min(4097, total_len - 1),
            prefix_len - 1,
            prefix_len,
            min(tile_size - 1, total_len - 1),
            min(tile_size, total_len - 1),
            min(2 * tile_size - 1, total_len - 1),
            min(2 * tile_size, total_len - 1),
            min(prefix_len + tile_size - 1, total_len - 1),
            min(prefix_len + tile_size, total_len - 1),
            total_len - 1,
        }
    )
    max_err = 0.0
    mean_err = 0.0
    for row in probe_rows:
        vis_end = prefix_len if row < prefix_len else total_len
        q_row = q[row].float()  # [H, D]
        scores = torch.einsum("hd,shd->hs", q_row, k_exp[:vis_end])
        probs = torch.softmax(scores, dim=-1)
        ref_row = torch.einsum("hs,shd->hd", probs, v_exp[:vis_end])
        diff = (tiled_out[row].float() - ref_row).abs()
        max_err = max(max_err, float(diff.max()))
        mean_err = max(mean_err, float(diff.mean()))
    assert max_err < 2e-2, f"tiled paged_span_prefill diverged from unsplit reference: max_err={max_err}"
    assert mean_err < 2e-3, f"tiled paged_span_prefill mean error too high: mean_err={mean_err}"

    # Verify warm prefix-cache suffix pass (tiled when suffix > tile_size) matches cold tiled suffix pass identically.
    suf_padded = ((suffix_len + tile_size - 1) // tile_size) * tile_size
    suf_q_pad = torch.zeros((suf_padded, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    suf_q_pad[:suffix_len] = q[prefix_len:]
    suf_pos_pad = torch.full((suf_padded,), -1, dtype=torch.int64, device=device)
    suf_pos_pad[:suffix_len] = torch.arange(prefix_len, total_len, dtype=torch.int64, device=device)
    suf_sr_pad = torch.zeros((suf_padded,), dtype=torch.int32, device=device)
    suf_sr_pad[:suffix_len] = torch.arange(suffix_len - 1, -1, -1, dtype=torch.int32, device=device)
    warm_tiles = []
    for start in range(0, suf_padded, tile_size):
        end = start + tile_size
        warm_tiles.append(
            paged_span_prefill(
                suf_q_pad[start:end],
                k_cache,
                v_lo_cache,
                v_hi_cache,
                page_table,
                lengths,
                suf_pos_pad[start:end],
                suf_sr_pad[start:end],
                softmax_scale=1.0,
            )
        )
    warm_suffix = torch.cat(warm_tiles, dim=0)[:suffix_len]
    assert torch.allclose(tiled_out[prefix_len:], warm_suffix, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not _RUN_CUDA, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_cuda_tiled_sliding_window_circular_kv_matches_untiled():
    """Prove tiled window_stage + commit_circular_kv matches untiled causal sliding window,
    including partial last tile (< 1024) and trailing empty tile (rem == 0)."""
    from hyperflare_recipes.components.window_attention import commit_circular_kv
    from hyperflare_recipes.components.window_staging import PreparedWindowStaging
    from hyperflare_recipes.recipes.bison1.staged import _TileMetadata

    torch.manual_seed(99)
    device = torch.device("cuda")
    window = 1024
    tile_size = 2048
    live_len = 2300  # Tile 0: 2048 live; Tile 1: 252 live (< window); Tile 2: 0 live (padded)
    padded = 3 * tile_size
    kv_heads, head_dim = 16, 256
    page_tokens = 128

    k_all = torch.randn(padded, kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25
    v_all = torch.randn(padded, kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25
    hist_k_tiled = torch.zeros((2, window, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    hist_v_tiled = torch.zeros_like(hist_k_tiled)
    hist_k_ref = hist_k_tiled.clone()
    hist_v_ref = hist_v_tiled.clone()

    starts = torch.tensor([0], dtype=torch.int64, device=device)
    lengths = torch.tensor([live_len], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1], dtype=torch.int64, device=device)

    # Reference untiled commit over all live_len tokens.
    ref_meta = _TileMetadata(
        starts=starts,
        lengths=lengths,
        state_rows=state_rows,
        query_start_loc=torch.tensor([0, live_len], dtype=torch.int32, device=device),
        max_query_tokens=live_len,
    )
    commit_circular_kv(k_all[:live_len], v_all[:live_len], hist_k_ref, hist_v_ref, ref_meta, lengths)

    # Tiled staging + commit across 3 tiles (2048, 252, 0).
    pages = (tile_size + window + page_tokens - 1) // page_tokens
    out_k = torch.empty((pages, page_tokens, kv_heads, head_dim), dtype=torch.float8_e4m3fn, device=device)
    out_v = torch.empty_like(out_k)
    init_meta = _TileMetadata(
        starts=starts,
        lengths=torch.tensor([tile_size], dtype=torch.int32, device=device),
        state_rows=state_rows,
        query_start_loc=torch.tensor([0, tile_size], dtype=torch.int32, device=device),
        max_query_tokens=tile_size,
    )
    staging = PreparedWindowStaging(
        hist_k_tiled, hist_v_tiled, k_all[:tile_size], v_all[:tile_size], out_k, out_v,
        init_meta, session=None, name="test_stage",
    ).functional(session=None)

    staged_tile1_k = None
    for t in range(3):
        off = t * tile_size
        tile_start = starts + off
        rem = (lengths.to(torch.int64) - off).clamp(0, tile_size).to(torch.int32)
        tile_qsl = torch.cat((torch.zeros_like(rem), rem))
        tile_meta = _TileMetadata(tile_start, rem, state_rows, tile_qsl, tile_size)
        sk, _sv = staging(k_all[off : off + tile_size], v_all[off : off + tile_size], metadata=tile_meta)
        if t == 1:
            staged_tile1_k = sk.view(-1, kv_heads, head_dim)[: window + 252].clone()
        commit_circular_kv(
            k_all[off : off + tile_size],
            v_all[off : off + tile_size],
            hist_k_tiled,
            hist_v_tiled,
            tile_meta,
            rem,
        )

    # Final circular history must be bit-for-bit identical after partial tile + empty trailing tile.
    assert torch.equal(hist_k_tiled.view(torch.uint8), hist_k_ref.view(torch.uint8))
    assert torch.equal(hist_v_tiled.view(torch.uint8), hist_v_ref.view(torch.uint8))
    # Tile 1 staged buffer must hold exact [1024..2047] from Tile 0 followed by [2048..2299].
    expected_tile1 = k_all[tile_size - window : live_len].to(torch.float8_e4m3fn)
    assert torch.equal(staged_tile1_k.view(torch.uint8), expected_tile1.view(torch.uint8))


@pytest.mark.skipif(not _RUN_CUDA, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_cuda_paged_span_prefill_torch_compile_fullgraph():
    """Verify paged_span_prefill compiles cleanly under torch.compile(fullgraph=True) with bit-exact output."""
    from hyperflare_recipes.components.span_paged_attention import paged_span_prefill

    torch.manual_seed(7)
    device = torch.device("cuda")
    prefix_len, suffix_len = 256, 64
    total_len = prefix_len + suffix_len
    num_heads, kv_heads, head_dim = 16, 2, 512

    q = torch.randn(total_len, num_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25
    k = torch.randn(total_len, kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25
    v = torch.randn(total_len, kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 0.25
    k_cache, v_lo_cache, v_hi_cache, page_table = _pack_paged_kv_fp8(k, v)
    lengths = torch.tensor([total_len], dtype=torch.int32, device=device)
    positions = torch.arange(total_len, dtype=torch.int64, device=device)
    span_right = _span_right_for_two_blocks(prefix_len, total_len).to(device=device, dtype=torch.int32)

    eager_out = paged_span_prefill(
        q, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right, softmax_scale=1.0
    )

    @torch.compile(fullgraph=True)
    def compiled_fn(qt, kc, vlo, vhi, pt, ln, pos, sr):
        return paged_span_prefill(qt, kc, vlo, vhi, pt, ln, pos, sr, softmax_scale=1.0)

    compiled_out = compiled_fn(q, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right)
    assert torch.equal(eager_out.view(torch.uint16), compiled_out.view(torch.uint16))


def test_paged_span_prefill_rejects_invalid_packed_metadata():
    """Verify host-side fail-closed validation for packed multi-request paged_span_prefill."""
    from hyperflare_recipes.components.span_paged_attention import paged_span_prefill

    q = torch.zeros((64, 16, 512), dtype=torch.bfloat16)
    kc = torch.zeros((4, 128, 2, 512), dtype=torch.float8_e4m3fn)
    vlo = torch.zeros((4, 128, 2, 256), dtype=torch.float8_e4m3fn)
    vhi = torch.zeros((4, 128, 2, 256), dtype=torch.float8_e4m3fn)
    pos = torch.zeros((64,), dtype=torch.int64)
    sr = torch.zeros((64,), dtype=torch.int32)

    with pytest.raises(ValueError, match="query_start_loc"):
        paged_span_prefill(
            q, kc, vlo, vhi,
            torch.zeros((4, 4), dtype=torch.int32),
            torch.zeros((4,), dtype=torch.int32),
            pos, sr,
        )
    with pytest.raises(ValueError, match="lengths"):
        paged_span_prefill(
            q, kc, vlo, vhi,
            torch.zeros((4, 4), dtype=torch.int32),
            torch.zeros((2,), dtype=torch.int32),
            pos, sr,
            query_start_loc=torch.zeros((5,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="1D or 2D"):
        paged_span_prefill(
            q, kc, vlo, vhi,
            torch.zeros((1, 1, 4), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            pos, sr,
        )


@pytest.mark.skipif(not _RUN_CUDA, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_cuda_packed_multi_request_paged_span_prefill_matches_unsplit_reference():
    """Prove packed multi-request (batch=4 with inactive lane & shared prefix) matches float32 ref and compiles."""
    from hyperflare_recipes.components.span_paged_attention import paged_span_prefill

    torch.manual_seed(314)
    device = torch.device("cuda")
    batch = 4
    packed_tokens = 512
    max_req_tokens = 128
    num_heads, kv_heads, head_dim = 16, 2, 512
    half_dim = head_dim // 2
    page_tokens = 128
    prefix_len = 200  # Shared cached prefix (2 pages: 0..127 and 128..199)
    # 4 packed lanes: 3 active warm suffixes with distinct lengths + 1 inactive lane (len=0)
    suffix_lens = [55, 64, 0, 80]

    # Allocate cache initialized with NaNs to verify zero out-of-bounds reads.
    num_pages = 16
    k_cache = torch.full((num_pages, page_tokens, kv_heads, head_dim), float("nan"), dtype=torch.float8_e4m3fn, device=device)
    v_lo_cache = torch.full((num_pages, page_tokens, kv_heads, half_dim), float("nan"), dtype=torch.float8_e4m3fn, device=device)
    v_hi_cache = torch.full((num_pages, page_tokens, kv_heads, half_dim), float("nan"), dtype=torch.float8_e4m3fn, device=device)

    # Shared prefix on pages [11, 5] for positions 0..199 (partially filled page 5).
    k_pref = torch.randn((prefix_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.25
    v_pref = torch.randn((prefix_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.25
    # Note: each request owns a private copy of the boundary page when appending suffix tokens past 200.
    page_table = torch.full((batch, 6), -1, dtype=torch.int32, device=device)
    private_pages = [(11, 5, 2), (11, 6, 3), (-1, -1, -1), (11, 7, 4)]

    q_packed = torch.zeros((packed_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    positions = torch.full((packed_tokens,), -1, dtype=torch.int64, device=device)
    span_right = torch.zeros((packed_tokens,), dtype=torch.int32, device=device)
    lengths = torch.zeros((batch,), dtype=torch.int32, device=device)
    qsl = [0]
    refs = {}

    for b, slen in enumerate(suffix_lens):
        q0 = qsl[-1]
        qsl.append(q0 + slen)
        if slen == 0:
            continue
        p0, p1, p2 = private_pages[b]
        page_table[b, 0] = p0
        page_table[b, 1] = p1
        page_table[b, 2] = p2
        total_len = prefix_len + slen
        lengths[b] = total_len

        k_suf = torch.randn((slen, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.25
        v_suf = torch.randn((slen, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.25
        k_full = torch.cat([k_pref, k_suf], dim=0)
        v_full = torch.cat([v_pref, v_suf], dim=0)
        for pos in range(total_len):
            pid = int(page_table[b, pos // page_tokens])
            off = pos % page_tokens
            k_cache[pid, off] = k_full[pos].to(torch.float8_e4m3fn)
            v_lo_cache[pid, off] = v_full[pos, :, :half_dim].to(torch.float8_e4m3fn)
            v_hi_cache[pid, off] = v_full[pos, :, half_dim:].to(torch.float8_e4m3fn)

        qb = torch.randn((slen, num_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.25
        q_packed[q0 : q0 + slen] = qb
        positions[q0 : q0 + slen] = torch.arange(prefix_len, total_len, dtype=torch.int64, device=device)
        span_right[q0 : q0 + slen] = torch.arange(slen - 1, -1, -1, dtype=torch.int32, device=device)

        k_ref = k_full.to(torch.float8_e4m3fn).float().repeat_interleave(num_heads // kv_heads, dim=1)
        v_ref = v_full.to(torch.float8_e4m3fn).float().repeat_interleave(num_heads // kv_heads, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qb.float(), k_ref)
        probs = torch.softmax(scores, dim=-1)
        refs[b] = (q0, slen, torch.einsum("hqk,khd->qhd", probs, v_ref))

    qsl_t = torch.tensor(qsl, dtype=torch.int32, device=device)
    out = paged_span_prefill(
        q_packed, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right,
        softmax_scale=1.0, query_start_loc=qsl_t, max_query_tokens=max_req_tokens,
    )
    assert torch.isfinite(out).all()
    assert bool((out[qsl[-1] :] == 0).all())
    for b, (q0, slen, ref_b) in refs.items():
        err = float((out[q0 : q0 + slen].float() - ref_b).abs().max())
        assert err < 2e-2, f"lane {b} diverged: max_err={err}"

    @torch.compile(fullgraph=True)
    def compiled_packed(qt, kc, vlo, vhi, pt, ln, pos, sr, cu):
        return paged_span_prefill(
            qt, kc, vlo, vhi, pt, ln, pos, sr,
            softmax_scale=1.0, query_start_loc=cu, max_query_tokens=max_req_tokens,
        )

    out_c = compiled_packed(q_packed, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right, qsl_t)
    assert torch.equal(out.view(torch.uint16), out_c.view(torch.uint16))


def test_paged_span_prefill_rejects_invalid_backend():
    """Verify host-side fail-closed backend validation without importing b12x."""
    from hyperflare_recipes.components.span_paged_attention import paged_span_prefill

    q = torch.zeros((64, 16, 512), dtype=torch.bfloat16)
    kc = torch.zeros((4, 128, 2, 512), dtype=torch.float8_e4m3fn)
    vlo = torch.zeros((4, 128, 2, 256), dtype=torch.float8_e4m3fn)
    vhi = torch.zeros((4, 128, 2, 256), dtype=torch.float8_e4m3fn)
    pt = torch.zeros((4,), dtype=torch.int32)
    ln = torch.zeros((1,), dtype=torch.int32)
    pos = torch.zeros((64,), dtype=torch.int64)
    sr = torch.zeros((64,), dtype=torch.int32)

    with pytest.raises(ValueError, match="backend"):
        paged_span_prefill(q, kc, vlo, vhi, pt, ln, pos, sr, backend="invalid")


@pytest.mark.skipif(not _RUN_CUDA, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_cuda_sm120_cute_bison1_geometry_matches_sdpa_and_cudagraph():
    """Verify SM120 CuTe DQ2Inline BF16-exact path on Bison-1 geometry (Q=32, KV=4, D=512).

    Proves:
    - Warm short suffix (max_query_tokens <= 128) stays on Triton; cold prefill (> 128) uses CuTe.
    - Exact PrefixLM visibility with NaN-initialized tail slots and mixed/all-padded (-1) rows.
    - BF16 numerical parity vs FP32 SDPA reference (max_err <= 2e-2).
    - Bit-exact torch.compile(fullgraph=True) and torch.cuda.CUDAGraph capture/replay.
    """
    from hyperflare_recipes.components.span_paged_attention import paged_span_prefill
    from hyperflare_recipes.components._span_paged_attention_cute_dispatch import (
        supports_span_paged_prefill_cute,
    )

    torch.manual_seed(2026)
    device = torch.device("cuda")
    prefix_len, suffix_len, padded = 1025, 511, 2048
    total_len = prefix_len + suffix_len
    num_heads, kv_heads, head_dim = 32, 4, 512

    q = torch.zeros((padded, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    q[:total_len] = torch.randn((total_len, num_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn((total_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn((total_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.5
    k_cache, v_lo_cache, v_hi_cache, page_table = _pack_paged_kv_fp8(k, v)
    lengths = torch.tensor([total_len], dtype=torch.int32, device=device)
    positions = torch.full((padded,), -1, dtype=torch.int64, device=device)
    positions[:total_len] = torch.arange(total_len, dtype=torch.int64, device=device)
    span_right = torch.zeros((padded,), dtype=torch.int32, device=device)
    span_right[:total_len] = _span_right_for_two_blocks(prefix_len, total_len).to(torch.int32)

    assert not supports_span_paged_prefill_cute(
        q[:128], k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions[:128], span_right[:128],
        max_req_tokens=128,
    )
    assert supports_span_paged_prefill_cute(
        q, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right,
        max_req_tokens=padded,
    )
    # Packed calls require int32 contiguous query_start_loc on the same CUDA device; mismatched
    # operand devices must fail closed back to Triton rather than misinterpreting memory.
    pt2 = torch.stack((page_table, page_table), dim=0)
    lens2 = torch.tensor([total_len, total_len], dtype=torch.int32, device=device)
    assert not supports_span_paged_prefill_cute(
        q, k_cache, v_lo_cache, v_hi_cache, pt2, lens2, positions, span_right,
        max_req_tokens=padded,
        query_start_loc=torch.tensor([0, 1024, padded], dtype=torch.int64, device=device),
    )
    assert not supports_span_paged_prefill_cute(
        q, k_cache, v_lo_cache, v_hi_cache, page_table.cpu(), lengths, positions, span_right,
        max_req_tokens=padded,
    )

    eager_out = paged_span_prefill(
        q, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right,
        softmax_scale=1.0, backend="cute",
    )
    triton_out = paged_span_prefill(
        q, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right,
        softmax_scale=1.0, backend="triton",
    )
    assert torch.isfinite(eager_out).all()
    assert bool((eager_out[total_len:] == 0).all())

    k_ref = k.to(torch.float8_e4m3fn).float()
    v_ref = v.to(torch.float8_e4m3fn).float()
    ref_sdpa = block_bidirectional_sdpa(
        q[:total_len].float(), k_ref, v_ref,
        positions=positions[:total_len], span_right=span_right[:total_len], scale=1.0,
    )
    max_err = float((eager_out[:total_len].float() - ref_sdpa).abs().max())
    assert max_err <= 2e-2, f"CuTe BF16-exact diverged from SDPA: max_err={max_err}"
    diff_triton = float((eager_out[:total_len].float() - triton_out[:total_len].float()).abs().max())
    assert diff_triton <= 2e-2, f"CuTe vs Triton diverged: max_diff={diff_triton}"

    @torch.compile(fullgraph=True)
    def compiled_cute(qt, kc, vlo, vhi, pt, ln, pos, sr):
        return paged_span_prefill(
            qt, kc, vlo, vhi, pt, ln, pos, sr, softmax_scale=1.0, backend="cute"
        )

    comp_out = compiled_cute(q, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right)
    torch.cuda.synchronize()
    assert torch.equal(eager_out.view(torch.uint16), comp_out.view(torch.uint16))

    # Unprepared standalone fallback must refuse CUDA graph capture.
    with pytest.raises(RuntimeError, match="without a prepared plan_handle"):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            compiled_cute(q, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right)

    # Graph capture succeeds bit-exact with a prepared plan handle.
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components._span_paged_attention_cute_dispatch import PreparedSpanPagedPrefill

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        span_plan = PreparedSpanPagedPrefill(
            num_heads=num_heads,
            kv_heads=kv_heads,
            page_size=int(k_cache.shape[1]),
            single_request=True,
            positions_dtype=positions.dtype,
            span_right_dtype=span_right.dtype,
            device=device,
            session=session,
            name="test.span_prefill",
        )
        session.freeze()

        @torch.compile(fullgraph=True)
        def compiled_cute_prepared(qt, kc, vlo, vhi, pt, ln, pos, sr):
            return paged_span_prefill(
                qt,
                kc,
                vlo,
                vhi,
                pt,
                ln,
                pos,
                sr,
                softmax_scale=1.0,
                backend="cute",
                plan_handle=span_plan.handle,
            )

        warm_out = compiled_cute_prepared(
            q, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right
        )
        torch.cuda.synchronize()
        assert torch.equal(eager_out.view(torch.uint16), warm_out.view(torch.uint16))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = compiled_cute_prepared(
                q, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right
            )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(eager_out.view(torch.uint16), cg_out.view(torch.uint16))


@pytest.mark.skipif(not _RUN_CUDA, reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_cuda_sm120_cute_packed_multi_request_cold_matches_reference():
    """Prove SM120 CuTe path handles packed batch=4 (max_query_tokens=256, inactive lane, NaN tails)."""
    from hyperflare_recipes.components.span_paged_attention import paged_span_prefill

    torch.manual_seed(2718)
    device = torch.device("cuda")
    batch = 4
    packed_tokens = 1024
    max_req_tokens = 256
    num_heads, kv_heads, head_dim = 32, 4, 512
    half_dim = head_dim // 2
    page_tokens = 128
    prefix_len = 190
    suffix_lens = [145, 0, 192, 65]

    num_pages = 24
    k_cache = torch.full((num_pages, page_tokens, kv_heads, head_dim), float("nan"), dtype=torch.float8_e4m3fn, device=device)
    v_lo_cache = torch.full((num_pages, page_tokens, kv_heads, half_dim), float("nan"), dtype=torch.float8_e4m3fn, device=device)
    v_hi_cache = torch.full((num_pages, page_tokens, kv_heads, half_dim), float("nan"), dtype=torch.float8_e4m3fn, device=device)

    k_pref = torch.randn((prefix_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
    v_pref = torch.randn((prefix_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.4
    page_table = torch.full((batch, 6), -1, dtype=torch.int32, device=device)
    private_pages = [(20, 10, 3, 1), (-1, -1, -1, -1), (20, 11, 4, 2), (20, 12, 5, 6)]

    q_packed = torch.zeros((packed_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    positions = torch.full((packed_tokens,), -1, dtype=torch.int64, device=device)
    span_right = torch.zeros((packed_tokens,), dtype=torch.int32, device=device)
    lengths = torch.zeros((batch,), dtype=torch.int32, device=device)
    qsl = [0]
    refs = {}

    for b, slen in enumerate(suffix_lens):
        q0 = qsl[-1]
        qsl.append(q0 + slen)
        if slen == 0:
            continue
        for idx, pid in enumerate(private_pages[b]):
            page_table[b, idx] = pid
        total_len = prefix_len + slen
        lengths[b] = total_len
        k_suf = torch.randn((slen, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
        v_suf = torch.randn((slen, kv_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.4
        k_full = torch.cat([k_pref, k_suf], dim=0)
        v_full = torch.cat([v_pref, v_suf], dim=0)
        for pos in range(total_len):
            pid = int(page_table[b, pos // page_tokens])
            off = pos % page_tokens
            k_cache[pid, off] = k_full[pos].to(torch.float8_e4m3fn)
            v_lo_cache[pid, off] = v_full[pos, :, :half_dim].to(torch.float8_e4m3fn)
            v_hi_cache[pid, off] = v_full[pos, :, half_dim:].to(torch.float8_e4m3fn)
        qb = torch.randn((slen, num_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.2
        q_packed[q0 : q0 + slen] = qb
        positions[q0 : q0 + slen] = torch.arange(prefix_len, total_len, dtype=torch.int64, device=device)
        span_right[q0 : q0 + slen] = torch.arange(slen - 1, -1, -1, dtype=torch.int32, device=device)
        k_ref = k_full.to(torch.float8_e4m3fn).float().repeat_interleave(num_heads // kv_heads, dim=1)
        v_ref = v_full.to(torch.float8_e4m3fn).float().repeat_interleave(num_heads // kv_heads, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qb.float(), k_ref)
        probs = torch.softmax(scores, dim=-1)
        refs[b] = (q0, slen, torch.einsum("hqk,khd->qhd", probs, v_ref))

    qsl_t = torch.tensor(qsl, dtype=torch.int32, device=device)
    out = paged_span_prefill(
        q_packed, k_cache, v_lo_cache, v_hi_cache, page_table, lengths, positions, span_right,
        softmax_scale=1.0, query_start_loc=qsl_t, max_query_tokens=max_req_tokens, backend="cute",
    )
    assert torch.isfinite(out).all()
    assert bool((out[qsl[-1] :] == 0).all())
    for b, (q0, slen, ref_b) in refs.items():
        err = float((out[q0 : q0 + slen].float() - ref_b).abs().max())
        assert err <= 2e-2, f"CuTe packed lane {b} diverged: max_err={err}"

    # Direct packed zero-store check: active q_len > 0 with lengths[b] == 0, all -1 page table,
    # and NaN-pre-filled output buffer must store deterministic zeros without NaN leakage.
    from hyperflare_recipes.components._span_paged_attention_cute_dispatch import (
        _execute_span_paged_prefill_cute,
    )

    zero_out = torch.full_like(q_packed, float("nan"))
    zero_lengths = torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device)
    zero_pt = torch.full((batch, 6), -1, dtype=torch.int32, device=device)
    zero_qsl = torch.tensor([0, 64, 128, 192, 256], dtype=torch.int32, device=device)
    _execute_span_paged_prefill_cute(
        q_packed,
        k_cache,
        v_lo_cache,
        v_hi_cache,
        zero_pt,
        zero_lengths,
        positions,
        span_right,
        zero_qsl,
        zero_out,
        1.0,
        max_req_tokens,
        False,
        -1,
    )
    assert bool((zero_out[:256] == 0).all())


def test_bison1_span_batch_compacts_prefill_span_right_when_leading_lane_invalid(monkeypatch):
    """Packed B>1 prefill must compact prefill_span_right alongside token_ids and positions."""
    from types import SimpleNamespace
    import hyperflare_recipes.components.paged_batch as paged_batch
    from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
    from ignition.components.sampling import DeviceRequestState, RUNNING
    from hyperflare_recipes.recipes.bison1.bootstrap import Bison1SpanBatch

    rows = 4
    tokens = 16
    lane0_len = 5
    lane1_len = 6
    raw_tokens = torch.arange(100, 100 + tokens, dtype=torch.int64)
    raw_span_right = torch.zeros(tokens, dtype=torch.int32)
    raw_span_right[:lane0_len] = torch.arange(lane0_len - 1, -1, -1, dtype=torch.int32)
    raw_span_right[lane0_len : lane0_len + lane1_len] = torch.arange(
        lane1_len - 1, -1, -1, dtype=torch.int32
    )

    class _FakeTokenState:
        def __init__(self, state, *args, **kwargs):
            self.state = state

        def prepare(self):
            return self

        def functional(self, *, dynamic_inputs: bool = False):
            return self

        def gather(self, *args, **kwargs):
            active = (self.state.status == RUNNING).to(torch.int32)
            return self.state.pending_token.clone(), self.state.consumed_tokens.clone(), None, active

    monkeypatch.setattr(paged_batch, "PreparedTokenState", _FakeTokenState)

    requests = DeviceRequestState.allocate("cpu", vocab_size=256, capacity=rows)
    requests.generation.fill_(1)
    requests.status.copy_(torch.tensor([RUNNING, RUNNING, 0, 0], dtype=torch.int32))
    requests.consumed_tokens.copy_(torch.tensor([0, 10, 0, 0], dtype=torch.int64))
    requests.pending_token.fill_(-1)

    inputs = BatchInputs.allocate(tokens, 2, "cpu", capacity=rows)
    inputs.live_rows.fill_(2)
    inputs.row_slot_ids[:rows].copy_(torch.tensor([0, 1, 0, 0], dtype=torch.int32))
    inputs.row_generations[:rows].fill_(1)
    inputs.request_state_rows[:, 0].copy_(torch.tensor([1, 2, 0, 0], dtype=torch.int64))
    inputs.query_lengths[:rows].copy_(torch.tensor([lane0_len, lane1_len, 0, 0], dtype=torch.int32))
    inputs.page_tables.zero_()
    inputs.token_ids.copy_(raw_tokens)

    pool = SimpleNamespace(memory_capacity=torch.tensor([5, 16]))
    meta_tmpl = Metadata.allocate(tokens, rows, 2, torch.device("cpu"), samples=rows, max_query_tokens=8)
    batch = Bison1SpanBatch(
        inputs,
        requests,
        meta_tmpl,
        mode="prefill",
        shard=SimpleNamespace(world_size=1),
        pool=pool,
        prefill_span_right=raw_span_right,
    )
    totals = torch.zeros((1, 2 * rows), dtype=torch.bfloat16)
    totals[0, 0] = 1.0  # Mark lane 0 invalid; lane 1 remains active.
    totals[0, rows + 1] = 1.0
    present = torch.tensor([True, True, False, False])
    out_meta = batch.begin(totals, present=present)
    assert out_meta.query_start_loc.tolist() == [0, 0, lane1_len, lane1_len, lane1_len]
    assert out_meta.token_ids[:lane1_len].tolist() == raw_tokens[lane0_len : lane0_len + lane1_len].tolist()
    assert out_meta.prefill_span_right is not None
    assert out_meta.prefill_span_right[:lane1_len].tolist() == [5, 4, 3, 2, 1, 0]
    assert out_meta.prefill_span_right[lane1_len:].tolist() == [0] * (tokens - lane1_len)


def test_paged_span_prefill_validates_metadata_and_split_v_shapes():
    """paged_span_prefill must fail closed on short metadata or mismatched split-V cache shapes."""
    from hyperflare_recipes.components.span_paged_attention import paged_span_prefill

    q = torch.zeros((4, 8, 64), dtype=torch.bfloat16)
    k = torch.zeros((2, 32, 2, 64), dtype=torch.float8_e4m3fn)
    v_lo = torch.zeros((2, 32, 2, 32), dtype=torch.float8_e4m3fn)
    v_hi = torch.zeros((2, 32, 2, 32), dtype=torch.float8_e4m3fn)
    pt = torch.zeros((2,), dtype=torch.int32)
    lengths = torch.tensor([4], dtype=torch.int32)
    positions = torch.arange(4, dtype=torch.int32)
    span_right = torch.zeros(4, dtype=torch.int32)

    with pytest.raises(ValueError, match="leading shapes"):
        paged_span_prefill(q, k, v_lo[:1], v_hi, pt, lengths, positions, span_right)
    with pytest.raises(ValueError, match="1D positions"):
        paged_span_prefill(q, k, v_lo, v_hi, pt, lengths, positions[:2], span_right)
    with pytest.raises(ValueError, match="1D prefill_span_right"):
        paged_span_prefill(q, k, v_lo, v_hi, pt, lengths, positions, span_right[:2])
    with pytest.raises(ValueError, match="1D lengths"):
        paged_span_prefill(q, k, v_lo, v_hi, pt, torch.empty((0,), dtype=torch.int32), positions, span_right)
    with pytest.raises(ValueError, match="key_cache head dim"):
        paged_span_prefill(q, torch.zeros((2, 32, 2, 32), dtype=torch.float8_e4m3fn), v_lo, v_hi, pt, lengths, positions, span_right)
    with pytest.raises(ValueError, match="power-of-2 half_dim"):
        paged_span_prefill(
            torch.zeros((4, 8, 96), dtype=torch.bfloat16),
            torch.zeros((2, 32, 2, 96), dtype=torch.float8_e4m3fn),
            torch.zeros((2, 32, 2, 48), dtype=torch.float8_e4m3fn),
            torch.zeros((2, 32, 2, 48), dtype=torch.float8_e4m3fn),
            pt,
            lengths,
            positions,
            span_right,
        )
    with pytest.raises(ValueError, match="integer positions"):
        paged_span_prefill(q, k, v_lo, v_hi, pt, lengths, positions.float(), span_right)
    with pytest.raises(ValueError, match="contiguous 1D positions"):
        paged_span_prefill(q, k, v_lo, v_hi, pt, lengths, torch.arange(8, dtype=torch.int32)[::2], span_right)
    with pytest.raises(ValueError, match="unit inner stride"):
        paged_span_prefill(q, k, v_lo, v_hi, torch.zeros((4,), dtype=torch.int32)[::2], lengths, positions, span_right)


def test_bison1_prepared_decoder_rejects_multi_request_tiled_prefill():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.bison1.bootstrap import Bison1PreparedDecoder

    scratch = SimpleNamespace(activations=torch.empty((16384, 4), dtype=torch.bfloat16))
    metadata = SimpleNamespace(starts=torch.zeros((2,), dtype=torch.int32))
    with pytest.raises(ValueError, match="single-request graph"):
        Bison1PreparedDecoder(
            None,
            scratch,
            metadata,
            None,
            mode="prefill",
            prefill_span_right=torch.zeros((16384,), dtype=torch.int32),
        )

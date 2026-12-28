# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA parity tests for Bison-1 QKV fusion, head_norm_rope, and staged RoPE."""

from __future__ import annotations

import os

import pytest
import torch

RUN_CUDA_TESTS = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"


def _gemma4_attn_refs():
    from hyperflare_recipes.recipes.gemma4.attention import (
        apply_rotary_pos_emb,
        rms_norm,
        rms_norm_no_scale,
    )

    return apply_rotary_pos_emb, rms_norm, rms_norm_no_scale


def _make_rotary_inv_freq(dim: int, theta: float, *, proportional: bool, factor: float = 0.25, device="cpu"):
    if proportional:
        rope_angles = int(factor * dim // 2)
        rotated = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, device=device, dtype=torch.float32) / dim))
        nope = torch.zeros(dim // 2 - rope_angles, device=device, dtype=torch.float32)
        return torch.cat((rotated, nope), dim=0), rotated
    full = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    return full, full


def _ref_cos_sin(positions: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pos = positions.clamp_min(0).float()[:, None]
    freq = pos * inv_freq[None, :]
    emb = torch.cat((freq, freq), dim=-1)
    return emb.cos().bfloat16(), emb.sin().bfloat16()


def test_bison1_staged_hoists_rope_out_of_tile_loops():
    """Verify staged tile runners accept hoisted compact RoPE tables without per-layer recompute."""
    import inspect
    import hyperflare_recipes.recipes.bison1.staged as staged

    assert not hasattr(staged, "_rotary_cos_sin")
    assert "tile_sliding_cs" in inspect.signature(staged.run_sliding_tile).parameters
    assert "tile_full_cs" in inspect.signature(staged.run_full_kv_tile).parameters
    assert "tile_full_cs" in inspect.signature(staged.run_full_attn_mlp_tile).parameters


def test_gemma4_rotary_active_pairs_sliding_and_proportional():
    from hyperflare_recipes.recipes.gemma4.config import ModelConfig

    raw = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 5376,
            "intermediate_size": 21504,
            "vocab_size": 262144,
            "num_hidden_layers": 6,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 4,
            "attention_k_eq_v": True,
            "sliding_window": 1024,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-6,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            },
        },
    }
    cfg = ModelConfig.from_dict(raw)
    assert cfg.rotary_active_pairs("sliding_attention") == 128
    assert cfg.rotary_active_pairs("full_attention") == 64


@pytest.mark.skipif(not (RUN_CUDA_TESTS and torch.cuda.is_available()), reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_cuda_head_norm_rope_weight_offset_zero_vs_one():
    from hyperflare_recipes.components.head_norm_rope import head_norm_rope

    apply_rotary_pos_emb, rms_norm, _ = _gemma4_attn_refs()
    torch.manual_seed(7)
    device = torch.device("cuda")
    tokens, heads, dim = 64, 8, 256
    x = torch.randn((tokens, heads, dim), dtype=torch.bfloat16, device=device)
    w = torch.randn((dim,), dtype=torch.bfloat16, device=device)
    inv_full, _ = _make_rotary_inv_freq(dim, 10000.0, proportional=False, device=device)
    pos = torch.arange(tokens, dtype=torch.int64, device=device)
    cos, sin = _ref_cos_sin(pos, inv_full)

    out_zero = torch.empty_like(x)
    out_one = torch.empty_like(x)
    head_norm_rope(x, w, cos, sin, out_zero, eps=1e-6, weight_offset=0.0)
    head_norm_rope(x, w, cos, sin, out_one, eps=1e-6)

    ref_zero = apply_rotary_pos_emb(rms_norm(x, w, 1e-6), cos, sin)
    ref_one_norm = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (w.float() + 1.0)).to(
        x.dtype
    )
    ref_one = apply_rotary_pos_emb(ref_one_norm, cos, sin)

    torch.testing.assert_close(out_zero.float(), ref_zero.float(), rtol=1.6e-2, atol=1e-2)
    torch.testing.assert_close(out_one.float(), ref_one.float(), rtol=1.6e-2, atol=1e-2)
    assert (out_zero.float() - ref_zero.float()).abs().mean().item() <= 1e-4
    assert (out_one.float() - ref_one.float()).abs().mean().item() <= 1e-4
    assert (out_zero.float() - out_one.float()).abs().max().item() > 0.1


@pytest.mark.skipif(not (RUN_CUDA_TESTS and torch.cuda.is_available()), reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_cuda_qkv_gemma4_norm_rope_sliding_parity_and_fullgraph():
    from hyperflare_recipes.components.head_norm_rope import qkv_gemma4_norm_rope, rotary_cos_sin

    apply_rotary_pos_emb, rms_norm, rms_norm_no_scale = _gemma4_attn_refs()
    torch.manual_seed(11)
    device = torch.device("cuda")
    tokens, q_heads, kv_heads, dim = 128, 32, 8, 256
    qkv = torch.randn((tokens, (q_heads + 2 * kv_heads) * dim), dtype=torch.bfloat16, device=device)
    qw = torch.randn((dim,), dtype=torch.bfloat16, device=device)
    kw = torch.randn((dim,), dtype=torch.bfloat16, device=device)
    inv_full, inv_active = _make_rotary_inv_freq(dim, 10000.0, proportional=False, device=device)
    pos = torch.arange(tokens, dtype=torch.int64, device=device)
    cos, sin = _ref_cos_sin(pos, inv_full)
    cos_sin = rotary_cos_sin(pos, inv_active)

    q_dim = q_heads * dim
    kv_dim = kv_heads * dim
    ref_q = apply_rotary_pos_emb(rms_norm(qkv[:, :q_dim].view(tokens, q_heads, dim), qw, 1e-6), cos, sin)
    ref_k = apply_rotary_pos_emb(rms_norm(qkv[:, q_dim : q_dim + kv_dim].view(tokens, kv_heads, dim), kw, 1e-6), cos, sin)
    ref_v = rms_norm_no_scale(qkv[:, q_dim + kv_dim :].view(tokens, kv_heads, dim), 1e-6)

    q, k, v = qkv_gemma4_norm_rope(qkv, qw, kw, cos_sin, q_heads=q_heads, kv_heads=kv_heads, head_dim=dim, eps=1e-6)
    torch.testing.assert_close(q.float(), ref_q.float(), rtol=1.6e-2, atol=1e-2)
    torch.testing.assert_close(k.float(), ref_k.float(), rtol=1.6e-2, atol=1e-2)
    torch.testing.assert_close(v.float(), ref_v.float(), rtol=1.6e-2, atol=1e-2)
    assert (q.float() - ref_q.float()).abs().mean().item() <= 1e-4
    assert (k.float() - ref_k.float()).abs().mean().item() <= 1e-4
    assert (v.float() - ref_v.float()).abs().mean().item() <= 1e-4

    compiled = torch.compile(
        lambda x, wq, wk, cs: qkv_gemma4_norm_rope(x, wq, wk, cs, q_heads=q_heads, kv_heads=kv_heads, head_dim=dim, eps=1e-6),
        fullgraph=True,
    )
    qc, kc, vc = compiled(qkv, qw, kw, cos_sin)
    assert torch.equal(q, qc) and torch.equal(k, kc) and torch.equal(v, vc)


@pytest.mark.skipif(not (RUN_CUDA_TESTS and torch.cuda.is_available()), reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1")
def test_cuda_qk_k_q_gemma4_norm_rope_full_keqv_proportional_parity():
    from hyperflare_recipes.components.head_norm_rope import (
        k_gemma4_norm_rope_keqv,
        q_gemma4_norm_rope,
        qk_gemma4_norm_rope_keqv,
        rotary_cos_sin,
    )

    apply_rotary_pos_emb, rms_norm, rms_norm_no_scale = _gemma4_attn_refs()
    torch.manual_seed(19)
    device = torch.device("cuda")
    tokens, q_heads, kv_heads, dim = 128, 32, 4, 512
    q_dim = q_heads * dim
    kv_dim = kv_heads * dim
    qk = torch.randn((tokens, q_dim + kv_dim), dtype=torch.bfloat16, device=device)
    qw = torch.randn((dim,), dtype=torch.bfloat16, device=device)
    kw = torch.randn((dim,), dtype=torch.bfloat16, device=device)
    inv_full, inv_active = _make_rotary_inv_freq(dim, 1000000.0, proportional=True, factor=0.25, device=device)
    pos = torch.arange(tokens, dtype=torch.int64, device=device)
    cos, sin = _ref_cos_sin(pos, inv_full)
    cos_sin = rotary_cos_sin(pos, inv_active)
    assert cos_sin.shape == (tokens, 128)

    ref_q = apply_rotary_pos_emb(rms_norm(qk[:, :q_dim].view(tokens, q_heads, dim), qw, 1e-6), cos, sin)
    k_raw = qk[:, q_dim:].contiguous()
    ref_k = apply_rotary_pos_emb(rms_norm(k_raw.view(tokens, kv_heads, dim), kw, 1e-6), cos, sin)
    ref_v = rms_norm_no_scale(k_raw.view(tokens, kv_heads, dim), 1e-6)
    ref_lo, ref_hi = ref_v[:, :, : dim // 2], ref_v[:, :, dim // 2 :]

    q, k, lo, hi = qk_gemma4_norm_rope_keqv(qk, qw, kw, cos_sin, q_heads=q_heads, kv_heads=kv_heads, head_dim=dim, eps=1e-6)
    assert (q.float() - ref_q.float()).abs().max().item() <= 2e-2
    assert (k.float() - ref_k.float()).abs().max().item() <= 2e-2
    assert (lo.float() - ref_lo.float()).abs().max().item() <= 2e-2
    assert (hi.float() - ref_hi.float()).abs().max().item() <= 2e-2

    k2, lo2, hi2 = k_gemma4_norm_rope_keqv(k_raw, kw, cos_sin, kv_heads=kv_heads, head_dim=dim, eps=1e-6)
    q2 = q_gemma4_norm_rope(qk[:, :q_dim].contiguous(), qw, cos_sin, q_heads=q_heads, head_dim=dim, eps=1e-6)
    assert torch.equal(q, q2) and torch.equal(k, k2) and torch.equal(lo, lo2) and torch.equal(hi, hi2)

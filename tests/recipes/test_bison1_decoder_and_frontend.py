# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Bison-1 FP32 lm_head scoring and template-driven decision metadata."""

import importlib.util
from pathlib import Path
import jinja2
import pytest
import torch

from hyperflare_recipes.recipes.bison1.config import Bison1Config, require_fp32_lm_head
from hyperflare_recipes.recipes.bison1.frontend import (
    DECISION_TEMPLATE,
    build_decision_settings,
)


def _fp32_lm_head_logits(hidden, weight, *, softcap: float | None = 30.0):
    """Reference FP32 lm_head projection with optional Gemma 4 softcapping."""
    import torch.nn.functional as F

    weight_fp32 = weight if weight.dtype == torch.float32 else weight.to(torch.float32)
    logits = F.linear(hidden.to(torch.float32), weight_fp32)
    if softcap is not None:
        if softcap <= 0:
            raise ValueError(f"final_logit_softcapping must be positive, got {softcap}")
        logits = torch.tanh(logits / float(softcap)) * float(softcap)
    return logits

_spec = importlib.util.spec_from_file_location("_test_bison1", Path(__file__).with_name("test_bison1.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_bison1_raw_config, _readout_raw = _mod._bison1_raw_config, _mod._readout_raw


def test_fp32_lm_head_avoids_bf16_quantization_error_at_high_magnitude():
    torch.manual_seed(7)
    hidden = torch.randn(4, 64, dtype=torch.bfloat16) * 4.0
    weight = torch.randn(128, 64, dtype=torch.bfloat16) * 1.5

    fp32_out = _fp32_lm_head_logits(hidden, weight, softcap=30.0)
    assert fp32_out.dtype == torch.float32

    ref = torch.tanh(torch.matmul(hidden.float(), weight.float().t()) / 30.0) * 30.0
    assert torch.allclose(fp32_out, ref, atol=1e-5, rtol=1e-5)

    # Compare against naive BF16 matmul (which introduces quantization jumps at large logit magnitudes).
    bf16_out = torch.tanh((torch.matmul(hidden, weight.t()).float()) / 30.0) * 30.0
    assert float((bf16_out - ref).abs().max()) > float((fp32_out - ref).abs().max())


def test_require_fp32_lm_head_fails_closed_when_disabled():
    cfg_ok = Bison1Config.from_dict(_bison1_raw_config(), readout_raw=_readout_raw(), fp32_lm_head=True)
    require_fp32_lm_head(cfg_ok)

    cfg_bad = Bison1Config.from_dict(_bison1_raw_config(), readout_raw=_readout_raw(), fp32_lm_head=False)
    with pytest.raises(ValueError, match="fp32_lm_head=True"):
        require_fp32_lm_head(cfg_bad)


def test_decision_settings_export_and_template_rendering():
    cfg = Bison1Config.from_dict(_bison1_raw_config(), readout_raw=_readout_raw())
    meta = build_decision_settings(cfg, slot_token_ids=[65, 66, 67])
    assert meta == {
        "max_slots": 256,
        "slot_token_ids": [65, 66, 67],
    }
    assert "has_template" not in meta
    assert "prefix_boundary_token_id" not in meta
    with pytest.raises(ValueError, match="duplicate"):
        build_decision_settings(cfg, slot_token_ids=[65, 65])
    assert "{% mark %}" in DECISION_TEMPLATE

    # Verify byte-for-byte parity with baselabs/bison-1 trained slot prompt.
    tpl = jinja2.Template(DECISION_TEMPLATE.replace("{% mark %}", ""))
    rendered_noul = tpl.render(
        state="hello world",
        question_type="noul",
        instructions="Is this urgent?",
        options=[
            {"label": "A", "name": "yes", "description": None},
            {"label": "B", "name": "no", "description": None},
        ],
        label_list="A, B",
        option_count=2,
    )
    expected_noul = (
        "<bos><|turn>system\n"
        "Apply the question to the state. Choose exactly one of the listed options. "
        "Respond with only its uppercase letter, with no explanation or reasoning.<turn|>\n"
        "<|turn>user\n"
        "<state>\nhello world\n</state>\n\n"
        "Question: Is this urgent?\n\n"
        "Options:\n"
        "A. yes: the statement is true / the answer is yes\n"
        "B. no: the statement is false / the answer is no\n\n"
        "Answer with one letter: A, B.<turn|>\n"
        "<|turn>model\n"
        "<|channel>thought\n"
        "<channel|>"
    )
    assert rendered_noul == expected_noul

    rendered_score = tpl.render(
        state="sample",
        question_type="score",
        instructions="",
        options=[
            {"label": "A", "name": "level 0", "description": "low"},
            {"label": "B", "name": "level 1", "description": "high"},
        ],
        label_list="A, B",
        option_count=2,
    )
    assert "Rate the state: Which level describes the state?" in rendered_score
    assert "A. level 0: low\nB. level 1: high" in rendered_score


def test_bison1_tiled_stages_rejects_audio_and_forwards_max_query_tokens():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.bison1.staged import (
        build_bison1_tiled_stages,
        run_full_attn_mlp_tile,
    )

    gen = SimpleNamespace(
        decoder=SimpleNamespace(
            prefill_tile_size=8192,
            mode="prefill",
            scoring=None,
            vision=None,
            audio=object(),
            ple_embedding=None,
            layers=(),
        ),
        context=None,
        _rows=1,
    )
    assert build_bison1_tiled_stages(gen) is None

    seen: dict = {}

    class _FakeAttn:
        max_query_tokens = 8192

        def attend(self, normalized, tile_full_cs, **kwargs):
            seen.update(kwargs)
            return normalized

    hidden = torch.zeros((4, 8), dtype=torch.bfloat16)
    layer = SimpleNamespace(
        eps=1e-6,
        input_layernorm=torch.ones(8, dtype=torch.bfloat16),
        post_attention_layernorm=torch.ones(8, dtype=torch.bfloat16),
        pre_feedforward_layernorm=torch.ones(8, dtype=torch.bfloat16),
        post_feedforward_layernorm=torch.ones(8, dtype=torch.bfloat16),
        apply_input_norm=lambda x: x,
        apply_post_attn_norm=lambda x: x,
        apply_pre_ffn_norm=lambda x: x,
        apply_post_ffn_norm=lambda x: x,
        gate_proj=lambda x: x,
        up_proj=lambda x: x,
        down_proj=lambda x: x,
        mlp_reduce=lambda x: x,
        layer_scalar=torch.tensor(1.0, dtype=torch.bfloat16),
        self_attn=_FakeAttn(),
    )
    out = run_full_attn_mlp_tile(
        layer,
        hidden,
        torch.arange(4, dtype=torch.int32),
        torch.zeros((4, 8), dtype=torch.bfloat16),
        torch.zeros((4,), dtype=torch.int32),
        torch.zeros((1, 2), dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
    )
    assert out.shape == hidden.shape
    assert seen["max_query_tokens"] == 8192


def test_cute_dispatch_rejects_query_mismatch_and_capture_fallback(monkeypatch):
    from types import SimpleNamespace
    import torch
    from hyperflare_recipes.components import _span_paged_attention_cute_dispatch as dispatch
    from hyperflare_recipes.components._span_paged_attention_cute import SpanPagedPrefillCuteQuery

    q = torch.zeros((4, 8, 512), dtype=torch.bfloat16)
    k_cache = torch.zeros((2, 64, 1, 512), dtype=torch.uint8)
    v_lo = torch.zeros((2, 64, 1, 256), dtype=torch.uint8)
    v_hi = torch.zeros((2, 64, 1, 256), dtype=torch.uint8)
    page_table = torch.zeros((1, 2), dtype=torch.int32)
    lengths = torch.tensor([4], dtype=torch.int32)
    positions = torch.arange(4, dtype=torch.int32)
    span_right = torch.zeros((4,), dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 4], dtype=torch.int32)
    output = torch.zeros((4, 8, 512), dtype=torch.bfloat16)

    wrong_query = SpanPagedPrefillCuteQuery(
        group_size=8,
        page_size=64,
        single_request=False,
        pos_is_i64=False,
        sr_is_i64=False,
    )
    monkeypatch.setattr(dispatch, "plan_from_handle", lambda h: SimpleNamespace(component_id="cmp"))
    monkeypatch.setattr(
        dispatch,
        "require_prepared",
        lambda plan, cid, dev: SimpleNamespace(query=wrong_query, run=lambda *a: None),
    )

    with pytest.raises(ValueError, match="does not match runtime query"):
        dispatch._execute_span_paged_prefill_cute(
            q,
            k_cache,
            v_lo,
            v_hi,
            page_table,
            lengths,
            positions,
            span_right,
            cu_seqlens_q,
            output,
            1.0,
            4,
            True,
            7,
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        dispatch._execute_span_paged_prefill_cute(
            q,
            k_cache,
            v_lo,
            v_hi,
            page_table,
            lengths,
            positions,
            span_right,
            cu_seqlens_q,
            output,
            1.0,
            4,
            True,
            -1,
        )

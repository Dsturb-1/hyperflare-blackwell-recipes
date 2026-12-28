# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Bison-1 FP32 lm_head scoring and template-driven decision metadata."""

import importlib.util
from pathlib import Path
import jinja2
import pytest
import torch

from hyperflare_recipes.recipes.bison1.config import Bison1Config
from hyperflare_recipes.recipes.bison1.decoder import fp32_lm_head_logits, require_fp32_lm_head
from hyperflare_recipes.recipes.bison1.frontend import (
    DECISION_TEMPLATE,
    build_decision_settings,
)

_spec = importlib.util.spec_from_file_location("_test_bison1", Path(__file__).with_name("test_bison1.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_bison1_raw_config, _readout_raw = _mod._bison1_raw_config, _mod._readout_raw


def test_fp32_lm_head_avoids_bf16_quantization_error_at_high_magnitude():
    torch.manual_seed(7)
    hidden = torch.randn(4, 64, dtype=torch.bfloat16) * 4.0
    weight = torch.randn(128, 64, dtype=torch.bfloat16) * 1.5

    fp32_out = fp32_lm_head_logits(hidden, weight, softcap=30.0)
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
    meta = build_decision_settings(cfg, slot_token_ids=[65, 66, 67], prefix_boundary_token_id=106)
    assert meta == {
        "has_template": True,
        "max_slots": 256,
        "slot_token_ids": [65, 66, 67],
        "prefix_boundary_token_id": 106,
    }
    with pytest.raises(ValueError, match="duplicate"):
        build_decision_settings(cfg, slot_token_ids=[65, 65])
    meta_mark = build_decision_settings(cfg, slot_token_ids=[65, 66])
    assert "prefix_boundary_token_id" not in meta_mark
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

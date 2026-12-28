# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Bison-1 SM120 NVFP4 (`nvfp4_mlp_only`) weight-plan validation."""

import importlib.util
from pathlib import Path
import pytest

from hyperflare_recipes.recipes.bison1.config import Bison1Config
from hyperflare_recipes.recipes.bison1.weights import validate_bison1_weight_plan

_spec = importlib.util.spec_from_file_location("_test_bison1", Path(__file__).with_name("test_bison1.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_bison1_raw_config, _readout_raw = _mod._bison1_raw_config, _mod._readout_raw


def test_nvfp4_mlp_only_plan_passes_with_180_mlp_layers_and_fp32_lm_head():
    cfg = Bison1Config.from_dict(_bison1_raw_config(nvfp4=True), readout_raw=_readout_raw())
    plan = validate_bison1_weight_plan(cfg)
    assert plan.is_nvfp4 is True
    assert plan.quantized_mlp_count == 180
    assert plan.group_size == 16
    assert plan.fp32_lm_head is True


def test_unquantized_reference_plan_passes():
    cfg = Bison1Config.from_dict(_bison1_raw_config(nvfp4=False), readout_raw=_readout_raw())
    plan = validate_bison1_weight_plan(cfg)
    assert plan.is_nvfp4 is False
    assert plan.quantized_mlp_count == 0
    assert plan.fp32_lm_head is True


def test_rejects_quantized_attention_lm_head_or_unsupported_fp8():
    # Quantizing self_attn must fail closed.
    bad_attn = _bison1_raw_config(nvfp4=True)
    bad_attn["quantization_config"]["ignore"].remove("model.language_model.layers.0.self_attn*")
    cfg_attn = Bison1Config.from_dict(bad_attn, readout_raw=_readout_raw())
    with pytest.raises(ValueError, match="nvfp4_mlp_only permits MLP projections only"):
        validate_bison1_weight_plan(cfg_attn)

    # Quantizing lm_head must fail closed.
    bad_head = _bison1_raw_config(nvfp4=True)
    bad_head["quantization_config"]["ignore"].remove("lm_head")
    cfg_head = Bison1Config.from_dict(bad_head, readout_raw=_readout_raw())
    with pytest.raises(ValueError, match="forbids quantizing lm_head"):
        validate_bison1_weight_plan(cfg_head)

    # Unsupported compressed-tensors per-channel FP8 must fail closed.
    fp8 = _bison1_raw_config(nvfp4=False)
    fp8["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {
                "format": "float-quantized",
                "weights": {"num_bits": 8, "strategy": "channel", "type": "float"},
                "targets": ["*mlp*"],
            }
        },
        "ignore": ["lm_head"],
    }
    cfg_fp8 = Bison1Config.from_dict(fp8, readout_raw=_readout_raw())
    with pytest.raises(ValueError, match="SM120 NVFP4"):
        validate_bison1_weight_plan(cfg_fp8)


def test_rejects_wrong_prefix_or_out_of_range_layer_indices_with_matching_count():
    from dataclasses import replace

    cfg = Bison1Config.from_dict(_bison1_raw_config(nvfp4=True), readout_raw=_readout_raw())
    tampered = dict(cfg.model.quantization)
    # Replace one valid MLP projection with an out-of-range layer index keeping total count == 180.
    removed = f"{cfg.model.text_prefix}.layers.0.mlp.gate_proj"
    spec = tampered.pop(removed)
    tampered[f"{cfg.model.text_prefix}.layers.{cfg.model.num_layers}.mlp.gate_proj"] = spec
    bad_cfg = replace(cfg, model=replace(cfg.model, quantization=tampered))
    with pytest.raises(ValueError, match="exact MLP layer coverage"):
        validate_bison1_weight_plan(bad_cfg)

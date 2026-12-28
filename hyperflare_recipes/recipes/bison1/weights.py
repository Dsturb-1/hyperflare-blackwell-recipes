# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 NVFP4 (nvfp4_mlp_only) weight-plan validation for Baselabs Bison-1.

Accepts unquantized BF16 reference checkpoints and SM120 ModelOpt NVFP4
(`nvfp4_mlp_only`: MLP gate/up/down quantized with group_size=16; attention,
norms, embeddings, and FP32 `lm_head` unquantized). Rejects unsupported
quantization layouts such as `compressed-tensors` per-channel FP8.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Bison1Config, require_fp32_lm_head

_ALLOWED_NVFP4_MLP_SUFFIXES = (".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj")


@dataclass(frozen=True)
class Bison1WeightPlan:
    """Validated weight quantization layout for Bison-1 on SM120."""

    is_nvfp4: bool
    quantized_mlp_count: int
    group_size: int | None
    fp32_lm_head: bool


def validate_bison1_weight_plan(config: Bison1Config) -> Bison1WeightPlan:
    """Validate that Bison-1 uses either unquantized weights or strict `nvfp4_mlp_only`."""
    require_fp32_lm_head(config)
    quant = config.model.quantization
    if not quant:
        return Bison1WeightPlan(
            is_nvfp4=False,
            quantized_mlp_count=0,
            group_size=None,
            fp32_lm_head=True,
        )

    if "lm_head" in quant:
        raise ValueError("Bison-1 forbids quantizing lm_head (must remain FP32)")

    for name, spec in quant.items():
        algo = spec.get("quant_algo")
        group_size = spec.get("group_size")
        if algo != "NVFP4" or group_size != 16:
            raise ValueError(
                f"Bison-1 supports unquantized BF16 or SM120 NVFP4 (group_size=16) only; "
                f"layer {name!r} declared {algo!r} (group_size={group_size!r})"
            )
        if not name.endswith(_ALLOWED_NVFP4_MLP_SUFFIXES):
            raise ValueError(
                f"Bison-1 nvfp4_mlp_only permits MLP projections only; "
                f"unexpected quantized layer {name!r}"
            )

    expected_keys = {
        f"{config.model.text_prefix}.layers.{i}.mlp.{proj}"
        for i in range(config.model.num_layers)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    actual_keys = set(quant)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"Bison-1 nvfp4_mlp_only expects exact MLP layer coverage ({len(expected_keys)} projections); "
            f"missing={len(missing)} (e.g. {missing[:3]}), extra={len(extra)} (e.g. {extra[:3]})"
        )

    return Bison1WeightPlan(
        is_nvfp4=True,
        quantized_mlp_count=len(quant),
        group_size=16,
        fp32_lm_head=True,
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in FP32 lm_head scoring for Baselabs Bison-1 slot-decision readout."""

from __future__ import annotations

from .config import Bison1Config


def require_fp32_lm_head(config: Bison1Config) -> None:
    """Fail closed if FP32 lm_head scoring is disabled for Bison-1."""
    if not config.fp32_lm_head:
        raise ValueError(
            "Bison-1 slot_lm readout requires fp32_lm_head=True to prevent BF16 "
            "logit quantization jumps at decision-token magnitudes"
        )


def fp32_lm_head_logits(hidden, weight, *, softcap: float | None = 30.0):
    """Project hidden states through lm_head in FP32 with optional Gemma 4 softcapping.

    Args:
        hidden: `[..., hidden_size]` (typically BF16 from decoder final norm)
        weight: `[vocab_size, hidden_size]` (embedding / lm_head weights)
        softcap: optional positive softcap (`30.0` for Gemma 4 / Bison-1)
    Returns:
        FP32 logits `[..., vocab_size]`.
    """
    import torch
    import torch.nn.functional as F

    weight_fp32 = weight if weight.dtype == torch.float32 else weight.to(torch.float32)
    logits = F.linear(hidden.to(torch.float32), weight_fp32)
    if softcap is not None:
        if softcap <= 0:
            raise ValueError(f"final_logit_softcapping must be positive, got {softcap}")
        logits = torch.tanh(logits / float(softcap)) * float(softcap)
    return logits


class FP32HeadProjection:
    """Picklable FP32 lm_head projection callable for CompilePool workers."""

    def __init__(self, head_fp32, *, softcap: float | None = None):
        self.head_fp32 = head_fp32
        self.softcap = softcap

    def __call__(self, hidden):
        return fp32_lm_head_logits(hidden, self.head_fp32, softcap=self.softcap)

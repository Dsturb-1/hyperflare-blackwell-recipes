# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration and slot-decision metadata validation for Baselabs Bison-1."""

from dataclasses import dataclass
import json
from pathlib import Path

from hyperflare_recipes.recipes.gemma4.config import ModelConfig as Gemma4ModelConfig

READOUT_FILENAME = "readout.json"
EXPECTED_READOUT = "slot_lm"
EXPECTED_FULL_ATTENTION = "block_bidirectional"
EXPECTED_SLIDING_ATTENTION = "causal"
DEFAULT_MAX_SLOTS = 256
DEFAULT_HEAD_DIM = 256


@dataclass(frozen=True)
class SlotDecisionMetadata:
    """Validated slot-decision modeling overrides declared by a Bison-1 checkpoint."""

    readout: str
    head_dim: int
    n_slots: int
    full_attention_mode: str
    sliding_attention_mode: str


def parse_slot_decision_metadata(
    raw: dict,
    readout_raw: dict | None = None,
) -> SlotDecisionMetadata:
    """Validate `baseten_modeling_overrides` (and optional `readout.json`) fail-closed."""
    overrides = raw.get("baseten_modeling_overrides")
    if not isinstance(overrides, dict) or not overrides:
        raise ValueError("Bison-1 requires a nonempty baseten_modeling_overrides block in config.json")

    readout = overrides.get("readout")
    if readout != EXPECTED_READOUT:
        raise ValueError(f"Bison-1 requires readout={EXPECTED_READOUT!r}, got {readout!r}")

    n_slots = overrides.get("n_slots")
    if type(n_slots) is not int or not 1 <= n_slots <= DEFAULT_MAX_SLOTS:
        raise ValueError(f"Bison-1 requires integer n_slots in [1, {DEFAULT_MAX_SLOTS}], got {n_slots!r}")

    head_dim = overrides.get("head_dim")
    if type(head_dim) is not int or head_dim <= 0:
        raise ValueError(f"Bison-1 requires positive integer head_dim, got {head_dim!r}")

    attention = overrides.get("attention")
    if not isinstance(attention, dict):
        raise ValueError("Bison-1 requires baseten_modeling_overrides.attention mapping")
    full_mode = attention.get("full_attention")
    sliding_mode = attention.get("sliding_attention")
    if full_mode != EXPECTED_FULL_ATTENTION:
        raise ValueError(
            f"Bison-1 requires attention.full_attention={EXPECTED_FULL_ATTENTION!r}, got {full_mode!r}"
        )
    if sliding_mode != EXPECTED_SLIDING_ATTENTION:
        raise ValueError(
            f"Bison-1 requires attention.sliding_attention={EXPECTED_SLIDING_ATTENTION!r}, got {sliding_mode!r}"
        )

    if readout_raw is not None:
        if not isinstance(readout_raw, dict):
            raise ValueError("Bison-1 readout.json must be a JSON object")
        for key, expected in (("readout", readout), ("head_dim", head_dim), ("n_slots", n_slots)):
            actual = readout_raw.get(key)
            if actual != expected:
                raise ValueError(
                    f"Bison-1 readout.json mismatch for {key}: expected {expected!r}, got {actual!r}"
                )

    return SlotDecisionMetadata(
        readout=readout,
        head_dim=head_dim,
        n_slots=n_slots,
        full_attention_mode=full_mode,
        sliding_attention_mode=sliding_mode,
    )


def normalize_bison1_text_config(raw: dict) -> dict:
    """Normalize zero-padded `per_layer_config` keys and strip overrides before Gemma 4 parsing."""
    text = raw.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("Bison-1 config.json must contain a text_config mapping")

    normalized_text = dict(text)
    per_layer = normalized_text.get("per_layer_config")
    if isinstance(per_layer, dict) and per_layer:
        canonical_per_layer: dict = {}
        for raw_key, entry in per_layer.items():
            if isinstance(raw_key, str) and raw_key.isascii() and raw_key.isdigit():
                canonical_key = str(int(raw_key))
            else:
                canonical_key = raw_key
            if canonical_key in canonical_per_layer:
                raise ValueError(f"Bison-1 per_layer_config contains duplicate layer index {canonical_key!r}")
            canonical_per_layer[canonical_key] = entry
        normalized_text["per_layer_config"] = canonical_per_layer

    normalized = dict(raw)
    normalized.pop("baseten_modeling_overrides", None)
    normalized["text_config"] = normalized_text
    return normalized


@dataclass(frozen=True)
class Bison1Config:
    """Complete structural and slot-decision configuration for Baselabs Bison-1."""

    model: Gemma4ModelConfig
    slot_decision: SlotDecisionMetadata
    fp32_lm_head: bool = True

    @classmethod
    def load(cls, snapshot: str | Path) -> "Bison1Config":
        root = Path(snapshot)
        config_path = root / "config.json"
        readout_path = root / READOUT_FILENAME
        if not readout_path.is_file():
            raise ValueError(f"Bison-1 checkpoint is missing required {READOUT_FILENAME}: {readout_path}")
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        readout_raw = json.loads(readout_path.read_text(encoding="utf-8"))
        return cls.from_dict(raw, readout_raw=readout_raw)

    @classmethod
    def from_dict(cls, raw: dict, *, readout_raw: dict | None = None, fp32_lm_head: bool = True) -> "Bison1Config":
        slot_decision = parse_slot_decision_metadata(raw, readout_raw=readout_raw)
        normalized = normalize_bison1_text_config(raw)
        model = Gemma4ModelConfig.from_dict(normalized)
        if model.enable_moe:
            raise ValueError("Bison-1 recipe targets dense Gemma 4 slot-decision checkpoints, not MoE")
        if not model.attention_k_eq_v:
            raise ValueError("Bison-1 requires attention_k_eq_v=True on full-attention layers")
        if model.ple_dim > 0:
            raise ValueError(
                f"Bison-1 recipe does not support per-layer embeddings (hidden_size_per_layer_input={model.ple_dim})"
            )
        if model.first_kv_shared_layer < model.num_layers:
            raise ValueError(
                "Bison-1 recipe does not support KV-shared layers "
                f"(first_kv_shared_layer={model.first_kv_shared_layer} < num_layers={model.num_layers})"
            )
        return cls(model=model, slot_decision=slot_decision, fp32_lm_head=fp32_lm_head)

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        return tuple(idx for idx in range(self.model.num_layers) if not self.model.is_sliding(idx))


def require_fp32_lm_head(config: Bison1Config) -> None:
    """Fail closed if FP32 lm_head scoring is disabled for Bison-1."""
    if not config.fp32_lm_head:
        raise ValueError(
            "Bison-1 slot_lm readout requires fp32_lm_head=True to prevent BF16 "
            "logit quantization jumps at decision-token magnitudes"
        )

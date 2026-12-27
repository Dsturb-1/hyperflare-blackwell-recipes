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
    """Normalize Bison-1 `per_layer_config` into Gemma 4 `ModelConfig` fields without mutating `raw`."""
    text = raw.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("Bison-1 config.json must contain a text_config mapping")

    normalized_text = dict(text)
    layers = normalized_text.get("layer_types")
    per_layer = normalized_text.get("per_layer_config")

    if normalized_text.get("global_head_dim") is None and isinstance(per_layer, dict) and isinstance(layers, list):
        full_indices = [idx for idx, kind in enumerate(layers) if kind == "full_attention"]
        if not full_indices:
            raise ValueError("Bison-1 layer_types must include at least one full_attention layer")
        head_dims = set()
        kv_heads = set()
        for idx in full_indices:
            entry = per_layer.get(f"{idx:02d}") or per_layer.get(str(idx))
            if not isinstance(entry, dict):
                raise ValueError(f"Bison-1 per_layer_config missing full_attention layer {idx:02d}")
            head_dims.add(entry.get("head_dim"))
            if "num_key_value_heads" in entry:
                kv_heads.add(entry["num_key_value_heads"])
        if len(head_dims) != 1:
            raise ValueError(f"Bison-1 full_attention layers must share one head_dim, got {sorted(head_dims)!r}")
        normalized_text["global_head_dim"] = next(iter(head_dims))
        if normalized_text.get("num_global_key_value_heads") is None and kv_heads:
            if len(kv_heads) != 1:
                raise ValueError(
                    f"Bison-1 full_attention layers must share one num_key_value_heads, got {sorted(kv_heads)!r}"
                )
            normalized_text["num_global_key_value_heads"] = next(iter(kv_heads))

    normalized_text.pop("per_layer_config", None)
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
        return cls(model=model, slot_decision=slot_decision, fp32_lm_head=fp32_lm_head)

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        return tuple(idx for idx in range(self.model.num_layers) if not self.model.is_sliding(idx))

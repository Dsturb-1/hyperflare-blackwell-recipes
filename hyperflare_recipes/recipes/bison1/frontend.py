# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Template-driven decision metadata and Jinja template for Baselabs Bison-1."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import string

from .config import Bison1Config

_LABELS = tuple(string.ascii_uppercase)
# Two-letter uppercase pairs that tokenize into multiple tokens under Gemma 4 / Bison-1's tokenizer
# and are excluded from the 256 single-token slot label table.
_NOT_ONE_TOKEN = frozenset({
    "BQ", "BZ", "CJ", "CQ", "CZ", "DQ", "DZ", "EJ", "EY", "FJ", "FQ", "FV", "FZ",
    "GJ", "GK", "GQ", "GZ", "HJ", "IY", "JF", "JG", "JH", "JL", "JN", "JQ",
})
_PAIRS = tuple(a + b for a in _LABELS for b in _LABELS if a + b not in _NOT_ONE_TOKEN)
SLOT_LABELS: tuple[str, ...] = _LABELS + _PAIRS[: 256 - len(_LABELS)]

# Generic Jinja template rendered by Helios when FrontendSettings.decision is declared.
# Matches baselabs/bison-1's trained PrefixLM slot prompt byte-for-byte, with `{% mark %}`
# marking the exact boundary between the shared state prefix [0..p) and the question suffix [p..N).
DECISION_TEMPLATE = (
    "<bos><|turn>system\n"
    "Apply the question to the state. Choose exactly one of the listed options. "
    "Respond with only its uppercase letter, with no explanation or reasoning.<turn|>\n"
    "<|turn>user\n"
    "<state>\n"
    "{{ state }}\n"
    "</state>\n\n"
    "{% mark %}"
    '{% if question_type == "score" %}Rate the state:{% else %}Question:{% endif %} '
    "{% if instructions %}{{ instructions }}"
    '{% elif question_type == "noul" %}Is the statement true, or is the answer to the question yes?'
    '{% elif question_type == "choice" %}Which option applies to the state?'
    "{% else %}Which level describes the state?{% endif %}\n\n"
    "Options:"
    "{% for opt in options %}\n"
    "{{ opt.label }}. {{ opt.name }}"
    "{% if opt.description is none %}"
    '{% if question_type == "noul" %}'
    '{% if opt.name == "yes" %}: the statement is true / the answer is yes'
    "{% else %}: the statement is false / the answer is no{% endif %}"
    "{% endif %}"
    "{% elif opt.description %}: {{ opt.description }}{% endif %}"
    "{% endfor %}\n\n"
    "Answer with one {% if option_count <= 26 %}letter{% else %}label{% endif %}: "
    "{{ label_list }}.<turn|>\n"
    "<|turn>model\n"
    "<|channel>thought\n"
    "<channel|>"
)


def resolve_slot_token_ids(snapshot: Path, n_slots: int = 256) -> list[int]:
    """Resolve and verify single-token IDs for Bison-1's slot labels from tokenizer.json."""
    from tokenizers import Tokenizer

    if not 1 <= n_slots <= len(SLOT_LABELS):
        raise ValueError(f"n_slots must be in [1, {len(SLOT_LABELS)}], got {n_slots}")
    tokenizer = Tokenizer.from_file(str(Path(snapshot) / "tokenizer.json"))
    ids: list[int] = []
    for label in SLOT_LABELS[:n_slots]:
        encoded = tokenizer.encode(label, add_special_tokens=False).ids
        if len(encoded) != 1:
            raise ValueError(
                f"Bison-1 slot label {label!r} did not tokenize to a single token: {encoded}"
            )
        ids.append(int(encoded[0]))
    if len(set(ids)) != len(ids):
        raise ValueError("Bison-1 slot_token_ids contain duplicate token IDs")
    return ids


def build_decision_settings(
    config: Bison1Config,
    *,
    slot_token_ids: Sequence[int],
    prefix_boundary_token_id: int | None = None,
    has_template: bool = True,
) -> dict:
    """Build generic `FrontendSettings.decision` metadata from validated Bison-1 config."""
    if type(has_template) is not bool:
        raise TypeError("decision has_template must be a bool")
    max_slots = config.slot_decision.n_slots
    ids = [int(tok) for tok in slot_token_ids]
    if not ids or len(ids) > max_slots:
        raise ValueError(f"slot_token_ids count must be in [1, {max_slots}], got {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError("slot_token_ids contains duplicate token IDs")
    if any(tok < 0 or tok >= config.model.vocabulary for tok in ids):
        raise ValueError("slot_token_ids contains out-of-vocabulary token ID")
    result: dict = {
        "has_template": has_template,
        "max_slots": max_slots,
        "slot_token_ids": ids,
    }
    if prefix_boundary_token_id is not None:
        boundary = int(prefix_boundary_token_id)
        if boundary < 0 or boundary >= config.model.vocabulary:
            raise ValueError(f"prefix_boundary_token_id out of vocabulary: {boundary}")
        result["prefix_boundary_token_id"] = boundary
    return result

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bison-1 model contract extending Gemma 4 with generic PREFILL_SPAN_RIGHT."""

from functools import partial
import torch

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.recipes.gemma4.config import PAGE_TOKENS
from hyperflare_recipes.recipes.gemma4.contract import FRONTEND, checkpoint_encoding
from hyperflare_recipes.recipes.gemma4.pool import resolve_kv_dtype


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary,
    world_size: int = 1,
    mtp: bool = False,
    vision: bool = False,
    image_slots: int = 0,
    audio: bool = False,
    audio_slots: int = 0,
    config=None,
):
    if audio or audio_slots:
        raise ValueError(
            f"Bison-1 recipe is text-only and does not support audio (audio={audio}, audio_slots={audio_slots})"
        )
    del world_size, mtp, vision, image_slots
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()}}
    for kind in ("prefill", "terminal_prefill", "scored_prefill"):
        if kind in inputs:
            inputs[kind] = {
                **inputs[kind],
                "prefill_span_right": c.binding("prefill_span_right", p.PREFILL_SPAN_RIGHT, p.PACKED_TOKEN),
            }
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    pending = c.state_view("request_pending_token", 8)
    regions = [
        c.history_region(
            buffers,
            f"cache.{name}",
            tensor,
            p.PAGED_KEY_VALUE,
            replicated=(
                config is not None
                and config.layer_kv_heads(int(name.split(".")[0].removeprefix("layer"))) == 1
            ),
        )
        for name, tensor in pool.pages.items()
    ]
    kv_dtype = resolve_kv_dtype(getattr(pool, "kv_dtype", torch.float8_e4m3fn))
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(
            pool,
            regions,
            buffers,
            field_encoding=partial(checkpoint_encoding, kv_dtype=kv_dtype),
        ),
        regions=[
            dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0),
            *regions,
        ],
        graphs=c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending, cursor=None),
        frontend=FRONTEND,
    )

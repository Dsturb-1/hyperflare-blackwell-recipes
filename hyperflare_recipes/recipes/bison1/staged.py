# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable intra-layer tiled staged compilation for long-context Bison-1 prefill.

Exact trained PrefixLM attention requires every full-attention layer to see the
complete logical prefix block `[0..prefix_len)` before committing layer outputs.
At 131,072-token capacity, materializing untiled intermediate attention and MLP
activations across all tokens would consume ~20+ GiB of transient graph scratch.

For prefill capacities larger than `PREFILL_TILE_TOKENS` (8,192), each layer
tiles token-local work into `T`-token slices (8,192 or 4,096) while preserving
exact semantics:
- `_Bison1TiledBeginStage` computes compact rotary `(cos, sin)` tables once per
  graph execution (`sliding_cs_tiles` `[num_tiles, T, 256]` and `full_cs_tiles`
  `[num_tiles, T, 128]` = 96 MiB total at 131k) instead of recomputing per layer.
- Sliding-window causal layers (50/60) process tiles sequentially in order,
  staging the 1,024-token circular window from `history_key`/`history_value` and
  committing each tile's live tail via `commit_circular_kv` (no-op on empty
  trailing tiles).
- Full-attention PrefixLM layers (10/60) execute two passes across tiles:
  Pass 1 writes K and V for all live tokens into the paged KV cache;
  Pass 2 computes Q and runs `paged_span_prefill` against the full paged KV
  cache using each token's true absolute position and `PREFILL_SPAN_RIGHT`
  extent, followed by O-projection and MLP, mutating `hidden_tiles[t]` in place.

Using Ignition's `CompiledStage` with indexed carry reads and `writes=()` in-place
tile mutation collapses 60 layers x up to 16 tiles into three reusable compiled
templates shared across all tiled capacities, keeping graph pool memory near
~2.5 GiB on SM120.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes.gemma4.attention import (
    apply_rotary_pos_emb,
    rms_norm,
    unpack_compact_rope,
)
from hyperflare_recipes.recipes.gemma4.decoder import softcap_logits

PREFILL_TILE_TOKENS = 8192
_FALLBACK_TILE_TOKENS = 4096


def resolve_prefill_tile_size(tokens: int) -> int | None:
    """Return the intra-layer prefill tile size for `tokens`, or None when untiled."""
    if tokens <= PREFILL_TILE_TOKENS:
        return None
    if tokens % PREFILL_TILE_TOKENS == 0:
        return PREFILL_TILE_TOKENS
    if tokens % _FALLBACK_TILE_TOKENS == 0:
        return _FALLBACK_TILE_TOKENS
    return None


class _TileMetadata(NamedTuple):
    starts: torch.Tensor
    lengths: torch.Tensor
    state_rows: torch.Tensor
    query_start_loc: torch.Tensor
    max_query_tokens: int


class _FinishMetadata(NamedTuple):
    token_ids: torch.Tensor
    query_start_loc: torch.Tensor


def _apply_layer_norm(layer, method_name: str, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    fn = getattr(layer, method_name, None)
    if fn is not None:
        return fn(x)
    return rms_norm(x, weight, layer.eps)


def unsupported_bison1_tiled_feature(decoder) -> str | None:
    """Return a descriptive reason when `decoder` attaches features unsupported by tiled prefill."""
    if getattr(decoder, "scoring", None) is not None:
        return "prompt scoring"
    if getattr(decoder, "vision", None) is not None:
        return "vision"
    if getattr(decoder, "audio", None) is not None:
        return "audio"
    if getattr(decoder, "ple_embedding", None) is not None:
        return "per-layer embeddings (PLE)"
    for layer in getattr(decoder, "layers", ()):
        if getattr(layer, "moe", None) is not None:
            return "MoE layers"
        if getattr(layer, "ple_gate", None) is not None:
            return "per-layer embedding gates (PLE)"
        attn = getattr(layer, "self_attn", None)
        if attn is not None and getattr(attn, "shared_kv", False):
            return "KV-shared layers"
    return None


def _apply_mlp(layer, residual: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
    apply_block = getattr(layer, "apply_mlp_block", None)
    if apply_block is not None:
        return apply_block(residual, attn_out)
    hidden = residual + _apply_layer_norm(layer, "apply_post_attn_norm", attn_out, layer.post_attention_layernorm)
    mlp_in = _apply_layer_norm(layer, "apply_pre_ffn_norm", hidden, layer.pre_feedforward_layernorm)
    gate = layer.gate_proj(mlp_in)
    up = layer.up_proj(mlp_in)
    activation = F.gelu(gate, approximate="tanh") * up
    mlp_out = layer.mlp_reduce(layer.down_proj(activation))
    out = hidden + _apply_layer_norm(layer, "apply_post_ffn_norm", mlp_out, layer.post_feedforward_layernorm)
    return out * layer.layer_scalar.to(out.dtype)


def _rebase_layer_caches(layer) -> None:
    """Rebase pool-backed cache slices to zero storage offset for stage template reuse."""
    from ignition.preparation.aot import rebase_view

    attn = layer.self_attn
    if layer.is_sliding:
        attn.history_key = rebase_view(attn.history_key)
        attn.history_value = rebase_view(attn.history_value)
        if attn.staging is not None:
            attn.staging.history_key = rebase_view(attn.staging.history_key)
            attn.staging.history_value = rebase_view(attn.staging.history_value)
    else:
        attn.key_cache = rebase_view(attn.key_cache)
        attn.value_lo_cache = rebase_view(attn.value_lo_cache)
        attn.value_hi_cache = rebase_view(attn.value_hi_cache)
        for writer in (attn.writer_v, attn.writer_k):
            for key in ("k_cache", "v_cache"):
                if key in writer.arguments and writer.arguments[key] is not None:
                    writer.arguments[key] = rebase_view(writer.arguments[key])


def run_sliding_tile(
    layer,
    tile_hidden: torch.Tensor,
    tile_sliding_cs: torch.Tensor,
    tile_offset: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    state_rows: torch.Tensor,
    tile_size: int,
) -> torch.Tensor:
    """Execute one causal sliding-window layer on a single `[tile_size, hidden]` slice."""
    from hyperflare_recipes.components.head_norm_rope import qkv_gemma4_norm_rope
    from hyperflare_recipes.components.window_attention import commit_circular_kv

    attn = layer.self_attn
    eps = layer.eps
    tile_start = starts + tile_offset
    rem = (lengths.to(torch.int64) - tile_offset).clamp(0, tile_size).to(torch.int32)
    tile_qsl = torch.cat((torch.zeros_like(rem), rem))
    tile_meta = _TileMetadata(tile_start, rem, state_rows, tile_qsl, tile_size)

    normalized = _apply_layer_norm(layer, "apply_input_norm", tile_hidden, layer.input_layernorm)

    qkv_proj = getattr(attn, "qkv_proj", None)
    if qkv_proj is not None:
        query, key, value = qkv_gemma4_norm_rope(
            qkv_proj(normalized),
            attn.q_norm,
            attn.k_norm,
            tile_sliding_cs,
            q_heads=attn.heads,
            kv_heads=attn.kv_heads,
            head_dim=attn.dim,
            eps=eps,
        )
    else:
        cos, sin = unpack_compact_rope(tile_sliding_cs, attn.dim)
        raw_q = attn.q_proj(normalized)
        q = rms_norm(raw_q.view(tile_size, attn.heads, attn.dim), attn.q_norm, eps)
        query = apply_rotary_pos_emb(q, cos, sin)
        key, value = attn._project_kv(normalized, cos, sin, tile_size)

    staged_key, staged_value = attn.staging(key, value, metadata=tile_meta)
    staged_lengths = torch.where(
        rem > 0, tile_start.clamp(max=attn.window).int() + rem, 0
    )
    paged_query = query if attn.prefill_query_scale is None else query * attn.prefill_query_scale
    attended = attn.attention(
        paged_query,
        k_cache=staged_key,
        v_cache=staged_value,
        page_table=attn.staged_pages,
        cache_seqlens=staged_lengths,
        cu_seqlens_q=tile_qsl,
    )
    commit_circular_kv(key, value, attn.history_key, attn.history_value, tile_meta, rem)
    attn_out = attn.reduce(attn.o_proj(attended.reshape(tile_size, -1)))
    return _apply_mlp(layer, tile_hidden, attn_out)


def run_full_kv_tile(
    layer,
    tile_hidden: torch.Tensor,
    tile_full_cs: torch.Tensor,
    tile_slots: torch.Tensor,
) -> None:
    """Pass 1 for a full-attention PrefixLM layer: project and write K/V for one tile."""
    normalized = _apply_layer_norm(layer, "apply_input_norm", tile_hidden, layer.input_layernorm)
    layer.self_attn.write_kv(normalized, tile_full_cs, slots=tile_slots)


def run_full_attn_mlp_tile(
    layer,
    tile_hidden: torch.Tensor,
    tile_pos: torch.Tensor,
    tile_full_cs: torch.Tensor,
    tile_span_right: torch.Tensor,
    page_table: torch.Tensor,
    cache_lengths: torch.Tensor,
) -> torch.Tensor:
    """Pass 2 for a full-attention PrefixLM layer: exact span attention over full KV + MLP."""
    if page_table.shape[0] != 1:
        raise ValueError(
            f"Bison-1 tiled full attention requires a single-request page_table (rows=1), got {page_table.shape[0]}"
        )
    normalized = _apply_layer_norm(layer, "apply_input_norm", tile_hidden, layer.input_layernorm)
    attn_out = layer.self_attn.attend(
        normalized,
        tile_full_cs,
        page_table_row=page_table[0],
        lengths=cache_lengths,
        positions=tile_pos,
        span_right=tile_span_right,
        max_query_tokens=layer.self_attn.max_query_tokens,
    )
    return _apply_mlp(layer, tile_hidden, attn_out)


class _Bison1TiledBeginStage:
    """Validate batch, unpack metadata, run embedding, and precompute tiled RoPE carries."""

    def __init__(self, gen, *, tokens: int, tile_size: int):
        self.batch = gen.batch
        self.validation = gen.validation
        self.sequence = gen.sequence
        self.sample = gen.sample
        self.rows = gen._rows
        self.embedding = gen.decoder.embedding
        self.embed_scale = gen.decoder.embed_scale
        self.full_span_right = gen.decoder.full_prefill_span_right
        self.sliding_rotary_inv_freq = gen.decoder.sliding_rotary_inv_freq
        self.full_rotary_inv_freq = gen.decoder.full_rotary_inv_freq
        self.sliding_cs_dim = int(self.sliding_rotary_inv_freq.shape[0]) * 2
        self.full_cs_dim = int(self.full_rotary_inv_freq.shape[0]) * 2
        self.tokens = tokens
        self.tile_size = tile_size
        self.num_tiles = tokens // tile_size
        self.hidden = gen.decoder.config.hidden

    def __call__(self):
        from hyperflare_recipes.components.head_norm_rope import rotary_cos_sin
        from hyperflare_recipes.recipes.gemma4.attention import cache_bindings
        from ignition.components.grammar_delivery import publish_single_token_grammar_proposals

        validation, present = self.batch.validate()
        m = self.batch.begin(self.validation(validation), present=present)
        if self.sample:
            b = self.batch.inputs
            publish_single_token_grammar_proposals(
                self.batch.requests,
                b.row_slot_ids[: self.rows],
                b.row_generations[: self.rows],
                b.live_rows,
                self.sequence,
            )
        hidden = (
            self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1]) * self.embed_scale
        ).view(self.num_tiles, self.tile_size, self.hidden)
        sliding_cs = rotary_cos_sin(m.positions, self.sliding_rotary_inv_freq).view(
            self.num_tiles, self.tile_size, self.sliding_cs_dim
        )
        full_cs = rotary_cos_sin(m.positions, self.full_rotary_inv_freq).view(
            self.num_tiles, self.tile_size, self.full_cs_dim
        )
        cache_meta = cache_bindings(m)
        tile_offsets = torch.arange(
            0, self.tokens, self.tile_size, dtype=torch.int64, device=m.positions.device
        ).view(self.num_tiles, 1)
        span_source = m.prefill_span_right if m.prefill_span_right is not None else self.full_span_right
        return (
            hidden,
            m.positions.view(self.num_tiles, self.tile_size),
            sliding_cs,
            full_cs,
            span_source.view(self.num_tiles, self.tile_size),
            cache_meta.slots.view(self.num_tiles, self.tile_size),
            tile_offsets,
            m.starts,
            m.lengths,
            m.state_rows,
            m.page_table,
            cache_meta.lengths,
            m.sample_indices,
            m.token_ids,
            m.query_start_loc,
        )


class _Bison1SlidingTileStage:
    """Reusable sliding-window tile stage mutating `tile_hidden` in place (`writes=()`)."""

    def __init__(self, layer, tile_size: int):
        self.layer = layer
        self.tile_size = tile_size

    def __call__(
        self,
        tile_hidden,
        tile_sliding_cs,
        tile_offset,
        starts,
        lengths,
        state_rows,
        _page_table,
        _cache_lengths,
        _sample_indices,
    ):
        out = run_sliding_tile(
            self.layer,
            tile_hidden,
            tile_sliding_cs,
            tile_offset,
            starts,
            lengths,
            state_rows,
            self.tile_size,
        )
        tile_hidden.copy_(out)
        return None


class _Bison1FullKVTileStage:
    """Reusable full-attention Pass 1 stage writing K/V for one tile (`writes=()`)."""

    def __init__(self, layer):
        self.layer = layer

    def __call__(self, tile_hidden, tile_full_cs, tile_slots):
        run_full_kv_tile(self.layer, tile_hidden, tile_full_cs, tile_slots)
        return None


class _Bison1FullAttnMlpTileStage:
    """Reusable full-attention Pass 2 stage mutating `tile_hidden` in place (`writes=()`)."""

    def __init__(self, layer):
        self.layer = layer

    def __call__(
        self,
        tile_hidden,
        tile_pos,
        tile_full_cs,
        tile_span_right,
        _starts,
        _lengths,
        _state_rows,
        page_table,
        cache_lengths,
        _sample_indices,
    ):
        out = run_full_attn_mlp_tile(
            self.layer,
            tile_hidden,
            tile_pos,
            tile_full_cs,
            tile_span_right,
            page_table,
            cache_lengths,
        )
        tile_hidden.copy_(out)
        return None


class _Bison1TiledTailStage:
    """Final row-only RMSNorm, persistent FP32 lm_head, batch finish, and completion."""

    def __init__(self, gen, *, tokens: int):
        from ignition.preparation.aot import rebase_view

        decoder = gen.decoder
        self.batch = gen.batch
        self.completion = gen.completion
        self.sample = gen.sample
        self.tokens = tokens
        self.hidden = decoder.config.hidden
        self.eps = decoder.eps
        self.softcap = decoder.softcap
        self.norm_weight = decoder.weights.norm if gen.sample else None
        self.head = decoder.head if gen.sample else None
        self.last_hidden = rebase_view(decoder.pool.last_hidden) if gen.sample else None

    def __call__(
        self,
        hidden_tiles,
        _starts,
        lengths,
        state_rows,
        _page_table,
        _cache_lengths,
        sample_indices,
        token_ids,
        query_start_loc,
    ):
        finish_meta = _FinishMetadata(token_ids=token_ids, query_start_loc=query_start_loc)
        if self.sample:
            from ignition.components.state import save_hidden

            flat_hidden = hidden_tiles.reshape(self.tokens, self.hidden)
            sampled = rms_norm(flat_hidden[sample_indices], self.norm_weight, self.eps)
            logits = self.head(sampled)
            softcap_logits(logits, self.softcap)
            save_hidden(sampled, self.last_hidden, state_rows, lengths > 0)
            self.batch.finish(finish_meta)
            self.completion.run(logits)
        else:
            self.batch.finish(finish_meta)
            self.completion.record_completion()
        return None


def build_bison1_tiled_stages(gen):
    """Build reusable CompiledStages for tiled long-context Bison-1 prefill graphs."""
    from ignition.preparation.aot import CompiledStage, StageTensorSpec

    decoder = gen.decoder
    tile_size = getattr(decoder, "prefill_tile_size", None)
    if (
        tile_size is None
        or decoder.mode != "prefill"
        or unsupported_bison1_tiled_feature(decoder) is not None
        or gen.context is not None
        or gen._rows != 1
    ):
        return None

    tokens = decoder.prefill_tokens
    num_tiles = tokens // tile_size
    hidden = decoder.config.hidden
    sliding_cs_dim = int(decoder.sliding_rotary_inv_freq.shape[0]) * 2
    full_cs_dim = int(decoder.full_rotary_inv_freq.shape[0]) * 2
    blocks = gen.batch.inputs.page_tables.shape[1]
    device = gen.batch.inputs.token_ids.device
    kv_dtype_name = str(decoder.pool.kv_dtype).removeprefix("torch.")
    variant = getattr(gen, "compilation_variant", "shared")

    for layer in decoder.layers:
        _rebase_layer_caches(layer)

    hidden_tiles_spec = StageTensorSpec((num_tiles, tile_size, hidden), torch.bfloat16, device)
    tile_hidden_spec = StageTensorSpec((tile_size, hidden), torch.bfloat16, device)
    tile_pos_spec = StageTensorSpec((tile_size,), torch.int64, device)
    tile_sliding_cs_spec = StageTensorSpec((tile_size, sliding_cs_dim), torch.bfloat16, device)
    tile_full_cs_spec = StageTensorSpec((tile_size, full_cs_dim), torch.bfloat16, device)
    tile_span_spec = StageTensorSpec((tile_size,), torch.int32, device)
    tile_slot_spec = StageTensorSpec((tile_size,), torch.int64, device)
    tile_offset_spec = StageTensorSpec((1,), torch.int64, device)
    # Fixed-shape metadata shared across all tiled capacities (12288..131072).
    meta_specs = (
        StageTensorSpec((1,), torch.int64, device),  # starts
        StageTensorSpec((1,), torch.int32, device),  # lengths
        StageTensorSpec((1,), torch.int64, device),  # state_rows
        StageTensorSpec((1, blocks), torch.int32, device),  # page_table
        StageTensorSpec((1,), torch.int32, device),  # cache_lengths
        StageTensorSpec((gen.batch.sample_count,), torch.int64, device),  # sample_indices
    )
    finish_meta_specs = (
        StageTensorSpec((tokens,), torch.int64, device),  # token_ids
        StageTensorSpec((2,), torch.int32, device),  # query_start_loc
    )

    begin_writes = (
        ("hidden_tiles", 1),
        ("pos_tiles", 1),
        ("sliding_cs_tiles", 1),
        ("full_cs_tiles", 1),
        ("span_tiles", 1),
        ("slot_tiles", 1),
        ("tile_offsets", 1),
        ("meta", len(meta_specs)),
        ("finish_meta", len(finish_meta_specs)),
    )
    stages: list[CompiledStage] = [
        CompiledStage(
            key=f"bison1.tiled_begin.t{tokens}.tile{tile_size}.s{int(gen.sample)}",
            forward=_Bison1TiledBeginStage(gen, tokens=tokens, tile_size=tile_size),
            example_args=None,
            variant=variant,
            signature=("bison1_tiled_begin", tokens, tile_size, blocks, gen.sample, kv_dtype_name, sliding_cs_dim, full_cs_dim),
            writes=begin_writes,
        )
    ]

    sliding_args = (tile_hidden_spec, tile_sliding_cs_spec, tile_offset_spec, *meta_specs)
    full_kv_args = (tile_hidden_spec, tile_full_cs_spec, tile_slot_spec)
    full_attn_args = (tile_hidden_spec, tile_pos_spec, tile_full_cs_spec, tile_span_spec, *meta_specs)

    # All three tile templates are independent of `tokens`, so all tiled capacities
    # (12288..131072) across both `prefill` and `terminal_prefill` compile each template once.
    sliding_sig = ("bison1_sliding_tile", tile_size, blocks, kv_dtype_name, sliding_cs_dim)
    full_kv_sig = ("bison1_full_kv_tile", tile_size, blocks, kv_dtype_name, full_cs_dim)
    full_attn_sig = ("bison1_full_attn_mlp_tile", tile_size, blocks, kv_dtype_name, full_cs_dim)

    for layer in decoder.layers:
        if layer.is_sliding:
            stage_fwd = _Bison1SlidingTileStage(layer, tile_size)
            for t in range(num_tiles):
                stages.append(
                    CompiledStage(
                        key=f"bison1.sliding_tile.t{tile_size}",
                        forward=stage_fwd,
                        example_args=sliding_args,
                        variant="shared",
                        signature=sliding_sig,
                        reads=(("hidden_tiles", t), ("sliding_cs_tiles", t), ("tile_offsets", t), "meta"),
                        writes=(),
                    )
                )
        else:
            kv_fwd = _Bison1FullKVTileStage(layer)
            for t in range(num_tiles):
                stages.append(
                    CompiledStage(
                        key=f"bison1.full_kv_tile.t{tile_size}",
                        forward=kv_fwd,
                        example_args=full_kv_args,
                        variant="shared",
                        signature=full_kv_sig,
                        reads=(("hidden_tiles", t), ("full_cs_tiles", t), ("slot_tiles", t)),
                        writes=(),
                    )
                )
            attn_fwd = _Bison1FullAttnMlpTileStage(layer)
            for t in range(num_tiles):
                stages.append(
                    CompiledStage(
                        key=f"bison1.full_attn_mlp_tile.t{tile_size}",
                        forward=attn_fwd,
                        example_args=full_attn_args,
                        variant="shared",
                        signature=full_attn_sig,
                        reads=(("hidden_tiles", t), ("pos_tiles", t), ("full_cs_tiles", t), ("span_tiles", t), "meta"),
                        writes=(),
                    )
                )

    stages.append(
        CompiledStage(
            key=f"bison1.tiled_tail.t{tokens}.tile{tile_size}.s{int(gen.sample)}",
            forward=_Bison1TiledTailStage(gen, tokens=tokens),
            example_args=(hidden_tiles_spec, *meta_specs, *finish_meta_specs),
            variant=variant,
            signature=("bison1_tiled_tail", tokens, tile_size, blocks, gen.sample, kv_dtype_name),
            reads=("hidden_tiles", "meta", "finish_meta"),
            writes=None,
            drop_slots=(
                "hidden_tiles",
                "pos_tiles",
                "sliding_cs_tiles",
                "full_cs_tiles",
                "span_tiles",
                "slot_tiles",
                "tile_offsets",
                "meta",
                "finish_meta",
            ),
        )
    )
    return tuple(stages)

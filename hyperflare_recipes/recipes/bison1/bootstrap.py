# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 single-rank preparation for Baselabs Bison-1 reusing Gemma 4 bootstrap."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.frontend import annotated_template_asset
from ignition.preparation.persistent import persistent_copy, persistent_zeros

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.frontend_assets import verified_text_asset
from hyperflare_recipes.components.head_norm_rope import (
    k_gemma4_norm_rope_keqv,
    q_gemma4_norm_rope,
    qk_gemma4_norm_rope_keqv,
    rotary_cos_sin,
)
from hyperflare_recipes.components.paged_attention import PreparedPagedKVWriter
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.span_paged_attention import paged_span_prefill
from hyperflare_recipes.recipes.gemma4.attention import (
    apply_rotary_pos_emb,
    cache_bindings,
    prepare_projection,
    rms_norm,
    rms_norm_no_scale,
)
from hyperflare_recipes.recipes.gemma4.bootstrap import (
    PreparationConfig as Gemma4PreparationConfig,
    prepare_rank as prepare_gemma4_rank,
)
from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder

from .config import Bison1Config
from .contract import prepare as prepare_contract
from .decoder import FP32HeadProjection, fp32_lm_head_logits, require_fp32_lm_head
from .frontend import DECISION_TEMPLATE, build_decision_settings, resolve_slot_token_ids
from .recipe import (
    BISON1_EXTRA_PREFILL_CAPACITIES,
    BISON1_PACKED_PREFILL_CANDIDATES,
    RECIPE as BISON1_RECIPE,
    build_gemma4_parameters,
)
from .staged import (
    build_bison1_tiled_stages,
    resolve_prefill_tile_size,
    run_full_attn_mlp_tile,
    run_full_kv_tile,
    run_sliding_tile,
)
from .weights import validate_bison1_weight_plan


class Bison1FullPrefillAttention:
    """Block-bidirectional PrefixLM full-attention for Bison-1 prefill graphs."""

    def __init__(
        self,
        layer: int,
        weights: dict,
        config,
        source: torch.Tensor,
        metadata,
        pool,
        *,
        prefill_span_right: torch.Tensor,
        tiled: bool = False,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        runtime=None,
        coordinator=None,
        session,
        name: str,
        workspace,
        examples,
        cache_metadata,
        unit_scale: torch.Tensor,
    ):
        self.layer = layer
        self.config = config
        self.eps = config.rms_norm_eps
        self.heads = config.local_heads(shard)
        self.kv_heads = config.local_kv_heads(layer, shard)
        self.dim = config.layer_head_dim(layer)
        tokens = source.shape[0]
        self.max_query_tokens = getattr(metadata, "max_query_tokens", tokens)
        self.prefill_span_right = prefill_span_right[:tokens]

        def zeros(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "bison1_attn." + role, shape, dtype, source.device)

        self.q_norm = weights["q_norm"]
        self.k_norm = weights["k_norm"]
        attended = zeros("attended", (tokens, self.heads * self.dim))
        partial_output = zeros("partial_output", (tokens, config.hidden))
        output = zeros("output", (tokens, config.hidden))

        self.qk_proj = None
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        q_dim = self.heads * self.dim
        kv_dim = self.kv_heads * self.dim
        if "qk_proj" in weights:
            qk_weight = weights["qk_proj"]
            if not tiled:
                qk_raw = zeros("qk_raw", (tokens, q_dim + kv_dim))
                self.qk_proj = prepare_projection(
                    source, qk_weight, qk_raw, session=session, name=name + ".qk_proj", workspace=workspace
                )
            else:
                # Row slices of a 2D row-major BF16 weight matrix stay contiguous with zero extra VRAM,
                # avoiding wasted Q compute in tiled Pass 1 and wasted K compute in tiled Pass 2.
                q_raw = zeros("q_raw", (tokens, q_dim))
                k_raw = zeros("k_raw", (tokens, kv_dim))
                self.q_proj = prepare_projection(
                    source, qk_weight[:q_dim], q_raw, session=session, name=name + ".q_proj", workspace=workspace
                )
                self.k_proj = prepare_projection(
                    source, qk_weight[q_dim:], k_raw, session=session, name=name + ".k_proj", workspace=workspace
                )
        else:
            q_raw = zeros("q_raw", (tokens, q_dim))
            k_raw = zeros("k_raw", (tokens, kv_dim))
            self.q_proj = prepare_projection(source, weights["q_proj"], q_raw, session=session, name=name + ".q_proj", workspace=workspace)
            self.k_proj = prepare_projection(source, weights["k_proj"], k_raw, session=session, name=name + ".k_proj", workspace=workspace)
            if "v_proj" in weights:
                v_raw = zeros("v_raw", (tokens, kv_dim))
                self.v_proj = prepare_projection(source, weights["v_proj"], v_raw, session=session, name=name + ".v_proj", workspace=workspace)
        self.o_proj = prepare_projection(attended, weights["o_proj"], partial_output, session=session, name=name + ".o_proj", workspace=workspace)
        self.reduce = PreparedAllReduce(partial_output, output, runtime=runtime, session=session, coordinator=coordinator, name=name + ".reduce")

        key_cache, value_lo_cache, value_hi_cache = pool.attention(layer, config, shard=shard)
        self.key_cache = key_cache
        self.value_lo_cache = value_lo_cache
        self.value_hi_cache = value_hi_cache

        half_dim = self.dim // 2
        key_buf = zeros("key", (tokens, self.kv_heads, self.dim))
        val_lo = zeros("value_lo", (tokens, self.kv_heads, half_dim))
        val_hi = zeros("value_hi", (tokens, self.kv_heads, half_dim))
        scale = None if pool.kv_dtype == torch.bfloat16 else unit_scale
        self.writer_v = PreparedPagedKVWriter(
            val_lo,
            val_hi,
            value_lo_cache,
            value_hi_cache,
            cache_metadata.slots,
            session=session,
            name=name + ".cache_write_v",
            k_scale=scale,
            v_scale=scale,
            caller_owned_placeholders=True,
        )
        self.writer_k = PreparedPagedKVWriter(
            key_buf,
            val_hi,
            key_cache,
            value_hi_cache,
            cache_metadata.slots,
            session=session,
            name=name + ".cache_write_k",
            k_scale=scale,
            v_scale=scale,
            caller_owned_placeholders=True,
        )

        self.span_prefill_plan = None
        self.span_prefill_handle = -1
        if (
            pool.kv_dtype == torch.float8_e4m3fn
            and self.dim == 512
            and self.max_query_tokens > 128
            and source.device.type == "cuda"
        ):
            from hyperflare_recipes.components._span_paged_attention_cute import (
                PreparedSpanPagedPrefill,
                is_sm120,
            )

            if is_sm120(source.device):
                span_plan = PreparedSpanPagedPrefill(
                    num_heads=self.heads,
                    kv_heads=self.kv_heads,
                    page_size=int(key_cache.shape[1]),
                    single_request=(metadata.page_table.shape[0] == 1),
                    positions_dtype=metadata.positions.dtype,
                    span_right_dtype=self.prefill_span_right.dtype,
                    device=source.device,
                    session=session,
                    name=name + ".span_prefill",
                    examples=examples,
                )
                self.span_prefill_plan = span_plan
                self.span_prefill_handle = span_plan.handle

        for proj in (self.qk_proj, self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            if proj is not None:
                proj.functional(session=session)
        self.reduce.functional(session=session)
        self.writer_v = self.writer_v.functional()
        self.writer_k = self.writer_k.functional()

    @staticmethod
    def _pack_cos_sin(cos, sin):
        if sin is None:
            return cos
        half = cos.shape[-1] // 2
        return torch.cat((cos[:, :half], sin[:, :half]), dim=-1)

    def write_kv(self, source, cos, sin=None, *, slots):
        tokens = source.shape[0]
        k_raw = self.k_proj(source)
        if self.v_proj is None and source.is_cuda:
            cos_sin = self._pack_cos_sin(cos, sin)
            key, lo, hi = k_gemma4_norm_rope_keqv(
                k_raw,
                self.k_norm,
                cos_sin,
                kv_heads=self.kv_heads,
                head_dim=self.dim,
                eps=self.eps,
            )
            self.writer_v(lo, hi, slots)
            self.writer_k(key, hi, slots)
            return
        v_raw = k_raw if self.v_proj is None else self.v_proj(source)
        k = rms_norm(k_raw.view(tokens, self.kv_heads, self.dim), self.k_norm, self.eps)
        key = apply_rotary_pos_emb(k, cos, sin)
        value = rms_norm_no_scale(v_raw.view(tokens, self.kv_heads, self.dim), self.eps)

        half_dim = self.dim // 2
        lo, hi = value[:, :, :half_dim].contiguous(), value[:, :, half_dim:].contiguous()
        self.writer_v(lo, hi, slots)
        self.writer_k(key, hi, slots)

    def _attend_query(
        self,
        query,
        tokens: int,
        *,
        page_table_row,
        lengths,
        positions,
        span_right,
        query_start_loc=None,
        max_query_tokens=None,
    ):
        attended = paged_span_prefill(
            query,
            self.key_cache,
            self.value_lo_cache,
            self.value_hi_cache,
            page_table_row,
            lengths,
            positions,
            span_right,
            softmax_scale=1.0,
            query_start_loc=query_start_loc,
            max_query_tokens=max_query_tokens,
            plan_handle=self.span_prefill_handle,
        )
        return self.reduce(self.o_proj(attended.reshape(tokens, -1)))

    def attend(
        self,
        source,
        cos,
        sin=None,
        *,
        page_table_row,
        lengths,
        positions,
        span_right,
        query_start_loc=None,
        max_query_tokens=None,
    ):
        tokens = source.shape[0]
        raw_q = self.q_proj(source)
        if source.is_cuda:
            cos_sin = self._pack_cos_sin(cos, sin)
            query = q_gemma4_norm_rope(
                raw_q,
                self.q_norm,
                cos_sin,
                q_heads=self.heads,
                head_dim=self.dim,
                eps=self.eps,
            )
        else:
            q = rms_norm(raw_q.view(tokens, self.heads, self.dim), self.q_norm, self.eps)
            query = apply_rotary_pos_emb(q, cos, sin)
        return self._attend_query(
            query,
            tokens,
            page_table_row=page_table_row,
            lengths=lengths,
            positions=positions,
            span_right=span_right,
            query_start_loc=query_start_loc,
            max_query_tokens=max_query_tokens,
        )

    def __call__(self, source, cos, sin=None, *, metadata, cache_metadata, **_unused):
        page_table = metadata.page_table[0] if metadata.page_table.shape[0] == 1 else metadata.page_table
        if self.qk_proj is not None:
            tokens = source.shape[0]
            cos_sin = self._pack_cos_sin(cos, sin)
            query, key, lo, hi = qk_gemma4_norm_rope_keqv(
                self.qk_proj(source),
                self.q_norm,
                self.k_norm,
                cos_sin,
                q_heads=self.heads,
                kv_heads=self.kv_heads,
                head_dim=self.dim,
                eps=self.eps,
            )
            self.writer_v(lo, hi, cache_metadata.slots)
            self.writer_k(key, hi, cache_metadata.slots)
            return self._attend_query(
                query,
                tokens,
                page_table_row=page_table,
                lengths=cache_metadata.lengths,
                positions=metadata.positions,
                span_right=self.prefill_span_right,
                query_start_loc=metadata.query_start_loc,
                max_query_tokens=self.max_query_tokens,
            )
        self.write_kv(source, cos, sin, slots=cache_metadata.slots)
        return self.attend(
            source,
            cos,
            sin,
            page_table_row=page_table,
            lengths=cache_metadata.lengths,
            positions=metadata.positions,
            span_right=self.prefill_span_right,
            query_start_loc=metadata.query_start_loc,
            max_query_tokens=self.max_query_tokens,
        )


_FP32HeadProjection = FP32HeadProjection


class Bison1FP32Resume(PreparedResume):
    """Resume graph using persistent FP32 lm_head scoring for Bison-1."""

    def __init__(self, weights, *args, softcap: float | None = None, head_fp32: torch.Tensor | None = None, **kwargs):
        kwargs.setdefault("logits_dtype", torch.float32)
        super().__init__(weights, *args, **kwargs)
        head = head_fp32 if head_fp32 is not None else persistent_copy(weights.head.to(torch.float32))
        self.softcap = softcap
        self.projection = _FP32HeadProjection(head, softcap=self.softcap)


class Bison1PreparedDecoder(PreparedDecoder):
    """Gemma 4 decoder customized with Bison-1 PrefixLM full-attention and persistent FP32 lm_head."""

    def __init__(self, *args, prefill_span_right: torch.Tensor, head_fp32_cache: list[tuple[torch.Tensor, torch.Tensor]], **kwargs):
        mode = kwargs["mode"]
        scratch = args[1]
        tokens = scratch.activations.shape[0]
        tile_size = resolve_prefill_tile_size(tokens) if mode == "prefill" else None
        self.prefill_tokens = tokens
        self.prefill_tile_size = tile_size
        self.full_prefill_span_right = prefill_span_right[:tokens]
        attn_factory = (
            partial(Bison1FullPrefillAttention, prefill_span_right=prefill_span_right, tiled=(tile_size is not None))
            if mode == "prefill"
            else None
        )
        super().__init__(
            *args,
            full_prefill_attn_factory=attn_factory,
            create_head=False,
            layer_tokens=tile_size,
            use_prepared_rms_norm=True,
            use_compact_rope=True,
            **kwargs,
        )
        self._head_weight_fp32 = _cached_fp32_head(self.weights.head, head_fp32_cache)
        if self.sample:
            self.head = SimpleNamespace(gather=SimpleNamespace(runtime=None))
            fp32_logits = declaration_tensor(
                kwargs["examples"],
                "bison1.fp32_logits",
                tuple(self.scratch.logits.shape),
                torch.float32,
                self.scratch.logits.device,
            )
            self.scratch = replace(self.scratch, logits=fp32_logits)

    def _run_prompt_scoring(self, normalized: torch.Tensor) -> None:
        for start, count, _projection, reduction in self.scoring.parts:
            scores = fp32_lm_head_logits(normalized[start : start + count], self._head_weight_fp32, softcap=self.softcap)
            reduction(scores.to(torch.bfloat16))

    def _project_sampled_logits(self, sampled: torch.Tensor) -> torch.Tensor:
        return fp32_lm_head_logits(sampled, self._head_weight_fp32, softcap=self.softcap)

    def __call__(self, metadata):
        if self.prefill_tile_size is None:
            return super().__call__(metadata)
        m = metadata
        tile_size = self.prefill_tile_size
        tokens = self.prefill_tokens
        num_tiles = tokens // tile_size
        cache_meta = cache_bindings(m)
        hidden = (
            self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1]) * self.embed_scale
        ).view(num_tiles, tile_size, self.config.hidden)
        pos_tiles = m.positions.view(num_tiles, tile_size)
        sliding_cs_tiles = rotary_cos_sin(m.positions, self.sliding_rotary_inv_freq).view(num_tiles, tile_size, -1)
        full_cs_tiles = rotary_cos_sin(m.positions, self.full_rotary_inv_freq).view(num_tiles, tile_size, -1)
        span_tiles = self.full_prefill_span_right.view(num_tiles, tile_size)
        slot_tiles = cache_meta.slots.view(num_tiles, tile_size)
        tile_offsets = torch.arange(0, tokens, tile_size, dtype=torch.int64, device=m.positions.device).view(num_tiles, 1)

        for layer in self.layers:
            if layer.is_sliding:
                for t in range(num_tiles):
                    out = run_sliding_tile(
                        layer,
                        hidden[t],
                        sliding_cs_tiles[t],
                        tile_offsets[t],
                        m.starts,
                        m.lengths,
                        m.state_rows,
                        tile_size,
                    )
                    hidden[t].copy_(out)
            else:
                for t in range(num_tiles):
                    run_full_kv_tile(layer, hidden[t], full_cs_tiles[t], slot_tiles[t])
                for t in range(num_tiles):
                    out = run_full_attn_mlp_tile(
                        layer,
                        hidden[t],
                        pos_tiles[t],
                        full_cs_tiles[t],
                        span_tiles[t],
                        m.page_table,
                        cache_meta.lengths,
                    )
                    hidden[t].copy_(out)

        if not self.sample and self.scoring is None:
            return None, None, None, None
        flat_hidden = hidden.reshape(tokens, self.config.hidden)
        if self.scoring is not None:
            normalized = rms_norm(flat_hidden, self.weights.norm, self.eps)
            self._run_prompt_scoring(normalized)
            if not self.sample:
                return None, None, None, None
            sampled = normalized[m.sample_indices]
        else:
            sampled = rms_norm(flat_hidden[m.sample_indices], self.weights.norm, self.eps)
        logits = self._project_sampled_logits(sampled)
        return sampled, logits, None, None


class Bison1PreparedGeneration(PreparedGeneration):
    """PreparedGeneration exposing reusable tiled CompiledStages for >8k prefill graphs."""

    def compiled_stages(self):
        return build_bison1_tiled_stages(self)


def _cached_fp32_head(
    head: torch.Tensor, cache: list[tuple[torch.Tensor, torch.Tensor]]
) -> torch.Tensor:
    for source, cached in cache:
        if source is head:
            return cached
    cached = head if head.dtype == torch.float32 else persistent_copy(head.to(torch.float32))
    cache.append((head, cached))
    return cached


def _to_gemma4_config(common_kwargs: dict, *, devices, hosts, minimum_pages, hub_cache) -> Gemma4PreparationConfig:
    gemma4_params = build_gemma4_parameters(common_kwargs["parameters"])
    merged = {
        **common_kwargs,
        "parameters": gemma4_params,
        "devices": devices,
        "hosts": hosts,
        "minimum_pages": minimum_pages,
        "hub_cache": hub_cache,
        "packed_prefill_candidates": BISON1_PACKED_PREFILL_CANDIDATES,
    }
    return Gemma4PreparationConfig(**merged)


def prepare(
    snapshot,
    common_kwargs: dict,
    *,
    devices=(0,),
    hosts=None,
    minimum_pages: int = 8,
    hub_cache: Path | None = None,
    progress=None,
    core_storage=None,
):
    snapshot = Path(snapshot).resolve()
    bison_cfg = Bison1Config.load(snapshot)
    require_fp32_lm_head(bison_cfg)
    validate_bison1_weight_plan(bison_cfg)

    gemma4_config = _to_gemma4_config(
        common_kwargs,
        devices=devices,
        hosts=hosts,
        minimum_pages=minimum_pages,
        hub_cache=hub_cache,
    )

    head_fp32_cache: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _extra_buffers(tokens: int, device: torch.device) -> dict[str, torch.Tensor]:
        return {"prefill_span_right": persistent_zeros((tokens,), torch.int32, device)}

    def _decoder_extra_kwargs(extra_buffers: dict[str, torch.Tensor], _mode: str) -> dict:
        return {
            "prefill_span_right": extra_buffers["prefill_span_right"],
            "head_fp32_cache": head_fp32_cache,
        }

    def _resume_cls(weights, *args, **kwargs):
        return Bison1FP32Resume(
            weights,
            *args,
            head_fp32=_cached_fp32_head(weights.head, head_fp32_cache),
            **kwargs,
        )

    def _finalize_server_config(server_config: dict, assets: dict, snap: Path, _cfg) -> None:
        chat_tpl = snap / "chat_template.jinja"
        if chat_tpl.is_file():
            patch_path = Path(__file__).resolve().parent.parent / "gemma4" / "assets" / "chat_template.google.patch.json"
            assets["chat_template"] = annotated_template_asset(chat_tpl.read_bytes(), patch_path)
        assets["decision_template"] = verified_text_asset(DECISION_TEMPLATE)
        slot_ids = resolve_slot_token_ids(snap, bison_cfg.slot_decision.n_slots)
        server_config["frontend"]["decision"] = build_decision_settings(bison_cfg, slot_token_ids=slot_ids)

    return prepare_gemma4_rank(
        snapshot,
        gemma4_config,
        rank=0,
        group=None,
        progress=progress,
        core_storage=core_storage,
        model_config=bison_cfg.model,
        decoder_cls=Bison1PreparedDecoder,
        resume_cls=_resume_cls,
        generation_cls=Bison1PreparedGeneration,
        extra_buffers_fn=_extra_buffers,
        extra_prefill_fields=("prefill_span_right",),
        decoder_extra_kwargs_fn=_decoder_extra_kwargs,
        contract_prepare=prepare_contract,
        identity_extra={
            "slot_decision": bison_cfg.slot_decision.__dict__,
            "contract": "bison1.prefixlm.v1",
        },
        workload_schema="bison1",
        numerical_policy="fp32_lm_head",
        sampling_defaults=BISON1_RECIPE.sampling_defaults.as_dict(),
        finalize_server_config=_finalize_server_config,
        fuse_bf16_qkv=True,
        extra_prefill_capacities=BISON1_EXTRA_PREFILL_CAPACITIES,
    )

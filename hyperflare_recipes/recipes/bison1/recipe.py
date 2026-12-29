# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Baselabs Bison-1 SM120 slot-decision verifier recipe declaration."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    PackedPrefillParameters,
)

BISON1_REPOSITORY = "baselabs/bison-1"
BISON1_REVISION = "c76ff8c168309eb0587812920dabfe090a030d0e"
BISON1_NVFP4_REPOSITORY = "Dsturb/bison-1-NVFP4"
BISON1_NVFP4_REVISION = "f88b389dbde9012dddd4826c0e9e8b23856f8103"
BISON1_ARCHITECTURE = "Gemma4ForConditionalGeneration"
_GRAPH_BYTES = 4 << 30
_PREFILL_TILE_TOKENS = 8192
_PREFILL_FALLBACK_TILE_TOKENS = 4096
_HIDDEN_BYTES_PER_TOKEN = 5376 * 2
# Short prompts can use 128 and 192 without a separate terminal graph. Every capacity
# above 256 also gets a terminal graph, keeping the protected tail at 256 tokens.
BISON1_EXTRA_PREFILL_CAPACITIES: tuple[int, ...] = (128, 192, 384, 768, 1536, 3072, 6144, 12288)
# Each packed shape bounds the number of questions, tokens per suffix and total tokens.
# Keep both four-question budgets: four full 128-token suffixes require 512 slots.
BISON1_PACKED_PREFILL_CANDIDATES: tuple[tuple[int, int, int], ...] = (
    (2, 128, 256),
    (4, 128, 384),
    (4, 128, 512),
    (8, 128, 1024),
    (16, 128, 1024),
    (16, 128, 1280),
    (16, 128, 2048),
)

# Per-rank state row and paged KV page costs matching Gemma 4 31B text-only layout
# (`continuation_layout(cfg.model, shard).row_bytes`, `page_bytes(cfg.model, shard)`).
# Single-GPU (TP1) only; prepare() rejects world_size != 1.
_BISON1_RANKS = {
    1: RankCosts(424_684_288, 5_242_880, _GRAPH_BYTES),
}


@dataclass(frozen=True)
class Bison1Parameters(RecipeParameters):
    """Preparation parameters for Bison-1 slot-decision checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    packed_prefill: PackedPrefillParameters = PackedPrefillParameters()
    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(supported_dtypes=("fp8",))

    def validate(self, context) -> None:
        super().validate(context)
        if self.prefill_chunk > _PREFILL_TILE_TOKENS:
            from ignition.components.capacity import prefill_capacities
            from hyperflare_recipes.recipes.gemma4.config import merge_prefill_capacities

            if self.prefill_chunk % _PREFILL_FALLBACK_TILE_TOKENS != 0:
                raise UsageError(
                    f"Bison-1 prefill_chunk above {_PREFILL_TILE_TOKENS} must be a multiple of "
                    f"{_PREFILL_FALLBACK_TILE_TOKENS} for tiled PrefixLM execution, got {self.prefill_chunk}"
                )
            caps = merge_prefill_capacities(
                prefill_capacities(self.prefill_chunk),
                self.prefill_chunk,
                BISON1_EXTRA_PREFILL_CAPACITIES,
            )
            unsupported = [
                cap for cap in caps if cap > _PREFILL_TILE_TOKENS and cap % _PREFILL_FALLBACK_TILE_TOKENS != 0
            ]
            if unsupported:
                raise UsageError(
                    f"Bison-1 prefill_chunk={self.prefill_chunk} derives unsupported tiled prefill "
                    f"capacities {unsupported} above {_PREFILL_TILE_TOKENS} (must be multiples of "
                    f"{_PREFILL_FALLBACK_TILE_TOKENS})"
                )

    def adjust_headroom_bytes(self, headroom_bytes: int, context) -> int:
        headroom_bytes = super().adjust_headroom_bytes(headroom_bytes, context)
        if self.prefill_chunk <= _PREFILL_TILE_TOKENS:
            return headroom_bytes
        from ignition import planning

        untiled_surcharge = (
            max(0, self.prefill_chunk - planning.HEADROOM_CHUNK_TOKENS)
            * planning.HEADROOM_CHUNK_TOKEN_BYTES
        )
        tiled_surcharge = (
            max(0, _PREFILL_TILE_TOKENS - planning.HEADROOM_CHUNK_TOKENS)
            * planning.HEADROOM_CHUNK_TOKEN_BYTES
            + self.prefill_chunk * _HIDDEN_BYTES_PER_TOKEN
            + (128 << 20)
        )
        return max(0, headroom_bytes - untiled_surcharge + tiled_surcharge)


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from .config import Bison1Config, require_fp32_lm_head
    from .frontend import build_decision_settings, resolve_slot_token_ids
    from .weights import validate_bison1_weight_plan

    # Fail closed on checkpoint metadata, FP32 lm_head, NVFP4 weight plan, and slot tokenizer IDs
    # before loading weights or capturing graphs.
    cfg = Bison1Config.load(snapshot)
    require_fp32_lm_head(cfg)
    validate_bison1_weight_plan(cfg)
    slot_ids = resolve_slot_token_ids(Path(snapshot), cfg.slot_decision.n_slots)
    decision_settings = build_decision_settings(cfg, slot_token_ids=slot_ids)

    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1:
        raise ValueError(f"Bison-1 SM120 recipe requires single-GPU (world_size=1), got {plan.world_size}")
    return prepare_model(
        snapshot,
        common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=(0,),
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        hub_cache=plan.hub_cache,
        progress=progress,
        core_storage=core_storage,
        bison_cfg=cfg,
        decision_settings=decision_settings,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


def inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate replacement checkpoints against Bison-1 slot-decision and weight-plan rules."""
    del replacement
    from .config import Bison1Config, READOUT_FILENAME
    from .weights import validate_bison1_weight_plan

    readout_path = metadata / READOUT_FILENAME
    if not readout_path.is_file():
        raise ValueError(f"Bison-1 replacement checkpoint is missing required {READOUT_FILENAME}")
    raw = json.loads((metadata / "config.json").read_text(encoding="utf-8"))
    readout_raw = json.loads(readout_path.read_text(encoding="utf-8"))
    cfg = Bison1Config.from_dict(raw, readout_raw=readout_raw)
    validate_bison1_weight_plan(cfg)
    return None


def build_gemma4_parameters(params):
    """Project Bison-1 parameters onto text-only Gemma 4 preparation parameters."""
    from hyperflare_recipes.recipes.gemma4.recipe import RECIPE as GEMMA4_RECIPE

    vision = (
        replace(GEMMA4_RECIPE.parameters.vision, language_model_only=True, image_concurrency=None)
        if GEMMA4_RECIPE.parameters.vision is not None
        else None
    )
    audio = (
        replace(GEMMA4_RECIPE.parameters.audio, enabled=False)
        if GEMMA4_RECIPE.parameters.audio is not None
        else None
    )
    return replace(
        GEMMA4_RECIPE.parameters,
        max_concurrency=params.max_concurrency,
        max_concurrency_limit=params.max_concurrency_limit,
        prefill_chunk=params.prefill_chunk,
        prompt_logprobs=params.prompt_logprobs,
        native_dense_activations=params.native_dense_activations,
        packed_prefill=params.packed_prefill,
        kv_cache_dtype=params.kv_cache_dtype,
        mixed_prefill=None,
        speculation=None,
        vision=vision,
        audio=audio,
    )


RECIPE = Recipe(
    name="bison1",
    served_model_name="Bison-1",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    # The `baselabs/bison-1` model card (https://huggingface.co/baselabs/bison-1) documents
    # a single-pass decision model post-trained from `google/gemma-4-31B-it` with no
    # text-generation sampling recommendations; inherit the Gemma 4 model-card sampling
    # recommendations (https://huggingface.co/google/gemma-4-31B-it, matching `gemma4/recipe.py`).
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=64,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        Checkpoint(
            alias="bison-1",
            repository=BISON1_REPOSITORY,
            revision=BISON1_REVISION,
            architecture=BISON1_ARCHITECTURE,
            stored_bytes=65_364_750_040,
            device_bytes=62_333_727_872,
            expansion_bytes=0,
            ranks=_BISON1_RANKS,
            plain_ranks=_BISON1_RANKS,
        ),
        Checkpoint(
            alias="bison-1-nvfp4",
            repository=BISON1_NVFP4_REPOSITORY,
            revision=BISON1_NVFP4_REVISION,
            architecture=BISON1_ARCHITECTURE,
            stored_bytes=32_633_255_032,
            device_bytes=31_481_767_960,
            expansion_bytes=0,
            ranks=_BISON1_RANKS,
            plain_ranks=_BISON1_RANKS,
        ),
    ),
    context=131072,
    page_tokens=128,
    verification_rows=0,
    parameters=Bison1Parameters(
        max_concurrency=16,
        max_concurrency_limit=64,
        prefill_chunk=131072,
        packed_prefill=PackedPrefillParameters(enabled=True),
    ),
    ranks=_BISON1_RANKS,
    plain_ranks=_BISON1_RANKS,
)

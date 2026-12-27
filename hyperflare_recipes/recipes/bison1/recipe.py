# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Baselabs Bison-1 SM120 slot-decision verifier recipe declaration."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import PromptLogprobsParameters, RecipeParameters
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
# Persistent FP32 lm_head weight copy materialized once on SM120 (262144 * 5376 * 4 bytes).
_FP32_HEAD_EXPANSION_BYTES = 262_144 * 5_376 * 4
_PREFILL_TILE_TOKENS = 8192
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


def merge_prefill_capacities(
    base: tuple[int, ...],
    prefill_chunk_size: int,
    extra_prefill_capacities: tuple[int, ...] = (),
) -> tuple[int, ...]:
    """Merge opt-in 64-aligned extra prefill capacities into a base capacity ladder."""
    if not extra_prefill_capacities:
        return base
    extra: list[int] = []
    for cap in extra_prefill_capacities:
        if type(cap) is not int or cap <= 0 or cap % 64 != 0:
            raise ValueError(
                f"extra_prefill_capacities entries must be positive multiples of 64, got {cap!r}"
            )
        if cap <= prefill_chunk_size and cap not in base and cap not in extra:
            extra.append(cap)
    return tuple(sorted((*base, *extra)))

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
    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters()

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
    from .config import Bison1Config
    from .decoder import require_fp32_lm_head
    from .weights import validate_bison1_weight_plan

    # Fail closed on checkpoint metadata, FP32 lm_head, and NVFP4 MLP-only weight plan.
    cfg = Bison1Config.load(snapshot)
    require_fp32_lm_head(cfg)
    validate_bison1_weight_plan(cfg)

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
    from hyperflare_recipes.recipes.gemma4.recipe import Gemma4Parameters, RECIPE as GEMMA4_RECIPE

    vision = (
        replace(GEMMA4_RECIPE.parameters.vision, language_model_only=True, image_concurrency=None)
        if GEMMA4_RECIPE.parameters.vision is not None
        else None
    )
    gemma4_params = replace(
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
    )
    if not isinstance(gemma4_params, Gemma4Parameters):
        raise TypeError("Expected Gemma4Parameters for shared Gemma 4 preparation")
    return gemma4_params


RECIPE = Recipe(
    name="bison1",
    served_model_name="Bison-1",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    # Bison-1 is a non-generative decision model (https://huggingface.co/baselabs/bison-1)
    # post-trained from google/gemma-4-31B-it; decision endpoints read exact logprobs
    # without text sampling. Metadata defaults match the base Gemma-4-31B-it model card.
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
            expansion_bytes=_FP32_HEAD_EXPANSION_BYTES,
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
            expansion_bytes=_FP32_HEAD_EXPANSION_BYTES,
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
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    ranks=_BISON1_RANKS,
    plain_ranks=_BISON1_RANKS,
)

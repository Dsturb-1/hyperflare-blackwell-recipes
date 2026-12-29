# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the top-level Baselabs Bison-1 recipe and checkpoint validation."""

import ast
import json
from pathlib import Path

import pytest

from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.bison1.config import Bison1Config, parse_slot_decision_metadata
from hyperflare_recipes.recipes.bison1.recipe import (
    BISON1_NVFP4_REPOSITORY,
    BISON1_NVFP4_REVISION,
    BISON1_REPOSITORY,
    BISON1_REVISION,
    RECIPE as BISON1,
    inspect_replacement,
)
from hyperflare_recipes.recipes.gemma4.recipe import RECIPE as GEMMA4


def _bison1_raw_config(*, nvfp4: bool = False) -> dict:
    layer_types = [
        "full_attention" if idx % 6 == 5 else "sliding_attention"
        for idx in range(60)
    ]
    per_layer_config = {
        f"{idx:02d}": {"head_dim": 512, "num_key_value_heads": 4}
        for idx in range(5, 60, 6)
    }
    raw = {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "attention_bias": False,
            "attention_k_eq_v": True,
            "enable_moe_block": False,
            "final_logit_softcapping": 30.0,
            "head_dim": 256,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": 5376,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 21504,
            "layer_types": layer_types,
            "max_position_embeddings": 262144,
            "model_type": "gemma4_text",
            "num_attention_heads": 32,
            "num_hidden_layers": 60,
            "num_key_value_heads": 16,
            "num_kv_shared_layers": 0,
            "per_layer_config": per_layer_config,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
            "sliding_window": 1024,
            "vocab_size": 262144,
        },
        "baseten_modeling_overrides": {
            "attention": {
                "full_attention": "block_bidirectional",
                "sliding_attention": "causal",
            },
            "readout": "slot_lm",
            "head_dim": 256,
            "n_slots": 256,
        },
    }
    if nvfp4:
        raw["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "config_groups": {
                "group_0": {
                    "weights": {"num_bits": 4, "group_size": 16, "type": "float", "dynamic": False},
                    "input_activations": {"num_bits": 4, "group_size": 16, "type": "float", "dynamic": False},
                    "targets": ["Linear"],
                }
            },
            "ignore": [
                "lm_head",
                "model.embed_vision*",
                "model.vision_tower*",
                *(f"model.language_model.layers.{i}.self_attn*" for i in range(60)),
            ],
        }
    return raw


def _readout_raw() -> dict:
    return {"readout": "slot_lm", "head_dim": 256, "n_slots": 256}


def test_bison1_held_out_of_official_catalog_and_resolves_explicitly():
    from ignition.errors import UsageError
    from ignition.registry import resolve as resolve_from
    from hyperflare_recipes.recipes import aliases as official_aliases, recipes as official_recipes

    # bison1 stays out of the official catalog until the prerequisite inference PRs land.
    assert BISON1 not in official_recipes()
    assert "bison-1" not in official_aliases()
    assert "bison-1-nvfp4" not in official_aliases()
    for alias in ("bison-1", "bison-1-nvfp4"):
        with pytest.raises(UsageError):
            resolve(alias)

    # Explicit opt-in recipe resolution still resolves both pinned checkpoints cleanly.
    by_alias = resolve_from("bison-1", recipes=(BISON1,))
    assert by_alias.recipe is BISON1
    assert by_alias.checkpoint.repository == BISON1_REPOSITORY
    assert by_alias.checkpoint.revision == BISON1_REVISION

    by_repo = resolve_from(BISON1_REPOSITORY, recipes=(BISON1,))
    assert by_repo.recipe is BISON1
    assert by_repo.checkpoint is by_alias.checkpoint

    by_pinned = resolve_from(f"{BISON1_REPOSITORY}@{BISON1_REVISION}", recipes=(BISON1,))
    assert by_pinned.recipe is BISON1
    assert by_pinned.checkpoint is by_alias.checkpoint

    nvfp4_alias = resolve_from("bison-1-nvfp4", recipes=(BISON1,))
    assert nvfp4_alias.recipe is BISON1
    assert nvfp4_alias.checkpoint.repository == BISON1_NVFP4_REPOSITORY
    assert nvfp4_alias.checkpoint.revision == BISON1_NVFP4_REVISION
    assert resolve_from(BISON1_NVFP4_REPOSITORY, recipes=(BISON1,)).checkpoint is nvfp4_alias.checkpoint
    assert (
        resolve_from(f"{BISON1_NVFP4_REPOSITORY}@{BISON1_NVFP4_REVISION}", recipes=(BISON1,)).checkpoint
        is nvfp4_alias.checkpoint
    )

    # Standard Gemma 4 remains unaffected in the official catalog.
    assert resolve("gemma-4-31b").recipe is GEMMA4
    assert resolve("gemma-4-31b-nvfp4").recipe is GEMMA4


def test_bison1_inspect_replacement_and_ambiguous_dir_guard(tmp_path):
    from ignition.errors import UsageError

    valid = tmp_path / "valid"
    valid.mkdir()
    (valid / "config.json").write_text(json.dumps(_bison1_raw_config(nvfp4=True)), encoding="utf-8")
    (valid / "readout.json").write_text(json.dumps(_readout_raw()), encoding="utf-8")
    assert inspect_replacement(valid, BISON1.checkpoints[1]) is None

    # Unregistered directory carrying baseten_modeling_overrides must never silently resolve as causal Gemma 4.
    with pytest.raises(UsageError, match="baseten_modeling_overrides"):
        resolve(str(valid))

    missing_readout = tmp_path / "missing_readout"
    missing_readout.mkdir()
    (missing_readout / "config.json").write_text(json.dumps(_bison1_raw_config(nvfp4=True)), encoding="utf-8")
    with pytest.raises(ValueError, match="readout.json"):
        inspect_replacement(missing_readout, BISON1.checkpoints[1])

    bad_readout = tmp_path / "bad_readout"
    bad_readout.mkdir()
    (bad_readout / "config.json").write_text(json.dumps(_bison1_raw_config(nvfp4=True)), encoding="utf-8")
    (bad_readout / "readout.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_replacement(bad_readout, BISON1.checkpoints[1])


def test_bison1_config_normalizes_per_layer_config_and_nvfp4(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_bison1_raw_config(nvfp4=True)), encoding="utf-8")
    (tmp_path / "readout.json").write_text(json.dumps(_readout_raw()), encoding="utf-8")

    cfg = Bison1Config.load(tmp_path)
    assert cfg.fp32_lm_head is True
    assert cfg.slot_decision.readout == "slot_lm"
    assert cfg.slot_decision.n_slots == 256
    assert cfg.slot_decision.full_attention_mode == "block_bidirectional"
    assert cfg.slot_decision.sliding_attention_mode == "causal"
    assert cfg.full_attention_layers == tuple(range(5, 60, 6))
    assert cfg.model.layer_head_dim(5) == 512
    assert cfg.model.layer_kv_heads(5) == 4
    assert cfg.model.layer_head_dim(0) == 256
    assert cfg.model.layer_kv_heads(0) == 16
    assert "lm_head" not in cfg.model.quantization
    assert "model.language_model.layers.0.self_attn.q_proj" not in cfg.model.quantization
    assert cfg.model.quantization["model.language_model.layers.0.mlp.gate_proj"] == {
        "quant_algo": "NVFP4",
        "group_size": 16,
    }


def test_bison1_config_fails_closed_on_missing_or_mismatched_metadata(tmp_path):
    raw = _bison1_raw_config()
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="readout.json"):
        Bison1Config.load(tmp_path)

    (tmp_path / "readout.json").write_text(
        json.dumps({"readout": "slot_lm", "head_dim": 256, "n_slots": 128}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="readout.json mismatch"):
        Bison1Config.load(tmp_path)

    bad_overrides = _bison1_raw_config()
    bad_overrides["baseten_modeling_overrides"]["attention"]["full_attention"] = "causal"
    with pytest.raises(ValueError, match="block_bidirectional"):
        parse_slot_decision_metadata(bad_overrides)

    no_overrides = _bison1_raw_config()
    no_overrides.pop("baseten_modeling_overrides")
    with pytest.raises(ValueError, match="baseten_modeling_overrides"):
        parse_slot_decision_metadata(no_overrides)


def test_bison1_recipe_has_zero_torch_imports():
    recipe_path = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "bison1" / "recipe.py"
    tree = ast.parse(recipe_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported


def test_bison1_rank_costs_match_pool_layout():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.gemma4.pool import continuation_layout, page_bytes

    cfg = Bison1Config.from_dict(_bison1_raw_config(), readout_raw=_readout_raw())
    assert tuple(BISON1.ranks) == (1,)
    assert tuple(BISON1.plain_ranks) == (1,)
    for ckpt in BISON1.checkpoints:
        assert tuple(ckpt.ranks) == (1,)
        assert tuple(ckpt.plain_ranks) == (1,)
    for world_size, costs in BISON1.ranks.items():
        shard = TensorParallelShard(0, world_size)
        assert costs.state_row_bytes == continuation_layout(cfg.model, shard).row_bytes
        assert costs.page_bytes == page_bytes(cfg.model, shard)


def test_build_gemma4_parameters_sets_language_model_only_and_131k():
    from dataclasses import replace
    from hyperflare_recipes.parameters import PackedPrefillParameters
    from hyperflare_recipes.recipes.bison1.recipe import build_gemma4_parameters

    g4 = build_gemma4_parameters(BISON1.parameters)
    assert g4.vision is not None
    assert g4.vision.language_model_only is True
    assert g4.vision.image_concurrency is None
    assert g4.audio is not None
    assert g4.audio.enabled is False
    assert g4.packed_prefill.enabled is True
    assert g4.mixed_prefill is None
    assert g4.speculation is None
    assert g4.prefill_chunk == 131072

    disabled = build_gemma4_parameters(
        replace(BISON1.parameters, packed_prefill=PackedPrefillParameters(enabled=False))
    )
    assert disabled.packed_prefill.enabled is False


def test_bison1_contract_prepare_matches_gemma4_bootstrap_kwargs_and_rejects_audio():
    import inspect
    from types import SimpleNamespace
    import torch
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.recipes.bison1.contract import prepare as prepare_contract
    from hyperflare_recipes.recipes.gemma4.contract import prepare as gemma4_contract_prepare

    gemma4_params = set(inspect.signature(gemma4_contract_prepare).parameters)
    bison1_params = set(inspect.signature(prepare_contract).parameters)
    assert gemma4_params.issubset(bison1_params)

    sig = GraphSignature(
        "prefill",
        1,
        128,
        ("token_ids", "prefill_positions", "query_lengths", "prefill_span_right"),
        speculation_enabled=False,
    )
    page_tensor = torch.zeros((2, 128, 4, 512), dtype=torch.float8_e4m3fn)
    pool = SimpleNamespace(
        layout=SimpleNamespace(row_bytes=4096),
        pages={"layer0.k": page_tensor},
        kv_dtype=torch.float8_e4m3fn,
    )
    buffers = {
        "cache.layer0.k": page_tensor,
        "state_pool": torch.zeros((2, 4096), dtype=torch.uint8),
        "request_pending_token": torch.zeros((2, 8), dtype=torch.uint8),
        "page_tables": torch.zeros((2, 4), dtype=torch.int32),
        "token_ids": torch.zeros((128,), dtype=torch.int32),
        "prefill_positions": torch.zeros((128,), dtype=torch.int32),
        "query_lengths": torch.zeros((1,), dtype=torch.int32),
        "prefill_span_right": torch.zeros((128,), dtype=torch.int32),
    }
    contract = prepare_contract(
        {"prefill-128": sig},
        buffers,
        pool,
        vocabulary=262144,
        world_size=1,
        mtp=False,
        vision=False,
        image_slots=0,
        audio=False,
        audio_slots=0,
        config=None,
    )
    assert contract["vocabulary"] == 262144

    with pytest.raises(ValueError, match="does not support audio"):
        prepare_contract(
            {"prefill-128": sig},
            buffers,
            pool,
            vocabulary=262144,
            world_size=1,
            mtp=False,
            vision=False,
            image_slots=0,
            audio=True,
            audio_slots=1,
            config=None,
        )


def test_bison1_tiled_headroom_fits_131k_on_sm120():
    from ignition import planning

    assert BISON1.parameters.prefill_chunk == 131072
    untiled = (1 << 30) + (131072 - planning.HEADROOM_CHUNK_TOKENS) * planning.HEADROOM_CHUNK_TOKEN_BYTES
    adjusted = BISON1.parameters.adjust_headroom_bytes(untiled, None)
    # Tiled headroom covers 8k tile activations + 131k hidden carry (~2.95 GiB), not untiled ~17.6 GiB.
    assert (2 << 30) < adjusted < (4 << 30)


def test_bison1_parameters_fail_closed_on_kv_dtype_and_unaligned_large_chunk():
    from dataclasses import replace
    from ignition.cli import parse_args
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes import recipes as official_recipes
    from hyperflare_recipes.recipes.bison1.recipe import RECIPE as BISON1

    assert BISON1.parameters.kv_cache_dtype.supported_dtypes == ("fp8",)
    assert BISON1.parameters.prompt_logprobs is None
    assert all(ckpt.expansion_bytes == 0 for ckpt in BISON1.checkpoints)

    combined_recipes = (*official_recipes(), BISON1)
    for alias in ("bison-1", "bison-1-nvfp4"):
        with pytest.raises(UsageError, match="--kv-cache-dtype is not supported"):
            parse_args(["export", alias, "--kv-cache-dtype", "fp8"], recipes=combined_recipes)

    ctx = ParameterContext(recipe=BISON1)
    bad_chunk = replace(BISON1.parameters, prefill_chunk=10240)
    with pytest.raises(UsageError, match="multiple of 4096"):
        bad_chunk.validate(ctx)
    for bad_ladder_chunk in (12288, 20480, 24576):
        with pytest.raises(UsageError, match="derives unsupported tiled prefill capacities"):
            replace(BISON1.parameters, prefill_chunk=bad_ladder_chunk).validate(ctx)
    for valid_chunk in (4096, 8192, 16384, 32768, 65536, 131072):
        replace(BISON1.parameters, prefill_chunk=valid_chunk).validate(ctx)

    bad_keqv = _bison1_raw_config()
    bad_keqv["text_config"]["attention_k_eq_v"] = False
    with pytest.raises(ValueError, match="attention_k_eq_v"):
        Bison1Config.from_dict(bad_keqv, readout_raw=_readout_raw())

    bad_ple = _bison1_raw_config()
    bad_ple["text_config"]["hidden_size_per_layer_input"] = 256
    bad_ple["text_config"]["vocab_size_per_layer_input"] = 262144
    with pytest.raises(ValueError, match="per-layer embeddings"):
        Bison1Config.from_dict(bad_ple, readout_raw=_readout_raw())

    bad_shared = _bison1_raw_config()
    bad_shared["text_config"]["num_kv_shared_layers"] = 2
    with pytest.raises(ValueError, match="KV-shared layers"):
        Bison1Config.from_dict(bad_shared, readout_raw=_readout_raw())


def test_bison1_recipe_prepare_threads_validated_config_without_reparsing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import hyperflare_recipes.recipes.bison1.bootstrap as bison_bootstrap
    import hyperflare_recipes.recipes.bison1.recipe as bison_recipe

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps(_bison1_raw_config(nvfp4=True)), encoding="utf-8")
    (snap / "readout.json").write_text(json.dumps(_readout_raw()), encoding="utf-8")

    load_calls = 0
    orig_load = Bison1Config.load

    def _counting_load(cls, path):
        nonlocal load_calls
        load_calls += 1
        return orig_load(path)

    resolve_calls = 0

    def _fake_resolve(_snap, n_slots):
        nonlocal resolve_calls
        resolve_calls += 1
        return list(range(100, 100 + n_slots))

    monkeypatch.setattr(Bison1Config, "load", classmethod(_counting_load))
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.bison1.frontend.resolve_slot_token_ids",
        _fake_resolve,
    )
    monkeypatch.setattr(bison_bootstrap, "resolve_slot_token_ids", _fake_resolve)
    monkeypatch.setattr(bison_recipe, "common_preparation_kwargs", lambda plan, **kw: {"parameters": plan.parameters})

    captured = {}

    def _fake_rank(*args, **kwargs):
        captured["called"] = True
        return "prepared-sentinel"

    monkeypatch.setattr(bison_bootstrap, "prepare_gemma4_rank", _fake_rank)

    fake_plan = SimpleNamespace(world_size=1, minimum_pages=8, hub_cache=None, parameters=BISON1.parameters)
    res = BISON1.prepare(snap, fake_plan, compile_forwards=False, kernel_cache=None, progress=None)
    assert res == "prepared-sentinel"
    assert captured["called"] is True
    assert load_calls == 1
    assert resolve_calls == 1


def test_bison1_prepare_validates_slot_tokenizer_before_weight_loading(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import hyperflare_recipes.recipes.bison1.bootstrap as bison_bootstrap

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps(_bison1_raw_config(nvfp4=True)), encoding="utf-8")
    (snap / "readout.json").write_text(json.dumps(_readout_raw()), encoding="utf-8")
    # Missing tokenizer.json must fail before prepare_gemma4_rank is ever called.
    called = []
    monkeypatch.setattr(bison_bootstrap, "prepare_gemma4_rank", lambda *a, **kw: called.append((a, kw)))

    with pytest.raises(Exception, match=r"tokenizer\.json"):
        bison_bootstrap.prepare(snap, {"parameters": BISON1.parameters})
    assert called == []

    fake_plan = SimpleNamespace(world_size=1, minimum_pages=8, hub_cache=None, parameters=BISON1.parameters)
    with pytest.raises(Exception, match=r"tokenizer\.json"):
        BISON1.prepare(
            snap,
            fake_plan,
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
        )
    assert called == []


def test_bison1_intermediate_prefill_capacities_opt_in_only():
    from ignition.components.capacity import prefill_capacities
    from hyperflare_recipes.recipes.bison1.recipe import BISON1_EXTRA_PREFILL_CAPACITIES
    from hyperflare_recipes.recipes.gemma4.config import merge_prefill_capacities
    from hyperflare_recipes.recipes.bison1.staged import resolve_prefill_tile_size

    assert BISON1_EXTRA_PREFILL_CAPACITIES == (128, 192, 384, 768, 1536, 3072, 6144, 12288)
    base_caps = prefill_capacities(131072)
    default_caps = merge_prefill_capacities(base_caps, 131072)
    for cap in (128, 192, 384, 768, 1536, 3072, 6144, 12288):
        assert cap not in default_caps

    bison_caps = merge_prefill_capacities(base_caps, 131072, BISON1_EXTRA_PREFILL_CAPACITIES)
    assert list(bison_caps) == sorted(bison_caps)
    for cap in (128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 32768, 65536, 131072):
        assert cap in bison_caps
    assert len(bison_caps) == len(default_caps) + 8

    for untiled_cap in (128, 192, 384, 768, 1536, 3072, 6144):
        assert resolve_prefill_tile_size(untiled_cap) is None
    assert resolve_prefill_tile_size(12288) == 4096

    # Smaller chunk sizes filter out larger extra capacities cleanly.
    small_base = prefill_capacities(4096)
    small_caps = merge_prefill_capacities(small_base, 4096, BISON1_EXTRA_PREFILL_CAPACITIES)
    for cap in (128, 192, 384, 768, 1536, 3072):
        assert cap in small_caps
    assert 6144 not in small_caps
    assert 12288 not in small_caps

    with pytest.raises(ValueError, match="multiples of 64"):
        merge_prefill_capacities(base_caps, 131072, (3000,))
    with pytest.raises(ValueError, match="multiples of 64"):
        merge_prefill_capacities(base_caps, 131072, (0,))


def test_bison1_packed_prefill_b2_b4_geometry():
    from ignition.components.capacity import request_capacity
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.components.packed_prefill import (
        SMALL_BATCH_PACKED_PREFILL_CANDIDATES,
        packed_prefill_graph_name,
        packed_prefill_shapes,
    )
    from hyperflare_recipes.recipes.bison1.recipe import (
        BISON1_PACKED_PREFILL_CANDIDATES,
        RECIPE as BISON1,
    )

    assert SMALL_BATCH_PACKED_PREFILL_CANDIDATES == ((2, 128, 256),)
    max_active = BISON1.parameters.max_concurrency
    assert max_active == 16
    assert BISON1.parameters.prefill_chunk == 131072
    shapes = packed_prefill_shapes(
        enabled=True,
        max_active=max_active,
        request_capacity=request_capacity(max_active),
        prefill_chunk_size=BISON1.parameters.prefill_chunk,
        candidates=BISON1_PACKED_PREFILL_CANDIDATES,
    )
    assert shapes == BISON1_PACKED_PREFILL_CANDIDATES
    assert shapes == (
        (2, 128, 256),
        (4, 128, 384),
        (4, 128, 512),
        (8, 128, 1024),
        (16, 128, 1024),
        (16, 128, 1280),
        (16, 128, 2048),
    )
    for batch, width, packed in shapes:
        signature = GraphSignature(
            "terminal_prefill",
            batch,
            width,
            ("token_ids", "positions", "query_lengths", "prefill_span_right"),
            speculation_enabled=False,
            packed_token_capacity=packed,
        )
        assert signature.packed_token_capacity == packed
        assert width <= packed <= batch * width
        assert packed_prefill_graph_name(batch, width, packed) == f"packed-terminal-prefill-b{batch}-w{width}-p{packed}"

    # max_active below four resolves through the shared batch-2 catalog.
    assert packed_prefill_shapes(
        enabled=True,
        max_active=2,
        request_capacity=request_capacity(2),
        prefill_chunk_size=BISON1.parameters.prefill_chunk,
        candidates=BISON1_PACKED_PREFILL_CANDIDATES,
    ) == ((2, 128, 256),)
    # Four active requests keep the batch-2 and both batch-4 Bison shapes.
    assert packed_prefill_shapes(
        enabled=True,
        max_active=4,
        request_capacity=request_capacity(4),
        prefill_chunk_size=BISON1.parameters.prefill_chunk,
        candidates=BISON1_PACKED_PREFILL_CANDIDATES,
    ) == ((2, 128, 256), (4, 128, 384), (4, 128, 512))
    with pytest.raises(ValueError, match="packed prefill graphs require aligned total token capacity"):
        GraphSignature(
            "terminal_prefill",
            4,
            128,
            ("token_ids",),
            speculation_enabled=False,
            packed_token_capacity=576,
        )


def test_bison1_terminal_prefill_capacity_threshold():
    from ignition.components.capacity import prefill_capacities
    from hyperflare_recipes.components.prompt_logprobs import (
        prefill_variants,
        terminal_prefill_capacities,
    )
    from hyperflare_recipes.recipes.bison1.recipe import (
        BISON1_EXTRA_PREFILL_CAPACITIES,
    )
    from hyperflare_recipes.recipes.gemma4.config import merge_prefill_capacities
    from hyperflare_recipes.recipes.gemma4.bootstrap import _resolve_prefill_capacities

    base_caps = prefill_capacities(131072)
    default_caps = merge_prefill_capacities(base_caps, 131072)
    bison_caps = merge_prefill_capacities(base_caps, 131072, BISON1_EXTRA_PREFILL_CAPACITIES)
    assert _resolve_prefill_capacities(131072) == default_caps
    assert _resolve_prefill_capacities(131072, BISON1_EXTRA_PREFILL_CAPACITIES) == bison_caps

    term_caps = terminal_prefill_capacities(bison_caps, has_terminal_op=True)
    # Only capacities at or below 256 stay single always-sampling prefill graphs; 384 and above
    # split into non-terminal prefill plus terminal_prefill (Helios tail-protection window 256).
    assert term_caps == tuple(cap for cap in bison_caps if cap > 256)
    for cap in (128, 192, 256):
        assert cap not in term_caps
    for cap in (384, 512, 768, 1536, 3072, 6144, 12288):
        assert cap in term_caps
    assert prefill_variants("prefill", 256, term_caps) == (("prefill", True),)
    assert prefill_variants("prefill", 384, term_caps) == (("prefill", False), ("terminal_prefill", True))
    assert terminal_prefill_capacities(bison_caps, has_terminal_op=False) == ()

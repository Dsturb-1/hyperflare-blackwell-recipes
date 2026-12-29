# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-side validation, dispatch, and Ignition preparation for SM120 CuTe span prefill."""

from __future__ import annotations

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x.preparation import PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared
from ignition.preparation.tuning import declare

from ._span_paged_attention_cute import (
    SPAN_PAGED_PREFILL_CUTE_CONTRACT,
    SpanPagedPrefillCuteQuery,
    SpanPagedPrefillCuteState,
    _CUTE_HALF_DIM,
    _CUTE_HEAD_DIM,
    _CUTE_MIN_COLD_QUERY_TOKENS,
    _CUTE_STAGE_ROWS,
    _standalone_state,
    compile_span_paged_prefill_cute,
)
from .native_operator import is_sm120, native_plan


@torch.library.custom_op("flare::span_paged_prefill_cute", mutates_args=("output",))
def _execute_span_paged_prefill_cute(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_lo_cache: torch.Tensor,
    v_hi_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    positions: torch.Tensor,
    span_right: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    output: torch.Tensor,
    softmax_scale: float,
    max_req_tokens: int,
    single_request: bool,
    plan_handle: int,
) -> None:
    for name, tensor in (
        ("q", q),
        ("k_cache", k_cache),
        ("v_lo_cache", v_lo_cache),
        ("v_hi_cache", v_hi_cache),
        ("output", output),
    ):
        if tensor.data_ptr() % 16 != 0:
            raise ValueError(f"span_paged_prefill_cute requires 16-byte aligned {name}")
    group_size = int(q.shape[1]) // int(k_cache.shape[2])
    page_size = int(k_cache.shape[1])
    query = SpanPagedPrefillCuteQuery(
        group_size=group_size,
        page_size=page_size,
        single_request=bool(single_request),
        pos_is_i64=positions.dtype == torch.int64,
        sr_is_i64=span_right.dtype == torch.int64,
    )
    if plan_handle >= 0:
        plan = plan_from_handle(plan_handle)
        state = require_prepared(plan, plan.component_id, output.device)
        if state.query != query:
            raise ValueError(
                f"span_paged_prefill_cute prepared plan descriptor {state.query!r} "
                f"does not match runtime query {query!r}"
            )
    else:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "span_paged_prefill_cute cannot fall back to standalone compilation "
                "during CUDA graph capture without a prepared plan_handle"
            )
        state = _standalone_state(query, output.device)
    state.run(
        q,
        k_cache,
        v_lo_cache,
        v_hi_cache,
        page_table,
        lengths,
        positions,
        span_right,
        cu_seqlens_q,
        output,
        softmax_scale,
        max_req_tokens,
    )


@_execute_span_paged_prefill_cute.register_fake
def _fake_span_paged_prefill_cute(
    q,
    k_cache,
    v_lo_cache,
    v_hi_cache,
    page_table,
    lengths,
    positions,
    span_right,
    cu_seqlens_q,
    output,
    softmax_scale,
    max_req_tokens,
    single_request,
    plan_handle,
):
    pass


def supports_span_paged_prefill_cute(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_lo_cache: torch.Tensor,
    value_hi_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    positions: torch.Tensor,
    prefill_span_right: torch.Tensor,
    *,
    max_req_tokens: int,
    query_start_loc: torch.Tensor | None = None,
) -> bool:
    """Return True when SM120 CuTe DSL cold-prefill kernel is valid and preferred."""
    if int(max_req_tokens) < _CUTE_MIN_COLD_QUERY_TOKENS:
        return False
    if query.ndim != 3 or int(query.shape[2]) != _CUTE_HEAD_DIM:
        return False
    if (
        key_cache.ndim != 4
        or value_lo_cache.ndim != 4
        or value_hi_cache.ndim != 4
        or value_lo_cache.shape[:3] != key_cache.shape[:3]
        or value_hi_cache.shape[:3] != key_cache.shape[:3]
        or int(key_cache.shape[3]) != _CUTE_HEAD_DIM
        or int(value_lo_cache.shape[3]) != _CUTE_HALF_DIM
        or int(value_hi_cache.shape[3]) != _CUTE_HALF_DIM
    ):
        return False
    tokens = int(query.shape[0])
    batch = 1 if page_table.ndim == 1 else (int(page_table.shape[0]) if page_table.ndim == 2 else 0)
    if batch <= 0:
        return False
    if (
        positions.ndim != 1
        or positions.numel() < tokens
        or prefill_span_right.ndim != 1
        or prefill_span_right.numel() < tokens
        or lengths.ndim != 1
        or lengths.numel() < batch
    ):
        return False
    page_tokens = int(key_cache.shape[1])
    if page_tokens < _CUTE_STAGE_ROWS or page_tokens % _CUTE_STAGE_ROWS != 0:
        return False
    if query.device.type != "cuda" or not is_sm120(query.device):
        return False
    for tensor in (
        key_cache,
        value_lo_cache,
        value_hi_cache,
        page_table,
        lengths,
        positions,
        prefill_span_right,
    ):
        if tensor.device != query.device:
            return False
    if batch > 1:
        if (
            query_start_loc is None
            or query_start_loc.ndim != 1
            or query_start_loc.numel() < batch + 1
            or query_start_loc.dtype != torch.int32
            or query_start_loc.stride(-1) != 1
            or query_start_loc.device != query.device
        ):
            return False
    if (
        query.dtype != torch.bfloat16
        or key_cache.dtype != torch.float8_e4m3fn
        or value_lo_cache.dtype != torch.float8_e4m3fn
        or value_hi_cache.dtype != torch.float8_e4m3fn
    ):
        return False
    if (
        page_table.dtype != torch.int32
        or lengths.dtype != torch.int32
        or positions.dtype not in (torch.int32, torch.int64)
        or prefill_span_right.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        query.stride(-1) != 1
        or key_cache.stride(-1) != 1
        or value_lo_cache.stride(-1) != 1
        or value_hi_cache.stride(-1) != 1
        or page_table.stride(-1) != 1
        or lengths.stride(-1) != 1
        or positions.stride(-1) != 1
        or prefill_span_right.stride(-1) != 1
    ):
        return False
    for cache in (key_cache, value_lo_cache, value_hi_cache):
        tile_stride = _CUTE_STAGE_ROWS * cache.stride(1)
        if tile_stride <= 0 or cache.stride(0) % tile_stride != 0:
            return False
    for tensor in (query, key_cache, value_lo_cache, value_hi_cache):
        if any((s * tensor.element_size()) % 16 != 0 for s in tensor.stride()[:-1]):
            return False
    if not torch.compiler.is_compiling() and get_proxy_mode() is None:
        for tensor in (query, key_cache, value_lo_cache, value_hi_cache):
            if tensor.data_ptr() % 16 != 0:
                return False
    return True


def launch_span_paged_prefill_cute(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_lo_cache: torch.Tensor,
    value_hi_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    positions: torch.Tensor,
    prefill_span_right: torch.Tensor,
    output: torch.Tensor,
    *,
    softmax_scale: float,
    query_start_loc: torch.Tensor | None,
    max_req_tokens: int,
    batch: int,
    plan_handle: int = -1,
) -> torch.Tensor:
    pt_2d = page_table.unsqueeze(0) if page_table.ndim == 1 else page_table
    single_request = int(batch) == 1
    eff_lengths = lengths[:1] if single_request else lengths
    if query_start_loc is None:
        from .span_paged_attention import _dummy_qsl

        eff_qsl = _dummy_qsl(query.device)
    else:
        eff_qsl = query_start_loc
    _execute_span_paged_prefill_cute(
        query,
        key_cache,
        value_lo_cache,
        value_hi_cache,
        pt_2d,
        eff_lengths,
        positions,
        prefill_span_right,
        eff_qsl,
        output,
        float(softmax_scale),
        int(max_req_tokens),
        single_request,
        plan_handle,
    )
    return output


class PreparedSpanPagedPrefill:
    """Ignition preparation handle pre-compiling the SM120 CuTe span-prefill kernel."""

    def __init__(
        self,
        *,
        num_heads: int,
        kv_heads: int,
        page_size: int,
        single_request: bool,
        positions_dtype: torch.dtype,
        span_right_dtype: torch.dtype,
        device: torch.device | str,
        session,
        name: str,
        examples=None,
    ):
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.query = SpanPagedPrefillCuteQuery(
            group_size=int(num_heads) // int(kv_heads),
            page_size=int(page_size),
            single_request=bool(single_request),
            pos_is_i64=positions_dtype == torch.int64,
            sr_is_i64=span_right_dtype == torch.int64,
        )
        payload = SPAN_PAGED_PREFILL_CUTE_CONTRACT.encode_query(self.query)

        def materialize(tactic):
            programs = compile_span_paged_prefill_cute(payload, tactic, dev.index)
            load_programs(programs)
            return attach_programs(SpanPagedPrefillCuteState(self.query, programs), *programs.values())

        self.plan = native_plan(
            contract=SPAN_PAGED_PREFILL_CUTE_CONTRACT,
            query=self.query,
            device=dev,
            scratch_bytes=lambda tactic: 0,
            materialize=materialize,
            compile_jobs=lambda tactic, detected: (
                CompileJob.create(
                    "hyperflare_recipes.components._span_paged_attention_cute:compile_span_paged_prefill_cute",
                    payload,
                    tactic,
                    detected.ordinal,
                ),
            ),
        )
        del examples
        if session is not None:
            h_q = int(num_heads)
            h_kv = int(kv_heads)
            ps = int(page_size)

            def _prepare_call(state):
                q_ex = torch.zeros((16, h_q, _CUTE_HEAD_DIM), dtype=torch.bfloat16, device=dev)
                k_ex = torch.zeros((1, ps, h_kv, _CUTE_HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
                vlo_ex = torch.zeros((1, ps, h_kv, _CUTE_HALF_DIM), dtype=torch.float8_e4m3fn, device=dev)
                vhi_ex = torch.zeros((1, ps, h_kv, _CUTE_HALF_DIM), dtype=torch.float8_e4m3fn, device=dev)
                pt_ex = torch.zeros((1, 1), dtype=torch.int32, device=dev)
                ln_ex = torch.tensor([16], dtype=torch.int32, device=dev)
                pos_ex = torch.arange(16, dtype=positions_dtype, device=dev)
                sr_ex = torch.zeros((16,), dtype=span_right_dtype, device=dev)
                qsl_ex = torch.tensor([0, 16], dtype=torch.int32, device=dev)
                out_ex = torch.empty((16, h_q, _CUTE_HEAD_DIM), dtype=torch.bfloat16, device=dev)
                return PreparedCall(
                    run=lambda: state.run(
                        q_ex, k_ex, vlo_ex, vhi_ex, pt_ex, ln_ex, pos_ex, sr_ex, qsl_ex, out_ex, 1.0, 16
                    ),
                    owners=(),
                    priming_owners=(q_ex, k_ex, vlo_ex, vhi_ex, pt_ex, ln_ex, pos_ex, sr_ex, qsl_ex, out_ex),
                )

            declare(
                session,
                (
                    self.plan.request(
                        name=name,
                        prepare_call=_prepare_call,
                    ),
                ),
            )

    @property
    def handle(self) -> int:
        return self.plan.handle

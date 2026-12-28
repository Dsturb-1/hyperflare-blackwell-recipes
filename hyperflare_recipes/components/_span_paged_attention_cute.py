# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CuTe DSL BF16-exact paged span-bounded prefill attention (D=512, FP8 KV).

Eliminates the SM120 Triton TILE_M=4 KV-reload bottleneck on long cold prefills
by staging 128-byte swizzled FP8 KV planes via async TMA directly into shared
memory (3-stage pipeline, 65,536 B SMEM), converting FP8->BF16 in registers with
native SM120 intrinsics, and executing 4x2=8 compute warps (BLOCK_M=64, D=256
per warp, inline TMA on warp 0) so the kernel stays at <=8 warps (255 regs/thread,
0 B local memory spill).

Warm short suffixes (max_query_tokens <= 128) remain on the Triton TILE_M=4 path
to avoid any packed-suffix occupancy regression.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack, make_fake_tensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import ld_shared_f32, st_shared_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_v2_u32,
    shared_ptr_to_u32,
    st_global_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x.attention.paged.forward_paged import (
    _assume_tensor_aligned,
    _exit_thread,
    _make_paged_kv_tma_source_tensor,
    _paged_kv_tma_plane_layout,
    pack_f32x2_to_bfloat2,
)
from b12x.attention.paged_decode._kernel import (
    LOG2_E,
    SMEM_LIMIT,
    _issue_kv_stage_at,
    _kv_stage_loads,
    _pv_fp8_into_ofrag,
    _qk_fp8_into_sfrag,
    _update_mdo_states_fp32_pack_p_fast,
)
from b12x.preparation import PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared
from ignition.preparation.tuning import declare

from .native_operator import is_sm120, native_contract, native_plan

_CUTE_MIN_COLD_QUERY_TOKENS = 129
_CUTE_HEAD_DIM = 512
_CUTE_HALF_DIM = 256
_CUTE_NUM_M_WARPS = 4
_CUTE_BLOCK_M = _CUTE_NUM_M_WARPS * 16  # 64 packed (tok, head) rows
_CUTE_STAGE_ROWS = 16
_CUTE_NUM_STAGES = 3
_COMPILE_VERSION = 1


@cute.jit
def _sync_d_pair(m_warp: Int32):
    if m_warp == Int32(0):
        cute.arch.barrier(barrier_id=2, number_of_threads=64)
    elif m_warp == Int32(1):
        cute.arch.barrier(barrier_id=3, number_of_threads=64)
    elif m_warp == Int32(2):
        cute.arch.barrier(barrier_id=4, number_of_threads=64)
    else:
        cute.arch.barrier(barrier_id=5, number_of_threads=64)


class SpanPagedPrefillCuteDQ2Kernel:
    """SM120 inline-TMA D=256/warp BF16-exact span-bounded prefill kernel.

    8 warps total (4 M-warps x 2 D-halves, warp 0 issues async TMA inline):
    fits SM120's <=8-warp 255-register tier with zero local memory spills and
    65,536 B shared memory (3 TMA stages + double-buffered S reduction).
    """

    def __init__(
        self,
        *,
        group_size: int = 8,
        page_size: int = 128,
        single_request: bool = True,
        num_m_warps: int = _CUTE_NUM_M_WARPS,
        stage_rows: int = _CUTE_STAGE_ROWS,
        num_stages: int = _CUTE_NUM_STAGES,
    ):
        self.group_size = int(group_size)
        self.page_size = int(page_size)
        self.single_request = bool(single_request)
        self.num_m_warps = int(num_m_warps)
        self.block_m = self.num_m_warps * 16
        self.ncw = self.num_m_warps * 2
        self.num_warps = self.ncw
        self.stage_rows = int(stage_rows)
        self.num_stages = int(num_stages)
        self.nkv = self.stage_rows // 16

        self.num_k_planes = 4
        self.num_v_half_planes = 2
        self.kv_plane_stage_bytes = self.stage_rows * 128
        self.kv_plane_total_bytes = self.num_stages * self.kv_plane_stage_bytes
        self.k_bytes = self.num_k_planes * self.kv_plane_total_bytes
        self.v_half_bytes = self.num_v_half_planes * self.kv_plane_total_bytes
        self.kv_total_bytes = self.k_bytes + 2 * self.v_half_bytes
        self.kv_copy_bytes_k = self.num_k_planes * self.kv_plane_stage_bytes
        self.kv_copy_bytes_v = 2 * self.num_v_half_planes * self.kv_plane_stage_bytes

        # Double-buffered S reduction across D-half warp pairs -> 1 barrier per KV tile.
        self.s_reduce_floats_per_warp = self.nkv * 8 * 32
        self.s_reduce_buf_bytes = self.num_m_warps * 2 * self.s_reduce_floats_per_warp * 4
        self.s_reduce_bytes = 2 * self.s_reduce_buf_bytes
        self.shared_storage_bytes = self.kv_total_bytes + self.s_reduce_bytes
        if self.shared_storage_bytes + 1536 > SMEM_LIMIT:
            raise ValueError(f"SMEM budget exceeded: {self.shared_storage_bytes} + 1536 > {SMEM_LIMIT}")

    def _get_shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "full_K": cute.struct.MemRange[cutlass.Int64, self.num_stages],
            "full_V": cute.struct.MemRange[cutlass.Int64, self.num_stages],
            "empty": cute.struct.MemRange[cutlass.Int64, self.num_stages],
            "payload": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, int(self.shared_storage_bytes)], 1024
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKCache: cute.Tensor,
        mVLoCache: cute.Tensor,
        mVHiCache: cute.Tensor,
        mPageTable: cute.Tensor,
        mSeqLens: cute.Tensor,
        mPositions: cute.Tensor,
        mSpanRight: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mO: cute.Tensor,
        sm_scale_log2: Float32,
        max_packed_tiles: Int32,
        stream: cuda.CUstream,
    ):
        mQ = _assume_tensor_aligned(mQ)
        mKCache = _assume_tensor_aligned(mKCache)
        mVLoCache = _assume_tensor_aligned(mVLoCache)
        mVHiCache = _assume_tensor_aligned(mVHiCache)
        mO = _assume_tensor_aligned(mO)

        mKCacheT = _make_paged_kv_tma_source_tensor(mKCache, self.stage_rows)
        mVLoCacheT = _make_paged_kv_tma_source_tensor(mVLoCache, self.stage_rows)
        mVHiCacheT = _make_paged_kv_tma_source_tensor(mVHiCache, self.stage_rows)
        plane_layout = _paged_kv_tma_plane_layout(self.stage_rows, 128)
        tma_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
            tma_op, mKCacheT, plane_layout, (self.stage_rows, 128), 1
        )
        tma_atom_Vlo, tma_tensor_Vlo = cpasync.make_tiled_tma_atom(
            tma_op, mVLoCacheT, plane_layout, (self.stage_rows, 128), 1
        )
        tma_atom_Vhi, tma_tensor_Vhi = cpasync.make_tiled_tma_atom(
            tma_op, mVHiCacheT, plane_layout, (self.stage_rows, 128), 1
        )
        k_tiles_per_entry = Int32(mKCache.stride[0] // (self.stage_rows * mKCache.stride[1]))
        vlo_tiles_per_entry = Int32(mVLoCache.stride[0] // (self.stage_rows * mVLoCache.stride[1]))
        vhi_tiles_per_entry = Int32(mVHiCache.stride[0] // (self.stage_rows * mVHiCache.stride[1]))

        self.kernel(
            mQ,
            tma_tensor_K,
            tma_tensor_Vlo,
            tma_tensor_Vhi,
            mPageTable,
            mSeqLens,
            mPositions,
            mSpanRight,
            mCuSeqlensQ,
            mO,
            tma_atom_K,
            tma_atom_Vlo,
            tma_atom_Vhi,
            k_tiles_per_entry,
            vlo_tiles_per_entry,
            vhi_tiles_per_entry,
            sm_scale_log2,
        ).launch(
            grid=(max_packed_tiles, mKCache.shape[2], mSeqLens.shape[0]),
            block=[32, self.num_warps, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKCacheT: cute.Tensor,
        mVLoCacheT: cute.Tensor,
        mVHiCacheT: cute.Tensor,
        mPageTable: cute.Tensor,
        mSeqLens: cute.Tensor,
        mPositions: cute.Tensor,
        mSpanRight: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mO: cute.Tensor,
        tma_atom_K: cute.CopyAtom,
        tma_atom_Vlo: cute.CopyAtom,
        tma_atom_Vhi: cute.CopyAtom,
        k_tiles_per_entry: Int32,
        vlo_tiles_per_entry: Int32,
        vhi_tiles_per_entry: Int32,
        sm_scale_log2: Float32,
    ):
        STAGE = self.stage_rows
        S = self.num_stages
        NCW = self.ncw
        BLOCK_M = self.block_m
        GROUP_SIZE = self.group_size

        lane, warp, _ = cute.arch.thread_idx()
        tile_m_idx, kv_head_idx, request_idx = cute.arch.block_idx()

        total_tokens = Int32(mQ.shape[0])
        if const_expr(self.single_request):
            q_start = Int32(0)
            q_end = total_tokens
        else:
            q_start = mCuSeqlensQ[request_idx]
            q_end = mCuSeqlensQ[request_idx + Int32(1)]
            if q_start < Int32(0):
                q_start = Int32(0)
            if q_end > total_tokens:
                q_end = total_tokens
        q_len = q_end - q_start
        if q_len <= Int32(0):
            _exit_thread()

        total_packed = q_len * Int32(GROUP_SIZE)
        block_packed_start = tile_m_idx * Int32(BLOCK_M)
        if block_packed_start >= total_packed:
            _exit_thread()

        max_pages = Int32(mPageTable.shape[1])
        max_kv = max_pages * Int32(self.page_size)
        seq_len = mSeqLens[request_idx]
        if seq_len < Int32(0):
            seq_len = Int32(0)
        if seq_len > max_kv:
            seq_len = max_kv

        block_packed_end = block_packed_start + Int32(BLOCK_M)
        if block_packed_end > total_packed:
            block_packed_end = total_packed

        first_tok = block_packed_start // Int32(GROUP_SIZE)
        last_tok = (block_packed_end - Int32(1)) // Int32(GROUP_SIZE)
        cta_kv_end = Int32(0)
        tok = first_tok
        while tok <= last_tok:
            pos = Int32(mPositions[q_start + tok])
            if pos >= Int32(0):
                sr = Int32(mSpanRight[q_start + tok])
                sr_pos = cutlass.select_(sr > Int32(0), sr, Int32(0))
                cand = pos + sr_pos + Int32(1)
                if cand > seq_len:
                    cand = seq_len
                if cand > cta_kv_end:
                    cta_kv_end = cand
            tok += Int32(1)

        m_warp = warp >> Int32(1)
        d_half = warp & Int32(1)
        head_base = kv_head_idx * Int32(GROUP_SIZE)
        lane_group = lane >> Int32(2)
        lane_quad = lane & Int32(3)
        lane_pair_base = lane_quad * Int32(2)
        d_col_offset = d_half * Int32(256)

        if cta_kv_end <= Int32(0):
            mOBytes = cute.flatten(cute.recast_tensor(mO, cutlass.Uint8))
            o_tok_stride_bytes = Int64(mO.stride[0]) * Int64(2)
            o_head_stride_bytes = Int64(mO.stride[1]) * Int64(2)
            for row_slot in cutlass.range_constexpr(2):
                packed_row = block_packed_start + m_warp * Int32(16) + lane_group + Int32(8 * row_slot)
                if packed_row < total_packed:
                    tok_local = packed_row // Int32(GROUP_SIZE)
                    head_local = head_base + (packed_row - tok_local * Int32(GROUP_SIZE))
                    out_base = Int64(q_start + tok_local) * o_tok_stride_bytes + Int64(head_local) * o_head_stride_bytes
                    for mma_d in cutlass.range_constexpr(16):
                        dim_low = d_col_offset + Int32(mma_d * 16) + lane_pair_base
                        st_global_u32(get_ptr_as_int64(mOBytes, out_base + Int64(dim_low * 2)), Uint32(0))
                        st_global_u32(get_ptr_as_int64(mOBytes, out_base + Int64((dim_low + Int32(8)) * 2)), Uint32(0))
            _exit_thread()

        ntiles = (cta_kv_end + Int32(STAGE - 1)) // Int32(STAGE)
        tidx = lane + warp * Int32(32)
        max_pidx = max_pages - Int32(1)

        SharedStorage = self._get_shared_storage_cls()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        full_K = storage.full_K.data_ptr()
        full_V = storage.full_V.data_ptr()
        empty = storage.empty.data_ptr()
        if tidx < Int32(S):
            cute.arch.mbarrier_init(full_K + tidx, Int32(1))
            cute.arch.mbarrier_init(full_V + tidx, Int32(1))
            cute.arch.mbarrier_init(empty + tidx, Int32(NCW))
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        payload_u8 = storage.payload.get_tensor(
            cute.make_layout((self.shared_storage_bytes,), stride=(1,))
        )

        load_K0, load_K1, load_K2, load_K3 = _kv_stage_loads(
            mKCacheT, tma_atom_K, payload_u8, kv_head_idx, 0,
            self.num_k_planes, STAGE, S, self.kv_plane_total_bytes, True,
        )
        load_Vlo0, load_Vlo1, _, _ = _kv_stage_loads(
            mVLoCacheT, tma_atom_Vlo, payload_u8, kv_head_idx, self.k_bytes,
            self.num_v_half_planes, STAGE, S, self.kv_plane_total_bytes, True,
        )
        load_Vhi0, load_Vhi1, _, _ = _kv_stage_loads(
            mVHiCacheT, tma_atom_Vhi, payload_u8, kv_head_idx, self.k_bytes + self.v_half_bytes,
            self.num_v_half_planes, STAGE, S, self.kv_plane_total_bytes, True,
        )

        # Prefetch initial S KV stages before loading Q into registers.
        if warp == Int32(0):
            t_init = Int32(0)
            init_end = cutlass.select_(ntiles < Int32(S), ntiles, Int32(S))
            while t_init < init_end:
                token_base = t_init * Int32(STAGE)
                page_idx = token_base // Int32(self.page_size)
                if page_idx > max_pidx:
                    page_idx = max_pidx
                page_id = mPageTable[request_idx, page_idx]
                if page_id < Int32(0):
                    page_id = Int32(0)
                page_tile_idx = (token_base - page_idx * Int32(self.page_size)) // Int32(STAGE)
                _issue_kv_stage_at(
                    load_K0, load_K1, load_K2, load_K3,
                    self.num_k_planes, STAGE, t_init, full_K + t_init, self.kv_copy_bytes_k,
                    page_id, token_base, Int32(self.page_size), k_tiles_per_entry,
                    use_evict_first=False, cache_policy=Int64(0),
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_V + t_init, Int32(self.kv_copy_bytes_v))
                vlo_src = Int64(page_id) * Int64(vlo_tiles_per_entry) + Int64(page_tile_idx)
                vhi_src = Int64(page_id) * Int64(vhi_tiles_per_entry) + Int64(page_tile_idx)
                load_Vlo0(src_idx=vlo_src, dst_idx=t_init, tma_bar_ptr=full_V + t_init)
                load_Vlo1(src_idx=vlo_src, dst_idx=t_init, tma_bar_ptr=full_V + t_init)
                load_Vhi0(src_idx=vhi_src, dst_idx=t_init, tma_bar_ptr=full_V + t_init)
                load_Vhi1(src_idx=vhi_src, dst_idx=t_init, tma_bar_ptr=full_V + t_init)
                t_init += Int32(1)

        causal_hi = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
        q_regs = cute.make_rmem_tensor(cute.make_layout((16, 1, 4), stride=(4, 4, 1)), Uint32)
        mQBytes = cute.flatten(cute.recast_tensor(mQ, cutlass.Uint8))
        q_tok_stride_bytes = Int64(mQ.stride[0]) * Int64(2)
        q_head_stride_bytes = Int64(mQ.stride[1]) * Int64(2)

        warp_hi_min = Int32(0x7FFFFFFF)
        for row_slot in cutlass.range_constexpr(2):
            packed_row = block_packed_start + m_warp * Int32(16) + lane_group + Int32(8 * row_slot)
            valid_r = False
            hi_r = Int32(-1)
            row_byte = Int64(0)
            if packed_row < total_packed:
                tok_local = packed_row // Int32(GROUP_SIZE)
                head_local = head_base + (packed_row - tok_local * Int32(GROUP_SIZE))
                q_pos = Int32(mPositions[q_start + tok_local])
                if q_pos >= Int32(0):
                    valid_r = True
                    sr = Int32(mSpanRight[q_start + tok_local])
                    sr_pos = cutlass.select_(sr > Int32(0), sr, Int32(0))
                    hi_r = q_pos + sr_pos
                    if hi_r >= seq_len:
                        hi_r = seq_len - Int32(1)
                    row_byte = Int64(q_start + tok_local) * q_tok_stride_bytes + Int64(head_local) * q_head_stride_bytes
            causal_hi[row_slot] = hi_r
            eff_hi = cutlass.select_(valid_r, hi_r, Int32(0x7FFFFFFF))
            if eff_hi < warp_hi_min:
                warp_hi_min = eff_hi
            for mma_d in cutlass.range_constexpr(16):
                col = d_col_offset + Int32(mma_d * 16) + lane_quad * Int32(4)
                qv0 = Uint32(0)
                qv1 = Uint32(0)
                if valid_r:
                    qv0, qv1 = ld_global_nc_v2_u32(get_ptr_as_int64(mQBytes, row_byte + Int64(col * 2)))
                q_regs[mma_d, 0, row_slot + 0] = qv0
                q_regs[mma_d, 0, row_slot + 2] = qv1

        for offset in (1, 2, 4, 8, 16):
            other_hi = cute.arch.shuffle_sync_bfly(warp_hi_min, offset=offset)
            if other_hi < warp_hi_min:
                warp_hi_min = other_hi

        o_frag = cute.make_rmem_tensor(cute.make_layout((1, 16, 8), stride=(128, 8, 1)), Float32)
        m_frag = cute.make_rmem_tensor(cute.make_layout((1, 2), stride=(2, 1)), Float32)
        d_frag = cute.make_rmem_tensor(cute.make_layout((1, 2), stride=(2, 1)), Float32)
        for mma_d in cutlass.range_constexpr(16):
            for reg_id in cutlass.range_constexpr(8):
                o_frag[0, mma_d, reg_id] = Float32(0.0)
        for row_slot in cutlass.range_constexpr(2):
            m_frag[0, row_slot] = Float32(-Float32.inf)
            d_frag[0, row_slot] = Float32(1.0)

        frag_s_tile_layout = cute.make_layout((1, 1, 8), stride=(8, 8, 1))
        p_frag_tile = cute.make_rmem_tensor(cute.make_layout((1, 1, 4), stride=(4, 4, 1)), Uint32)

        payload_base = shared_ptr_to_u32(payload_u8.iterator)
        k_plane_base0 = payload_base + d_half * Int32(2 * self.kv_plane_total_bytes)
        k_plane_base1 = k_plane_base0 + Int32(self.kv_plane_total_bytes)
        v_plane_base0 = payload_base + Int32(self.k_bytes) + d_half * Int32(self.v_half_bytes)
        v_plane_base1 = v_plane_base0 + Int32(self.kv_plane_total_bytes)

        s_red_base = payload_base + Int32(self.kv_total_bytes)
        my_s_off = (m_warp * Int32(2) + d_half) * Int32(self.s_reduce_floats_per_warp * 4)
        other_s_off = (m_warp * Int32(2) + (Int32(1) - d_half)) * Int32(self.s_reduce_floats_per_warp * 4)

        unmasked_limit = cutlass.select_(
            warp_hi_min == Int32(0x7FFFFFFF),
            Int32(0),
            cutlass.select_(warp_hi_min < cta_kv_end, warp_hi_min + Int32(1), cta_kv_end),
        )
        if unmasked_limit < Int32(0):
            unmasked_limit = Int32(0)
        unmasked_ntiles = unmasked_limit // Int32(STAGE)

        # Unmasked interior loop: all keys in [0, unmasked_ntiles * STAGE) are visible and in-bounds.
        t = Int32(0)
        while t < unmasked_ntiles:
            buf = t % Int32(S)
            use = t // Int32(S)
            cute.arch.mbarrier_wait(full_K + buf, phase=use & Int32(1))

            stage_off = buf * Int32(self.kv_plane_stage_bytes)
            kp0 = k_plane_base0 + stage_off
            kp1 = k_plane_base1 + stage_off
            vp0 = v_plane_base0 + stage_off
            vp1 = v_plane_base1 + stage_off

            frag_S = cute.make_rmem_tensor(frag_s_tile_layout, Float32)
            frag_S.fill(0.0)
            _qk_fp8_into_sfrag(frag_S, q_regs, kp0, kp1, lane, Int32(0), 16, s_sub=0)

            s_slot_base = s_red_base + (t & Int32(1)) * Int32(self.s_reduce_buf_bytes)
            for r in cutlass.range_constexpr(8):
                byte_off = (Int32(r * 32) + lane) * Int32(4)
                st_shared_f32(s_slot_base + my_s_off + byte_off, frag_S[0, 0, r])
            _sync_d_pair(m_warp)
            for r in cutlass.range_constexpr(8):
                byte_off = (Int32(r * 32) + lane) * Int32(4)
                frag_S[0, 0, r] = frag_S[0, 0, r] + ld_shared_f32(s_slot_base + other_s_off + byte_off)

            _update_mdo_states_fp32_pack_p_fast(
                frag_S, o_frag, m_frag, d_frag, p_frag_tile, sm_scale_log2, 1, 16,
            )

            cute.arch.mbarrier_wait(full_V + buf, phase=use & Int32(1))
            _pv_fp8_into_ofrag(
                o_frag, p_frag_tile, vp0, vp1, lane, Int32(0), 16,
                Int32(STAGE), Int32(0), p_sub=0, mask_v=False, use_window=False,
            )

            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(empty + buf)

            t_next = t + Int32(S)
            if warp == Int32(0) and t_next < ntiles:
                cute.arch.mbarrier_wait(empty + buf, phase=use & Int32(1))
                tok_next = t_next * Int32(STAGE)
                pidx = tok_next // Int32(self.page_size)
                if pidx > max_pidx:
                    pidx = max_pidx
                pid = mPageTable[request_idx, pidx]
                if pid < Int32(0):
                    pid = Int32(0)
                ptile = (tok_next - pidx * Int32(self.page_size)) // Int32(STAGE)
                _issue_kv_stage_at(
                    load_K0, load_K1, load_K2, load_K3,
                    self.num_k_planes, STAGE, buf, full_K + buf, self.kv_copy_bytes_k,
                    pid, tok_next, Int32(self.page_size), k_tiles_per_entry,
                    use_evict_first=False, cache_policy=Int64(0),
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_V + buf, Int32(self.kv_copy_bytes_v))
                vlo_s = Int64(pid) * Int64(vlo_tiles_per_entry) + Int64(ptile)
                vhi_s = Int64(pid) * Int64(vhi_tiles_per_entry) + Int64(ptile)
                load_Vlo0(src_idx=vlo_s, dst_idx=buf, tma_bar_ptr=full_V + buf)
                load_Vlo1(src_idx=vlo_s, dst_idx=buf, tma_bar_ptr=full_V + buf)
                load_Vhi0(src_idx=vhi_s, dst_idx=buf, tma_bar_ptr=full_V + buf)
                load_Vhi1(src_idx=vhi_s, dst_idx=buf, tma_bar_ptr=full_V + buf)
            t += Int32(1)

        # Masked tail loop: exact PREFILL_SPAN_RIGHT visibility + NaN-safe V tail masking.
        while t < ntiles:
            buf = t % Int32(S)
            use = t // Int32(S)
            cute.arch.mbarrier_wait(full_K + buf, phase=use & Int32(1))

            tile_base = t * Int32(STAGE)
            tile_tokens = cutlass.select_(tile_base + Int32(STAGE) <= cta_kv_end, Int32(STAGE), cta_kv_end - tile_base)
            stage_off = buf * Int32(self.kv_plane_stage_bytes)
            kp0 = k_plane_base0 + stage_off
            kp1 = k_plane_base1 + stage_off
            vp0 = v_plane_base0 + stage_off
            vp1 = v_plane_base1 + stage_off

            frag_S = cute.make_rmem_tensor(frag_s_tile_layout, Float32)
            frag_S.fill(0.0)
            _qk_fp8_into_sfrag(frag_S, q_regs, kp0, kp1, lane, Int32(0), 16, s_sub=0)

            s_slot_base = s_red_base + (t & Int32(1)) * Int32(self.s_reduce_buf_bytes)
            for r in cutlass.range_constexpr(8):
                byte_off = (Int32(r * 32) + lane) * Int32(4)
                st_shared_f32(s_slot_base + my_s_off + byte_off, frag_S[0, 0, r])
            _sync_d_pair(m_warp)
            for r in cutlass.range_constexpr(8):
                byte_off = (Int32(r * 32) + lane) * Int32(4)
                frag_S[0, 0, r] = frag_S[0, 0, r] + ld_shared_f32(s_slot_base + other_s_off + byte_off)

            for reg_id in cutlass.range_constexpr(8):
                row_slot = (reg_id % 4) // 2
                key_local = lane_pair_base + Int32(8 * (reg_id // 4) + (reg_id % 2))
                key_abs = tile_base + key_local
                if key_local >= tile_tokens or key_abs > causal_hi[row_slot]:
                    frag_S[0, 0, reg_id] = Float32(-Float32.inf)

            _update_mdo_states_fp32_pack_p_fast(
                frag_S, o_frag, m_frag, d_frag, p_frag_tile, sm_scale_log2, 1, 16,
            )

            cute.arch.mbarrier_wait(full_V + buf, phase=use & Int32(1))
            _pv_fp8_into_ofrag(
                o_frag, p_frag_tile, vp0, vp1, lane, Int32(0), 16,
                tile_tokens, Int32(0), p_sub=0, mask_v=True, use_window=False,
            )

            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(empty + buf)

            t_next = t + Int32(S)
            if warp == Int32(0) and t_next < ntiles:
                cute.arch.mbarrier_wait(empty + buf, phase=use & Int32(1))
                tok_next = t_next * Int32(STAGE)
                pidx = tok_next // Int32(self.page_size)
                if pidx > max_pidx:
                    pidx = max_pidx
                pid = mPageTable[request_idx, pidx]
                if pid < Int32(0):
                    pid = Int32(0)
                ptile = (tok_next - pidx * Int32(self.page_size)) // Int32(STAGE)
                _issue_kv_stage_at(
                    load_K0, load_K1, load_K2, load_K3,
                    self.num_k_planes, STAGE, buf, full_K + buf, self.kv_copy_bytes_k,
                    pid, tok_next, Int32(self.page_size), k_tiles_per_entry,
                    use_evict_first=False, cache_policy=Int64(0),
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_V + buf, Int32(self.kv_copy_bytes_v))
                vlo_s = Int64(pid) * Int64(vlo_tiles_per_entry) + Int64(ptile)
                vhi_s = Int64(pid) * Int64(vhi_tiles_per_entry) + Int64(ptile)
                load_Vlo0(src_idx=vlo_s, dst_idx=buf, tma_bar_ptr=full_V + buf)
                load_Vlo1(src_idx=vlo_s, dst_idx=buf, tma_bar_ptr=full_V + buf)
                load_Vhi0(src_idx=vhi_s, dst_idx=buf, tma_bar_ptr=full_V + buf)
                load_Vhi1(src_idx=vhi_s, dst_idx=buf, tma_bar_ptr=full_V + buf)
            t += Int32(1)

        mOBytes = cute.flatten(cute.recast_tensor(mO, cutlass.Uint8))
        o_tok_stride_bytes = Int64(mO.stride[0]) * Int64(2)
        o_head_stride_bytes = Int64(mO.stride[1]) * Int64(2)
        for row_slot in cutlass.range_constexpr(2):
            packed_row = block_packed_start + m_warp * Int32(16) + lane_group + Int32(8 * row_slot)
            if packed_row < total_packed:
                tok_local = packed_row // Int32(GROUP_SIZE)
                head_local = head_base + (packed_row - tok_local * Int32(GROUP_SIZE))
                m_star = m_frag[0, row_slot]
                d_star = d_frag[0, row_slot]
                has_mass = (causal_hi[row_slot] >= Int32(0)) and (m_star != -Float32.inf)
                inv_d = Float32(0.0)
                if has_mass:
                    inv_d = cute.arch.rcp_approx(d_star)
                out_base = Int64(q_start + tok_local) * o_tok_stride_bytes + Int64(head_local) * o_head_stride_bytes
                for mma_d in cutlass.range_constexpr(16):
                    dim_low = d_col_offset + Int32(mma_d * 16) + lane_pair_base
                    o0 = o_frag[0, mma_d, row_slot * 2 + 0] * inv_d
                    o1 = o_frag[0, mma_d, row_slot * 2 + 1] * inv_d
                    o2 = o_frag[0, mma_d, row_slot * 2 + 4] * inv_d
                    o3 = o_frag[0, mma_d, row_slot * 2 + 5] * inv_d
                    st_global_u32(
                        get_ptr_as_int64(mOBytes, out_base + Int64(dim_low * 2)),
                        pack_f32x2_to_bfloat2(o0, o1),
                    )
                    st_global_u32(
                        get_ptr_as_int64(mOBytes, out_base + Int64((dim_low + Int32(8)) * 2)),
                        pack_f32x2_to_bfloat2(o2, o3),
                    )


@dataclass(frozen=True)
class SpanPagedPrefillCuteQuery:
    group_size: int
    page_size: int
    single_request: bool
    pos_is_i64: bool
    sr_is_i64: bool


SPAN_PAGED_PREFILL_CUTE_CONTRACT = native_contract(
    component_id="flare.span_paged_prefill_cute_bf16",
    query_type=SpanPagedPrefillCuteQuery,
    tactics=lambda q: (("dq2_m4_st16_s3",),),
    semantic_version=_COMPILE_VERSION,
)


def _fake_operand(dtype, rank: int, align: int):
    shape = tuple(cute.sym_int(32) for _ in range(rank))
    strides = tuple(1 if idx == rank - 1 else cute.sym_int(64) for idx in range(rank))
    return make_fake_tensor(dtype, shape, strides, assumed_align=align)


def _kernel_operand(tensor: torch.Tensor, dtype, align: int):
    converted = from_dlpack(tensor, assumed_align=align)
    converted.element_type = dtype
    return converted.mark_layout_dynamic(leading_dim=tensor.ndim - 1)


@program_cache(scope="preparation")
def compile_span_paged_prefill_cute(payload, tactic, ordinal):
    del tactic
    query = SpanPagedPrefillCuteQuery(**dict(payload))
    kernel = SpanPagedPrefillCuteDQ2Kernel(
        group_size=query.group_size,
        page_size=query.page_size,
        single_request=query.single_request,
    )
    pos_dt = cutlass.Int64 if query.pos_is_i64 else cutlass.Int32
    sr_dt = cutlass.Int64 if query.sr_is_i64 else cutlass.Int32
    key = (
        query.group_size,
        query.page_size,
        query.single_request,
        query.pos_is_i64,
        query.sr_is_i64,
    )
    with torch.cuda.device(ordinal):
        stream = current_cuda_stream()
        raw = b12x_compile(
            kernel,
            _fake_operand(cutlass.BFloat16, 3, 16),
            _fake_operand(cutlass.Uint8, 4, 16),
            _fake_operand(cutlass.Uint8, 4, 16),
            _fake_operand(cutlass.Uint8, 4, 16),
            _fake_operand(cutlass.Int32, 2, 4),
            _fake_operand(cutlass.Int32, 1, 4),
            _fake_operand(pos_dt, 1, 8 if query.pos_is_i64 else 4),
            _fake_operand(sr_dt, 1, 8 if query.sr_is_i64 else 4),
            _fake_operand(cutlass.Int32, 1, 4),
            _fake_operand(cutlass.BFloat16, 3, 16),
            Float32(LOG2_E),
            Int32(1),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "flare.span_paged_prefill_cute_bf16", _COMPILE_VERSION, key
            ),
        )
    return {"forward": raw}


@dataclass(frozen=True)
class SpanPagedPrefillCuteState:
    query: SpanPagedPrefillCuteQuery
    programs: dict

    def run(
        self,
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
    ) -> None:
        pos_dt = cutlass.Int64 if self.query.pos_is_i64 else cutlass.Int32
        sr_dt = cutlass.Int64 if self.query.sr_is_i64 else cutlass.Int32
        pos_align = 8 if self.query.pos_is_i64 else 4
        sr_align = 8 if self.query.sr_is_i64 else 4
        max_packed_tiles = (int(max_req_tokens) * self.query.group_size + _CUTE_BLOCK_M - 1) // _CUTE_BLOCK_M
        with torch.cuda.device(q.device):
            run_compiled(
                self.programs["forward"],
                (
                    _kernel_operand(q, cutlass.BFloat16, 16),
                    _kernel_operand(k_cache.view(torch.uint8), cutlass.Uint8, 16),
                    _kernel_operand(v_lo_cache.view(torch.uint8), cutlass.Uint8, 16),
                    _kernel_operand(v_hi_cache.view(torch.uint8), cutlass.Uint8, 16),
                    _kernel_operand(page_table, cutlass.Int32, 4),
                    _kernel_operand(lengths, cutlass.Int32, 4),
                    _kernel_operand(positions, pos_dt, pos_align),
                    _kernel_operand(span_right, sr_dt, sr_align),
                    _kernel_operand(cu_seqlens_q, cutlass.Int32, 4),
                    _kernel_operand(output, cutlass.BFloat16, 16),
                    Float32(float(softmax_scale) * LOG2_E),
                    Int32(max_packed_tiles),
                    current_cuda_stream(),
                ),
            )


def _standalone_state(query: SpanPagedPrefillCuteQuery, device: torch.device) -> SpanPagedPrefillCuteState:
    ordinal = torch.cuda.current_device() if device.index is None else int(device.index)
    payload = SPAN_PAGED_PREFILL_CUTE_CONTRACT.encode_query(query)
    programs = compile_span_paged_prefill_cute(payload, ("dq2_m4_st16_s3",), ordinal)
    load_programs(programs)
    return SpanPagedPrefillCuteState(query, programs)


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
    if plan_handle >= 0:
        plan = plan_from_handle(plan_handle)
        state = require_prepared(plan, plan.component_id, output.device)
    else:
        group_size = int(q.shape[1]) // int(k_cache.shape[2])
        page_size = int(k_cache.shape[1])
        query = SpanPagedPrefillCuteQuery(
            group_size=group_size,
            page_size=page_size,
            single_request=bool(single_request),
            pos_is_i64=positions.dtype == torch.int64,
            sr_is_i64=span_right.dtype == torch.int64,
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
    eff_qsl = (
        torch.empty((2,), dtype=torch.int32, device=query.device)
        if single_request or query_start_loc is None
        else query_start_loc
    )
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

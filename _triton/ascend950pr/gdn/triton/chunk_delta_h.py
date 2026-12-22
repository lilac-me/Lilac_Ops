# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Copyright (c) 2026, VeOmni contributors.
#
# 950PR rewrite: the forward kernel consumes k/w/u/v_new/g directly in the
# native [B, T, H, D] layout (no host permute+contiguous of 200-450 MB tensors)
# and writes h as [B, NT, H, K, V] chunk-major, which is what chunk_fwd_o and
# chunk_bwd_dqkwg already index.  The backward kernel likewise reads g natively.

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from .utils import prepare_chunk_indices, prepare_chunk_offsets, get_autotune_config


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'SAVE_NEW_VALUE': lambda args: args['v_new'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kernel_h_native(
        k,
        v,
        w,
        v_new,
        g,
        h,
        h0,
        ht,
        cu_seqlens,
        chunk_offsets,
        T,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        NT: tl.constexpr,
        USE_G: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        SAVE_NEW_VALUE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T_local = eos - bos
        NT_local = tl.cdiv(T_local, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        T_local = T
        NT_local = tl.cdiv(T_local, BT)
        boh = i_n * NT_local

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    # native [B, T, H, D] bases
    k_base = k + (bos * H + i_h) * K
    w_base = w + (bos * H + i_h) * K
    v_base = v + (bos * H + i_h) * V
    h_base = h + (boh * H + i_h) * K * V
    if SAVE_NEW_VALUE:
        v_new_base = v_new + (bos * H + i_h) * V

    if USE_INITIAL_STATE:
        h0_ptr = h0 + i_nh * K * V
    if STORE_FINAL_STATE:
        ht_ptr = ht + i_nh * K * V

    if USE_INITIAL_STATE:
        p_h0_1 = tl.make_block_ptr(h0_ptr, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        if K > 64:
            p_h0_2 = tl.make_block_ptr(h0_ptr, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        if K > 128:
            p_h0_3 = tl.make_block_ptr(h0_ptr, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            b_h3 += tl.load(p_h0_3, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        if K > 192:
            p_h0_4 = tl.make_block_ptr(h0_ptr, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            b_h4 += tl.load(p_h0_4, boundary_check=(0, 1), padding_option="zero").to(tl.float32)

    for i_t in range(NT_local):
        p_h1 = tl.make_block_ptr(h_base + i_t * H * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_h2 = tl.make_block_ptr(h_base + i_t * H * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_h3 = tl.make_block_ptr(h_base + i_t * H * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_h4 = tl.make_block_ptr(h_base + i_t * H * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), boundary_check=(0, 1))

        m_t_w = (i_t * BT + tl.arange(0, BT)) < T_local
        p_w = tl.make_block_ptr(w_base, (T_local, K), (H * K, 1), (i_t * BT, 0), (BT, 64), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w = tl.make_block_ptr(w_base, (T_local, K), (H * K, 1), (i_t * BT, 64), (BT, 64), (1, 0))
            b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
            b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            p_w = tl.make_block_ptr(w_base, (T_local, K), (H * K, 1), (i_t * BT, 128), (BT, 64), (1, 0))
            b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
            b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            p_w = tl.make_block_ptr(w_base, (T_local, K), (H * K, 1), (i_t * BT, 192), (BT, 64), (1, 0))
            b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
            b_v += tl.dot(b_w, b_h4.to(b_w.dtype))

        p_v = tl.make_block_ptr(v_base, (T_local, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero") - b_v

        if SAVE_NEW_VALUE:
            p_v_new = tl.make_block_ptr(v_new_base, (T_local, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_v_new, b_v.to(p_v_new.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T_local) - 1

        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)).to(tl.float32) < T_local
            b_g_last = tl.load(g + (bos + last_idx) * H + i_h)
            p_g = tl.make_block_ptr(g + bos * H + i_h, (T_local,), (H,), (i_t * BT,), (BT,), (0,))
            b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")
            b_v *= (m_t * tl.exp(b_g_last - b_g))[:, None]
            # kill any 0*inf=NaN produced above before b_v enters the h update dot
            b_v = tl.where((m_t > 0.5)[:, None], b_v, 0.0)
            b_g_last_exp = tl.exp(b_g_last)
            b_h1 *= b_g_last_exp
            if K > 64:
                b_h2 *= b_g_last_exp
            if K > 128:
                b_h3 *= b_g_last_exp
            if K > 192:
                b_h4 *= b_g_last_exp

        b_v = b_v.to(k.dtype.element_ty)

        p_k = tl.make_block_ptr(k_base, (K, T_local), (1, H * K), (0, i_t * BT), (64, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_h1 += tl.dot(b_k, b_v)

        if K > 64:
            p_k = tl.make_block_ptr(k_base, (K, T_local), (1, H * K), (64, i_t * BT), (64, BT), (0, 1))
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_h2 += tl.dot(b_k, b_v)
        if K > 128:
            p_k = tl.make_block_ptr(k_base, (K, T_local), (1, H * K), (128, i_t * BT), (64, BT), (0, 1))
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_h3 += tl.dot(b_k, b_v)
        if K > 192:
            p_k = tl.make_block_ptr(k_base, (K, T_local), (1, H * K), (192, i_t * BT), (64, BT), (0, 1))
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_h4 += tl.dot(b_k, b_v)

    if STORE_FINAL_STATE:
        p_ht = tl.make_block_ptr(ht_ptr, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_ht = tl.make_block_ptr(ht_ptr, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_ht = tl.make_block_ptr(ht_ptr, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_ht = tl.make_block_ptr(ht_ptr, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), boundary_check=(0, 1))




@triton.jit(do_not_specialize=['T'])
def _pack_tail_scratch_kernel(src, cu_seqlens, T, H: tl.constexpr, K: tl.constexpr, BT: tl.constexpr):
    """Copy each sequence's partial tail block into the spare rows of `src`.

    Spare rows live at [T + i_n*BT, +BT); the row stride stays H*K, so bwd_dhu
    reaches them with plain integer arithmetic (no pointer select, no gather).
    """
    pid = tl.program_id(0)
    i_n = pid // BT
    j = pid % BT
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    Tl = eos - bos
    nt = (Tl + BT - 1) // BT
    rem = Tl - (nt - 1) * BT
    offs = tl.arange(0, H * K)
    v = tl.load(src + (bos + (nt - 1) * BT + j) * H * K + offs,
                mask=(j < rem) & ((nt - 1) * BT + j < T), other=0.0)
    tl.store(src + (T + i_n * BT + j) * H * K + offs, v)


def _pack_tail_scratch(src, cu_seqlens, T, H, K, BT, N):
    _pack_tail_scratch_kernel[(N * BT,)](src, cu_seqlens, T, H=H, K=K, BT=BT)


def chunk_gated_delta_rule_fwd_h(
        k: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        gk: Optional[torch.Tensor] = None,
        initial_state: Optional[torch.Tensor] = None,
        output_final_state: bool = False,
        chunk_size: int = 64,
        save_new_value: bool = True,
        cu_seqlens: Optional[torch.LongTensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    V = u.shape[-1]
    BT = chunk_size
    assert gk is None, "gk path is not supported by the optimized kernel"

    chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size) if cu_seqlens is not None else None
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, K, V)
    final_state = k.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else None

    BV = 128
    v_new = torch.empty_like(u) if save_new_value else None
    chunk_gated_delta_rule_fwd_kernel_h_native[(triton.cdiv(V, BV), N * H)](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BV=BV,
        NT=NT,
    )
    return h, v_new, final_state


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_dhu_scratch(
        q,
        k,
        w,
        g,
        dht,
        dh0,
        do,
        dh,
        dv,
        dv2,
        cu_seqlens,
        chunk_offsets,
        scale,
        T,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_G: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        USE_FINAL_STATE_GRADIENT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T_local = eos - bos
        NT_local = tl.cdiv(T_local, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        T_local = T
        NT_local = tl.cdiv(T_local, BT)
        boh = i_n * NT_local

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    # per-sequence zero-padded tail block lives at rows [T + i_n*BT, +BT)
    tail_off = (T + i_n * BT) * H * K + i_h * K
    do_base = do + (bos * H + i_h) * V
    dv_base = dv + (bos * H + i_h) * V
    dv2_base = dv2 + (bos * H + i_h) * V
    dh_base = dh + (boh * H + i_h) * K * V

    if USE_INITIAL_STATE:
        dh0 += i_nh * K * V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K * V

    stride_v = H * V
    stride_k = H * K

    if USE_FINAL_STATE_GRADIENT:
        p_dht1 = tl.make_block_ptr(dht, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        b_dh1 += tl.load(p_dht1, boundary_check=(0, 1), padding_option="zero")
        if K > 64:
            p_dht2 = tl.make_block_ptr(dht, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            b_dh2 += tl.load(p_dht2, boundary_check=(0, 1), padding_option="zero")
        if K > 128:
            p_dht3 = tl.make_block_ptr(dht, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            b_dh3 += tl.load(p_dht3, boundary_check=(0, 1), padding_option="zero")
        if K > 192:
            p_dht4 = tl.make_block_ptr(dht, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            b_dh4 += tl.load(p_dht4, boundary_check=(0, 1), padding_option="zero")

    for i_t in range(NT_local - 1, -1, -1):
        p_dh1 = tl.make_block_ptr(dh_base + i_t * H * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_dh2 = tl.make_block_ptr(dh_base + i_t * H * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_dh3 = tl.make_block_ptr(dh_base + i_t * H * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_dh4 = tl.make_block_ptr(dh_base + i_t * H * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T_local) - 1
        m_t_d = (i_t * BT + tl.arange(0, BT)) < T_local
        # row 0 of the current chunk's BT-row block: original tensor for full
        # chunks, the zero-padded scratch for the tail chunk.  Integer offset
        # only -- a scalar pointer select costs ~1 ms on this backend.
        is_tail_i = (i_t == (NT_local - 1)).to(tl.int32)
        row0 = (bos + i_t * BT) * H * K + i_h * K
        off = row0 + is_tail_i * (tail_off - row0)
        if USE_G:
            bg_last = tl.load(g + (bos + last_idx) * H + i_h)
            bg_last_exp = tl.exp(bg_last)
            p_g = tl.make_block_ptr(base=g + bos * H + i_h, shape=(T_local,), strides=(H,),
                                    offsets=(i_t * BT,), block_shape=(BT,), order=(0,))
            b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")
            b_g = tl.where(m_t_d, b_g, 0.0)
            b_g_exp = tl.exp(b_g)

        p_dv = tl.make_block_ptr(dv_base, (T_local, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv2 = tl.make_block_ptr(dv2_base, (T_local, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_do = tl.make_block_ptr(do_base, (T_local, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))

        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option="zero")

        p_k = tl.make_block_ptr(k + off, (BT, K), (stride_k, 1), (0, 0), (BT, 64), (1, 0))
        b_k = tl.load(p_k)
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

        if K > 64:
            p_k = tl.make_block_ptr(k + off, (BT, K), (stride_k, 1), (0, 64), (BT, 64), (1, 0))
            b_k = tl.load(p_k)
            b_dv += tl.dot(b_k, b_dh2.to(b_k.dtype))
        if K > 128:
            p_k = tl.make_block_ptr(k + off, (BT, K), (stride_k, 1), (0, 128), (BT, 64), (1, 0))
            b_k = tl.load(p_k)
            b_dv += tl.dot(b_k, b_dh3.to(b_k.dtype))
        if K > 192:
            p_k = tl.make_block_ptr(k + off, (BT, K), (stride_k, 1), (0, 192), (BT, 64), (1, 0))
            b_k = tl.load(p_k)
            b_dv += tl.dot(b_k, b_dh4.to(b_k.dtype))

        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)).to(tl.float32) < T_local
            b_dv *= (m_t * tl.exp(bg_last - b_g))[:, None]
        b_dv += tl.where(m_t_d[:, None], tl.load(p_dv, boundary_check=(0, 1), padding_option="zero"), 0.0)

        tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(w + off, (K, BT), (1, stride_k), (0, 0), (64, BT), (0, 1))
        p_q = tl.make_block_ptr(q + off, (K, BT), (1, stride_k), (0, 0), (64, BT), (0, 1))
        b_w = tl.load(p_w)
        b_q = tl.load(p_q)
        if USE_G:
            b_dh1 *= bg_last_exp
            b_q = b_q * b_g_exp[None, :]
        b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 64:
            p_q = tl.make_block_ptr(q + off, (K, BT), (1, stride_k), (64, 0), (64, BT), (0, 1))
            p_w = tl.make_block_ptr(w + off, (K, BT), (1, stride_k), (64, 0), (64, BT), (0, 1))
            b_q = tl.load(p_q)
            b_w = tl.load(p_w)
            if USE_G:
                b_dh2 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            b_dh2 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 128:
            p_q = tl.make_block_ptr(q + off, (K, BT), (1, stride_k), (128, 0), (64, BT), (0, 1))
            p_w = tl.make_block_ptr(w + off, (K, BT), (1, stride_k), (128, 0), (64, BT), (0, 1))
            b_q = tl.load(p_q)
            b_w = tl.load(p_w)
            if USE_G:
                b_dh3 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            b_dh3 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 192:
            p_q = tl.make_block_ptr(q + off, (K, BT), (1, stride_k), (192, 0), (64, BT), (0, 1))
            p_w = tl.make_block_ptr(w + off, (K, BT), (1, stride_k), (192, 0), (64, BT), (0, 1))
            b_q = tl.load(p_q)
            b_w = tl.load(p_w)
            if USE_G:
                b_dh4 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            b_dh4 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

    if USE_INITIAL_STATE:
        p_dh0 = tl.make_block_ptr(dh0, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_dh1 = tl.make_block_ptr(dh0, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh1, b_dh2.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_dh2 = tl.make_block_ptr(dh0, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh2, b_dh3.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_dh3 = tl.make_block_ptr(dh0, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh3, b_dh4.to(p_dh3.dtype.element_ty), boundary_check=(0, 1))


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_INITIAL_STATE': lambda args: args['dh0'] is not None,
    'USE_FINAL_STATE_GRADIENT': lambda args: args['dht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_dhu_masked(
        q,
        k,
        w,
        g,
        dht,
        dh0,
        do,
        dh,
        dv,
        dv2,
        cu_seqlens,
        chunk_offsets,
        scale,
        T,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_G: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        USE_FINAL_STATE_GRADIENT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T_local = eos - bos
        NT_local = tl.cdiv(T_local, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        T_local = T
        NT_local = tl.cdiv(T_local, BT)
        boh = i_n * NT_local

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    q_base = q + (bos * H + i_h) * K
    k_base = k + (bos * H + i_h) * K
    w_base = w + (bos * H + i_h) * K
    do_base = do + (bos * H + i_h) * V
    dv_base = dv + (bos * H + i_h) * V
    dv2_base = dv2 + (bos * H + i_h) * V
    dh_base = dh + (boh * H + i_h) * K * V

    if USE_INITIAL_STATE:
        dh0 += i_nh * K * V
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh * K * V

    stride_v = H * V
    stride_k = H * K

    if USE_FINAL_STATE_GRADIENT:
        p_dht1 = tl.make_block_ptr(dht, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        b_dh1 += tl.load(p_dht1, boundary_check=(0, 1), padding_option="zero")
        if K > 64:
            p_dht2 = tl.make_block_ptr(dht, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            b_dh2 += tl.load(p_dht2, boundary_check=(0, 1), padding_option="zero")
        if K > 128:
            p_dht3 = tl.make_block_ptr(dht, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            b_dh3 += tl.load(p_dht3, boundary_check=(0, 1), padding_option="zero")
        if K > 192:
            p_dht4 = tl.make_block_ptr(dht, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            b_dh4 += tl.load(p_dht4, boundary_check=(0, 1), padding_option="zero")

    for i_t in range(NT_local - 1, -1, -1):
        p_dh1 = tl.make_block_ptr(dh_base + i_t * H * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_dh2 = tl.make_block_ptr(dh_base + i_t * H * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_dh3 = tl.make_block_ptr(dh_base + i_t * H * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_dh4 = tl.make_block_ptr(dh_base + i_t * H * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T_local) - 1
        m_t_d = (i_t * BT + tl.arange(0, BT)) < T_local
        if USE_G:
            bg_last = tl.load(g + (bos + last_idx) * H + i_h)
            bg_last_exp = tl.exp(bg_last)
            p_g = tl.make_block_ptr(base=g + bos * H + i_h, shape=(T_local,), strides=(H,),
                                    offsets=(i_t * BT,), block_shape=(BT,), order=(0,))
            b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")
            b_g = tl.where(m_t_d, b_g, 0.0)
            b_g_exp = tl.exp(b_g)

        p_dv = tl.make_block_ptr(dv_base, (T_local, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv2 = tl.make_block_ptr(dv2_base, (T_local, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_do = tl.make_block_ptr(do_base, (T_local, V), (stride_v, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))

        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option="zero")

        p_k = tl.make_block_ptr(k_base, (T_local, K), (stride_k, 1), (i_t * BT, 0), (BT, 64), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))

        if K > 64:
            p_k = tl.make_block_ptr(k_base, (T_local, K), (stride_k, 1), (i_t * BT, 64), (BT, 64), (1, 0))
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_dv += tl.dot(b_k, b_dh2.to(b_k.dtype))
        if K > 128:
            p_k = tl.make_block_ptr(k_base, (T_local, K), (stride_k, 1), (i_t * BT, 128), (BT, 64), (1, 0))
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_dv += tl.dot(b_k, b_dh3.to(b_k.dtype))
        if K > 192:
            p_k = tl.make_block_ptr(k_base, (T_local, K), (stride_k, 1), (i_t * BT, 192), (BT, 64), (1, 0))
            b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
            b_dv += tl.dot(b_k, b_dh4.to(b_k.dtype))

        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)).to(tl.float32) < T_local
            b_dv *= (m_t * tl.exp(bg_last - b_g))[:, None]
        b_dv += tl.where(m_t_d[:, None], tl.load(p_dv, boundary_check=(0, 1), padding_option="zero"), 0.0)

        tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(w_base, (K, T_local), (1, stride_k), (0, i_t * BT), (64, BT), (0, 1))
        p_q = tl.make_block_ptr(q_base, (K, T_local), (1, stride_k), (0, i_t * BT), (64, BT), (0, 1))
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
        b_w = tl.where(m_t_d[None, :], b_w, 0.0)
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        b_q = tl.where(m_t_d[None, :], b_q, 0.0)
        if USE_G:
            b_dh1 *= bg_last_exp
            b_q = b_q * b_g_exp[None, :]
        b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 64:
            p_q = tl.make_block_ptr(q_base, (K, T_local), (1, stride_k), (64, i_t * BT), (64, BT), (0, 1))
            p_w = tl.make_block_ptr(w_base, (K, T_local), (1, stride_k), (64, i_t * BT), (64, BT), (0, 1))
            b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
            b_q = tl.where(m_t_d[None, :], b_q, 0.0)
            b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
            b_w = tl.where(m_t_d[None, :], b_w, 0.0)
            if USE_G:
                b_dh2 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            b_dh2 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 128:
            p_q = tl.make_block_ptr(q_base, (K, T_local), (1, stride_k), (128, i_t * BT), (64, BT), (0, 1))
            p_w = tl.make_block_ptr(w_base, (K, T_local), (1, stride_k), (128, i_t * BT), (64, BT), (0, 1))
            b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
            b_q = tl.where(m_t_d[None, :], b_q, 0.0)
            b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
            b_w = tl.where(m_t_d[None, :], b_w, 0.0)
            if USE_G:
                b_dh3 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            b_dh3 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))
        if K > 192:
            p_q = tl.make_block_ptr(q_base, (K, T_local), (1, stride_k), (192, i_t * BT), (64, BT), (0, 1))
            p_w = tl.make_block_ptr(w_base, (K, T_local), (1, stride_k), (192, i_t * BT), (64, BT), (0, 1))
            b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
            b_q = tl.where(m_t_d[None, :], b_q, 0.0)
            b_w = tl.load(p_w, boundary_check=(0, 1), padding_option="zero")
            b_w = tl.where(m_t_d[None, :], b_w, 0.0)
            if USE_G:
                b_dh4 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            b_dh4 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(b_w, b_dv.to(b_w.dtype))

    if USE_INITIAL_STATE:
        p_dh0 = tl.make_block_ptr(dh0, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_dh0, b_dh1.to(p_dh0.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_dh1 = tl.make_block_ptr(dh0, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh1, b_dh2.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_dh2 = tl.make_block_ptr(dh0, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh2, b_dh3.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_dh3 = tl.make_block_ptr(dh0, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0))
            tl.store(p_dh3, b_dh4.to(p_dh3.dtype.element_ty), boundary_check=(0, 1))




def _has_spare_rows(x: torch.Tensor, rows: int, H: int, K: int) -> bool:
    """True iff writing rows*H*K elements past the logical end stays inside the
    tensor's own storage (i.e. the buffer was allocated with scratch_rows)."""
    try:
        elem = x.element_size()
        have = x.untyped_storage().size() // elem
        need = x.storage_offset() + rows * H * K
        return have >= need
    except Exception:
        return False


def chunk_gated_delta_rule_bwd_dhu(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    do: torch.Tensor,
    dv: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    h0: Optional[torch.Tensor] = None,
    dht: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_size: int = 64,
    chunk_indices: Optional[torch.LongTensor] = None,
    use_exp2: bool = False,
    scratch_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = q.shape
    V = do.shape[-1]
    BT = 64
    assert gk is None, "gk path is not supported by the optimized kernel"
    assert K <= 256, "current kernel does not support head dimension being larger than 256."

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT, chunk_offsets = len(cu_seqlens) - 1, len(chunk_indices), prepare_chunk_offsets(cu_seqlens, BT)

    dh = q.new_empty(B, NT, H, K, V)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dv2 = torch.empty_like(dv)

    BV = 128
    # Fast path only when q/k/w are this operator's own buffers carrying
    # scratch_rows spare rows (verified against each tensor's own storage) and
    # the layout is the verified packed-varlen one.  Everything else
    # (caller-owned tensors, e.g. use_qk_l2norm_in_kernel=False; dense B>1;
    # direct calls) uses the masked kernel, which never writes past the
    # logical tensor.
    can_scratch = (
        scratch_rows > 0
        and cu_seqlens is not None
        and B == 1
        and _has_spare_rows(q, T + scratch_rows, H, K)
        and _has_spare_rows(k, T + scratch_rows, H, K)
        and _has_spare_rows(w, T + scratch_rows, H, K)
    )
    if can_scratch:
        _pack_tail_scratch(q, cu_seqlens, T, H, K, BT, N)
        _pack_tail_scratch(k, cu_seqlens, T, H, K, BT, N)
        _pack_tail_scratch(w, cu_seqlens, T, H, K, BT, N)
        chunk_gated_delta_rule_bwd_kernel_dhu_scratch[(triton.cdiv(V, BV), N * H)](
            q=q, k=k, w=w, g=g, dht=dht, dh0=dh0, do=do, dh=dh, dv=dv, dv2=dv2,
            cu_seqlens=cu_seqlens, chunk_offsets=chunk_offsets, scale=scale,
            T=T, H=H, K=K, V=V, BT=BT, BV=BV,
        )
    else:
        chunk_gated_delta_rule_bwd_kernel_dhu_masked[(triton.cdiv(V, BV), N * H)](
            q=q, k=k, w=w, g=g, dht=dht, dh0=dh0, do=do, dh=dh, dv=dv, dv2=dv2,
            cu_seqlens=cu_seqlens, chunk_offsets=chunk_offsets, scale=scale,
            T=T, H=H, K=K, V=V, BT=BT, BV=BV,
        )
    return dh, dh0, dv2

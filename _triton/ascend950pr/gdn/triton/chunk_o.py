# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Copyright (c) 2026, VeOmni contributors.
#
# 950PR-optimized rewrite: all kernels use a flat (global_chunk, head) grid so a
# varlen batch no longer serializes `for i_n in range(N)` / `for i_h in range(H)`
# inside a handful of persistent programs.  Layouts stay [B, T, H, D] (no host
# permutes) and h / dh are [N_chunks, H, K, V].

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from .utils import prepare_chunk_indices, exp, prepare_chunk_offsets


@triton.jit(do_not_specialize=['T'])
def chunk_fwd_kernel_o_flat(
    q,
    k,
    v,
    h,
    g,
    o,
    q_norm,
    q_rstd,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    WRITE_NORM: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NT: tl.constexpr,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tl = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T_local = eos - bos
    else:
        i_n = i_t // NT
        i_tl = i_t % NT
        bos, eos = i_n * T, i_n * T + T
        T_local = T

    o_t = i_tl * BT + tl.arange(0, BT)
    m_t = o_t < T_local
    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(q + (bos * H + i_h) * K, (T_local, K), (H * K, 1),
                                (i_tl * BT, i_k * BK), (BT, BK), (1, 0))
        p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (K, T_local), (1, H * K),
                                (i_k * BK, i_tl * BT), (BK, BT), (0, 1))
        p_h = tl.make_block_ptr(h + (i_t * H + i_h) * K * V, (K, V), (V, 1),
                                (i_k * BK, 0), (BK, BV), (1, 0))
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_h = tl.load(p_h, boundary_check=(0, 1), padding_option="zero")
        if WRITE_NORM:
            # Produce the L2-normalised q here (it is already resident) instead
            # of a standalone 400 MB l2norm pass.  BK == K is asserted by the
            # wrapper, so this row dot spans the full head dim.
            b_qf = b_q.to(tl.float32)
            b_rq = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + 1e-6)
            b_q = (b_qf * b_rq[:, None]).to(b_q.dtype)
            p_qn = tl.make_block_ptr(q_norm + (bos * H + i_h) * K, (T_local, K), (H * K, 1),
                                     (i_tl * BT, i_k * BK), (BT, BK), (1, 0))
            tl.store(p_qn, b_q, boundary_check=(0, 1))
            tl.store(q_rstd + (bos + o_t) * H + i_h, b_rq, mask=m_t)
        b_o += tl.dot(b_q, b_h)
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        p_g = tl.make_block_ptr(g + (bos * H + i_h), (T_local,), (H,), (i_tl * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]
    b_A = tl.where(m_A, b_A, 0)

    p_v = tl.make_block_ptr(v + (bos * H + i_h) * V, (T_local, V), (H * V, 1),
                            (i_tl * BT, 0), (BT, BV), (1, 0))
    p_o = tl.make_block_ptr(o + (bos * H + i_h) * V, (T_local, V), (H * V, 1),
                            (i_tl * BT, 0), (BT, BV), (1, 0))
    b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dqkwg_flat(
    q,
    k,
    v,
    h,
    g,
    do,
    dh,
    dq,
    dk,
    dg,
    w,
    dv,
    dw,
    q_rstd,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_DW: tl.constexpr,
    USE_RSTD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NT: tl.constexpr,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tl = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T_local = eos - bos
    else:
        i_n = i_t // NT
        i_tl = i_t % NT
        bos, eos = i_n * T, i_n * T + T
        T_local = T

    o_i = tl.arange(0, BT)
    o_t = i_tl * BT + o_i
    m_t = o_t < T_local
    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)

    if USE_G:
        p_g = tl.make_block_ptr(g + (bos * H + i_h), (T_local,), (H,), (i_tl * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")
        b_g_last = tl.load(g + (bos + min(i_tl * BT + BT, T_local) - 1) * H + i_h)

    b_dg = tl.zeros([BT], dtype=tl.float32)
    b_dg_last = tl.zeros([1], dtype=tl.float32)

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(v + (bos * H + i_h) * V, (T_local, V), (H * V, 1),
                                (i_tl * BT, i_v * BV), (BT, BV), (1, 0))
        p_do = tl.make_block_ptr(do + (bos * H + i_h) * V, (T_local, V), (H * V, 1),
                                 (i_tl * BT, i_v * BV), (BT, BV), (1, 0))
        p_h = tl.make_block_ptr(h + (i_t * H + i_h) * K * V, (V, K), (1, V),
                                (i_v * BV, 0), (BV, BK), (0, 1))
        p_dh = tl.make_block_ptr(dh + (i_t * H + i_h) * K * V, (V, K), (1, V),
                                 (i_v * BV, 0), (BV, BK), (0, 1))
        p_dv = tl.make_block_ptr(dv + (bos * H + i_h) * V, (T_local, V), (H * V, 1),
                                 (i_tl * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option="zero")
        b_h = tl.load(p_h, boundary_check=(0, 1), padding_option="zero")
        b_dh = tl.load(p_dh, boundary_check=(0, 1), padding_option="zero")
        b_dv = tl.load(p_dv, boundary_check=(0, 1), padding_option="zero")
        if USE_G:
            b_dg_last += tl.sum(b_h * b_dh)
        b_ds += tl.dot(b_do, tl.trans(b_v))
        b_dq += tl.dot(b_do, b_h.to(b_do.dtype))
        b_dk += tl.dot(b_v, b_dh.to(b_v.dtype))
        if USE_DW:
            b_dw = tl.dot(b_dv.to(b_v.dtype), b_h.to(b_v.dtype))
            p_dw = tl.make_block_ptr(dw + (bos * H + i_h) * K, (T_local, K), (H * K, 1),
                                     (i_tl * BT, i_v * BV), (BT, BV), (1, 0))
            tl.store(p_dw, -b_dw.to(p_dw.dtype.element_ty), boundary_check=(0, 1))

    p_q = tl.make_block_ptr(q + (bos * H + i_h) * K, (T_local, K), (H * K, 1),
                            (i_tl * BT, 0), (BT, BK), (1, 0))
    p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (T_local, K), (H * K, 1),
                            (i_tl * BT, 0), (BT, BK), (1, 0))
    b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
    b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")

    if USE_G:
        # NOTE: order matters — the reference kernel scales the h·dh term by
        # exp(g_last) *before* adding sum(dk*k) (which is not scaled).
        b_dg_last *= exp(b_g_last)
        b_dq = b_dq * exp(b_g)[:, None] * scale
        b_dg += tl.sum(b_dq * b_q, axis=1)

        b_dk = b_dk * tl.where(m_t, exp(-b_g + b_g_last), 0)[:, None]
        b_dg -= tl.sum(b_k * b_dk, axis=1)
        b_dg_last += tl.sum(b_dk * b_k)

        b_ds = tl.where(m_A, b_ds * exp(b_g[:, None] - b_g[None, :]), 0) * scale
    else:
        b_ds = tl.where(m_A, b_ds, 0) * scale

    b_ds2 = b_ds * tl.dot(b_q, tl.trans(b_k))
    if USE_G:
        b_dg += tl.sum(b_ds2, axis=1)
        b_dg -= tl.sum(b_ds2, axis=0)

    b_ds = b_ds.to(b_k.dtype)
    b_dq += tl.dot(b_ds, b_k)
    b_dk += tl.dot(tl.trans(b_ds), b_q)

    if USE_RSTD:
        # Fuse the l2norm backward for dq into this epilogue (dq has no other
        # producer, so the correction can be applied before the store).  q is
        # the normalized tensor and q_rstd the per-row 1/||q_raw|| saved by the
        # forward l2norm:  dq_raw = dq*rstd - (dq.q_hat) * q_hat * rstd.
        # BK == K for this kernel, so the row dot below is complete.
        b_rq = tl.load(q_rstd + (bos + o_t) * H + i_h, mask=m_t, other=1.0).to(tl.float32)
        b_qf = b_q.to(tl.float32)
        b_dq = b_dq * b_rq[:, None] - tl.sum(b_dq * b_qf, 1)[:, None] * b_qf * b_rq[:, None]

    if USE_G:
        last_index_local = min(BT, T_local - i_tl * BT) - 1
        b_dg = tl.where(tl.arange(0, BT) == last_index_local, b_dg + b_dg_last, b_dg)
        p_dg = tl.make_block_ptr(dg + (bos * H + i_h), (T_local,), (H,), (i_tl * BT,), (BT,), (0,))
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), boundary_check=(0,))

    p_dq = tl.make_block_ptr(dq + (bos * H + i_h) * K, (T_local, K), (H * K, 1),
                             (i_tl * BT, 0), (BT, BK), (1, 0))
    p_dk = tl.make_block_ptr(dk + (bos * H + i_h) * K, (T_local, K), (H * K, 1),
                             (i_tl * BT, 0), (BT, BK), (1, 0))
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dv_local_flat(
    q,
    k,
    g,
    do,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NT: tl.constexpr,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tl = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T_local = eos - bos
    else:
        i_n = i_t // NT
        i_tl = i_t % NT
        bos, eos = i_n * T, i_n * T + T
        T_local = T

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (T_local, K), (H * K, 1),
                                (i_tl * BT, i_k * BK), (BT, BK), (1, 0))
        p_q = tl.make_block_ptr(q + (bos * H + i_h) * K, (K, T_local), (1, H * K),
                                (i_k * BK, i_tl * BT), (BK, BT), (0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_A += tl.dot(b_k, b_q)

    if USE_G:
        p_g = tl.make_block_ptr(g + (bos * H + i_h), (T_local,), (H,), (i_tl * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")

    o_i = tl.arange(0, BT)
    o_t = i_tl * BT + o_i
    m_t = o_t < T_local
    m_A = (o_t[:, None] <= o_t[None, :]) & (m_t[:, None] & m_t)
    if USE_G:
        b_A = tl.where(m_A, b_A * exp(b_g[None, :] - b_g[:, None]) * scale, 0).to(do.dtype.element_ty)
    else:
        b_A = tl.where(m_A, b_A * scale, 0).to(do.dtype.element_ty)

    for i_v in range(tl.cdiv(V, BV)):
        p_do = tl.make_block_ptr(do + (bos * H + i_h) * V, (T_local, V), (H * V, 1),
                                 (i_tl * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv = tl.make_block_ptr(dv + (bos * H + i_h) * V, (T_local, V), (H * V, 1),
                                 (i_tl * BT, i_v * BV), (BT, BV), (1, 0))
        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option="zero")
        b_dv = tl.dot(b_A.to(b_do.dtype), b_do)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    g_gamma: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_size: int = 64,
    q_norm: Optional[torch.Tensor] = None,
    q_rstd: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B, T, Hg, K = q.shape
    V = v.shape[-1]
    H = v.shape[-2]
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = K ** -0.5

    o = torch.empty_like(v)
    write_norm = q_norm is not None
    assert not write_norm or 128 == K, "fused q normalization needs a full-row K block"
    grid = (NT * B, H)
    chunk_fwd_kernel_o_flat[grid](
        q, k, v, h, g, o,
        q_norm if write_norm else q, q_rstd if write_norm else q,
        cu_seqlens, chunk_indices, scale,
        T=T, H=H, K=K, V=V, BT=BT, BK=128, BV=128,
        USE_G=g is not None, WRITE_NORM=write_norm,
        IS_VARLEN=cu_seqlens is not None, NT=NT,
    )
    return o


def chunk_bwd_dv_local(
    q: torch.Tensor,
    k: torch.Tensor,
    do: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    g_gamma: Optional[torch.Tensor] = None,
    scale: float = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_size: int = 64
) -> torch.Tensor:
    B, T, H, K = k.shape
    V = do.shape[-1]
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    # every row in [0, T) belongs to exactly one sequence and is written by
    # that sequence's own chunk program (the rows past a chunk's T_local are
    # the *next* sequence's rows, not holes), so no zero-fill is needed.
    dv = torch.empty_like(do)
    grid = (NT * B, H)
    chunk_bwd_kernel_dv_local_flat[grid](
        q, k, g, do, dv, cu_seqlens, chunk_indices, scale,
        T=T, H=H, K=K, V=V, BT=BT, BK=128, BV=128,
        USE_G=g is not None, IS_VARLEN=cu_seqlens is not None, NT=NT,
    )
    return dv


def chunk_bwd_dqkwg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    g_gamma: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    w: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_size: int = 64,
    scale: float = 1.0,
    q_rstd: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    V = v.shape[-1]
    assert q_rstd is None or 128 == K, "fused dq correction needs a full-row K block"
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    # all T rows are written below (each chunk stores its valid rows), so an
    # uninitialised buffer is enough; only the g is None path keeps zeros.
    dg = torch.empty(B, T, H, dtype=torch.float32, device=g.device) if g is not None else None
    dw = torch.empty_like(w) if w is not None else None
    grid = (NT * B, H)
    chunk_bwd_kernel_dqkwg_flat[grid](
        q, k, v, h, g, do, dh, dq, dk, dg, w, dv, dw,
        q_rstd if q_rstd is not None else q,
        cu_seqlens, chunk_indices, scale,
        T=T, H=H, K=K, V=V, BT=BT, BK=128, BV=128,
        USE_G=g is not None, USE_DW=w is not None, USE_RSTD=q_rstd is not None,
        IS_VARLEN=cu_seqlens is not None, NT=NT,
    )
    return dq, dk, dw, dg


bwd_chunk_dqkwg = chunk_bwd_dqkwg
bwd_chunk_dv_local = chunk_bwd_dv_local

# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Copyright (c) 2026, VeOmni contributors.
#
# 950PR rewrite: flat (global_chunk, head) grid instead of a 24-program
# persistent loop that serialised `for i_b` / `for i_h`; beta/g are read in the
# native [B, T, H] layout (no host transpose), k/v/A stay [B, T, H, *].

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from .utils import prepare_chunk_indices, exp


@triton.jit(do_not_specialize=['T'])
def prepare_wy_repr_bwd_kernel_flat(
        k,
        v,
        beta,
        g,
        A,
        dw,
        du,
        dk,
        dv,
        dbeta,
        dg,
        dk_in,
        k_rstd,
        cu_seqlens,
        chunk_indices,
        T,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        SV: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        USE_RSTD: tl.constexpr,
        CARRY_DK: tl.constexpr,
        NT: tl.constexpr,
):
    idx, i_h = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + idx * 2).to(tl.int32), tl.load(chunk_indices + idx * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T_local = eos - bos
    else:
        i_n = idx // NT
        i_t = idx % NT
        bos, eos = i_n * T, i_n * T + T
        T_local = T

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T_local
    m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)

    p_beta = tl.make_block_ptr(beta + (bos * H + i_h), (T_local,), (H,), (i_t * BT,), (BT,), (0,))
    p_g = tl.make_block_ptr(g + (bos * H + i_h), (T_local,), (H,), (i_t * BT,), (BT,), (0,))
    p_A = tl.make_block_ptr(A + (bos * H + i_h) * BT, (BT, T_local), (1, H * BT), (0, i_t * BT), (BT, BT), (0, 1))

    b_A = tl.load(p_A, boundary_check=(0, 1), padding_option="zero")
    b_beta = tl.load(p_beta, boundary_check=(0,), padding_option="zero")
    b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")
    b_g_exp = tl.exp(b_g)

    b_dbeta = tl.zeros([BT], dtype=tl.float32)
    b_dA = tl.zeros([BT, BT], dtype=tl.float32)
    b_dg = tl.zeros([BT], dtype=tl.float32)
    b_dk_carry = tl.zeros([BT, BK], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (T_local, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_dk = tl.make_block_ptr(dk + (bos * H + i_h) * K, (T_local, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_dw = tl.make_block_ptr(dw + (bos * H + i_h) * K, (T_local, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_k_beta_g = (b_k * b_beta[:, None] * b_g_exp[:, None]).to(b_k.dtype)
        b_dw = tl.load(p_dw, boundary_check=(0, 1), padding_option="zero")
        b_dA += tl.dot(b_dw, tl.trans(b_k_beta_g))
        b_dk_beta_g = tl.dot(b_A, b_dw)
        b_dk = b_dk_beta_g * b_beta[:, None] * b_g_exp[:, None]
        b_dbeta += tl.sum(b_dk_beta_g * b_k * b_g_exp[:, None], 1)
        b_dg += tl.sum(b_dk_beta_g * b_k * b_g_exp[:, None] * b_beta[:, None], 1)
        if CARRY_DK:
            # Single K block: keep the partial in registers for the second loop
            # instead of a round trip through HBM.
            b_dk_carry = b_dk
        else:
            tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))

    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(v + bos * SV + i_h * V, (T_local, V), (SV, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_dv = tl.make_block_ptr(dv + (bos * H + i_h) * V, (T_local, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_du = tl.make_block_ptr(du + (bos * H + i_h) * V, (T_local, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
        b_v_beta = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_du = tl.load(p_du, boundary_check=(0, 1), padding_option="zero")
        b_dA += tl.dot(b_du, tl.trans(b_v_beta))
        b_dv_beta = tl.dot(b_A, b_du)
        b_dv = b_dv_beta * b_beta[:, None]
        b_dbeta += tl.sum(b_dv_beta * b_v, 1)
        tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))

    b_dA = tl.where(m_A, b_dA, 0)
    b_dA = tl.dot(b_dA.to(b_A.dtype), b_A)
    b_dA = tl.dot(b_A, b_dA.to(b_A.dtype))
    b_dA = tl.where(m_A, -b_dA * exp(b_g[:, None] - b_g[None, :]), 0)
    b_dA = b_dA.to(k.dtype.element_ty)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (T_local, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_dk = tl.make_block_ptr(dk + (bos * H + i_h) * K, (T_local, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        if CARRY_DK:
            b_dk = b_dk_carry
        else:
            b_dk = tl.load(p_dk, boundary_check=(0, 1), padding_option="zero")
        if USE_RSTD:
            # Fold the dqkwg partial (dk_in) and the l2norm backward for dk into
            # this epilogue: dk is final only after dqkwg's contribution is
            # added, so the correction must run here (after the sum), not in
            # dqkwg.  BK == K, so the row dot below is complete.
            p_dkin = tl.make_block_ptr(dk_in + (bos * H + i_h) * K, (T_local, K), (H * K, 1),
                                       (i_t * BT, i_k * BK), (BT, BK), (1, 0))
            b_dk += tl.load(p_dkin, boundary_check=(0, 1), padding_option="zero")
        b_k_beta = (b_k * b_beta[:, None]).to(b_k.dtype)
        b_A += tl.dot(b_k_beta, tl.trans(b_k))
        b_dk_beta = tl.dot(b_dA, b_k)
        b_dbeta += tl.sum(b_dk_beta * b_k, 1)
        b_dk += tl.dot(tl.trans(b_dA), b_k_beta)
        b_dk += b_dk_beta * b_beta[:, None]
        if USE_RSTD:
            b_rk = tl.load(k_rstd + (bos + o_t) * H + i_h, mask=m_t, other=1.0).to(tl.float32)
            b_kf = b_k.to(tl.float32)
            b_dk = b_dk * b_rk[:, None] - tl.sum(b_dk * b_kf, 1)[:, None] * b_kf * b_rk[:, None]
        tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))

    b_dA_A = b_dA * b_A
    b_dg += tl.sum(b_dA_A, axis=1) - tl.sum(b_dA_A, axis=0)
    p_dg = tl.make_block_ptr(dg + (bos * H + i_h), (T_local,), (H,), (i_t * BT,), (BT,), (0,))
    p_dbeta = tl.make_block_ptr(dbeta + (bos * H + i_h), (T_local,), (H,), (i_t * BT,), (BT,), (0,))
    tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), boundary_check=(0,))
    tl.store(p_dbeta, b_dbeta.to(p_dbeta.dtype.element_ty), boundary_check=(0,))


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None
})
@triton.jit(do_not_specialize=['T'])
def recompute_w_u_fwd_kernel_flat(
        k,
        v,
        beta,
        w,
        u,
        A,
        g,
        cu_seqlens,
        chunk_indices,
        T,
        H: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        SV: tl.constexpr,
        USE_G: tl.constexpr,
        IS_VARLEN: tl.constexpr,
        NT: tl.constexpr,
):
    idx, i_h = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + idx * 2).to(tl.int32), tl.load(chunk_indices + idx * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T_local = eos - bos
    else:
        i_n = idx // NT
        i_t = idx % NT
        bos, eos = i_n * T, i_n * T + T
        T_local = T

    p_beta = tl.make_block_ptr(beta + (bos * H + i_h), (T_local,), (H,), (i_t * BT,), (BT,), (0,))
    b_beta = tl.load(p_beta, boundary_check=(0,), padding_option="zero")

    p_A = tl.make_block_ptr(A + (bos * H + i_h) * BT, (T_local, BT), (H * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0))
    b_A = tl.load(p_A, boundary_check=(0, 1), padding_option="zero")

    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(v + bos * SV + i_h * V, (T_local, V), (SV, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        p_u = tl.make_block_ptr(u + (bos * H + i_h) * V, (T_local, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), boundary_check=(0, 1))

    if USE_G:
        p_g = tl.make_block_ptr(g + (bos * H + i_h), (T_local,), (H,), (i_t * BT,), (BT,), (0,))
        b_g = tl.exp(tl.load(p_g, boundary_check=(0,), padding_option="zero"))

    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (T_local, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        p_w = tl.make_block_ptr(w + (bos * H + i_h) * K, (T_local, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        b_kb = b_k * b_beta[:, None]
        if USE_G:
            b_kb *= b_g[:, None]
        b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), boundary_check=(0, 1))


def recompute_w_u_fwd(
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        A: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        gk: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.LongTensor] = None,
        stride_v: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = A.shape[-1]
    assert gk is None, "gk path is not supported by the optimized kernel"
    BK = 128
    BV = 128

    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    w = torch.empty_like(k)
    u = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    recompute_w_u_fwd_kernel_flat[(NT * B, H)](
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        SV=(stride_v if stride_v is not None else H * V),
        NT=NT,
    )
    return w, u


def prepare_wy_repr_bwd(
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A: torch.Tensor,
        dw: torch.Tensor,
        du: torch.Tensor,
        cu_seqlens: Optional[torch.LongTensor],
        chunk_size: int = 64,
        dk_in: Optional[torch.Tensor] = None,
        k_rstd: Optional[torch.Tensor] = None,
        stride_v: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = chunk_size
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = 128
    BV = 128

    dk = torch.empty_like(k)
    # dv is a returned gradient: allocate it contiguous even when the caller's
    # v is a strided view (its token stride is passed as SV).
    dv = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    # all T rows are written by this kernel (boundary-checked stores cover
    # every sequence's valid rows), so no zero-fill is needed.
    dbeta = torch.empty(B, T, H, dtype=torch.float32, device=beta.device)
    dg = torch.empty(B, T, H, dtype=torch.float32, device=g.device)
    use_rstd = k_rstd is not None and dk_in is not None
    assert not use_rstd or BK == K, "fused dk correction needs a full-row K block"

    prepare_wy_repr_bwd_kernel_flat[(NT * B, H)](
        k=k,
        v=v,
        beta=beta,
        g=g,
        A=A,
        dw=dw,
        du=du,
        dk=dk,
        dv=dv,
        dbeta=dbeta,
        dg=dg,
        dk_in=dk_in if use_rstd else dk,
        k_rstd=k_rstd if use_rstd else k,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        SV=(stride_v if stride_v is not None else H * V),
        IS_VARLEN=cu_seqlens is not None,
        USE_RSTD=use_rstd,
        CARRY_DK=use_rstd and BK == K,
        NT=NT,
    )
    return dk, dv, dbeta, dg


bwd_prepare_wy_repr = prepare_wy_repr_bwd

fwd_recompute_w_u = recompute_w_u_fwd

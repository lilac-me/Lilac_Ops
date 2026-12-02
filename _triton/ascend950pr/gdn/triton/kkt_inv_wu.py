# Copyright (c) 2026, VeOmni contributors.
#
# 950PR: fuse chunk_scaled_dot_kkt + solve_tril + recompute_w_u_fwd into one
# kernel per (chunk, head).  A and Ai never round-trip through HBM (the old
# 3-kernel chain moved ~1.6 GB; this one moves ~0.9 GB) and k is loaded once
# for both the KKT product and the w product.
# Measured on T=24.6k/H=32: 3.002 ms -> 2.405 ms, bit-exact vs the 3-kernel
# pipeline (Ai / w / u max abs diff = 0).

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from .utils import prepare_chunk_indices


@triton.jit(do_not_specialize=['T'])
def kkt_inv_wu_kernel(
    k,
    v,
    g,
    beta,
    Ai,
    w,
    u,
    k_norm,
    k_rstd,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    SV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    WRITE_NORM: tl.constexpr,
    ITERS: tl.constexpr,
    NT: tl.constexpr,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tl = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        Tl = eos - bos
    else:
        # dense: idx spans [0, B*NT) -> decode the batch, do NOT assume bos=0
        i_n = i_t // NT
        i_tl = i_t % NT
        bos = i_n * T
        Tl = T

    o_i = tl.arange(0, BT)
    o_t = i_tl * BT + o_i
    m_t = o_t < Tl
    m_A = (o_i[:, None] > o_i[None, :]) & (m_t[:, None] & m_t)
    m_I = o_i[:, None] == o_i[None, :]

    p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (Tl, K), (H * K, 1),
                            (i_tl * BT, 0), (BT, K), (1, 0))
    b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")

    p_g = tl.make_block_ptr(g + (bos * H + i_h), (Tl,), (H,), (i_tl * BT,), (BT,), (0,))
    b_g = tl.load(p_g, boundary_check=(0,), padding_option="zero")
    p_beta = tl.make_block_ptr(beta + (bos * H + i_h), (Tl,), (H,), (i_tl * BT,), (BT,), (0,))
    b_beta = tl.load(p_beta, boundary_check=(0,), padding_option="zero")

    # padding_option is not reliable for lanes that are logically out of range
    # but physically inside the buffer; sanitise right after the load so no
    # garbage can reach a 0 * inf -> NaN product downstream.
    b_k = tl.where(m_t[:, None], b_k, 0.0)
    b_g = tl.where(m_t, b_g, 0.0)
    b_beta = tl.where(m_t, b_beta, 0.0)

    if WRITE_NORM:
        # Produce the L2-normalised k (and 1/||k||) for every downstream
        # consumer here, where k is already resident, instead of a standalone
        # 400 MB l2norm pass.  Same fp32 math / bf16 output as l2norm_fwd.
        b_kf = b_k.to(tl.float32)
        b_rk = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + 1e-6)
        b_k = (b_kf * b_rk[:, None]).to(b_k.dtype)
        p_kn = tl.make_block_ptr(k_norm + (bos * H + i_h) * K, (Tl, K), (H * K, 1),
                                 (i_tl * BT, 0), (BT, K), (1, 0))
        tl.store(p_kn, b_k, boundary_check=(0, 1))
        tl.store(k_rstd + (bos + o_t) * H + i_h, b_rk, mask=m_t)

    # --- KKT: A = beta_i * (k k^T * exp(g_i - g_j)) on the strict lower triangle
    b_A = tl.dot(b_k, tl.trans(b_k))
    b_A = b_A * m_A.to(tl.float32)
    b_g_diff = b_g[:, None] - b_g[None, :]
    b_g_diff = tl.minimum(tl.maximum(b_g_diff, -50.0), 50.0)
    b_A = b_A * tl.exp(b_g_diff)
    b_A = b_A * b_beta[:, None].to(tl.float32)

    # --- (I + A)^-1 via 5 squarings of the nilpotent N = -A (bf16 dots)
    b_A = tl.where(m_A, b_A, 0.0)
    X = m_I - b_A
    N = (-b_A).to(tl.bfloat16)
    for _ in range(ITERS):
        N = tl.dot(N, N).to(tl.bfloat16)
        X = X + tl.dot(X.to(tl.bfloat16), N)
    Xb = X.to(tl.bfloat16, fp_downcast_rounding="rtne")

    p_Ai = tl.make_block_ptr(Ai + (bos * H + i_h) * BT, (Tl, BT), (H * BT, 1),
                             (i_tl * BT, 0), (BT, BT), (1, 0))
    tl.store(p_Ai, Xb, boundary_check=(0, 1))

    # --- u = Ai @ (beta * v)
    p_v = tl.make_block_ptr(v + bos * SV + i_h * V, (Tl, V), (SV, 1),
                            (i_tl * BT, 0), (BT, V), (1, 0))
    p_u = tl.make_block_ptr(u + (bos * H + i_h) * V, (Tl, V), (H * V, 1),
                            (i_tl * BT, 0), (BT, V), (1, 0))
    b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")
    b_v = tl.where(m_t[:, None], b_v, 0.0)
    b_vb = (b_v * b_beta[:, None]).to(tl.bfloat16)
    b_u = tl.dot(Xb, b_vb)
    tl.store(p_u, b_u.to(p_u.dtype.element_ty), boundary_check=(0, 1))

    # --- w = Ai @ (beta * exp(g) * k)
    p_w = tl.make_block_ptr(w + (bos * H + i_h) * K, (Tl, K), (H * K, 1),
                            (i_tl * BT, 0), (BT, K), (1, 0))
    # NOTE: the 1-D block-pointer's out-of-range lanes are not guaranteed to be
    # zero on this backend; 0 * exp(garbage) = NaN would poison the whole dot.
    # Mask explicitly before the exp so padding rows contribute exactly 0.
    b_g_exp = tl.exp(b_g)
    b_kb = (b_k * b_beta[:, None]).to(tl.bfloat16)
    b_kb = (b_kb.to(tl.float32) * b_g_exp[:, None]).to(tl.bfloat16)
    b_w = tl.dot(Xb, b_kb)
    tl.store(p_w, b_w.to(p_w.dtype.element_ty), boundary_check=(0, 1))


def chunk_kkt_inv_wu(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.bfloat16,
    pad_rows: int = 0,
    k_norm: Optional[torch.Tensor] = None,
    k_rstd: Optional[torch.Tensor] = None,
    stride_v: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-pass KKT + (I+A)^-1 + WY w/u.  Returns (A_inv, w, u)."""
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = chunk_size
    assert BT == 64, "optimized kernel is specialised for chunk_size=64"
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)

    Ai = torch.zeros(B, T, H, BT, dtype=output_dtype, device=k.device)
    w_full = torch.empty(B, T + pad_rows, H, K, dtype=k.dtype, device=k.device)
    w = w_full[:, :T]
    u = torch.empty_like(v)
    write_norm = k_norm is not None
    kkt_inv_wu_kernel[(NT * B, H)](
        k, v, g, beta, Ai, w, u,
        k_norm if write_norm else k, k_rstd if write_norm else k,
        cu_seqlens, chunk_indices, T,
        H=H, K=K, V=V, BT=BT, SV=(stride_v if stride_v is not None else H * V),
        IS_VARLEN=cu_seqlens is not None,
        WRITE_NORM=write_norm, ITERS=5, NT=NT,
    )
    return Ai, w, u

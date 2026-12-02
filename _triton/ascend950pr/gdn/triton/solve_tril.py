# Copyright (c) 2026, VeOmni contributors.
#
# 950PR: (I + A)^-1 for strictly-lower-triangular A via the Neumann product form
#   (I+A)^-1 = (I+N)(I+N^2)(I+N^4)(I+N^8)(I+N^16)(I+N^32),  N = -A, N^64 = 0
# evaluated with 5 in-place squarings.  All dots are bf16 x bf16 (fp32 acc):
# on 950PR a 64x64 bf16 dot is ~3x cheaper than an fp32 one, and since Ai is
# stored as bf16 anyway the result matches the fp32 blocked inverse to within
# the bf16 storage rounding (measured gt_err identical: 1.99e-4).
# 4.22 ms -> 1.75 ms on the T=24.6k / H=32 case.

import torch
import triton
import triton.language as tl

from .utils import prepare_chunk_indices


@triton.jit(do_not_specialize=['T'])
def solve_tril_squaring_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    ITERS: tl.constexpr,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tl = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        Tl = eos - bos
    else:
        bos, i_tl, Tl = 0, i_t, T

    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    p_A = tl.make_block_ptr(A + (bos * H + i_h) * BT, (Tl, BT), (H * BT, 1),
                            (i_tl * BT, 0), (BT, BT), (1, 0))
    b_A = tl.load(p_A, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
    b_A = tl.where(m_A, b_A, 0.0)

    X = m_I - b_A                     # I + N,  N = -A
    N = (-b_A).to(tl.bfloat16)
    for _ in range(ITERS):            # 5 squarings cover N^0 .. N^63
        N = tl.dot(N, N).to(tl.bfloat16)
        X = X + tl.dot(X.to(tl.bfloat16), N)

    p_Ai = tl.make_block_ptr(Ai + (bos * H + i_h) * BT, (Tl, BT), (H * BT, 1),
                             (i_tl * BT, 0), (BT, BT), (1, 0))
    tl.store(p_Ai, X.to(tl.bfloat16, fp_downcast_rounding="rtne"), boundary_check=(0, 1))


def solve_tril(
    A: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float,
) -> torch.Tensor:
    """Compute (I + A)^-1 for strictly-lower-triangular A, shape [B, T, H, BT]."""
    B, T, H, BT = A.shape
    assert BT == 64, "optimized kernel is specialised for BT=64"
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)
    out_dtype = A.dtype if output_dtype is None else output_dtype
    Ai = torch.zeros_like(A, dtype=out_dtype)
    solve_tril_squaring_kernel[(NT * B, H)](
        A, Ai, cu_seqlens, chunk_indices, T,
        H=H, BT=BT, IS_VARLEN=cu_seqlens is not None, ITERS=5,
    )
    return Ai

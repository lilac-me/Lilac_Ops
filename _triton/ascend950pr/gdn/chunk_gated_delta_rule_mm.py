# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import contextlib
import functools
import warnings
from typing import Optional

import torch

from .triton.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from .triton.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from .triton.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from .triton.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from .triton.solve_tril import solve_tril
from .triton.kkt_inv_wu import chunk_kkt_inv_wu
from .triton.cumsum import chunk_local_cumsum
from .triton.utils import autocast_custom_bwd, autocast_custom_fwd, custom_device_ctx, input_guard
from .triton_core.l2norm import alloc_l2norm_out as _alloc_l2norm_out, l2norm_fwd as _l2norm_fwd


def chunk_gated_delta_rule_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: Optional[torch.LongTensor] = None,
        chunk_size: int = 64,
        scratch_rows: int = 0,
        q_norm: Optional[torch.Tensor] = None,
        k_norm: Optional[torch.Tensor] = None,
        q_rstd: Optional[torch.Tensor] = None,
        k_rstd: Optional[torch.Tensor] = None,
        fuse_l2norm: bool = False,
):
    # >0 only when the caller owns q/k/w and reserved the tail-scratch rows
    _pad = scratch_rows
    # fuse_l2norm=True: q_norm/k_norm are pre-allocated *output* buffers that
    # kkt_inv_wu (k) and fwd_o (q) fill while they already have the full row in
    # registers.  False: q_norm/k_norm (if given) are already normalised by the
    # standalone l2norm kernel; None -> no normalisation at all.
    if fuse_l2norm:
        qc, kc = q_norm, k_norm
        q_wr, k_wr, q_rst, k_rst = q_norm, k_norm, q_rstd, k_rstd
        q_in = q
        k_in = k
    else:
        qc = q if q_norm is None else q_norm
        kc = k if k_norm is None else k_norm
        q_wr = k_wr = q_rst = k_rst = None
        q_in, k_in = qc, kc
    g = chunk_local_cumsum(g, chunk_size=chunk_size, cu_seqlens=cu_seqlens, head_first=False)
    # 950PR: KKT + (I+A)^-1 + WY w/u fused into a single kernel (A/Ai stay in
    # registers; 3.00 ms -> 2.41 ms on T=24.6k, bit-exact).
    A, w, u = chunk_kkt_inv_wu(
        k=k_in,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        output_dtype=k.dtype,
        pad_rows=_pad,
        k_norm=k_wr,
        k_rstd=k_rst,
        stride_v=v.stride(1),
    )
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=kc,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
    )
    o = chunk_fwd_o(
        q=q_in,
        k=kc,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        q_norm=q_wr,
        q_rstd=q_rst,
    )
    return g, o, A, final_state, w, u, h, v_new


def chunk_gated_delta_rule_bwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        do: torch.Tensor,
        dht: torch.Tensor,
        cu_seqlens: Optional[torch.LongTensor] = None,
        chunk_size: int = 64,
        w: Optional[torch.Tensor] = None,
        u: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
        v_new: Optional[torch.Tensor] = None,
        scratch_rows: int = 0,
        q_rstd: Optional[torch.Tensor] = None,
        k_rstd: Optional[torch.Tensor] = None,
):
    # 950PR: reuse the forward's w/u/h/v_new when the autograd context kept
    # them (saves one recompute_w_u_fwd + one fwd_h recurrence per step, ~2.3 ms
    # at T=24.6k).  Falls back to recompute for the public stateless API.
    if w is None or u is None:
        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=A,
            g=g,
            cu_seqlens=cu_seqlens,
            stride_v=v.stride(1),
        )
    if h is None or v_new is None:
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
    dv = chunk_bwd_dv_local(
        q=q,
        k=k,
        g=g,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
        q=q,
        k=k,
        w=w,
        g=g,
        h0=initial_state,
        dht=dht,
        do=do,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        scratch_rows=scratch_rows,
    )
    dq, dk, dw, dg = chunk_bwd_dqkwg(
        q=q,
        k=k,
        v=v_new,
        w=w,
        g=g,
        h=h,
        dv=dv,
        do=do,
        dh=dh,
        chunk_size=chunk_size,
        scale=scale,
        cu_seqlens=cu_seqlens,
        q_rstd=q_rstd,
    )
    dk2, dv, db, dg2 = prepare_wy_repr_bwd(
        k=k,
        v=v,
        beta=beta,
        g=g,
        A=A,
        dw=dw,
        du=dv,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        dk_in=dk if k_rstd is not None else None,
        k_rstd=k_rstd,
        stride_v=v.stride(1),
    )
    if k_rstd is not None:
        # dk2 already holds dk_dqkwg + dk_wy with the l2norm backward applied
        dk = dk2
    else:
        dk.add_(dk2)
    dg.add_(dg2)
    if dg.dtype != torch.float32:
        raise ValueError(
            f"dg current type is {dg.dtype} , should be float32"
        )
    dg = chunk_local_cumsum(dg, chunk_size=chunk_size, reverse=True, cu_seqlens=cu_seqlens, head_first=False)
    return dq, dk, dv, db, dg, dh0


def _input_guard_keep_v(fn):
    """`input_guard` variant that leaves the 3rd positional tensor (v) in the
    caller's layout.  v is the only tensor whose (strided) layout is part of the
    API contract -- the kernels read its token stride explicitly as SV -- so
    materialising a contiguous copy would only burn ~200 MB of HBM per call."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        args = tuple(a if (not isinstance(a, torch.Tensor) or i == 3) else a.contiguous()
                     for i, a in enumerate(args))
        kwargs = {k: (v if not isinstance(v, torch.Tensor) else v.contiguous())
                  for k, v in kwargs.items()}
        tensor = next((a for a in args if isinstance(a, torch.Tensor)), None)
        if tensor is None:
            tensor = next((v for v in kwargs.values() if isinstance(v, torch.Tensor)), None)
        ctx = custom_device_ctx(tensor.device.index) if tensor is not None else contextlib.nullcontext()
        with ctx:
            return fn(*args, **kwargs)

    return wrapper


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):

    @staticmethod
    @_input_guard_keep_v
    @autocast_custom_fwd
    def forward(
            ctx,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            scale: float,
            initial_state: torch.Tensor,
            output_final_state: bool,
            cu_seqlens: Optional[torch.LongTensor] = None,
            scratch_rows: int = 0,
            chunk_size: int = 64,
            q_norm: Optional[torch.Tensor] = None,
            k_norm: Optional[torch.Tensor] = None,
            q_rstd: Optional[torch.Tensor] = None,
            k_rstd: Optional[torch.Tensor] = None,
            fuse_l2norm: bool = False,
    ):
        # q/k are the caller's raw tensors (autograd inputs); q_norm/k_norm are
        # the normalized ones used for compute (None -> q/k are already final).
        qc = q if q_norm is None else q_norm
        kc = k if k_norm is None else k_norm
        g, o, A, final_state, w, u, h, v_new = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            scratch_rows=scratch_rows,
            q_norm=q_norm,
            k_norm=k_norm,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            fuse_l2norm=fuse_l2norm,
        )
        ctx.save_for_backward(qc, q_rstd, kc, k_rstd, v, g, beta, A, initial_state, cu_seqlens, w, u, h, v_new)
        ctx.scale = scale
        ctx.scratch_rows = scratch_rows
        ctx.chunk_size = chunk_size
        return o.to(q.dtype), final_state

    @staticmethod
    @_input_guard_keep_v
    @autocast_custom_bwd
    def backward(
            ctx,
            do: torch.Tensor,
            dht: torch.Tensor
    ):
        q, q_rstd, k, k_rstd, v, g, beta, A, initial_state, cu_seqlens, w, u, h, v_new = ctx.saved_tensors
        dq, dk, dv, db, dg, dh0 = chunk_gated_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_size=ctx.chunk_size,
            w=w,
            u=u,
            h=h,
            v_new=v_new,
            scratch_rows=ctx.scratch_rows,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
        )
        return dq.to(q), dk.to(k), dv.to(v), dg.to(g), db.to(beta), None, dh0, None, None, None, None, None, None, None, None, None


@torch.compiler.disable
def chunk_gated_delta_rule(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = None,
        initial_state: torch.Tensor = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: Optional[torch.LongTensor] = None,
        chunk_size: int = 64,
        head_first: bool = False,
        **kwargs
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape `[B, T, H]`.
        beta (torch.Tensor):
            betas of shape `[B, T, H]`.
        scale (Optional[float]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool):
            Whether to apply L2norm to the q/k tensor internally. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        head_first (Optional[bool]):
            Whether the inputs are in the head-first format. Default: `False`.
            This argument has been deprecated.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    if q.dtype != k.dtype or k.dtype != v.dtype:
        raise ValueError(
            f"q current type is {q.dtype} , k current type is {k.dtype} ,v current type is {v.dtype} , they should are equal"
        )
    if q.dtype == torch.float32:
        raise ValueError(
            "ChunkGatedDeltaRuleFunction does not support float32. Please use bfloat16."
        )
    if len(beta.shape) != 3:
        raise ValueError(
            f"beta current shape len is {len(beta.shape)}, beta must be of shape [B, T, H] if head_first=False, or [B, H, T] otherwise."
        )

    if head_first:
        warnings.warn(
            "head_first is deprecated and will be removed in a future version. "
            "Please use head_first=False for now instead."
        )
    if not head_first and q.shape[1] < q.shape[2]:
        warnings.warn(
            f"Input tensor shape suggests potential format mismatch: seq_len ({q.shape[1]}) < num_heads ({q.shape[2]}). "
            "This may indicate the inputs were passed in head-first format [B, H, T, ...] "
            "when head_first=False was specified. "
            "Please verify your input tensor format matches the expected shape [B, T, H, ...]."
        )
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5

    # Tail-scratch fast path requires q/k to be THIS op's own buffers (allocated
    # by the fused l2norm) in the verified packed-varlen layout.  Any other
    # input (use_qk_l2norm_in_kernel=False -> caller-owned tensors, dense B>1,
    # direct calls) leaves scratch_rows=0 and takes the masked fallback, which
    # never writes past the logical tensor.
    _pad_rows = 0
    q_norm = k_norm = q_rstd = k_rstd = None
    _fuse_l2 = False
    if use_qk_l2norm_in_kernel:
        if cu_seqlens is not None and q.shape[0] == 1:
            _pad_rows = (len(cu_seqlens) - 1) * chunk_size
        # 950PR: no standalone l2norm kernel at all.  The output buffers are
        # allocated here and filled by the consumers that already load q/k in
        # full rows: kkt_inv_wu writes k_norm/k_rstd, fwd_o writes q_norm/q_rstd.
        # The normalization's backward is fused into dqkwg/wy_bwd epilogues.
        # Only K == 128 (the operator's production shape) takes this path; any
        # other head dim keeps the standalone kernel (fuse_l2norm=False).
        if q.shape[-1] == 128:
            q_norm, q_rstd = _alloc_l2norm_out(q, _pad_rows)
            k_norm, k_rstd = _alloc_l2norm_out(k, _pad_rows)
            _fuse_l2 = True
        else:
            q_norm, q_rstd = _l2norm_fwd(q, eps=1e-6, pad_rows=_pad_rows)
            k_norm, k_rstd = _l2norm_fwd(k, eps=1e-6, pad_rows=_pad_rows)

    o, final_state = ChunkGatedDeltaRuleFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        _pad_rows,
        chunk_size,
        q_norm,
        k_norm,
        q_rstd,
        k_rstd,
        _fuse_l2,
    )
    return o, final_state

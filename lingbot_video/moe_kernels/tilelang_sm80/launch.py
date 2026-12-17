"""Raw forward/backward launches and intermediate buffers for TileLang SM80."""

from __future__ import annotations

import torch

from .dispatch import expert_frequency_and_starts_int32
from .programs import (
    build_tile_map,
    get_dx_reduction_kernel,
    get_down_projection_kernel,
    get_gather_w13_swiglu_kernel,
    get_grouped_nn_kernel,
    get_grouped_tn_kernel,
)


def _swiglu_backward_into_eager(da, h, dh):
    I = da.shape[1]
    h1 = h[:, :I]
    h3 = h[:, I:]
    sigmoid = torch.sigmoid(h1)
    silu = h1 * sigmoid
    dh[:, :I] = da * h3 * (sigmoid + silu * (1.0 - sigmoid))
    dh[:, I:] = da * silu


_SWIGLU_BACKWARD_IMPL = None


def swiglu_backward_into(da, h, dh):
    """Write the fused SwiGLU gradient into caller-provided storage.

    da is the post-SwiGLU activation gradient with shape [TK, I]. h is the
    saved fused W1/W3 pre-activation with shape [TK, 2I]. dh is the output
    buffer, also shape [TK, 2I].
    """
    global _SWIGLU_BACKWARD_IMPL
    if _SWIGLU_BACKWARD_IMPL is None:
        # This small Inductor kernel is part of the TileLang v1 operator, not
        # the later full-model compile feature. Do not silently fall back to a
        # multi-op eager chain and invalidate the backend's performance claim.
        _SWIGLU_BACKWARD_IMPL = torch.compile(
            _swiglu_backward_into_eager,
            backend="inductor",
            dynamic=True,
        )
    _SWIGLU_BACKWARD_IMPL(da, h, dh)


def tilelang_moe_forward_raw(
    tokens: torch.Tensor,
    token_idx: torch.Tensor,
    expert_frequency: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gather_w13_swiglu_config=None,
    down_projection_config=None,
):
    """Run the routed-expert forward pass with two TileLang kernels.

    T is the number of original tokens, H is the hidden size, I is the expert
    intermediate size, E is the number of routed experts, K is top-k, and TK
    is the routed-row count. Production full-route dispatch supplies
    TK = T * K, including zero-score routes. T, TK, and the route-tile map
    length are runtime dimensions, so one compiled kernel serves changing
    text lengths. The TK routes are already in expert-major order.
    expert_frequency
    partitions those routes into one contiguous range per expert, while
    token_idx maps every route back to its source token.

    Input:
      tokens - Original token table, shape [T, H], BF16. It is not expanded to
        [TK, H]; the first kernel gathers source rows through token_idx.
      token_idx - Source token row for every expert-major route, shape [TK],
        int32. A token selected by multiple experts appears multiple times.
      expert_frequency - Number of consecutive route rows owned by every
        expert, shape [E], int64. expert_frequency[e] is T_e; the values sum to
        TK and also define the expert tile maps.
      w13 - Fused W1 and W3 weights, shape [E, 2I, H], BF16. The first I rows
        are W1 and the second I rows are W3.
      w2 - Down-projection weights, shape [E, H, I], BF16.
      gather_w13_swiglu_config and down_projection_config - Optional tuning
        overrides for the two kernels. Normal training leaves them unset and
        uses the reviewed SM80 defaults.

    Kernel sequence:
      1. The gather-W13-SwiGLU kernel gathers x = tokens[token_idx[r]] for each
         route r. It reuses that gathered input for two GEMM accumulations,
         forming one fused W13 projection:

           h1 = x @ W1[e].T
           h3 = x @ W3[e].T
           a  = silu(h1) * h3

         It writes h = concat(h1, h3), needed by backward, and a, which is the
         input of the down projection.
      2. The down-projection kernel computes
         y[r] = a[r] @ W2[e].T with a grouped GEMM.

    Both kernels use FP32 matrix accumulators and store BF16. a has one extra
    trailing row tile of storage so the down-projection kernel can use
    unguarded vector loads on partial expert tiles. Invalid tile lanes are
    masked from stores and never contribute to the returned valid rows.

    Output, in return order:
      a - SwiGLU result, shape [TK, I], BF16, saved for W2 backward.
      h - Concatenated W1/W3 pre-activations, shape [TK, 2I], BF16, saved for
        the SwiGLU backward.
      y - Expert output for every route, shape [TK, H], BF16, still in
        expert-major order. Router-score weighting and restoration to [T, H]
        happen outside this function.
    """
    T, H = tokens.shape
    E, two_I, _ = w13.shape
    I = two_I // 2
    TK = token_idx.shape[0]

    gather_kernel, gather_block_rows, gather_route_tile_capacity = (
        get_gather_w13_swiglu_kernel(
            H,
            I,
            E,
            TK,
            gather_w13_swiglu_config,
        )
    )
    down_kernel, down_block_rows, down_route_tile_capacity = (
        get_down_projection_kernel(
            H,
            I,
            E,
            TK,
            down_projection_config,
        )
    )

    gather_tile_map = build_tile_map(
        expert_frequency,
        gather_block_rows,
        gather_route_tile_capacity,
    )
    down_tile_map = (
        gather_tile_map
        if (down_block_rows, down_route_tile_capacity)
        == (gather_block_rows, gather_route_tile_capacity)
        else build_tile_map(
            expert_frequency,
            down_block_rows,
            down_route_tile_capacity,
        )
    )

    a_padded = torch.empty(
        TK + down_block_rows,
        I,
        device=tokens.device,
        dtype=torch.bfloat16,
    )
    a = a_padded[:TK]
    h = torch.empty(
        TK,
        2 * I,
        device=tokens.device,
        dtype=torch.bfloat16,
    )
    y = torch.empty(
        TK,
        H,
        device=tokens.device,
        dtype=torch.bfloat16,
    )
    gather_kernel(tokens, token_idx, w13, *gather_tile_map, a, h)
    down_kernel(a_padded, w2, *down_tile_map, y)
    return a, h, y


def tilelang_moe_backward_raw(
    dy: torch.Tensor,
    tokens: torch.Tensor,
    token_idx: torch.Tensor,
    expert_frequency: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    a: torch.Tensor,
    h: torch.Tensor,
    nn_cfg=None,
    tn_cfg=None,
):
    """Run the routed-expert backward pass and produce token and weight grads.

    T, H, I, E, K, and TK have the same meanings as in the forward function.
    dy, a, h, and token_idx all use the same expert-major route order.
    Repeated token_idx values are expected because one token is sent to
    multiple routed experts.

    Input:
      dy - Gradient of the per-route expert output, shape [TK, H], BF16.
      tokens - Original forward input, shape [T, H], BF16.
      token_idx - Source token row for every expert-major route, shape [TK],
        int32.
      expert_frequency - Number of consecutive route rows owned by every
        expert, shape [E], int64. expert_frequency[e] is T_e and the values sum
        to TK.
      w13 - Fused W1 and W3 weights from forward, shape [E, 2I, H], BF16.
      w2 - Down-projection weights from forward, shape [E, H, I], BF16.
      a - Saved SwiGLU result from forward, shape [TK, I], BF16.
      h - Saved concatenated W1/W3 pre-activations, shape [TK, 2I], BF16.
      nn_cfg - Optional tuning overrides shared by the route-gradient GEMMs.
      tn_cfg - Optional tuning overrides shared by the two weight-gradient
        GEMMs. Normal training leaves both configuration arguments unset.

    Backward sequence:
      1. The da kernel computes da[r] = dy[r] @ W2[e] for every route with a
         grouped NN GEMM.
      2. The compiled pointwise SwiGLU backward splits h into h1 and h3 and
         computes:

           dh1 = da * h3 * silu'(h1)
           dh3 = da * silu(h1)

         The concatenated result dh has shape [TK, 2I].
      3. The dx-reduction kernel computes each route's input gradient
         dh[r] @ W13[e], then uses FP32 atomic adds to accumulate it directly
         into dx_reduced[token_idx[r]]. This sums all supplied route gradients
         for each token without materializing a separate [TK, H]
         route-gradient tensor.
         Production dispatch supplies exactly K route rows per token.
      4. The dw13 kernel computes, independently for every expert:

           dW13[e] = dh_e.T @ tokens[token_idx_e]

      5. The dw2 kernel computes, independently for every expert:

           dW2[e] = dy_e.T @ a_e

    These are four TileLang backward kernel launches. The SwiGLU derivative
    between the da and dx-reduction kernels is a separate Inductor-compiled
    pointwise step. Padded input storage lets those two route-gradient kernels
    keep vectorized loads on partial tiles; invalid tile lanes never store or
    atomically contribute.

    Output, in return order:
      dx_reduced - Gradient of the original token table, shape [T, H], BF16.
        Route contributions accumulate in FP32 before the final BF16
        conversion.
      dw13 - Gradient of the fused W1/W3 weights, shape [E, 2I, H], BF16.
      dw2 - Gradient of the down-projection weights, shape [E, H, I], BF16.

    token_idx and expert_frequency are integer dispatch metadata, so the
    autograd wrapper does not request gradients for them.
    """
    T, H = tokens.shape
    E, two_I, _ = w13.shape
    I = two_I // 2
    TK = token_idx.shape[0]

    da_kernel, da_block_rows, da_tile_capacity = get_grouped_nn_kernel(
        I, H, E, TK, nn_cfg
    )
    dx_reduction_kernel, dx_block_rows, dx_tile_capacity = (
        get_dx_reduction_kernel(H, two_I, E, TK, nn_cfg)
    )
    dw13_kernel = get_grouped_tn_kernel(
        two_I, H, E, True, tn_cfg
    )
    dw2_kernel = get_grouped_tn_kernel(
        H, I, E, False, tn_cfg
    )

    da_tile_map = build_tile_map(
        expert_frequency,
        da_block_rows,
        da_tile_capacity,
    )
    dx_tile_map = (
        da_tile_map
        if (dx_block_rows, dx_tile_capacity)
        == (da_block_rows, da_tile_capacity)
        else build_tile_map(
            expert_frequency,
            dx_block_rows,
            dx_tile_capacity,
        )
    )
    expert_frequency_int32, expert_start_offsets_int32 = (
        expert_frequency_and_starts_int32(expert_frequency)
    )

    device = dy.device
    dy_padded = torch.empty(
        TK + da_block_rows,
        H,
        device=device,
        dtype=torch.bfloat16,
    )
    dy_padded[:TK] = dy
    da = torch.empty(
        TK,
        I,
        device=device,
        dtype=torch.bfloat16,
    )
    da_kernel(
        dy_padded,
        w2,
        *da_tile_map,
        da,
    )

    dh_padded = torch.empty(
        TK + dx_block_rows,
        two_I,
        device=device,
        dtype=torch.bfloat16,
    )
    swiglu_backward_into(da, h, dh_padded[:TK])
    dh = dh_padded[:TK]

    dx_reduced_fp32 = torch.zeros(
        T,
        H,
        device=device,
        dtype=torch.float32,
    )
    dx_reduction_kernel(
        dh_padded,
        w13,
        token_idx,
        *dx_tile_map,
        dx_reduced_fp32,
    )

    dw13 = torch.empty(
        E,
        two_I,
        H,
        device=device,
        dtype=torch.bfloat16,
    )
    dw13_kernel(
        dh,
        tokens,
        token_idx,
        expert_frequency_int32,
        expert_start_offsets_int32,
        dw13,
    )
    dw2 = torch.empty(
        E,
        H,
        I,
        device=device,
        dtype=torch.bfloat16,
    )
    dw2_kernel(
        dy_padded[:TK],
        a,
        token_idx,
        expert_frequency_int32,
        expert_start_offsets_int32,
        dw2,
    )

    return dx_reduced_fp32.to(tokens.dtype), dw13, dw2


__all__ = ["tilelang_moe_backward_raw", "tilelang_moe_forward_raw"]

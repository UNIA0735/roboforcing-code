"""PyTorch custom-op schema, validation, and autograd for TileLang SM80."""

import torch

from .dispatch import validate_dispatch_metadata
from .launch import tilelang_moe_backward_raw, tilelang_moe_forward_raw
from .runtime import ensure_sm80_device


def _validate_op_inputs(tokens, token_idx, expert_frequency, w13, w2):
    torch._check(tokens.dtype == torch.bfloat16)
    torch._check(w13.dtype == torch.bfloat16)
    torch._check(w2.dtype == torch.bfloat16)
    torch._check(token_idx.dtype == torch.int32)
    torch._check(expert_frequency.dtype == torch.int64)
    torch._check(tokens.ndim == 2)
    torch._check(token_idx.ndim == 1)
    torch._check(expert_frequency.ndim == 1)
    torch._check(w13.ndim == 3)
    torch._check(w2.ndim == 3)
    torch._check(tokens.shape[0] > 0)
    torch._check(tokens.shape[1] > 0)
    torch._check(w2.shape[2] > 0)
    torch._check(token_idx.shape[0] > 0)
    torch._check(expert_frequency.shape[0] > 0)
    torch._check(w13.shape[2] == tokens.shape[1])
    torch._check(w2.shape[1] == tokens.shape[1])
    torch._check(w13.shape[1] == 2 * w2.shape[2])
    torch._check(w13.shape[0] == expert_frequency.shape[0])
    torch._check(w2.shape[0] == expert_frequency.shape[0])
    torch._check(token_idx.device == tokens.device)
    torch._check(expert_frequency.device == tokens.device)
    torch._check(w13.device == tokens.device)
    torch._check(w2.device == tokens.device)
    # Unguarded vector loads require production H/I tile divisibility.
    torch._check(tokens.shape[1] % 256 == 0)
    torch._check(w2.shape[2] % 256 == 0)
    int32_max = torch.iinfo(torch.int32).max
    torch._check(tokens.shape[0] <= int32_max)
    torch._check(token_idx.shape[0] <= int32_max)
    torch._check(expert_frequency.shape[0] <= int32_max)


def _validate_backward_inputs(
    dy,
    tokens,
    token_idx,
    expert_frequency,
    w13,
    w2,
    a,
    h,
):
    _validate_op_inputs(tokens, token_idx, expert_frequency, w13, w2)
    torch._check(dy.dtype == torch.bfloat16)
    torch._check(a.dtype == torch.bfloat16)
    torch._check(h.dtype == torch.bfloat16)
    torch._check(dy.ndim == 2)
    torch._check(a.ndim == 2)
    torch._check(h.ndim == 2)
    torch._check(dy.shape[0] == token_idx.shape[0])
    torch._check(dy.shape[1] == tokens.shape[1])
    torch._check(a.shape[0] == token_idx.shape[0])
    torch._check(a.shape[1] == w2.shape[2])
    torch._check(h.shape[0] == token_idx.shape[0])
    torch._check(h.shape[1] == w13.shape[1])
    torch._check(dy.device == tokens.device)
    torch._check(a.device == tokens.device)
    torch._check(h.device == tokens.device)


@torch.library.custom_op(
    "lingbot_moe::tilelang_experts_fwd_v1",
    mutates_args=(),
    device_types="cuda",
)
def tilelang_experts_fwd_v1(
    tokens: torch.Tensor,
    token_idx: torch.Tensor,
    expert_frequency: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused expert forward.

    Input follows tilelang_moe_experts: tokens [T, H], token_idx [TK],
    expert_frequency [E], w13 [E, 2I, H], and w2 [E, H, I].

    Output is a tuple containing expert output y [TK, H], the SwiGLU result a
    [TK, I], and the fused W1/W3 pre-activation h [TK, 2I]. All three are BF16
    in expert-major route order. a and h are saved for backward.
    """
    # TileLang JIT/runtime setup and packed launches consult CUDA's current
    # device. Select the input tensor's device for the complete
    # real-op boundary; torch.cuda.device restores the caller's device even if
    # validation, compilation, or launch raises.
    with torch.cuda.device(tokens.device):
        ensure_sm80_device(torch.cuda.current_device())
        _validate_op_inputs(tokens, token_idx, expert_frequency, w13, w2)
        validate_dispatch_metadata(tokens, token_idx, expert_frequency)
        a, h, y = tilelang_moe_forward_raw(
            tokens.contiguous(),
            token_idx.contiguous(),
            expert_frequency.contiguous(),
            w13.contiguous(),
            w2.contiguous(),
        )
        return y, a.contiguous(), h


@torch.library.register_fake(tilelang_experts_fwd_v1)
def _tilelang_experts_fwd_fake_v1(
    tokens,
    token_idx,
    expert_frequency,
    w13,
    w2,
):
    _validate_op_inputs(tokens, token_idx, expert_frequency, w13, w2)
    TK = token_idx.shape[0]
    H = tokens.shape[1]
    I = w2.shape[2]
    return (
        tokens.new_empty((TK, H)),
        tokens.new_empty((TK, I)),
        tokens.new_empty((TK, 2 * I)),
    )


@torch.library.custom_op(
    "lingbot_moe::tilelang_experts_bwd_v1",
    mutates_args=(),
    device_types="cuda",
)
def tilelang_experts_bwd_v1(
    dy: torch.Tensor,
    tokens: torch.Tensor,
    token_idx: torch.Tensor,
    expert_frequency: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    a: torch.Tensor,
    h: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused expert backward.

    Input adds dy [TK, H] and the saved a [TK, I] and h [TK, 2I] to the forward
    inputs. All data and weight tensors are BF16; token_idx is int32 and
    expert_frequency is int64.

    Output is dx_reduced [T, H], dw13 [E, 2I, H], and dw2 [E, H, I], in that
    order.
    """
    with torch.cuda.device(tokens.device):
        ensure_sm80_device(torch.cuda.current_device())
        _validate_backward_inputs(
            dy,
            tokens,
            token_idx,
            expert_frequency,
            w13,
            w2,
            a,
            h,
        )
        validate_dispatch_metadata(tokens, token_idx, expert_frequency)
        return tilelang_moe_backward_raw(
            dy.contiguous(),
            tokens.contiguous(),
            token_idx.contiguous(),
            expert_frequency.contiguous(),
            w13.contiguous(),
            w2.contiguous(),
            a.contiguous(),
            h.contiguous(),
        )


@torch.library.register_fake(tilelang_experts_bwd_v1)
def _tilelang_experts_bwd_fake_v1(
    dy,
    tokens,
    token_idx,
    expert_frequency,
    w13,
    w2,
    a,
    h,
):
    _validate_backward_inputs(
        dy,
        tokens,
        token_idx,
        expert_frequency,
        w13,
        w2,
        a,
        h,
    )
    return (
        tokens.new_empty(tokens.shape),
        w13.new_empty(w13.shape),
        w2.new_empty(w2.shape),
    )


class _TilelangMoeExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, token_idx, expert_frequency, w13, w2):
        y, a, h = tilelang_experts_fwd_v1(
            tokens,
            token_idx,
            expert_frequency,
            w13,
            w2,
        )
        ctx.save_for_backward(
            tokens,
            token_idx,
            expert_frequency,
            w13,
            w2,
            a,
            h,
        )
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        tokens, token_idx, expert_frequency, w13, w2, a, h = ctx.saved_tensors
        dx_reduced, dw13, dw2 = tilelang_experts_bwd_v1(
            dy,
            tokens,
            token_idx,
            expert_frequency,
            w13,
            w2,
            a,
            h,
        )
        return (
            dx_reduced if ctx.needs_input_grad[0] else None,
            None,
            None,
            dw13 if ctx.needs_input_grad[3] else None,
            dw2 if ctx.needs_input_grad[4] else None,
        )


def tilelang_moe_experts(
    tokens: torch.Tensor,
    token_idx: torch.Tensor,
    expert_frequency: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Compute expert outputs from rows grouped by expert.

    T is the token count, H is the hidden size, I is the expert intermediate
    size, E is the expert count, K is top-k, and TK is the supplied routed-row
    count. Production full-route dispatch supplies TK = T * K, including
    zero-score routes. T and TK are runtime dimensions, while H, I, E and the
    kernel tuning parameters remain statically specialized. Weighting and
    restoration happen outside this operator.

    Input:
      tokens - Original token table, shape [T, H], BF16.
      token_idx - Source token row for each expert-major route, shape [TK],
        int32. Repeated values mean one token was routed to multiple experts.
      expert_frequency - Number of consecutive rows owned by each expert,
        shape [E], int64. expert_frequency[e] is T_e and the values sum to TK.
      w13 - Fused W1 and W3 weights, shape [E, 2I, H], BF16.
      w2 - Down-projection weights, shape [E, H, I], BF16.

    Output:
      Expert output y, shape [TK, H], BF16, still in expert-major order.
      Router-score combine and restoration to [T, H] happen outside this op on
      the existing PyTorch autograd path.
    """
    return _TilelangMoeExperts.apply(
        tokens,
        token_idx,
        expert_frequency,
        w13,
        w2,
    )


__all__ = [
    "tilelang_experts_bwd_v1",
    "tilelang_experts_fwd_v1",
    "tilelang_moe_experts",
]

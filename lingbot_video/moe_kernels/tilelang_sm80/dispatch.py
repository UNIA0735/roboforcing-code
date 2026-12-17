"""Build expert-dispatch metadata from router outputs."""

from __future__ import annotations

import os

import torch


def build_expert_dispatch_metadata(
    tokens: torch.Tensor,
    top_scores: torch.Tensor,
    top_indices: torch.Tensor,
    E: int,
):
    """Convert router output into the expert-major order used by TileLang.

    Input:
      tokens - Original token table, shape [T, H]. T is the token count and H
        is the hidden size. This function only uses its shape and device. The
        first TileLang GEMM gathers the token rows later.
      top_scores - Router combine weights, shape [T, K], floating point. K is
        top-k. Zero scores are retained so the routed-row count is always
        TK = T * K for a compiled input shape.
      top_indices - Selected expert ids, shape [T, K], int64. Each value is
        between 0 and E - 1 and is paired with the score at the same
        [token, top-k slot] position.
      E - Number of routed experts.

    Output, in return order:
      expert_frequency - Routed-row count for every expert, shape [E], int64.
        Its sum is TK = T * K, including routes whose combine score is zero.
        expert_frequency[e] is the per-expert route count T_e.
      sorted_route_positions - Positions in the flattened [T, K] route table,
        shape [TK], int64, stably sorted by expert id. Dividing these positions
        by K gives the source row in tokens, so no [TK, H] token buffer is
        created here.
      sorted_route_scores - Combine weights aligned with
        sorted_route_positions, shape [TK] with the same dtype as top_scores.
        The caller uses them while restoring expert outputs to token order.
      T - Original token count as a Python integer in eager execution.
      K - Top-k as a Python integer in eager execution.

    The stable sort keeps the original route order within each expert, matching
    the existing PyTorch grouped-MoE dispatch semantics. Because zero scores
    remain in the differentiable restore, their expert-output gradient is zero,
    while the gradient with respect to the zero combine score follows the
    ordinary weighted-sum derivative.
    """
    T = tokens.shape[0]
    K = top_indices.shape[1]
    # Each entry in the flattened [T, K] table is one route. Its position keeps
    # both coordinates: position // K is the token row, and position % K is the
    # top-k slot.
    flat_route_scores = top_scores.reshape(-1)
    flat_expert_ids = top_indices.reshape(-1)

    # Keep every top-k route, including padding routes whose combine score is
    # zero. This makes TK depend only on the statically compiled T and K instead
    # of on router values. Zero-score rows do extra expert computation, but the
    # existing restore multiplies them by zero before combining token outputs.
    # expert_frequency[e] is T_e: the number of consecutive GEMM rows expert e
    # will own after the expert-major sort below.
    expert_frequency = torch.zeros(
        E,
        device=tokens.device,
        dtype=torch.int64,
    )
    expert_frequency.scatter_add_(
        0,
        flat_expert_ids,
        torch.ones_like(flat_expert_ids, dtype=torch.int64),
    )

    # Reorder routes into expert-major order while preserving the original
    # order inside each expert. argsort returns positions in the original
    # flattened [T, K] route table, so it is also the restore permutation.
    expert_sort_order = torch.argsort(flat_expert_ids, stable=True)
    sorted_route_positions = expert_sort_order
    sorted_route_scores = flat_route_scores[sorted_route_positions]
    return (
        expert_frequency,
        sorted_route_positions,
        sorted_route_scores,
        T,
        K,
    )


def expert_frequency_and_starts_int32(expert_frequency: torch.Tensor):
    """Return int32 expert frequencies and starts for the TN kernels.

    Input expert_frequency has shape [E] and expert_frequency[e] is T_e. Both
    returned tensors have shape [E]. expert_start_offsets[e] is the exclusive
    expert-major route offset for expert e; unlike SonicMoE's [E + 1] offset
    tensor, this array omits the final TK sentinel because the local TN kernels
    do not consume it.
    """
    expert_frequency_int64 = expert_frequency.to(torch.int64)
    expert_start_offsets = (
        torch.cumsum(expert_frequency_int64, dim=0) - expert_frequency_int64
    )
    return (
        expert_frequency_int64.to(torch.int32).contiguous(),
        expert_start_offsets.to(torch.int32).contiguous(),
    )


def validate_dispatch_metadata(tokens, token_idx, expert_frequency) -> None:
    """Optionally run synchronized value checks in tests and diagnostics."""
    enabled = os.environ.get(
        "LINGBOT_MOE_VALIDATE_TILELANG_INPUTS",
        "0",
    ).lower().strip()
    if enabled not in {"1", "true", "yes", "on"}:
        return
    if bool((expert_frequency < 0).any().item()):
        raise RuntimeError(
            "TileLang expert_frequency contains a negative extent"
        )
    frequency_sum = int(expert_frequency.sum().item())
    if frequency_sum != token_idx.numel():
        raise RuntimeError(
            "TileLang expert_frequency sum "
            f"{frequency_sum} != routed rows TK={token_idx.numel()}"
        )
    token_min = int(token_idx.min().item())
    token_max = int(token_idx.max().item())
    if token_min < 0 or token_max >= tokens.shape[0]:
        raise RuntimeError(
            "TileLang token_idx is out of bounds: "
            f"min={token_min} max={token_max} tokens={tokens.shape[0]}"
        )


__all__ = [
    "build_expert_dispatch_metadata",
    "expert_frequency_and_starts_int32",
    "validate_dispatch_metadata",
]

"""MoE load-balancing for LingBot-Video: online bias correction + sequence-wise
auxiliary loss + per-sequence load monitoring.

Everything here is opt-in and OFF by default. With no active ``BalanceContext``
the patched code path in ``LingBotVideoSparseMoeBlock.forward`` is bit-identical
to the unpatched model (verified by tests/unit_tests/test_moe_balance.py).

Formulas follow DeepSeek-V3 (arXiv:2412.19437) eq. (16)-(20) and the LingBot-Video
report eq. (5)-(11), which define the same two mechanisms:

Online bias correction (aux-loss-free), DS-V3 sec. 2.1.2 / LingBot eq. (5):

    b_j <- b_j - eta * sign(n_j - n_bar)

  ``n_j`` is the number of valid token assignments selecting expert j,
  **accumulated globally across ranks** (LingBot eq. 5 text), ``n_bar`` the mean
  load. ``b_j`` only shifts expert *selection*; the gating weight always uses the
  bias-free score. DS-V3 used eta ("bias update speed" gamma) = 0.001 for the
  first 14.3T tokens and 0.0 for the last 500B. Optional mean-centering
  (LingBot eq. 6) removes the one degree of freedom that cannot change any
  top-k outcome, keeping |b| from drifting.

Sequence-wise auxiliary loss, DS-V3 eq. (17)-(20) / LingBot eq. (7)-(9):

    L_seq = sum_i f_i * P_i,           L_aux = lambda_aux * L_seq

    f_i = (N_r / (K_r * T)) * sum_t 1[ s_i,t in TopK({s_j,t}, K_r) ]
    P_i = (1 / T) * sum_t  s_i,t / sum_j s_j,t

Two details are easy to get wrong and are the reason this is not a two-liner:

  * ``f_i`` counts the **unbiased** top-K_r taken over **all** N_r experts --
    before the correction bias and before group-limited routing. It is NOT the
    executed routing decision, so the block's ``top_indices`` cannot be reused;
    the aux term must correct the router's intrinsic preference rather than the
    post-hoc bias compensation.
  * ``P_i`` normalizes over **all** N_r experts (eq. 19), not within the top-K.
    Reusing the block's ``top_scores`` (top-k normalized, scaled by
    ``route_scale``) would silently change the coefficient.

``f_i`` is detached so gradients flow only through ``P_i`` (DS-V3 eq. 18 text).
The gradient is injected *inside* the block via ``_AddAuxLoss`` rather than by
adding a hook-captured tensor to the outer loss: non-reentrant activation
checkpointing re-runs the block forward, and in-region injection is applied on
the recomputed graph automatically. (The historical claim that a differentiable
aux loss cannot compose with non-reentrant AC does not hold -- non-reentrant AC
builds a graph on the first pass too; it only refrains from *saving* tensors.
The concern applies to reentrant AC.)
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist


class _AddAuxLoss(torch.autograd.Function):
    """Identity on ``out``; seeds ``aux``'s grad with 1 on the backward pass.

    Lets the auxiliary loss contribute gradients from inside the block (and thus
    from inside a checkpointed region) without being added to the reported
    training loss value.
    """

    @staticmethod
    def forward(ctx, out: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        ctx.aux_requires_grad = aux.requires_grad
        ctx.aux_dtype = aux.dtype
        ctx.aux_device = aux.device
        return out

    @staticmethod
    def backward(ctx, grad_out):
        grad_aux = None
        if ctx.aux_requires_grad:
            grad_aux = torch.ones((), dtype=ctx.aux_dtype, device=ctx.aux_device)
        return grad_out, grad_aux


class BalanceContext:
    """Per-forward collector for balance statistics and the aux-loss term.

    One instance is installed for the duration of a micro-step. Because
    LingBot-Video trains with batch size 1, one forward == one packed video
    sequence, so statistics gathered here are already *sequence-wise* in the
    sense of DS-V3 eq. (17).

    ``lambda_aux == 0`` keeps the aux path entirely out of the graph (no
    ``_AddAuxLoss`` call, no extra top-k), so enabling the monitor costs nothing
    numerically.
    """

    def __init__(
        self,
        lambda_aux: float = 0.0,
        collect_load: bool = True,
        num_experts: int | None = None,
    ):
        self.lambda_aux = float(lambda_aux)
        self.collect_load = bool(collect_load)
        self.num_experts = num_experts
        # layer_idx -> tensor(num_experts): executed-routing counts (for bias update)
        self.counts: dict[int, torch.Tensor] = {}
        # layer_idx -> float: this micro-step's L_seq value, for logging
        self.aux_values: dict[int, float] = {}
        self._n_layers_seen = 0

    @property
    def aux_enabled(self) -> bool:
        return self.lambda_aux != 0.0

    def reset_micro_step(self) -> None:
        """Clear per-micro-step records so ONE context object serves the whole
        run. torch.compile guards compiled MoE frames on the context's object
        identity: a fresh BalanceContext per micro-step forces a full Dynamo
        recompile each micro-step, and grad accumulation >= the recompile
        limit (8) aborts training ("Dynamo recompile limit exceeded")."""
        self.counts.clear()
        self.aux_values.clear()
        self._n_layers_seen = 0

    def record(self, layer_idx: int, counts: torch.Tensor, aux_value: float | None):
        # Activation checkpointing re-runs the forward; keep the first record per
        # layer so counts are not double-counted.
        if layer_idx in self.counts:
            return
        self.counts[layer_idx] = counts
        if aux_value is not None:
            self.aux_values[layer_idx] = aux_value
        self._n_layers_seen += 1

    def aux_loss_mean(self) -> float:
        if not self.aux_values:
            return 0.0
        return sum(self.aux_values.values()) / len(self.aux_values)


# Deliberately a module-level global, NOT threading.local().

# Non-reentrant activation checkpointing re-runs the block forward from an
# autograd worker thread (observed thread name "Dummy-1"). With thread-local
# storage that thread sees no context, so the aux path is skipped on recompute
# while it ran on the original forward -- the saved-tensor counts then differ and
# checkpointing aborts:

#     CheckpointError: A different number of tensors was saved during the
#     original forward and recomputation. forward: 107, recomputation: 103

# (Exactly 2 tensors per MoE layer, i.e. the aux subgraph.) The context must be
# visible from whichever thread runs the (re)computation, so a plain global is
# the correct storage here, not merely a simpler one.

# Safe because each rank is its own process (torchrun) and the training loop is
# sequential; concurrent forwards in one process would need pipeline parallelism,
# which this stack rejects up front.
_ACTIVE_CTX: "BalanceContext | None" = None


def current_context() -> BalanceContext | None:
    return _ACTIVE_CTX


class balance_context:
    """Context manager installing a :class:`BalanceContext` for one micro-step.

    Must stay installed across ``backward()``, not just the forward: AC recompute
    happens during backward and has to reproduce the same graph.
    """

    def __init__(self, ctx: BalanceContext | None):
        self.ctx = ctx
        self._prev = None

    def __enter__(self) -> BalanceContext | None:
        global _ACTIVE_CTX
        self._prev = _ACTIVE_CTX
        _ACTIVE_CTX = self.ctx
        return self.ctx

    def __exit__(self, *exc):
        global _ACTIVE_CTX
        _ACTIVE_CTX = self._prev
        return False


def compute_sequence_aux_loss(
    scores: torch.Tensor, top_k: int
) -> torch.Tensor:
    """L_seq = sum_i f_i * P_i for one sequence (DS-V3 eq. 17-20).

    ``scores``: (T, N_r) raw router affinities -- sigmoid/softmax output BEFORE
    the correction bias and BEFORE group-limited routing.

    Returns a scalar with grad flowing only through ``P_i``.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be (T, N_r), got {tuple(scores.shape)}")
    T, n_experts = scores.shape
    if T == 0:
        return scores.sum() * 0.0

    # f_i: unbiased top-K_r over ALL experts, detached (eq. 18).
    with torch.no_grad():
        unbiased_topk = torch.topk(scores, k=top_k, dim=-1, sorted=False)[1]
        f = torch.bincount(
            unbiased_topk.reshape(-1), minlength=n_experts
        ).to(scores.dtype) * (n_experts / (top_k * T))

    # P_i: mean over tokens of the full-N_r-normalized score (eq. 19-20).
    denom = scores.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    P = (scores / denom).mean(dim=0)
    return (f * P).sum()


def routing_counts(top_indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """n_j: executed-routing assignment counts per expert (detached)."""
    return torch.bincount(
        top_indices.detach().reshape(-1), minlength=num_experts
    ).float()


def maybe_apply_balance(
    block, out: torch.Tensor, scores: torch.Tensor, top_indices: torch.Tensor
) -> torch.Tensor:
    """Hook called from ``LingBotVideoSparseMoeBlock.forward``.

    Returns ``out`` unchanged (identity) when no context is installed -- the
    default -- so the model stays bit-identical. Otherwise records load counts
    and, when ``lambda_aux != 0``, injects the aux-loss gradient in-region.
    """
    ctx = current_context()
    if ctx is None:
        return out

    if ctx.aux_enabled:
        l_seq = compute_sequence_aux_loss(scores, block.router.top_k)
        out = _AddAuxLoss.apply(out, ctx.lambda_aux * l_seq)
    if torch.compiler.is_compiling():
        # Inside a compiled region only the pure-tensor gradient graft above
        # survives; everything below is Python bookkeeping that must not be
        # traced. Extracting the aux float materializes an unbacked scalar
        # whose node crosses graphs during the checkpoint HOP copy and
        # crashes Dynamo ("does not belong to this Graph"), and reading
        # _balance_layer_idx guards on a per-layer int, so every MoE block
        # would specialize its own graph and blow the recompile limit. The
        # aux GRADIENT is fully preserved; only the logging value is
        # unavailable, so ctx.aux_loss_mean() reads 0 for compiled steps.
        # Executed-route telemetry stays with BiasRouterLoadMonitor, which
        # is compile-aware.
        return out
    layer_idx = getattr(block, "_balance_layer_idx", id(block))
    aux_value = None
    if ctx.aux_enabled:
        aux_value = float(l_seq.detach())
    if ctx.collect_load:
        ctx.record(
            layer_idx, routing_counts(top_indices, block.num_experts), aux_value
        )
    elif aux_value is not None:
        ctx.record(layer_idx, None, aux_value)
    return out


# --------------------------------------------------------------------------
# Online bias correction (LingBot eq. 5-6 / DS-V3 sec. 2.1.2)
# --------------------------------------------------------------------------


@torch.no_grad()
def apply_bias_sign_update(
    transformer,
    counts: dict[int, torch.Tensor],
    eta: float,
    centering: bool = True,
) -> dict[str, float]:
    """b_j <- b_j - eta * sign(n_j - n_bar), then optionally mean-center.

    ``counts`` maps layer index -> per-expert load for THIS optimizer step
    (summed over the grad-accumulation window). Counts are all-reduced (SUM)
    first, because eq. (5) specifies loads "accumulated globally across ranks":
    without it every rank would drift on its own bias, and unlike gradients this
    buffer gets no FSDP reduction (it is a replicated buffer, not a parameter).

    The ledger is packed into ONE ``[n_layers, n_experts + 1]`` collective whose
    shape comes from the MODEL STRUCTURE, never from routed data, so every rank
    of a homogeneous model contributes an identically shaped tensor and the
    collective is always matched. The previous form ran one all_reduce per layer
    inside a loop that ``continue``d on a layer missing from ``counts``: a
    rank-local skip desynchronized the collective count and hung NCCL. The
    trailing column carries a presence flag so the invariant can be validated
    AFTER the collective, on reduced values -- a violation then raises the same
    error on every rank instead of deadlocking.

    This is the standalone form: it reduces the ledger itself, for callers that
    hold only rank-local counts. The trainer instead reduces once via
    ``router_bias.reduce_step_counts`` (its monitor already keeps a per-step
    ledger) and feeds the result to :func:`apply_bias_sign_update_global`, so the
    step-balance metrics and this update share a single collective rather than
    reducing the same counts twice.

    Runs at optimizer-step granularity and never touches autograd.
    """
    routers = _ordered_routers(transformer)
    if eta == 0.0 or not routers:
        return {
            "bias_update_norm": 0.0,
            "bias_abs_max": _bias_abs_max(transformer),
        }
    global_counts = reduce_layer_counts(transformer, counts)
    return apply_bias_sign_update_global(
        transformer, global_counts, eta=eta, centering=centering
    )


def reduce_layer_counts(transformer, counts: dict[int, torch.Tensor]) -> torch.Tensor:
    """Globally sum one optimizer step's per-layer routing ledger.

    Packs into ONE ``[n_layers, n_experts + 1]`` collective whose shape comes
    from the MODEL STRUCTURE, never from routed data, so every rank of a
    homogeneous model contributes an identically shaped tensor and the collective
    is always matched. The trailing column is a presence flag, validated AFTER
    the collective on reduced values -- a violated invariant then raises the same
    error on every rank instead of deadlocking NCCL.

    Returns the globally-summed ``[n_layers, n_experts]`` counts.
    """
    routers = _ordered_routers(transformer)
    if not routers:
        return torch.zeros(0, 0)
    n_layers = len(routers)
    n_experts = routers[0].e_score_correction_bias.numel()
    device = routers[0].e_score_correction_bias.device

    packed = torch.zeros(n_layers, n_experts + 1, device=device)
    for layer_idx, n_j in counts.items():
        if n_j is None or not 0 <= layer_idx < n_layers:
            continue
        packed[layer_idx, :n_experts] = n_j.detach().float().to(device)
        packed[layer_idx, n_experts] = 1.0
    if dist.is_initialized():
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    present = packed[:, n_experts]
    if float(present.min()) <= 0 or float(present.max()) != float(present.min()):
        raise RuntimeError(
            "router step ledger asymmetric (a layer contributed counts on zero "
            f"or an unequal number of ranks): present={present.tolist()}"
        )
    return packed[:, :n_experts]


@torch.no_grad()
def apply_bias_sign_update_global(
    transformer,
    global_counts: torch.Tensor,
    eta: float,
    centering: bool = True,
) -> dict[str, float]:
    """:func:`apply_bias_sign_update` on ALREADY globally-summed counts.

    ``global_counts`` is the ``[n_layers, n_experts]`` tensor from
    :func:`reduce_layer_counts` or ``router_bias.reduce_step_counts``; row i
    belongs to ``_ordered_routers()[i]``, so a layer can never receive another
    layer's counts. Every rank applies the identical delta to its replicated
    bias buffer.
    """
    routers = _ordered_routers(transformer)
    if eta == 0.0 or not routers or not global_counts.numel():
        return {
            "bias_update_norm": 0.0,
            "bias_abs_max": _bias_abs_max(transformer),
        }
    delta = eta * torch.sign(
        global_counts - global_counts.mean(dim=-1, keepdim=True)
    )
    total_delta = 0.0
    for router, layer_delta in zip(routers, delta.unbind(0)):
        bias = router.e_score_correction_bias
        bias.sub_(layer_delta.to(device=bias.device, dtype=bias.dtype))
        if centering:
            # Removes the uniform component, which cannot change any top-k
            # outcome, so |b| does not drift (LingBot eq. 6).
            bias.sub_(bias.mean())
        total_delta += float(layer_delta.abs().sum())
    return {
        "bias_update_norm": total_delta,
        "bias_abs_max": _bias_abs_max(transformer),
    }


def _bias_abs_max(transformer) -> float:
    m = 0.0
    for router in _ordered_routers(transformer):
        m = max(m, float(router.e_score_correction_bias.abs().max()))
    return m


def _ordered_routers(transformer):
    """Routers in block order; cached on the transformer.

    Ordering must match the ``_balance_layer_idx`` assigned by
    :func:`tag_router_layers`, so both derive from the same traversal.
    """
    cached = getattr(transformer, "_balance_routers", None)
    if cached is not None:
        return cached
    from lingbot_video.transformer_lingbot_video import LingBotVideoRouter

    routers = [m for m in transformer.modules() if isinstance(m, LingBotVideoRouter)]
    transformer._balance_routers = routers
    return routers


def tag_router_layers(transformer) -> int:
    """Assign each MoE block a stable ``_balance_layer_idx``.

    Uses the same ``modules()`` traversal order as :func:`_ordered_routers`, so
    ``counts[layer_idx]`` lines up with the router that produced it.
    """
    from lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock

    idx = 0
    for module in transformer.modules():
        if isinstance(module, LingBotVideoSparseMoeBlock):
            module._balance_layer_idx = idx
            idx += 1
    return idx


# --------------------------------------------------------------------------
# Per-sequence load monitoring
# --------------------------------------------------------------------------


def load_stats(counts: dict[int, torch.Tensor], num_experts: int, top_k: int) -> dict:
    """Load statistics for one micro-step (== one sequence at batch size 1).

    Reported per-sequence rather than accumulated across micro-steps: batch-level
    aggregation can hide intra-sequence collapse entirely (16 sequences each
    using a disjoint set of K experts aggregate to a perfectly uniform
    histogram), which is exactly the failure mode the sequence-wise aux loss
    exists to prevent. ``*_min`` over layers surfaces the worst layer before the
    mean moves.

    Scale notes, both consequences of top-k indices being distinct per token:
      * normalized entropy floors at log(top_k)/log(num_experts), not 0
        (0.4286 for 8/128) -- a reading of 0.5 is near-collapse, not healthy;
      * a single expert's share ceilings at 1/top_k (12.5% for top_k=8).
    """
    if not counts:
        return {}
    entropies, max_shares = [], []
    for layer_counts in counts.values():
        if layer_counts is None:
            continue
        total = layer_counts.sum().clamp(min=1)
        probs = layer_counts / total
        ent = -(probs * (probs + 1e-12).log()).sum() / math.log(len(probs))
        entropies.append(float(ent))
        max_shares.append(float(probs.max()))
    if not entropies:
        return {}
    return {
        "seq_load_entropy_mean": sum(entropies) / len(entropies),
        "seq_load_entropy_min": min(entropies),
        "seq_max_expert_share": max(max_shares),
        "seq_load_entropy_floor": math.log(top_k) / math.log(num_experts),
    }

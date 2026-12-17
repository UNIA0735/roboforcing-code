"""TileLang programs, launch geometry, and compiled-kernel cache for SM80.

The forward is two kernels: gather+W13+SwiGLU, then W2. The backward uses
grouped NN, grouped NN with fp32 token scatter, and two grouped TN programs.

Model shapes follow SonicMoE's implementation notation: T tokens, hidden size
H, expert intermediate size I, E experts, top-k K, and TK = T * K routes. T,
TK, and the route-tile map length are runtime symbols so one compiled kernel
serves every text length. Model dimensions and tuning parameters stay static.
Generic NN GEMM code uses N and K_gemm for its output and reduction dimensions.
The TN weight-gradient code uses M_gemm and N_gemm for its two output axes; its
runtime reduction dimension is the per-expert route count T_e. These suffixes
keep GEMM dimensions distinct from model top-k K and global route count TK.

Keep runtime annotation evaluation enabled in this file. TileLang reads the
TL.Tensor annotations inside each TL.prim_func while building a kernel;
postponed annotations would turn them into strings and make the builder reject
them.
"""

from typing import Any, Dict, Tuple

import torch

from .runtime import load_tilelang_dsl, load_validated_tilelang_runtime


_TILELANG_CACHE: Dict[Tuple, Any] = {}


# Loading the DSL stays inside each factory so importing standalone inference or
# the explicit grouped-mm training fallback never requires TileLang.
def _make_gather_w13_swiglu_program(
    H, I, E, BM, BN, BK, threads, stages
):
    """Build the fused gather, W13 projection, and SwiGLU program.

    tokens has shape [T, H], token_idx has shape [TK], and w13 has shape
    [E, 2I, H]. For each expert-major route, the program gathers one token,
    computes the fused W1/W3 projection h with shape [TK, 2I], then applies
    SwiGLU and writes a with shape [TK, I]. Both outputs are BF16 after FP32
    accumulation.

    tile_expert_idx, tile_route_start, and tile_valid_rows each have shape
    [route_tile_capacity]. They identify the expert, first route, and valid
    route count for every fixed launch-grid tile.
    """
    TL, make_swizzled_layout = load_tilelang_dsl()
    T = TL.dynamic("T")
    TK = TL.dynamic("TK")
    route_tile_capacity = TL.dynamic("route_tile_capacity")

    dt = "bfloat16"

    @TL.prim_func
    def gather_w13_swiglu(
        tokens: TL.Tensor((T, H), dt),
        token_idx: TL.Tensor((TK,), "int32"),
        w13: TL.Tensor((E, 2 * I, H), dt),
        tile_expert_idx: TL.Tensor((route_tile_capacity,), "int32"),
        tile_route_start: TL.Tensor((route_tile_capacity,), "int32"),
        tile_valid_rows: TL.Tensor((route_tile_capacity,), "int32"),
        a: TL.Tensor((TK, I), dt),
        h: TL.Tensor((TK, 2 * I), dt),
    ):
        with TL.Kernel(
            TL.ceildiv(I, BN), route_tile_capacity, threads=threads
        ) as (bx, by):
            A_s = TL.alloc_shared((BM, BK), dt)
            B1_s = TL.alloc_shared((BN, BK), dt)
            B3_s = TL.alloc_shared((BN, BK), dt)
            token_idx_s = TL.alloc_shared((BM,), "int32")
            C1 = TL.alloc_fragment((BM, BN), "float32")
            C3 = TL.alloc_fragment((BM, BN), "float32")
            TL.annotate_layout({
                A_s: make_swizzled_layout(A_s),
                B1_s: make_swizzled_layout(B1_s),
                B3_s: make_swizzled_layout(B3_s),
            })
            expert_idx = tile_expert_idx[by]
            route_start = tile_route_start[by]
            valid_rows = tile_valid_rows[by]
            for i in TL.Parallel(BM):
                token_idx_s[i] = TL.if_then_else(
                    i < valid_rows,
                    token_idx[route_start + i],
                    0,
                )
            TL.clear(C1)
            TL.clear(C3)
            for ko in TL.Pipelined(TL.ceildiv(H, BK), num_stages=stages):
                for i, j in TL.Parallel(BM, BK):
                    A_s[i, j] = tokens[token_idx_s[i], ko * BK + j]
                TL.copy(w13[expert_idx, bx * BN, ko * BK], B1_s)
                TL.copy(w13[expert_idx, I + bx * BN, ko * BK], B3_s)
                TL.gemm(A_s, B1_s, C1, transpose_B=True)
                TL.gemm(A_s, B3_s, C3, transpose_B=True)
            for i, j in TL.Parallel(BM, BN):
                if i < valid_rows:
                    h[route_start + i, bx * BN + j] = C1[i, j]
                    h[route_start + i, I + bx * BN + j] = C3[i, j]
                    a[route_start + i, bx * BN + j] = (
                        C1[i, j] / (1.0 + TL.exp(-C1[i, j]))
                    ) * C3[i, j]

    return gather_w13_swiglu


def _make_down_projection_program(
    H, I, E, BM, BN, BK, threads, stages
):
    """Compute y[route] = a[route] @ w2[expert(route)].T.

    a has shape [TK + BM, I] and is sorted by expert. It is over-allocated by
    one route tile so the A-loader needs no per-element bounds guard. A guarded
    load defeats vectorization and costs about 30% in the first benchmark
    round. w2 has
    shape [E, H, I], and y has shape [TK, H]. Stores are row-masked, so the
    padding rows never escape.
    """
    TL, make_swizzled_layout = load_tilelang_dsl()
    TK = TL.dynamic("TK")
    route_tile_capacity = TL.dynamic("route_tile_capacity")

    dt = "bfloat16"

    @TL.prim_func
    def down_projection(
        a: TL.Tensor((TK + BM, I), dt),
        w2: TL.Tensor((E, H, I), dt),
        tile_expert_idx: TL.Tensor((route_tile_capacity,), "int32"),
        tile_route_start: TL.Tensor((route_tile_capacity,), "int32"),
        tile_valid_rows: TL.Tensor((route_tile_capacity,), "int32"),
        y: TL.Tensor((TK, H), dt),
    ):
        with TL.Kernel(
            TL.ceildiv(H, BN), route_tile_capacity, threads=threads
        ) as (bx, by):
            A_s = TL.alloc_shared((BM, BK), dt)
            B_s = TL.alloc_shared((BN, BK), dt)
            C = TL.alloc_fragment((BM, BN), "float32")
            TL.annotate_layout({
                A_s: make_swizzled_layout(A_s),
                B_s: make_swizzled_layout(B_s),
            })
            expert_idx = tile_expert_idx[by]
            route_start = tile_route_start[by]
            valid_rows = tile_valid_rows[by]
            TL.clear(C)
            for ko in TL.Pipelined(TL.ceildiv(I, BK), num_stages=stages):
                for i, j in TL.Parallel(BM, BK):
                    A_s[i, j] = a[route_start + i, ko * BK + j]
                TL.copy(w2[expert_idx, bx * BN, ko * BK], B_s)
                TL.gemm(A_s, B_s, C, transpose_B=True)
            for i, j in TL.Parallel(BM, BN):
                if i < valid_rows:
                    y[route_start + i, bx * BN + j] = C[i, j]

    return down_projection


def _make_grouped_nn_program(
    N, K_gemm, E, BM, BN, BK, threads, stages
):
    """Compute y[route] = a[route] @ w[expert(route)] grouped by expert.

    N and K_gemm are the output and reduction dimensions of this generic GEMM;
    K_gemm is unrelated to the model's top-k K. a has shape [TK + BM, K_gemm],
    w has shape [E, K_gemm, N], and y has shape [TK, N].
    """
    TL, make_swizzled_layout = load_tilelang_dsl()
    TK = TL.dynamic("TK")
    route_tile_capacity = TL.dynamic("route_tile_capacity")

    dt = "bfloat16"

    @TL.prim_func
    def grouped_nn(
        a: TL.Tensor((TK + BM, K_gemm), dt),
        w: TL.Tensor((E, K_gemm, N), dt),
        tile_expert_idx: TL.Tensor((route_tile_capacity,), "int32"),
        tile_route_start: TL.Tensor((route_tile_capacity,), "int32"),
        tile_valid_rows: TL.Tensor((route_tile_capacity,), "int32"),
        y: TL.Tensor((TK, N), dt),
    ):
        with TL.Kernel(
            TL.ceildiv(N, BN), route_tile_capacity, threads=threads
        ) as (bx, by):
            A_s = TL.alloc_shared((BM, BK), dt)
            B_s = TL.alloc_shared((BK, BN), dt)
            C = TL.alloc_fragment((BM, BN), "float32")
            TL.annotate_layout({
                A_s: make_swizzled_layout(A_s),
                B_s: make_swizzled_layout(B_s),
            })
            expert_idx = tile_expert_idx[by]
            route_start = tile_route_start[by]
            valid_rows = tile_valid_rows[by]
            TL.clear(C)
            for ko in TL.Pipelined(TL.ceildiv(K_gemm, BK), num_stages=stages):
                for i, j in TL.Parallel(BM, BK):
                    A_s[i, j] = a[route_start + i, ko * BK + j]
                TL.copy(w[expert_idx, ko * BK, bx * BN], B_s)
                TL.gemm(A_s, B_s, C)
            for i, j in TL.Parallel(BM, BN):
                if i < valid_rows:
                    y[route_start + i, bx * BN + j] = C[i, j]

    return grouped_nn


def _make_dx_reduction_program(
    H, two_I, E, BM, BN, BK, threads, stages
):
    """Grouped NN GEMM with an FP32 token-gradient scatter epilogue.

    dh has shape [TK + BM, 2I], w13 has shape [E, 2I, H], token_idx has shape
    [TK], and dx_reduced has shape [T, H].
    """
    TL, make_swizzled_layout = load_tilelang_dsl()
    T = TL.dynamic("T")
    TK = TL.dynamic("TK")
    route_tile_capacity = TL.dynamic("route_tile_capacity")

    dt = "bfloat16"

    @TL.prim_func
    def dx_reduction(
        dh: TL.Tensor((TK + BM, two_I), dt),
        w13: TL.Tensor((E, two_I, H), dt),
        token_idx: TL.Tensor((TK,), "int32"),
        tile_expert_idx: TL.Tensor((route_tile_capacity,), "int32"),
        tile_route_start: TL.Tensor((route_tile_capacity,), "int32"),
        tile_valid_rows: TL.Tensor((route_tile_capacity,), "int32"),
        dx_reduced: TL.Tensor((T, H), "float32"),
    ):
        with TL.Kernel(
            TL.ceildiv(H, BN), route_tile_capacity, threads=threads
        ) as (bx, by):
            A_s = TL.alloc_shared((BM, BK), dt)
            B_s = TL.alloc_shared((BK, BN), dt)
            C = TL.alloc_fragment((BM, BN), "float32")
            TL.annotate_layout({
                A_s: make_swizzled_layout(A_s),
                B_s: make_swizzled_layout(B_s),
            })
            expert_idx = tile_expert_idx[by]
            route_start = tile_route_start[by]
            valid_rows = tile_valid_rows[by]
            TL.clear(C)
            for ko in TL.Pipelined(TL.ceildiv(two_I, BK), num_stages=stages):
                for i, j in TL.Parallel(BM, BK):
                    A_s[i, j] = dh[route_start + i, ko * BK + j]
                TL.copy(w13[expert_idx, ko * BK, bx * BN], B_s)
                TL.gemm(A_s, B_s, C)
            for i, j in TL.Parallel(BM, BN):
                if i < valid_rows:
                    TL.atomic_add(
                        dx_reduced[
                            token_idx[route_start + i], bx * BN + j
                        ],
                        C[i, j],
                    )

    return dx_reduction


def _make_grouped_tn_program(
    M_gemm,
    N_gemm,
    E,
    BMR,
    BN,
    BK,
    threads,
    stages,
    gather_a,
):
    """Compute dW[e] = b_e.T @ a_e using each expert's route count T_e.

    For this weight-gradient GEMM, M_gemm and N_gemm are the two output axes;
    the runtime reduction dimension is T_e. b has shape [TK, M_gemm], a has
    shape [source_rows, N_gemm], and dW has shape [E, M_gemm, N_gemm]. When
    gather_a is true, token_idx with shape [TK] gathers a from the original
    [T, N_gemm] token table. Otherwise a is already in expert-major route
    order [TK, N_gemm].
    """
    TL, _ = load_tilelang_dsl()
    TK = TL.dynamic("TK")
    source_rows = TL.dynamic("T") if gather_a else TK

    dt = "bfloat16"

    @TL.prim_func
    def grouped_tn(
        b: TL.Tensor((TK, M_gemm), dt),
        a: TL.Tensor((source_rows, N_gemm), dt),
        token_idx: TL.Tensor((TK,), "int32"),
        expert_frequency: TL.Tensor((E,), "int32"),
        expert_start_offsets: TL.Tensor((E,), "int32"),
        dw: TL.Tensor((E, M_gemm, N_gemm), dt),
    ):
        with TL.Kernel(
            TL.ceildiv(M_gemm, BN),
            TL.ceildiv(N_gemm, BK),
            E,
            threads=threads,
        ) as (bx, by, bz):
            # Separate tail buffers avoid a TileLang layout-inference reshape
            # conflict between multi-stage pipeline and non-pipeline use.
            B_s = TL.alloc_shared((BMR, BN), dt)
            A_s = TL.alloc_shared((BMR, BK), dt)
            B_t = TL.alloc_shared((BMR, BN), dt)
            A_t = TL.alloc_shared((BMR, BK), dt)
            C = TL.alloc_fragment((BN, BK), "float32")
            expert_start = expert_start_offsets[bz]
            expert_route_count = expert_frequency[bz]
            full_route_tiles = expert_route_count // BMR
            TL.clear(C)
            for mo in TL.Pipelined(full_route_tiles, num_stages=stages):
                for i, j in TL.Parallel(BMR, BN):
                    B_s[i, j] = b[
                        expert_start + mo * BMR + i,
                        bx * BN + j,
                    ]
                if gather_a:
                    for i, j in TL.Parallel(BMR, BK):
                        A_s[i, j] = a[
                            token_idx[expert_start + mo * BMR + i],
                            by * BK + j,
                        ]
                else:
                    for i, j in TL.Parallel(BMR, BK):
                        A_s[i, j] = a[
                            expert_start + mo * BMR + i,
                            by * BK + j,
                        ]
                TL.gemm(B_s, A_s, C, transpose_A=True)
            for i, j in TL.Parallel(BMR, BN):
                B_t[i, j] = TL.if_then_else(
                    full_route_tiles * BMR + i < expert_route_count,
                    b[
                        TL.min(
                            expert_start + full_route_tiles * BMR + i,
                            TK - 1,
                        ),
                        bx * BN + j,
                    ],
                    TL.cast(0, dt),
                )
            if gather_a:
                for i, j in TL.Parallel(BMR, BK):
                    A_t[i, j] = TL.if_then_else(
                        full_route_tiles * BMR + i < expert_route_count,
                        a[
                            token_idx[
                                TL.min(
                                    expert_start
                                    + full_route_tiles * BMR
                                    + i,
                                    TK - 1,
                                )
                            ],
                            by * BK + j,
                        ],
                        TL.cast(0, dt),
                    )
            else:
                for i, j in TL.Parallel(BMR, BK):
                    A_t[i, j] = TL.if_then_else(
                        full_route_tiles * BMR + i < expert_route_count,
                        a[
                            TL.min(
                                expert_start + full_route_tiles * BMR + i,
                                TK - 1,
                            ),
                            by * BK + j,
                        ],
                        TL.cast(0, dt),
                    )
            TL.gemm(B_t, A_t, C, transpose_A=True)
            for i, j in TL.Parallel(BN, BK):
                dw[bz, bx * BN + i, by * BK + j] = C[i, j]

    return grouped_tn


def max_expert_route_tile_capacity(
    TK: int,
    E: int,
    block_rows: int,
) -> int:
    """Return this invocation's route-tile capacity for the launch grid.

    If expert e owns T_e routes, it needs ceil(T_e / block_rows) route
    tiles. Across all experts, the complete tiles total at most
    TK // block_rows, and every expert can contribute at most one partially
    filled tail tile. Therefore TK // block_rows + E is already a safe upper
    bound.

    Keep one additional inactive slot as conservative launch-grid slack.
    build_tile_map sets every unused slot's row count to zero, so it cannot
    write output.
    """
    return TK // block_rows + E + 1


def build_tile_map(
    expert_frequency: torch.Tensor,
    block_rows: int,
    route_tile_capacity: int,
):
    """Build fixed-capacity metadata for expert-specific route tiles.

    expert_frequency has shape [E] and expert_frequency[e] is T_e. The three
    returned int32 tensors all have shape [route_tile_capacity]: expert id,
    first expert-major route, and valid route count for each tile. Unused
    capacity has a valid count of zero, so the fixed launch grid cannot write
    output for those slots.
    """
    E = expert_frequency.shape[0]
    device = expert_frequency.device
    expert_frequency = expert_frequency.to(torch.int64)
    tiles_per_expert = (expert_frequency + block_rows - 1) // block_rows
    expert_tile_end = torch.cumsum(tiles_per_expert, dim=0)
    expert_tile_start = expert_tile_end - tiles_per_expert
    expert_route_start = (
        torch.cumsum(expert_frequency, dim=0) - expert_frequency
    )

    tile_slots = torch.arange(
        route_tile_capacity,
        device=device,
        dtype=torch.int64,
    )
    tile_expert_idx = torch.bucketize(tile_slots, expert_tile_end, right=True)
    valid_tile = tile_expert_idx < E
    safe_expert_idx = tile_expert_idx.clamp(max=E - 1)
    expert_local_tile = tile_slots - expert_tile_start[safe_expert_idx]
    tile_route_start = (
        expert_route_start[safe_expert_idx] + expert_local_tile * block_rows
    )
    tile_valid_rows = (
        expert_frequency[safe_expert_idx] - expert_local_tile * block_rows
    ).clamp(
        min=0,
        max=block_rows,
    )
    tile_valid_rows = torch.where(
        valid_tile,
        tile_valid_rows,
        torch.zeros_like(tile_valid_rows),
    )
    tile_route_start = torch.where(
        valid_tile,
        tile_route_start,
        torch.zeros_like(tile_route_start),
    )
    tile_expert_idx = torch.where(
        valid_tile,
        safe_expert_idx,
        torch.zeros_like(safe_expert_idx),
    )
    return (
        tile_expert_idx.to(torch.int32).contiguous(),
        tile_route_start.to(torch.int32).contiguous(),
        tile_valid_rows.to(torch.int32).contiguous(),
    )


_DEFAULT_GATHER_W13_SWIGLU = dict(BM=64, BN=256, BK=64, threads=256, stages=2)
_DEFAULT_DOWN_PROJECTION = dict(BM=128, BN=256, BK=64, threads=256, stages=2)
_DEFAULT_NN = dict(BM=128, BN=256, BK=64, threads=256, stages=2)
_DEFAULT_TN = dict(BMR=64, BN=256, BK=128, threads=256, stages=2)


def _compiled(kind: str, key: Tuple, builder):
    full_key = (kind,) + key
    kernel = _TILELANG_CACHE.get(full_key)
    if kernel is None:
        tilelang = load_validated_tilelang_runtime()
        program = builder()
        # Do not let process-wide TileLang environment variables select a
        # different target or host ABI for this explicitly SM80-only backend.
        kernel = tilelang.compile(
            program,
            out_idx=None,
            target={"kind": "cuda", "arch": "sm_80"},
            execution_backend="tvm_ffi",
        )
        _TILELANG_CACHE[full_key] = kernel
    return kernel


def get_gather_w13_swiglu_kernel(H, I, E, TK, config=None):
    """Return the shape-polymorphic gather-W13-SwiGLU kernel and tile map size."""
    config = dict(_DEFAULT_GATHER_W13_SWIGLU, **(config or {}))
    route_tile_capacity = max_expert_route_tile_capacity(TK, E, config["BM"])
    key = (H, I, E) + tuple(sorted(config.items()))
    return (
        _compiled(
            "gather_w13_swiglu",
            key,
            lambda: _make_gather_w13_swiglu_program(
                H,
                I,
                E,
                config["BM"],
                config["BN"],
                config["BK"],
                config["threads"],
                config["stages"],
            ),
        ),
        config["BM"],
        route_tile_capacity,
    )


def get_down_projection_kernel(H, I, E, TK, config=None):
    """Return the shape-polymorphic W2 kernel and its runtime tile map size."""
    config = dict(_DEFAULT_DOWN_PROJECTION, **(config or {}))
    route_tile_capacity = max_expert_route_tile_capacity(TK, E, config["BM"])
    key = (H, I, E) + tuple(sorted(config.items()))
    return (
        _compiled(
            "down_projection",
            key,
            lambda: _make_down_projection_program(
                H,
                I,
                E,
                config["BM"],
                config["BN"],
                config["BK"],
                config["threads"],
                config["stages"],
            ),
        ),
        config["BM"],
        route_tile_capacity,
    )


def get_grouped_nn_kernel(N, K_gemm, E, TK, cfg=None):
    cfg = dict(_DEFAULT_NN, **(cfg or {}))
    route_tile_capacity = max_expert_route_tile_capacity(TK, E, cfg["BM"])
    key = (N, K_gemm, E) + tuple(sorted(cfg.items()))
    return (
        _compiled(
            "nn",
            key,
            lambda: _make_grouped_nn_program(
                N,
                K_gemm,
                E,
                cfg["BM"],
                cfg["BN"],
                cfg["BK"],
                cfg["threads"],
                cfg["stages"],
            ),
        ),
        cfg["BM"],
        route_tile_capacity,
    )


def get_dx_reduction_kernel(H, two_I, E, TK, cfg=None):
    cfg = dict(_DEFAULT_NN, **(cfg or {}))
    route_tile_capacity = max_expert_route_tile_capacity(TK, E, cfg["BM"])
    key = (H, two_I, E) + tuple(sorted(cfg.items()))
    return (
        _compiled(
            "dx_reduction",
            key,
            lambda: _make_dx_reduction_program(
                H,
                two_I,
                E,
                cfg["BM"],
                cfg["BN"],
                cfg["BK"],
                cfg["threads"],
                cfg["stages"],
            ),
        ),
        cfg["BM"],
        route_tile_capacity,
    )


def get_grouped_tn_kernel(
    M_gemm,
    N_gemm,
    E,
    gather_a,
    cfg=None,
):
    cfg = dict(_DEFAULT_TN, **(cfg or {}))
    key = (M_gemm, N_gemm, E, gather_a) + tuple(sorted(cfg.items()))
    return _compiled(
        "tn",
        key,
        lambda: _make_grouped_tn_program(
            M_gemm,
            N_gemm,
            E,
            cfg["BMR"],
            cfg["BN"],
            cfg["BK"],
            cfg["threads"],
            cfg["stages"],
            gather_a,
        ),
    )


__all__ = [
    "build_tile_map",
    "get_dx_reduction_kernel",
    "get_down_projection_kernel",
    "get_gather_w13_swiglu_kernel",
    "get_grouped_nn_kernel",
    "get_grouped_tn_kernel",
]

import math
import os
from typing import Optional, Tuple

import torch
from .retired_config import RETIRED_ACTION_DEFAULTS, validate_retired_actions
from .constants import VAE_SPATIAL_COMPRESSION, VAE_TEMPORAL_COMPRESSION
from .per_view_rope import reset_video_spatial_positions, resolve_per_view_layout, validate_per_view_layout
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models._modeling_parallel import ContextParallelInput, ContextParallelOutput
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin

from lingbot_video.domain_aware_linear import DomainAwareLinear
from lingbot_video.hand_point_inject import (
    HAND_INJECTOR_ATTR,
    HAND_POINT_INJECTORS,
    HandInjectCtx as _HandInjectCtx,
    HandPointInjector,
    get_hand_point_injector,
    hand_point_inject_modes,
    is_xattn_mode,
    overrides as _injector_overrides,
    register_hand_point_injector,
)
from lingbot_video.causal_layout import (
    CausalLayout,
    _runs as _runs_of,
    build_action_groups,
    build_attention_groups,
)

try:
    from flash_attn_interface import flash_attn_varlen_func as flash_attn_varlen_func_v3
except Exception:  # pragma: no cover - optional CUDA kernel.
    flash_attn_varlen_func_v3 = None

try:
    from .moe_pack_kernels import reorder_tokens_triton_pack
    from .moe_restore_kernels import restore_tokens_triton
    from .sglang_moe_shim import (
        LightSglangMoeRunnerConfig,
        LightSglangStandardTopKOutput,
        ensure_sglang_moe_ready,
        fp8_scale_from_amax,
        quantize_to_fp8_e4m3fn,
        sglang_fused_experts,
    )
except ImportError:  # pragma: no cover - allows direct file loading in diagnostics.
    from moe_pack_kernels import reorder_tokens_triton_pack
    from moe_restore_kernels import restore_tokens_triton
    from sglang_moe_shim import (
        LightSglangMoeRunnerConfig,
        LightSglangStandardTopKOutput,
        ensure_sglang_moe_ready,
        fp8_scale_from_amax,
        quantize_to_fp8_e4m3fn,
        sglang_fused_experts,
    )


LINGBOT_VIDEO_FP32_MODULES = (
    "time_embedder",
    "time_modulation",
    "scale_shift_table",
    "norm",
    "norm1",
    "norm2",
    "norm3",

    "norm4",
    "norm_q",
    "norm_k",
    "norm_post_attn",
    "norm_post_ffn",
    "norm_out",
    "norm_out_modulation",
    "router",
)


def should_keep_in_fp32(name: str) -> bool:
    return any(module_name in name.split(".") for module_name in LINGBOT_VIDEO_FP32_MODULES)


def _moe_expert_backend() -> str:
    return os.environ.get("LINGBOT_MOE_EXPERT_BACKEND", "grouped_mm").lower().strip()


def _moe_pad_backend() -> str:
    return os.environ.get("LINGBOT_MOE_PAD_BACKEND", "loop").lower().strip()


def _moe_reorder_backend() -> str:
    # Evaluation/benchmark override. Training forwards pass "sort" directly.
    return os.environ.get("LINGBOT_MOE_REORDER_BACKEND", "sort").lower().strip()


def _moe_restore_backend() -> str:
    # Evaluation/benchmark override. Training forwards pass "scatter" directly.
    return os.environ.get("LINGBOT_MOE_RESTORE_BACKEND", "scatter").lower().strip()


def _all_to_all_split_cat(
    local_input: torch.Tensor,
    scatter_dim: int,
    gather_dim: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    world_size = dist.get_world_size(group)
    input_list = [
        tensor.contiguous()
        for tensor in torch.tensor_split(local_input, world_size, scatter_dim)
    ]
    output_list = [torch.empty_like(input_list[0]) for _ in range(world_size)]
    dist.all_to_all(output_list, input_list, group=group)
    return torch.cat(output_list, dim=gather_dim).contiguous()


class LingBotVideoRMSNorm(nn.Module):
    """RMSNorm with fp32 accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply complex RoPE to `(B, S, H, D)` attention tensors."""
    with torch.amp.autocast("cuda", enabled=False):
        x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        out = torch.view_as_real(x_c * freqs_cis.unsqueeze(2)).flatten(3)
        return out.type_as(x)


def apply_prope_projmat(mats: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Rotate `(B, S, H, D)` attention tensors by per-token 4x4 PRoPE matrices.

    ``mats`` is `(B, S, 4, 4)`; head_dim is consumed as D//4 four-vectors that
    ALL receive the token's matrix (the mosaic "full" tiling). One einsum in
    the native layout -- no transpose, no data-dependent branch -- so the call
    stays fullgraph-compilable inside the attention block.
    """
    B, S, H, D = x.shape
    if D % 4 != 0:
        raise ValueError(f"PRoPE requires head_dim divisible by 4, got {D}")
    out = torch.einsum("bsij,bshpj->bshpi", mats, x.reshape(B, S, H, D // 4, 4))
    return out.reshape(B, S, H, D)


GROUPED_PROPE_QKVO = True


def apply_grouped_prope_projmat(mats: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply four subcell matrices to four equal feature groups of each head.

    ``mats`` is (B, S, 4, 4, 4), with subcells ordered top-left,
    top-right, bottom-left, bottom-right. This is a new positional convention;
    the patch embedding has already mixed its four input cells.
    """
    B, S, H, D = x.shape
    if D % 16 != 0:
        raise ValueError(f"grouped PRoPE requires head_dim divisible by 16, got {D}")
    out = torch.einsum(
        "bsgij,bshgpj->bshgpi", mats, x.reshape(B, S, H, 4, D // 16, 4)
    )
    return out.reshape(B, S, H, D)


class LingBotVideoRotaryEmbedding(nn.Module):
    """Complex64 RoPE table indexed by position ids."""

    def __init__(self, axes_dims: Tuple[int, ...], axes_lens: Tuple[int, ...], theta: float):
        super().__init__()
        self.axes_dims = tuple(axes_dims)
        self.axes_lens = list(axes_lens)
        self.theta = theta
        self.freqs_cis = None

    @staticmethod
    def precompute_freqs_cis(dim: Tuple[int, ...], end: Tuple[int, ...], theta: float):
        freqs_cis = []
        for d, e in zip(dim, end):
            freqs = 1.0 / (
                theta ** (torch.arange(0, d, 2, dtype=torch.float64, device="cpu") / d)
            )
            timestep = torch.arange(e, device=freqs.device, dtype=torch.float64)
            freqs = torch.outer(timestep, freqs).float()
            freqs_cis.append(torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64))
        return freqs_cis

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        # position_ids: (S, 3) int → (S, head_dim/2) complex64
        if position_ids.is_floating_point():
            # Real-time positions (fractional allowed, e.g. t = 6 x seconds):
            # rotate directly with the same float64 math as the table build,
            # so integer-valued inputs reproduce table entries bit-for-bit on
            # matching hardware (CPU-verified; CUDA libm may differ by ~1 ULP
            # from the CPU-built table — numerically inconsequential).
            device = position_ids.device
            parts = []
            for i, d in enumerate(self.axes_dims):
                inv = 1.0 / (
                    self.theta
                    ** (torch.arange(0, d, 2, dtype=torch.float64, device=device) / d)
                )
                fr = torch.outer(position_ids[:, i].to(torch.float64), inv).float()
                parts.append(torch.polar(torch.ones_like(fr), fr).to(torch.complex64))
            return torch.cat(parts, dim=-1)
        device = position_ids.device
        max_vals = position_ids.max(dim=0).values.tolist()
        needs_rebuild = self.freqs_cis is None or any(m >= l for m, l in zip(max_vals, self.axes_lens))
        if needs_rebuild:
            for i in range(len(self.axes_lens)):
                if max_vals[i] >= self.axes_lens[i]:
                    self.axes_lens[i] = int(max_vals[i] * 1.5) + 1
            self.freqs_cis = self.precompute_freqs_cis(
                self.axes_dims, tuple(self.axes_lens), theta=self.theta
            )
            self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]
        elif self.freqs_cis[0].device != device:
            self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]

        return torch.cat([self.freqs_cis[i][position_ids[:, i]] for i in range(len(self.axes_dims))], dim=-1)


def make_joint_position_ids(
    text_len: int, grid_t: int, grid_h: int, grid_w: int, device: torch.device,
    video_time_indices: Optional[torch.Tensor] = None,
    action_segment_len: int = 0,
    action_time_indices: Optional[torch.Tensor] = None,
    video_rope_layout: Optional[str] = None,
) -> torch.Tensor:
    """"""
    if video_time_indices is not None:
        if video_time_indices.numel() != grid_t:
            raise ValueError(
                f"video_time_indices has {video_time_indices.numel()} entries, expected {grid_t}"
            )
        tt = video_time_indices.to(device=device)
        tt = tt.to(torch.float32) if tt.is_floating_point() else tt.to(torch.int32)
    else:
        tt = torch.arange(grid_t, device=device, dtype=torch.int32) + (text_len + 1)
    hh = torch.arange(grid_h, device=device, dtype=tt.dtype)
    ww = torch.arange(grid_w, device=device, dtype=tt.dtype)
    grid = torch.stack(torch.meshgrid(tt, hh, ww, indexing="ij"), dim=-1).flatten(0, 2)
    if video_rope_layout:
        grid = reset_video_spatial_positions(grid, grid_t, grid_h, grid_w, video_rope_layout)
    text_t = torch.arange(text_len, device=device, dtype=tt.dtype) + 1
    text_pos = torch.stack(
        [text_t, torch.zeros_like(text_t), torch.zeros_like(text_t)], dim=-1
    )
    if action_segment_len > 0:
        if action_time_indices is not None:


            at = torch.as_tensor(action_time_indices, device=device)
            if at.numel() != action_segment_len:
                raise ValueError(
                    f"action_time_indices has {at.numel()} entries, expected "
                    f"{action_segment_len}"
                )
            at = at.to(torch.float32) + float(text_len + 1)
            seg_pos = torch.stack(
                [at, torch.zeros_like(at), torch.zeros_like(at)], dim=-1
            ).to(grid.dtype if grid.is_floating_point() else torch.float32)
            if not grid.is_floating_point():
                grid = grid.to(torch.float32)
                text_pos = text_pos.to(torch.float32)
            return torch.cat([grid, seg_pos, text_pos], dim=0)

        if action_segment_len != grid_t:
            raise ValueError(
                f"action_segment_len {action_segment_len} must equal grid_t "
                f"{grid_t} when action_time_indices is not given (one action "
                "token per latent frame); pass action_time_indices for the "
                "frame-rate layout"
            )
        seg_pos = torch.stack(
            [tt, torch.zeros_like(tt), torch.zeros_like(tt)],
            dim=-1,
        )
        return torch.cat([grid, seg_pos, text_pos], dim=0)  # (Nx + gt + L, 3)
    return torch.cat([grid, text_pos], dim=0)  # (Nx + L, 3)


def _cat_interleave(
    a: torch.Tensor,
    len_a: list[int],
    b: torch.Tensor,
    len_b: list[int],
) -> torch.Tensor:
    a_split = torch.split(a, len_a, dim=1)
    b_split = torch.split(b, len_b, dim=1)
    blocks: list[torch.Tensor] = []
    for x_part, text_part in zip(a_split, b_split):
        blocks.extend([x_part, text_part])
    return torch.cat(blocks, dim=1)


class LingBotVideoTextEmbedder(nn.Module):
    """Matches CondProjection: RMSNorm(text_dim, eps=1e-6 fixed) -> Linear-SiLU-Linear."""

    def __init__(self, text_dim: int, hidden_size: int):
        super().__init__()
        self.norm = LingBotVideoRMSNorm(text_dim, eps=1e-6)
        self.linear_1 = nn.Linear(text_dim, hidden_size, bias=True)
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.linear_2(F.silu(self.linear_1(x)))


class _ReadOnlyKV:
    """"""

    __slots__ = ("k", "v", "text_k", "text_v", "groups")

    def __init__(self, k, v, text_k, text_v, groups):
        self.k, self.v, self.text_k, self.text_v = k, v, text_k, text_v
        self.groups = tuple((int(a), int(b), int(c)) for a, b, c in groups)

    def __getitem__(self, key):
        if key not in self.__slots__:
            raise KeyError(key)
        return getattr(self, key)


class LingBotVideoAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, norm_eps, qkv_bias, out_bias):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.to_q = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_k = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_v = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.norm_q = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.norm_k = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.to_out = nn.Linear(hidden_size, hidden_size, bias=out_bias)

    def forward(
        self,
        x,
        rotary_emb,
        attention_mask=None,
        packed_indices: Optional[dict[str, torch.Tensor]] = None,
        parallel_config=None,
        prope_mats: Optional[torch.Tensor] = None,
        attn_groups=None,
        kv_cache: Optional[dict] = None,
        current_start: int = 0,
        kv_text_len: int = 0,
        kv_batch=None,
    ):
        # Entry-time None check only; the applies below are branch-free. The
        # matrices arrive fp32 from the trainer and are cast once to the bulk
        # compute dtype (same convention as the block's bulk_dtype).
        use_prope = prope_mats is not None
        grouped_prope = use_prope and prope_mats.ndim == 6
        if use_prope:
            prope_mats = prope_mats.to(self.to_q.weight.dtype)
        B, S, _ = x.shape
        if os.environ.get("LINGBOT_FUSED_QKV_LINEAR") == "1":
            weight = torch.cat(
                (self.to_q.weight, self.to_k.weight, self.to_v.weight),
                dim=0,
            )
            bias = None
            if self.to_q.bias is not None:
                bias = torch.cat(
                    (self.to_q.bias, self.to_k.bias, self.to_v.bias),
                    dim=0,
                )
            qkv = F.linear(x, weight, bias)
            q, k, v = qkv.view(B, S, 3, self.num_heads, self.head_dim).unbind(2)
        else:
            q = self.to_q(x).unflatten(2, (self.num_heads, self.head_dim))
            k = self.to_k(x).unflatten(2, (self.num_heads, self.head_dim))
            v = self.to_v(x).unflatten(2, (self.num_heads, self.head_dim))
        q = apply_rotary_emb(self.norm_q(q), rotary_emb)
        k = apply_rotary_emb(self.norm_k(k), rotary_emb)
        if grouped_prope:


            q = apply_grouped_prope_projmat(prope_mats[:, :, :, 1], q)
            k = apply_grouped_prope_projmat(prope_mats[:, :, :, 2], k)
            if GROUPED_PROPE_QKVO:
                v = apply_grouped_prope_projmat(prope_mats[:, :, :, 2], v)
        elif use_prope:
            # PRoPE conjugation: P^T on Q, P^{-1} on K and V (dim2 order of
            # prope_mats is stack(P, P^T, P^{-1})); P closes it on the output.
            q = apply_prope_projmat(prope_mats[:, :, 1], q)
            k = apply_prope_projmat(prope_mats[:, :, 2], k)
            v = apply_prope_projmat(prope_mats[:, :, 2], v)
        # dispatch_attention_fn expects (B, S, H, D) in and out (same as the diffusers Wan processor)
        if kv_batch is not None:


            if (kv_cache is not None or attn_groups is not None or packed_indices is not None
                    or attention_mask is not None or parallel_config is not None):
                raise ValueError("kv_batch 不与 kv_cache/attn_groups/packed/padding/context parallel 同用")
            out = self._kv_batch_attention(q, k, v, kv_batch)
        elif kv_cache is not None:


            if (attn_groups is not None or packed_indices is not None
                    or attention_mask is not None or parallel_config is not None):
                raise ValueError("kv_cache 不与 attn_groups/packed/padding/context parallel 同用")
            out = self._kv_cache_attention(q, k, v, kv_cache, current_start, kv_text_len)
        elif attn_groups is not None:


            if packed_indices is not None or attention_mask is not None or parallel_config is not None:
                raise ValueError("attn_groups 不支持 packed/padding/context parallel")
            outs = []
            last = len(attn_groups) - 1
            for gi, (q0, q1, kranges) in enumerate(attn_groups):
                if len(kranges) == 1:
                    k0, k1 = kranges[0]
                    kk, vv = k[:, k0:k1], v[:, k0:k1]
                else:
                    kk = torch.cat([k[:, a:b] for a, b in kranges], dim=1)
                    vv = torch.cat([v[:, a:b] for a, b in kranges], dim=1)
                if gi == last:


                    ct = torch.promote_types(q.dtype, torch.float32)
                    qt = q[:, q0:q1].transpose(1, 2).to(ct)
                    kt = kk.transpose(1, 2).to(ct)
                    vt = vv.transpose(1, 2).to(ct)
                    w = torch.softmax(qt @ kt.transpose(-1, -2) * (self.head_dim ** -0.5), dim=-1)
                    outs.append((w @ vt).transpose(1, 2).to(q.dtype))
                else:
                    outs.append(dispatch_attention_fn(q[:, q0:q1], kk, vv, attn_mask=None))
            out = torch.cat(outs, dim=1)
        elif packed_indices is None:
            out = dispatch_attention_fn(
                q,
                k,
                v,
                attn_mask=attention_mask,
                parallel_config=parallel_config,
            )
        else:
            if flash_attn_varlen_func_v3 is None:
                raise RuntimeError("flash_attn_interface.flash_attn_varlen_func is required.")
            if parallel_config is None:
                result = flash_attn_varlen_func_v3(
                    q=q.reshape(-1, self.num_heads, self.head_dim),
                    k=k.reshape(-1, self.num_heads, self.head_dim),
                    v=v.reshape(-1, self.num_heads, self.head_dim),
                    cu_seqlens_q=packed_indices["cu_seqlens_kv"],
                    cu_seqlens_k=packed_indices["cu_seqlens_kv"],
                    max_seqlen_q=packed_indices["max_seqlen_in_batch_kv"],
                    max_seqlen_k=packed_indices["max_seqlen_in_batch_kv"],
                    causal=False,
                )
                out = result[0] if isinstance(result, tuple) else result
                out = out.reshape(B, S, self.num_heads, self.head_dim)
            else:
                group = parallel_config.context_parallel_config._ulysses_mesh.get_group()
                world_size = dist.get_world_size(group)
                local_heads = self.num_heads // world_size
                q_global = _all_to_all_split_cat(
                    q.reshape(B, S, self.num_heads * self.head_dim),
                    scatter_dim=2,
                    gather_dim=1,
                    group=group,
                ).view(B, S * world_size, local_heads, self.head_dim)
                k_global = _all_to_all_split_cat(
                    k.reshape(B, S, self.num_heads * self.head_dim),
                    scatter_dim=2,
                    gather_dim=1,
                    group=group,
                ).view(B, S * world_size, local_heads, self.head_dim)
                v_global = _all_to_all_split_cat(
                    v.reshape(B, S, self.num_heads * self.head_dim),
                    scatter_dim=2,
                    gather_dim=1,
                    group=group,
                ).view(B, S * world_size, local_heads, self.head_dim)
                q_flat = q_global.reshape(-1, local_heads, self.head_dim)
                k_flat = k_global.reshape(-1, local_heads, self.head_dim)
                v_flat = v_global.reshape(-1, local_heads, self.head_dim)
                result = flash_attn_varlen_func_v3(
                    q=q_flat,
                    k=k_flat,
                    v=v_flat,
                    cu_seqlens_q=packed_indices["cu_seqlens_kv"],
                    cu_seqlens_k=packed_indices["cu_seqlens_kv"],
                    max_seqlen_q=packed_indices["max_seqlen_in_batch_kv"],
                    max_seqlen_k=packed_indices["max_seqlen_in_batch_kv"],
                    causal=False,
                )
                out_global = result[0] if isinstance(result, tuple) else result
                out_global = out_global.reshape(B, S * world_size, local_heads * self.head_dim)
                out = _all_to_all_split_cat(
                    out_global,
                    scatter_dim=1,
                    gather_dim=2,
                    group=group,
                ).view(B, S, self.num_heads, self.head_dim)
        if use_prope and not grouped_prope:
            out = apply_prope_projmat(prope_mats[:, :, 0], out)
        elif grouped_prope and GROUPED_PROPE_QKVO:
            out = apply_grouped_prope_projmat(prope_mats[:, :, :, 0], out)
        return self.to_out(out.flatten(2, 3).type_as(x))

    def _kv_cache_attention(self, q, k, v, kv_cache, current_start, kv_text_len):
        """"""
        S = q.shape[1]
        n_text = int(kv_text_len)
        num_new_tokens = S - n_text
        if num_new_tokens <= 0:
            raise ValueError(f"KV 缓存前向要至少 1 个视频 token，收到 S={S} 文本={n_text}")
        if kv_cache["k"].dtype != k.dtype or kv_cache["v"].dtype != v.dtype:

            raise TypeError(
                f"KV 缓存 dtype {kv_cache['k'].dtype} 与本层 K/V dtype {k.dtype} 不一致")
        current_end = int(current_start) + num_new_tokens
        kv_cache_size = kv_cache["k"].shape[1]
        global_end = int(kv_cache["global_end_index"].item())
        local_end = int(kv_cache["local_end_index"].item())
        local_end_index = local_end + current_end - global_end
        local_start_index = local_end_index - num_new_tokens
        if local_start_index < 0 or local_end_index > kv_cache_size:
            raise ValueError(
                f"KV 缓存越界：写入 [{local_start_index}, {local_end_index})，容量 {kv_cache_size}")
        kv_cache["k"][:, local_start_index:local_end_index] = k[:, :num_new_tokens]
        kv_cache["v"][:, local_start_index:local_end_index] = v[:, :num_new_tokens]
        if n_text:
            if kv_cache["text_is_init"]:
                raise RuntimeError("文本 K/V 已在缓存里，不能再预填充一次")
            if tuple(kv_cache["text_k"].shape) != tuple(k[:, num_new_tokens:].shape):
                raise ValueError(
                    f"文本缓存形状 {tuple(kv_cache['text_k'].shape)} 与本次文本 K "
                    f"{tuple(k[:, num_new_tokens:].shape)} 不一致")
            kv_cache["text_k"].copy_(k[:, num_new_tokens:])
            kv_cache["text_v"].copy_(v[:, num_new_tokens:])
            kv_cache["text_is_init"] = True
        elif not kv_cache["text_is_init"]:
            raise RuntimeError("文本 K/V 还没进缓存：第一次前向必须是锚帧加文本的预填充")
        kk = torch.cat([kv_cache["k"][:, :local_end_index], kv_cache["text_k"]], dim=1)
        vv = torch.cat([kv_cache["v"][:, :local_end_index], kv_cache["text_v"]], dim=1)
        outs = [dispatch_attention_fn(q[:, :num_new_tokens], kk, vv, attn_mask=None)]
        if n_text:

            ct = torch.promote_types(q.dtype, torch.float32)
            qt = q[:, num_new_tokens:].transpose(1, 2).to(ct)
            kt = kk.transpose(1, 2).to(ct)
            vt = vv.transpose(1, 2).to(ct)
            w = torch.softmax(qt @ kt.transpose(-1, -2) * (self.head_dim ** -0.5), dim=-1)
            outs.append((w @ vt).transpose(1, 2).to(q.dtype))
        kv_cache["global_end_index"].fill_(current_end)
        kv_cache["local_end_index"].fill_(local_end_index)
        return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]

    def _kv_batch_attention(self, q, k, v, kv_batch):
        """"""
        ck, cv = kv_batch["k"], kv_batch["v"]
        tk, tv = kv_batch["text_k"], kv_batch["text_v"]
        for name, t in (("k", ck), ("v", cv), ("text_k", tk), ("text_v", tv)):
            if t.dtype != k.dtype:
                raise TypeError(
                    f"kv_batch 的 {name} dtype {t.dtype} 与本层 K/V dtype {k.dtype} 不一致")
        outs = []
        pos = 0
        for q0, q1, ce in kv_batch["groups"]:
            q0, q1, ce = int(q0), int(q1), int(ce)
            if q0 != pos or q1 <= q0 or ce < 0 or ce > ck.shape[1]:
                raise ValueError(f"kv_batch 分组 {kv_batch['groups']} 没有首尾相接或越界")
            pos = q1
            kk = torch.cat([ck[:, :ce], k[:, q0:q1], tk], dim=1)
            vv = torch.cat([cv[:, :ce], v[:, q0:q1], tv], dim=1)
            outs.append(dispatch_attention_fn(q[:, q0:q1], kk, vv, attn_mask=None))
        if pos != q.shape[1]:
            raise ValueError(f"kv_batch 分组覆盖到 {pos}，序列长 {q.shape[1]}")
        return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]


class LingBotVideoActionCrossAttention(nn.Module):
    """"""

    def __init__(self, hidden_size, num_heads, norm_eps, qkv_bias, out_bias):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.to_q = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_k = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_v = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.norm_q = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.norm_k = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.to_out = nn.Linear(hidden_size, hidden_size, bias=out_bias)

    def forward(self, x, ctx, q_rotary=None, k_rotary=None, groups=None,
                crossattn_cache=None):
        """"""
        B, S, _ = x.shape
        q = self.to_q(x).unflatten(2, (self.num_heads, self.head_dim))
        if crossattn_cache is not None and crossattn_cache["is_init"]:
            k, v = crossattn_cache["k"], crossattn_cache["v"]
            q = self.norm_q(q)
            if q_rotary is not None:
                q = apply_rotary_emb(q, q_rotary)
        else:
            k = self.to_k(ctx).unflatten(2, (self.num_heads, self.head_dim))
            v = self.to_v(ctx).unflatten(2, (self.num_heads, self.head_dim))
            q = self.norm_q(q)
            k = self.norm_k(k)
            if q_rotary is not None:
                q = apply_rotary_emb(q, q_rotary)
                k = apply_rotary_emb(k, k_rotary)
            if crossattn_cache is not None:
                crossattn_cache["k"] = k
                crossattn_cache["v"] = v
                crossattn_cache["is_init"] = True
        if groups is not None:
            out = torch.cat([
                dispatch_attention_fn(q[:, q0:q1], k[:, :n], v[:, :n], attn_mask=None)
                if n > 0 else q.new_zeros(B, q1 - q0, self.num_heads, self.head_dim)
                for q0, q1, n in groups
            ], dim=1)
        else:
            out = dispatch_attention_fn(q, k, v, attn_mask=None)
        return self.to_out(out.flatten(2, 3).type_as(x))


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------


HAND_POINT_INJECT_MODES = ("none", "xattn_rope3d", "xattn_time_only")


HAND_POINT_JOINTS = 21
HAND_POINT_SIDES = 2


HAND_POINT_IN_FRAME = 0
HAND_POINT_OUT_OF_FRAME = 1
HAND_POINT_ABSENT = 2
HAND_POINT_UNPROJECTABLE = 3

HAND_POINT_STATE_CLASSES = 3


HAND_POINT_SCALARS = 8
HAND_POINT_DISP_FRAMES = 3
HAND_POINT_FOURIER_BANDS = 8


def hand_point_feature_dim(fourier_bands: int = HAND_POINT_FOURIER_BANDS) -> int:
    """"""
    return HAND_POINT_SCALARS * (1 + 2 * int(fourier_bands)) + HAND_POINT_DISP_FRAMES


def hand_point_token_layout(
    uv: torch.Tensor,
    state: torch.Tensor,
    pane_xywh,
    *,
    latent_frames: int,
    grid_hw,
    token_px: int,
    video_time: torch.Tensor,
    mode: str,
):
    """"""
    if mode not in ("xattn_rope3d", "xattn_time_only"):
        raise ValueError(f"hand point mode must be xattn_rope3d|xattn_time_only, got {mode!r}")
    G = int(latent_frames)
    gh, gw = (int(grid_hw[0]), int(grid_hw[1]))
    J = HAND_POINT_JOINTS
    if uv.ndim != 5 or tuple(uv.shape[2:]) != (HAND_POINT_SIDES, J, 2):
        raise ValueError(f"hand_points_uv must be (B,T,2,{J},2), got {tuple(uv.shape)}")
    if tuple(state.shape) != tuple(uv.shape[:4]):
        raise ValueError(
            f"hand_points_state {tuple(state.shape)} does not match uv {tuple(uv.shape)}")
    T = int(uv.shape[1])
    if T != (G - 1) * VAE_TEMPORAL_COMPRESSION + 1:
        raise ValueError(
            f"hand points cover {T} frames, expected {(G - 1) * VAE_TEMPORAL_COMPRESSION + 1} "
            f"for {G} latent frames")
    if not bool(torch.isfinite(uv).all()):
        raise ValueError("hand_points_uv must be finite (absent points use 0 placeholders)")
    known = ((state == HAND_POINT_IN_FRAME) | (state == HAND_POINT_OUT_OF_FRAME)
             | (state == HAND_POINT_ABSENT) | (state == HAND_POINT_UNPROJECTABLE))
    if not bool(known.all()):
        raise ValueError("hand_points_state carries an unknown state code")
    x0, y0, pw, ph = (int(v) for v in pane_xywh)
    if pw <= 0 or ph <= 0 or x0 < 0 or y0 < 0:
        raise ValueError(f"hand point pane must be a positive rectangle, got {pane_xywh}")
    if x0 + pw > gw * token_px or y0 + ph > gh * token_px:
        raise ValueError(
            f"hand point pane {pane_xywh} leaves the {gw * token_px}x{gh * token_px} canvas")
    vt = torch.as_tensor(video_time).reshape(-1)
    if vt.numel() != G:
        raise ValueError(f"video_time has {vt.numel()} entries, expected {G}")

    device = uv.device
    B = int(uv.shape[0])
    last = torch.arange(G, device=device) * VAE_TEMPORAL_COMPRESSION
    uv_last = uv[:, last].to(torch.float64)                    # (B, G, 2, J, 2)
    st_last = state[:, last]
    in_frame = st_last == HAND_POINT_IN_FRAME
    out_frame = st_last == HAND_POINT_OUT_OF_FRAME
    present = in_frame | out_frame
    wh = torch.tensor([float(pw), float(ph)], dtype=torch.float64, device=device)
    coords = torch.where(present[..., None], uv_last / wh, torch.zeros_like(uv_last))
    disps, valids = [], []
    for j in range(HAND_POINT_DISP_FRAMES):
        frame = (last - HAND_POINT_DISP_FRAMES + j).clamp(min=0)
        uv_f = uv[:, frame].to(torch.float64)
        st_f = state[:, frame]
        ok = (present & ((st_f == HAND_POINT_IN_FRAME) | (st_f == HAND_POINT_OUT_OF_FRAME))
              & (last > 0)[None, :, None, None])
        disps.append(torch.where(ok[..., None], (uv_f - uv_last) / wh,
                                 torch.zeros_like(uv_last)))
        valids.append(ok)
    scalars = torch.cat([coords] + disps, dim=-1).to(torch.float32)
    disp_valid = torch.stack(valids, dim=-1)
    state_class = torch.full_like(st_last, 2, dtype=torch.long)
    state_class = torch.where(in_frame, torch.zeros_like(state_class), state_class)
    state_class = torch.where(out_frame, torch.ones_like(state_class), state_class)

    if B != 1:
        raise ValueError("hand point keys are built per sample; batch size must be 1")
    half = float(token_px) / 2.0
    if mode == "xattn_rope3d":
        px = uv_last[..., 0] + float(x0)
        py = uv_last[..., 1] + float(y0)
        px_in = px.clamp(float(x0), float(x0 + pw))
        py_in = py.clamp(float(y0), float(y0 + ph))
        px_out = px.clamp(float(x0) + half, float(x0 + pw) - half)
        py_out = py.clamp(float(y0) + half, float(y0 + ph) - half)
        px = torch.where(in_frame, px_in, torch.where(out_frame, px_out,
                                                      torch.full_like(px, float(x0) + half)))
        py = torch.where(in_frame, py_in, torch.where(out_frame, py_out,
                                                      torch.full_like(py, float(y0) + half)))
        rows = ((py - half) / float(token_px)).to(torch.float32)[0]   # (G, 2, J)
        cols = ((px - half) / float(token_px)).to(torch.float32)[0]
    else:
        rows = torch.zeros((G, HAND_POINT_SIDES, J), dtype=torch.float32, device=device)
        cols = torch.zeros_like(rows)
    times = vt.to(device=device, dtype=torch.float32)
    t_pts = times[:, None, None].expand(G, HAND_POINT_SIDES, J)
    pts = torch.stack([t_pts, rows, cols], dim=-1).reshape(G * HAND_POINT_SIDES * J, 3)
    null = torch.stack([times, torch.zeros_like(times), torch.zeros_like(times)], dim=-1)
    return {
        "scalars": scalars,
        "disp_valid": disp_valid,
        "state_class": state_class,
        "absent": (~present).reshape(B, G, HAND_POINT_SIDES * J),
        "key_pos": torch.cat([pts, null], dim=0),
        "present": present.reshape(B, -1).any(dim=1),
    }


class LingBotVideoHandPointEncoder(nn.Module):
    """"""

    def __init__(self, hidden_size: int, fourier_bands: int = HAND_POINT_FOURIER_BANDS):
        super().__init__()
        self.fourier_bands = int(fourier_bands)
        self.joint_embed = nn.Embedding(HAND_POINT_JOINTS, hidden_size)
        self.side_embed = nn.Embedding(HAND_POINT_SIDES, hidden_size)
        self.state_embed = nn.Embedding(HAND_POINT_STATE_CLASSES, hidden_size)
        self.feat_in = nn.Linear(hand_point_feature_dim(self.fourier_bands), hidden_size)
        self.feat_out = nn.Linear(hidden_size, hidden_size)
        self.modality_embed = nn.Parameter(torch.zeros(hidden_size))
        self.null_embed = nn.Parameter(torch.zeros(hidden_size))

    def fourier(self, scalars: torch.Tensor) -> torch.Tensor:
        """"""
        freqs = (2.0 ** torch.arange(self.fourier_bands, device=scalars.device,
                                     dtype=torch.float32)) * math.pi
        ang = scalars.to(torch.float32)[..., None] * freqs
        return torch.cat([scalars.to(torch.float32), ang.sin().flatten(-2),
                          ang.cos().flatten(-2)], dim=-1)

    def forward(self, scalars, disp_valid, state_class):
        """"""
        B, G = int(scalars.shape[0]), int(scalars.shape[1])
        feat = torch.cat([self.fourier(scalars), disp_valid.to(torch.float32)], dim=-1)
        feat = feat.to(self.feat_in.weight.dtype)
        h = self.feat_out(F.silu(self.feat_in(feat)))
        dev = scalars.device
        joints = self.joint_embed(torch.arange(HAND_POINT_JOINTS, device=dev))
        sides = self.side_embed(torch.arange(HAND_POINT_SIDES, device=dev))
        h = (h + joints[None, None, None] + sides[None, None, :, None]
             + self.state_embed(state_class) + self.modality_embed)
        null = (self.null_embed + self.modality_embed).expand(B, G, -1)
        return h.reshape(B, G * HAND_POINT_SIDES * HAND_POINT_JOINTS, -1), null


class LingBotVideoHandPointCrossAttention(nn.Module):
    """"""

    def __init__(self, hidden_size, num_heads, norm_eps, qkv_bias, out_bias):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.to_q = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_k = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_v = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.norm_q = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.norm_k = LingBotVideoRMSNorm(self.head_dim, norm_eps)
        self.to_out = nn.Linear(hidden_size, hidden_size, bias=out_bias)

    def project_kv(self, ctx, k_rotary, absent, null_key_mask):
        """"""
        G, P = int(absent.shape[1]), int(absent.shape[2])
        k = self.to_k(ctx).unflatten(2, (self.num_heads, self.head_dim))
        v = self.to_v(ctx).unflatten(2, (self.num_heads, self.head_dim))
        k = apply_rotary_emb(self.norm_k(k), k_rotary)
        n_pts = G * P
        k_pts = k[:, :n_pts].unflatten(1, (G, P))
        v_pts = v[:, :n_pts].unflatten(1, (G, P))
        k_null = k[:, n_pts:] * null_key_mask.to(k.dtype)
        v_null = v[:, n_pts:]
        hole = absent[:, :, :, None, None]
        k_pts = torch.where(hole, k_null.unsqueeze(2), k_pts)
        v_pts = torch.where(hole, v_null.unsqueeze(2), v_pts)
        k = torch.cat([k_pts.flatten(1, 2), k_null], dim=1)
        v = torch.cat([v_pts.flatten(1, 2), v_null], dim=1)
        return k, v

    def forward(self, x, ctx, q_rotary, k_rotary, absent, null_key_mask):
        """x (B, S, D) · ctx (B, G*42 + G, D) · absent (B, G, 42) bool。"""
        q = self.to_q(x).unflatten(2, (self.num_heads, self.head_dim))
        q = apply_rotary_emb(self.norm_q(q), q_rotary)
        k, v = self.project_kv(ctx, k_rotary, absent, null_key_mask)
        out = dispatch_attention_fn(q, k, v, attn_mask=None)
        return self.to_out(out.flatten(2, 3).type_as(x))


class LingBotVideoMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LingBotVideoRouter(nn.Module):
    """Matches the TokenChoiceTopKRouter inference path (no capacity/jitter/load stats).

    The asymmetry must be preserved: selection uses the bias-added score, while gating
    weights gather the bias-free score.
    """

    def __init__(self, hidden_size, num_experts, top_k, score_func, norm_topk_prob,
                 n_group, topk_group, route_scale):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.score_func = score_func
        self.norm_topk_prob = norm_topk_prob
        self.n_group = n_group
        self.topk_group = topk_group
        self.route_scale = route_scale
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts), persistent=True)

    def _group_limited_topk(self, scores_for_choice):
        seq_len = scores_for_choice.shape[0]
        experts_per_group = self.num_experts // self.n_group
        grouped = scores_for_choice.view(seq_len, self.n_group, experts_per_group)
        group_scores = grouped.topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(seq_len, self.n_group, experts_per_group)
            .reshape(seq_len, -1)
        )
        masked = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        return torch.topk(masked, k=self.top_k, dim=-1, sorted=False)[1]

    def forward(self, tokens: torch.Tensor):
        with torch.amp.autocast(tokens.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.weight.float())
        if self.score_func == "softmax":
            scores = F.softmax(logits, dim=-1)
        else:
            scores = logits.sigmoid()
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
        if self.n_group is not None and self.n_group > 1:
            top_indices = self._group_limited_topk(scores_for_choice)
        else:
            top_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        top_scores = scores.gather(1, top_indices)
        if self.top_k > 1 and self.norm_topk_prob:
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-20)
        top_scores = top_scores * self.route_scale
        return top_indices, top_scores.to(tokens.dtype), logits, scores, scores_for_choice


class LingBotVideoGroupedExperts(nn.Module):
    """Weight layout matches GroupedExperts: w1 [E,I,H], w2 [E,H,I], w3 [E,I,H]. Eager per-expert compute."""

    def __init__(self, num_experts, hidden_size, intermediate_size):
        super().__init__()
        self.num_experts = num_experts
        self.w1 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        self.w3 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size))


def _round_up_to_multiple(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


class LingBotVideoSparseMoeBlock(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_experts, top_k,
                 moe_intermediate_size, score_func, norm_topk_prob, n_group, topk_group,
                 routed_scaling_factor, n_shared_experts):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.router = LingBotVideoRouter(
            hidden_size, num_experts, top_k, score_func, norm_topk_prob,
            n_group, topk_group, routed_scaling_factor,
        )
        self.experts = LingBotVideoGroupedExperts(num_experts, hidden_size, moe_intermediate_size)
        self._sglang_w13_cache: Optional[torch.Tensor] = None
        self._sglang_w13_cache_key = None
        self._sglang_fp8_cache = None
        self._sglang_fp8_cache_key = None
        self.shared_experts = None
        if n_shared_experts is not None and n_shared_experts > 0:
            self.shared_experts = LingBotVideoMLP(
                hidden_size, moe_intermediate_size * n_shared_experts
            )

    @staticmethod
    def _reorder_tokens(
        tokens: torch.Tensor,
        top_scores: torch.Tensor,
        top_indices: torch.Tensor,
        num_experts: int,
        *,
        backend: Optional[str] = None,
    ):
        if backend is None:
            backend = _moe_reorder_backend()
        if backend in {"triton_pack", "pack", "triton"}:
            return reorder_tokens_triton_pack(tokens, top_scores, top_indices, num_experts)
        if backend not in {"sort", "argsort", "default"}:
            raise ValueError(
                f"Unsupported LINGBOT_MOE_REORDER_BACKEND={backend!r}; "
                "expected sort or triton_pack"
            )
        num_tokens = tokens.shape[0]
        top_k = top_indices.shape[1]
        # A flattened [token, top-k slot] position identifies one route. Keep
        # that original position through filtering and sorting so the expert
        # outputs can later be restored without losing their top-k slot.
        # This is the legacy grouped-mm contract. The TileLang backend does not
        # call this function: its dispatch keeps all T*K routes so TK remains
        # independent of zero-valued router scores.
        flat_route_scores = top_scores.reshape(-1)
        flat_expert_ids = top_indices.reshape(-1)
        active_route_positions = torch.where(flat_route_scores != 0)[0]
        active_expert_ids = flat_expert_ids[active_route_positions]

        counts = torch.zeros(num_experts, device=tokens.device, dtype=torch.int64)
        counts.scatter_add_(
            0,
            active_expert_ids,
            torch.ones_like(active_expert_ids, dtype=torch.int64),
        )

        expert_sort_order = torch.argsort(active_expert_ids, stable=True)
        sorted_route_positions = active_route_positions[expert_sort_order]
        sorted_route_scores = flat_route_scores[sorted_route_positions]
        original_token_idx = sorted_route_positions // top_k
        permuted_tokens = tokens[original_token_idx]
        return (
            permuted_tokens,
            counts,
            sorted_route_positions,
            sorted_route_scores,
            num_tokens,
            top_k,
        )

    @staticmethod
    def _pad_grouped_tokens_loop(tokens: torch.Tensor, counts: torch.Tensor, align: int = 8):
        num_tokens = tokens.shape[0]
        num_experts = int(counts.shape[0])
        max_len = _round_up_to_multiple(num_tokens + num_experts * align, align)
        counts_i64 = counts.to(torch.int64)
        total_per_expert = torch.clamp_min(counts_i64, align)
        aligned_counts = (
            (total_per_expert + align - 1) // align * align
        ).to(torch.int32)
        write_offsets = torch.cumsum(aligned_counts, dim=0) - aligned_counts
        start_indices = torch.cumsum(counts_i64, dim=0) - counts_i64

        fill_value = num_tokens
        permuted_indices = torch.full(
            (max_len,), fill_value, dtype=torch.int64, device=tokens.device
        )
        for expert_idx in range(num_experts):
            length = int(counts_i64[expert_idx].item())
            if length == 0:
                continue
            write_start = int(write_offsets[expert_idx].item())
            start = int(start_indices[expert_idx].item())
            permuted_indices[write_start:write_start + length] = torch.arange(
                start, start + length, device=tokens.device, dtype=torch.int64
            )

        tokens_with_pad = torch.vstack((tokens, tokens.new_zeros((tokens.shape[-1],))))
        input_shape = tokens_with_pad.shape
        return input_shape, tokens_with_pad[permuted_indices], permuted_indices, aligned_counts

    @staticmethod
    def _pad_grouped_tokens_vectorized(tokens: torch.Tensor, counts: torch.Tensor, align: int = 8):
        num_tokens = tokens.shape[0]
        num_experts = int(counts.shape[0])
        max_len = _round_up_to_multiple(num_tokens + num_experts * align, align)
        counts_i64 = counts.to(torch.int64)
        total_per_expert = torch.clamp_min(counts_i64, align)
        aligned_counts_i64 = (total_per_expert + align - 1) // align * align
        write_offsets = torch.cumsum(aligned_counts_i64, dim=0) - aligned_counts_i64
        end_offsets = torch.cumsum(aligned_counts_i64, dim=0)
        start_indices = torch.cumsum(counts_i64, dim=0) - counts_i64

        slots = torch.arange(max_len, dtype=torch.int64, device=tokens.device)
        expert_idx = torch.bucketize(slots, end_offsets, right=True)
        valid_expert = expert_idx < num_experts
        safe_expert_idx = expert_idx.clamp(max=num_experts - 1)
        local_idx = slots - write_offsets[safe_expert_idx]
        source_idx = start_indices[safe_expert_idx] + local_idx
        valid = valid_expert & (local_idx < counts_i64[safe_expert_idx])
        fill = torch.full_like(source_idx, num_tokens)
        permuted_indices = torch.where(valid, source_idx, fill)

        tokens_with_pad = torch.vstack((tokens, tokens.new_zeros((tokens.shape[-1],))))
        input_shape = tokens_with_pad.shape
        return (
            input_shape,
            tokens_with_pad[permuted_indices],
            permuted_indices,
            aligned_counts_i64.to(torch.int32),
        )

    @staticmethod
    def _pad_grouped_tokens(tokens: torch.Tensor, counts: torch.Tensor, align: int = 8):
        backend = _moe_pad_backend()
        if backend in {"loop", "default"}:
            return LingBotVideoSparseMoeBlock._pad_grouped_tokens_loop(tokens, counts, align)
        if backend in {"vectorized", "torch"}:
            return LingBotVideoSparseMoeBlock._pad_grouped_tokens_vectorized(tokens, counts, align)
        raise ValueError(
            f"Unsupported LINGBOT_MOE_PAD_BACKEND={backend!r}; expected loop or vectorized"
        )

    @staticmethod
    def _unpad_grouped_tokens(output: torch.Tensor, input_shape: torch.Size, permuted_indices: torch.Tensor):
        unpermuted = output.new_empty(input_shape)
        unpermuted[permuted_indices, :] = output
        return unpermuted[:-1]

    def _run_grouped_experts(self, tokens: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        if not hasattr(torch, "_grouped_mm"):
            return self._run_experts_for_loop(tokens, counts)
        input_shape, padded_tokens, permuted_indices, aligned_counts = self._pad_grouped_tokens(tokens, counts)
        offsets = torch.cumsum(aligned_counts, dim=0, dtype=torch.int32)
        h = F.silu(
            torch._grouped_mm(
                padded_tokens.bfloat16(),
                self.experts.w1.bfloat16().transpose(-2, -1),
                offs=offsets,
            )
        )
        h = h * torch._grouped_mm(
            padded_tokens.bfloat16(),
            self.experts.w3.bfloat16().transpose(-2, -1),
            offs=offsets,
        )
        out = torch._grouped_mm(
            h,
            self.experts.w2.bfloat16().transpose(-2, -1),
            offs=offsets,
        ).type_as(padded_tokens)
        return self._unpad_grouped_tokens(out, input_shape, permuted_indices)

    def _run_experts_for_loop(self, tokens: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        count_list = counts.tolist()
        splits = torch.split(tokens, count_list, dim=0)
        outputs = []
        for expert_idx, expert_tokens in enumerate(splits):
            if expert_tokens.numel() == 0:
                continue
            h = F.silu(expert_tokens @ self.experts.w1[expert_idx].transpose(-2, -1))
            h = h * (expert_tokens @ self.experts.w3[expert_idx].transpose(-2, -1))
            h = h @ self.experts.w2[expert_idx].transpose(-2, -1)
            outputs.append(h)
        if not outputs:
            return tokens.new_zeros(tokens.shape)
        return torch.cat(outputs, dim=0)

    def _get_sglang_w13(self) -> torch.Tensor:
        key = (
            self.experts.w1.data_ptr(),
            self.experts.w3.data_ptr(),
            self.experts.w1.device,
            self.experts.w3.device,
            self.experts.w1.dtype,
            self.experts.w3.dtype,
        )
        if self._sglang_w13_cache is None or self._sglang_w13_cache_key != key:
            self._sglang_w13_cache = torch.cat(
                (self.experts.w1.bfloat16(), self.experts.w3.bfloat16()), dim=1
            ).contiguous()
            self._sglang_w13_cache_key = key
        return self._sglang_w13_cache

    @staticmethod
    def _quantize_fp8_weight_per_expert(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weight_float = weight.float()
        scale = fp8_scale_from_amax(weight_float.abs().amax(dim=(1, 2)))
        quantized = quantize_to_fp8_e4m3fn(weight_float, scale[:, None, None]).contiguous()
        return quantized, scale.contiguous()

    def _get_sglang_fp8_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (
            self.experts.w1.data_ptr(),
            self.experts.w2.data_ptr(),
            self.experts.w3.data_ptr(),
            self.experts.w1.device,
            self.experts.w2.device,
            self.experts.w3.device,
            self.experts.w1.dtype,
            self.experts.w2.dtype,
            self.experts.w3.dtype,
        )
        if self._sglang_fp8_cache is None or self._sglang_fp8_cache_key != key:
            w13 = torch.cat((self.experts.w1.float(), self.experts.w3.float()), dim=1).contiguous()
            w13_fp8, w13_scale = self._quantize_fp8_weight_per_expert(w13)
            w2_fp8, w2_scale = self._quantize_fp8_weight_per_expert(self.experts.w2)
            self._sglang_fp8_cache = (w13_fp8, w2_fp8, w13_scale, w2_scale)
            self._sglang_fp8_cache_key = key
        return self._sglang_fp8_cache

    def _run_aiter_experts(
        self,
        tokens: torch.Tensor,
        top_scores: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:
        """AITER fused MoE path (bf16 gated-SiLU). Requires the ``aiter`` package."""
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe

        hidden = tokens.contiguous().bfloat16()
        w13 = self._get_sglang_w13()
        w2 = self.experts.w2.bfloat16().contiguous()
        topk_weight = top_scores.float().contiguous()
        topk_ids = top_indices.to(torch.int32).contiguous()
        out = fused_moe(
            hidden,
            w13,
            w2,
            topk_weight,
            topk_ids,
            activation=ActivationType.Silu,
            quant_type=QuantType.No,
            doweight_stage1=True,
        )
        return out.type_as(tokens)

    def _run_sglang_triton_experts(
        self,
        tokens: torch.Tensor,
        top_scores: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:
        ensure_sglang_moe_ready()
        topk_output = LightSglangStandardTopKOutput(
            top_scores.float(),
            top_indices.to(torch.int32),
            torch.empty(0, device=tokens.device),
        )
        runner_config = LightSglangMoeRunnerConfig(
            num_experts=self.num_experts,
            num_local_experts=self.num_experts,
            activation="silu",
            is_gated=True,
            inplace=False,
        )
        return sglang_fused_experts(
            tokens.contiguous().bfloat16(),
            self._get_sglang_w13(),
            self.experts.w2.bfloat16().contiguous(),
            topk_output,
            runner_config,
        ).type_as(tokens)

    def _run_sglang_triton_fp8_experts(
        self,
        tokens: torch.Tensor,
        top_scores: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:
        ensure_sglang_moe_ready()
        topk_output = LightSglangStandardTopKOutput(
            top_scores.float(),
            top_indices.to(torch.int32),
            torch.empty(0, device=tokens.device),
        )
        runner_config = LightSglangMoeRunnerConfig(
            num_experts=self.num_experts,
            num_local_experts=self.num_experts,
            activation="silu",
            is_gated=True,
            inplace=False,
        )
        w13_fp8, w2_fp8, w13_scale, w2_scale = self._get_sglang_fp8_weights()
        return sglang_fused_experts(
            tokens.contiguous().bfloat16(),
            w13_fp8,
            w2_fp8,
            topk_output,
            runner_config,
            use_fp8_w8a8=True,
            w1_scale=w13_scale,
            w2_scale=w2_scale,
        ).type_as(tokens)

    def _run_selected_experts(
        self,
        tokens: torch.Tensor,
        top_scores: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:
        backend = _moe_expert_backend()
        # Training has one reviewed, differentiable dispatch contract. Keep
        # legacy backend knobs available only to eval/benchmark callers.
        reorder_backend = "sort" if self.training else None
        restore_backend = "scatter" if self.training else None
        if backend in {"grouped_mm", "torch_grouped_mm", "default"}:
            (
                permuted_tokens,
                counts,
                sorted_route_positions,
                sorted_route_scores,
                num_tokens,
                top_k,
            ) = self._reorder_tokens(
                tokens,
                top_scores,
                top_indices,
                self.router.num_experts,
                backend=reorder_backend,
            )
            expert_output = self._run_grouped_experts(permuted_tokens, counts)
            return self._restore_tokens(
                expert_output,
                sorted_route_positions,
                sorted_route_scores,
                num_tokens,
                top_k,
                backend=restore_backend,
            )
        if backend == "tilelang_sm80_v1":
            from lingbot_video.moe_kernels.tilelang_sm80 import (
                build_expert_dispatch_metadata,
                tilelang_moe_experts,
            )

            (
                expert_frequency,
                sorted_route_positions,
                sorted_route_scores,
                T,
                K,
            ) = build_expert_dispatch_metadata(
                tokens,
                top_scores,
                top_indices,
                self.router.num_experts,
            )
            token_idx = torch.div(
                sorted_route_positions,
                K,
                rounding_mode="floor",
            ).to(torch.int32)
            w13 = torch.cat(
                (
                    self.experts.w1.bfloat16(),
                    self.experts.w3.bfloat16(),
                ),
                dim=1,
            ).contiguous()

            expert_output = tilelang_moe_experts(
                tokens.bfloat16().contiguous(),
                token_idx.contiguous(),
                expert_frequency.contiguous(),
                w13,
                self.experts.w2.bfloat16().contiguous(),
            ).type_as(tokens)
            return self._restore_tokens(
                expert_output,
                sorted_route_positions,
                sorted_route_scores,
                T,
                K,
                backend=restore_backend,
            )
        if backend in {"aiter", "aiter_fused", "fused_moe"}:
            return self._run_aiter_experts(tokens, top_scores, top_indices)
        if backend in {"sglang_triton", "triton", "sglang"}:
            return self._run_sglang_triton_experts(tokens, top_scores, top_indices)
        if backend in {"sglang_triton_fp8", "triton_fp8", "sglang_fp8"}:
            return self._run_sglang_triton_fp8_experts(tokens, top_scores, top_indices)
        raise ValueError(
            f"Unsupported LINGBOT_MOE_EXPERT_BACKEND={backend!r}; "
            "expected grouped_mm, tilelang_sm80_v1, aiter, sglang_triton, "
            "or sglang_triton_fp8"
        )

    @staticmethod
    def _restore_tokens(
        expert_output: torch.Tensor,
        sorted_route_positions: torch.Tensor,
        sorted_route_scores: torch.Tensor,
        num_tokens: int,
        top_k: int,
        *,
        backend: Optional[str] = None,
    ) -> torch.Tensor:
        if backend is None:
            backend = _moe_restore_backend()
        if backend in {"triton", "triton_fused", "fused"}:
            return LingBotVideoSparseMoeBlock._restore_tokens_triton(
                expert_output,
                sorted_route_positions,
                sorted_route_scores,
                num_tokens,
                top_k,
            )
        if backend in {"index_add", "index_add_", "scatter_add"}:
            return LingBotVideoSparseMoeBlock._restore_tokens_index_add(
                expert_output,
                sorted_route_positions,
                sorted_route_scores,
                num_tokens,
                top_k,
            )
        if backend in {"weighted_scatter", "weighted", "fast_scatter"}:
            return LingBotVideoSparseMoeBlock._restore_tokens_weighted_scatter(
                expert_output,
                sorted_route_positions,
                sorted_route_scores,
                num_tokens,
                top_k,
            )
        if backend in {"chunked", "chunked_scatter", "scatter_chunked"}:
            return LingBotVideoSparseMoeBlock._restore_tokens_chunked_scatter(
                expert_output,
                sorted_route_positions,
                sorted_route_scores,
                num_tokens,
                top_k,
            )
        if backend not in {"scatter", "default"}:
            raise ValueError(
                f"Unsupported LINGBOT_MOE_RESTORE_BACKEND={backend!r}; "
                "expected scatter, chunked_scatter, weighted_scatter, index_add, or triton"
            )
        dim = expert_output.shape[-1]
        # Scatter expert-major rows back into their original [token, top-k slot]
        # positions. A retained route with a zero score contributes zero below.
        route_outputs = torch.zeros(
            (num_tokens * top_k, dim),
            dtype=expert_output.dtype,
            device=expert_output.device,
        )
        route_outputs[sorted_route_positions] = expert_output
        route_outputs = route_outputs.reshape(num_tokens, top_k, dim)

        # Restore scores with the same route positions, then combine the K
        # expert outputs belonging to each token.
        route_scores = torch.zeros(
            num_tokens * top_k,
            dtype=sorted_route_scores.dtype,
            device=sorted_route_scores.device,
        )
        route_scores[sorted_route_positions] = sorted_route_scores
        route_scores = route_scores.reshape(num_tokens, top_k, 1)
        return (route_outputs.float() * route_scores).sum(dim=1).to(
            expert_output.dtype
        )

    @staticmethod
    def _restore_tokens_chunked_scatter(
        expert_output: torch.Tensor,
        sorted_route_positions: torch.Tensor,
        sorted_route_scores: torch.Tensor,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        dim = expert_output.shape[-1]
        chunk_size = int(os.environ.get("LINGBOT_MOE_RESTORE_CHUNK_SIZE", "128"))
        if chunk_size <= 0:
            raise ValueError("LINGBOT_MOE_RESTORE_CHUNK_SIZE must be positive")

        route_scores = torch.zeros(
            num_tokens * top_k,
            dtype=sorted_route_scores.dtype,
            device=sorted_route_scores.device,
        )
        route_scores[sorted_route_positions] = sorted_route_scores
        route_scores = route_scores.reshape(num_tokens, top_k, 1)
        output = expert_output.new_empty((num_tokens, dim))
        for start in range(0, dim, chunk_size):
            end = min(start + chunk_size, dim)
            route_output_chunk = torch.zeros(
                (num_tokens * top_k, end - start),
                dtype=expert_output.dtype,
                device=expert_output.device,
            )
            route_output_chunk[sorted_route_positions] = expert_output[:, start:end]
            route_output_chunk = route_output_chunk.reshape(
                num_tokens,
                top_k,
                end - start,
            )
            output[:, start:end] = (
                route_output_chunk.float() * route_scores
            ).sum(dim=1).to(expert_output.dtype)
        return output

    @staticmethod
    def _restore_tokens_triton(
        expert_output: torch.Tensor,
        sorted_route_positions: torch.Tensor,
        sorted_route_scores: torch.Tensor,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        return restore_tokens_triton(
            expert_output,
            sorted_route_positions,
            sorted_route_scores,
            num_tokens,
            top_k,
        )

    @staticmethod
    def _restore_tokens_weighted_scatter(
        expert_output: torch.Tensor,
        sorted_route_positions: torch.Tensor,
        sorted_route_scores: torch.Tensor,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        weighted_route_outputs = (
            expert_output
            * sorted_route_scores[:, None].to(expert_output.dtype)
        ).to(expert_output.dtype)
        route_outputs = torch.zeros(
            (num_tokens * top_k, expert_output.shape[-1]),
            dtype=expert_output.dtype,
            device=expert_output.device,
        )
        route_outputs[sorted_route_positions] = weighted_route_outputs
        return route_outputs.reshape(
            num_tokens,
            top_k,
            expert_output.shape[-1],
        ).sum(dim=1)

    @staticmethod
    def _restore_tokens_index_add(
        expert_output: torch.Tensor,
        sorted_route_positions: torch.Tensor,
        sorted_route_scores: torch.Tensor,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        route_token_indices = torch.div(
            sorted_route_positions,
            top_k,
            rounding_mode="floor",
        )
        weighted_route_outputs = (
            expert_output.float() * sorted_route_scores[:, None].float()
        )
        out = torch.zeros(
            (num_tokens, expert_output.shape[-1]),
            dtype=torch.float32,
            device=expert_output.device,
        )
        out.index_add_(0, route_token_indices, weighted_route_outputs)
        return out.to(expert_output.dtype)

    def forward(self, hidden_states: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        # hidden_states: (B, S, H); padding_mask: (B*S,) with 1=valid (only needed when B>1)
        B = hidden_states.shape[0]
        tokens = hidden_states.view(-1, self.hidden_size)
        top_indices, top_scores, logits, scores, scores_for_choice = self.router(tokens)
        # Keep the raw (bias-free, pre-group-limited) scores alive only while a
        # load-balancing context is installed; otherwise free them as before so
        # the default path's memory profile is unchanged.
        from .moe_balance import current_context, maybe_apply_balance

        balance_scores = scores if current_context() is not None else None
        del logits, scores, scores_for_choice
        if padding_mask is not None:
            pm = padding_mask.unsqueeze(-1).to(top_scores.dtype)
            top_scores = top_scores * pm
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-9)
            top_scores = top_scores * self.router.route_scale

        out = self._run_selected_experts(tokens, top_scores, top_indices)

        out = out.view(B, -1, self.hidden_size)
        if self.shared_experts is not None:
            shared_output = self.shared_experts(hidden_states)
            out = out + shared_output
        if balance_scores is not None:
            # Identity unless a BalanceContext is installed: records per-sequence
            # expert load and (when lambda_aux != 0) injects the sequence-wise
            # aux-loss gradient in-region, which is AC-recompute safe.
            out = maybe_apply_balance(self, out, balance_scores, top_indices)
        return out


class LingBotVideoBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        intermediate_size,
        norm_eps,
        qkv_bias,
        out_bias,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        decoder_sparse_step,
        mlp_only_layers,
        n_shared_experts,
        score_func,
        norm_topk_prob,
        n_group,
        topk_group,
        routed_scaling_factor,
        layer_idx: int,
        action_cross_attn: bool = False,
        hand_point_cross_attn: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        h = hidden_size
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 6 * h))
        self.norm1 = LingBotVideoRMSNorm(h, norm_eps)
        self.attn = LingBotVideoAttention(
            h, num_attention_heads, norm_eps, qkv_bias, out_bias
        )
        self.norm_post_attn = LingBotVideoRMSNorm(h, norm_eps)
        self.norm2 = LingBotVideoRMSNorm(h, norm_eps)


        if action_cross_attn:
            self.norm3 = LingBotVideoRMSNorm(h, norm_eps)
            self.action_attn = LingBotVideoActionCrossAttention(
                h, num_attention_heads, norm_eps, qkv_bias, out_bias
            )


        if hand_point_cross_attn:
            self.norm4 = LingBotVideoRMSNorm(h, norm_eps)
            self.point_attn = LingBotVideoHandPointCrossAttention(
                h, num_attention_heads, norm_eps, qkv_bias, out_bias
            )
        # Sparsity decision matches MoEBlock: mlp_only_layers + decoder_sparse_step + num_experts
        if layer_idx not in mlp_only_layers and (
            num_experts > 0 and (layer_idx + 1) % decoder_sparse_step == 0
        ):
            self.ffn = LingBotVideoSparseMoeBlock(
                h, intermediate_size, num_experts, num_experts_per_tok,
                moe_intermediate_size, score_func, norm_topk_prob,
                n_group, topk_group, routed_scaling_factor,
                n_shared_experts,
            )
        else:
            self.ffn = LingBotVideoMLP(h, intermediate_size)
        self.norm_post_ffn = LingBotVideoRMSNorm(h, norm_eps)

    def forward(
        self,
        x,
        temb6,
        rotary_emb,
        attention_mask=None,
        moe_padding_mask=None,
        packed_indices: Optional[dict[str, torch.Tensor]] = None,
        parallel_config=None,
        prope_mats: Optional[torch.Tensor] = None,
        action_ctx: Optional[torch.Tensor] = None,
        action_ctx_gate: Optional[torch.Tensor] = None,
        action_q_rotary: Optional[torch.Tensor] = None,
        action_k_rotary: Optional[torch.Tensor] = None,
        point_ctx: Optional[torch.Tensor] = None,
        point_ctx_gate: Optional[torch.Tensor] = None,
        point_q_rotary: Optional[torch.Tensor] = None,
        point_k_rotary: Optional[torch.Tensor] = None,
        point_absent: Optional[torch.Tensor] = None,
        point_null_key_mask: Optional[torch.Tensor] = None,
        hand_injector: Optional[nn.Module] = None,
        hand_inject_ctx: Optional[dict] = None,
        hand_inject_gate: Optional[torch.Tensor] = None,
        attn_groups=None,
        action_groups=None,
        kv_cache: Optional[dict] = None,
        crossattn_cache: Optional[dict] = None,
        current_start: int = 0,
        kv_text_len: int = 0,
        kv_batch=None,
    ):


        attn_kv = ({} if kv_cache is None else dict(
            kv_cache=kv_cache, current_start=current_start, kv_text_len=kv_text_len))
        if kv_batch is not None:
            if kv_cache is not None:
                raise ValueError("kv_batch 与 kv_cache 不能同传")
            attn_kv = dict(kv_batch=kv_batch)
        xattn_kv = {} if crossattn_cache is None else dict(crossattn_cache=crossattn_cache)
        expected_tokens = x.shape[0] * x.shape[1]
        if temb6.ndim != 2 or temb6.shape[0] != expected_tokens:
            raise ValueError(
                "LingBotVideoBlock expects token-level temb6 with shape "
                f"(B*S, 6D); got {tuple(temb6.shape)} for hidden states {tuple(x.shape)}."
            )
        # AdaLN mod: dense and MoE both keep scale_shift_table fp32 (master
        # moe/models.py:80 dropped the accidental `.to(dtype=c.dtype)` cast).
        mod = temb6.view(x.shape[0], x.shape[1], -1) + self.scale_shift_table.unsqueeze(0)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

        # AdaLN modulation / norms run in fp32 (sensitive path); cast to the bulk
        # compute dtype only at the bf16 Linear boundary. This replaces the old
        # ambient autocast, which rounded Linear inputs to bf16 at the same point.
        bulk_dtype = self.attn.to_q.weight.dtype
        attn_in = self.norm1(x) * scale_msa + shift_msa
        if hand_injector is not None:


            n_vid = hand_inject_gate.shape[1]
            head = attn_in[:, :n_vid]

            mod = hand_injector.modulate_block(
                self.layer_idx, head, getattr(hand_inject_ctx, "data", hand_inject_ctx))
            if tuple(mod.shape) != tuple(head.shape):
                raise ValueError(
                    f"modulate_block 返回 {tuple(mod.shape)}，应与输入 {tuple(head.shape)} 同形")
            attn_in = torch.cat(
                [torch.where(hand_inject_gate, mod.to(head.dtype), head), attn_in[:, n_vid:]],
                dim=1)
        attn_in = attn_in.to(bulk_dtype)
        attn_out = self.attn(
            attn_in,
            rotary_emb,
            attention_mask,
            packed_indices=packed_indices,
            parallel_config=parallel_config,
            prope_mats=prope_mats,
            attn_groups=attn_groups,
            **attn_kv,
        )
        x = x + (gate_msa * self.norm_post_attn(attn_out)).to(x.dtype)

        if action_ctx is not None:


            xattn_in = self.norm3(x).to(bulk_dtype)
            action_delta = self.action_attn(
                xattn_in, action_ctx, action_q_rotary, action_k_rotary,
                groups=action_groups, **xattn_kv,
            ).to(x.dtype)
            if action_ctx_gate is not None:
                # Always execute the branch. A zero tensor gate keeps its
                # sharded projections and replicated norms in backward.
                action_delta = action_delta * action_ctx_gate.to(x.dtype)
            x = x + action_delta

        if point_ctx is not None:


            pin = self.norm4(x).to(bulk_dtype)
            point_delta = self.point_attn(
                pin, point_ctx, point_q_rotary, point_k_rotary,
                point_absent, point_null_key_mask,
            ).to(x.dtype)
            if point_ctx_gate is not None:
                point_delta = point_delta * point_ctx_gate.to(x.dtype)
            x = x + point_delta

        ffn_in =(self.norm2(x) * scale_mlp + shift_mlp).to(bulk_dtype)
        if isinstance(self.ffn, LingBotVideoSparseMoeBlock):
            ffn_out = self.ffn(ffn_in, padding_mask=moe_padding_mask)
        else:
            ffn_out = self.ffn(ffn_in)
        ffn_normed = self.norm_post_ffn(ffn_out)
        x = x + (gate_mlp * ffn_normed).to(x.dtype)
        return x


_ACTION_REPR_VALUES = ("absolute", "relative", "upstream_relative")


class LingBotVideoTransformer3DModel(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = False
    _no_split_modules = ["LingBotVideoBlock"]
    _keep_in_fp32_modules = list(LINGBOT_VIDEO_FP32_MODULES)

    def to(self, *args, **kwargs):
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if dtype is None or dtype == torch.float32:
            return super().to(*args, **kwargs)

        dtype_is_floating = torch.is_floating_point(torch.empty((), dtype=dtype))
        if not dtype_is_floating:
            return super().to(*args, **kwargs)

        if device is not None:
            super().to(device=device, non_blocking=non_blocking)

        for name, param in self.named_parameters():
            if not torch.is_floating_point(param):
                continue
            target_dtype = torch.float32 if should_keep_in_fp32(name) else dtype
            param.data = param.data.to(dtype=target_dtype, non_blocking=non_blocking)
            if param.grad is not None:
                param.grad.data = param.grad.data.to(dtype=target_dtype, non_blocking=non_blocking)

        for name, buffer in self.named_buffers():
            if not torch.is_floating_point(buffer):
                continue
            target_dtype = torch.float32 if should_keep_in_fp32(name) else dtype
            buffer.data = buffer.data.to(dtype=target_dtype, non_blocking=non_blocking)

        return self

    def configure_video_rope_per_view(self, enabled: bool, layout_name: str):
        """Configure camera-local video h/w coordinates before model execution.

        Mixed names are resolved against each forward's full spatial grid.
        This changes no weights, temporal coordinates, text/actions or PRoPE.
        """
        if type(enabled) is not bool or not isinstance(layout_name, str):
            raise TypeError("video RoPE requires a bool switch and string layout")
        if enabled:
            if tuple(self.config.patch_size) != (1, 2, 2):
                raise ValueError("per-view video RoPE requires patch_size=(1,2,2)")
            validate_per_view_layout(layout_name)
        previous = (getattr(self, "_video_rope_per_view", False),
                    getattr(self, "_video_rope_layout", ""))
        if previous != (enabled, layout_name):
            self.rope.freqs_cis = None
            self._video_rope_generation = getattr(self, "_video_rope_generation", 0) + 1
        self._video_rope_per_view = enabled
        self._video_rope_layout = layout_name
        self.register_to_config(video_rope_per_view=enabled, video_rope_layout=layout_name)

    @register_to_config
    def __init__(
        self,
        patch_size: Tuple[int, int, int] = (1, 2, 2),
        in_channels: int = 16,
        out_channels: int = 16,
        hidden_size: int = 2048,
        num_attention_heads: int = 16,
        depth: int = 24,
        intermediate_size: int = 6144,
        text_dim: int = 2560,
        freq_dim: int = 256,
        norm_eps: float = 1e-6,
        rope_theta: float = 256.0,
        axes_dims: Tuple[int, int, int] = (32, 48, 48),
        axes_lens: Tuple[int, int, int] = (8192, 1024, 1024),
        qkv_bias: bool = False,
        out_bias: bool = True,
        patch_embed_bias: bool = True,
        timestep_mlp_bias: bool = True,
        num_experts: int = 0,
        num_experts_per_tok: int = 8,
        moe_intermediate_size: int = 512,
        decoder_sparse_step: int = 1,
        mlp_only_layers: Tuple[int, ...] = (),
        n_shared_experts: Optional[int] = None,
        score_func: str = "sigmoid",
        norm_topk_prob: bool = True,
        n_group: Optional[int] = None,
        topk_group: Optional[int] = None,
        routed_scaling_factor: float = 1.0,
        action_cross_attn: bool = False,
        a2v_action_inject: str = "none",
        action_rope_align: str = RETIRED_ACTION_DEFAULTS["action_rope_align"],
        action_repr: str = "absolute",
        action_target: bool = False,
        action_dim: int = 27,
        num_embodiment_domains: int = 32,
        a2v_hand_points_inject: str = "none",
        video_rope_per_view: bool = False,
        video_rope_layout: str = "",
    ):
        super().__init__()
        validate_retired_actions({"action_rope_align": action_rope_align})
        if action_cross_attn and a2v_action_inject != "shared_cross_attn":
            raise ValueError("独立 action_cross_attn 已于 2026-09-24 退役；请使用共享动作编码")
        if a2v_action_inject not in ("none", "shared_cross_attn"):
            raise ValueError("a2v_action_inject must be none|shared_cross_attn")
        if a2v_action_inject == "shared_cross_attn":
            if not action_target or action_dim != 66 or num_embodiment_domains != 1:
                raise ValueError(
                    "shared_cross_attn requires action_target=True, "
                    "action_dim=66, num_embodiment_domains=1")
            action_cross_attn = True
            self.register_to_config(action_cross_attn=True)
        # G(action_repr=relative): the transformer itself is repr-agnostic --
        # the flag is registered on the config purely as provenance so the
        # runner can cross-check an npz export against the loaded weights
        # (feeding relative-repr vectors to an absolute-trained checkpoint
        # would silently produce garbage with no error anywhere).


        if action_repr not in _ACTION_REPR_VALUES:
            raise ValueError(
                "action_repr must be one of "
                f"{'|'.join(_ACTION_REPR_VALUES)}, got {action_repr!r}"
            )


        _modes = hand_point_inject_modes()
        if a2v_hand_points_inject not in _modes:
            raise ValueError(
                "a2v_hand_points_inject must be one of "
                f"{'|'.join(_modes)}, got {a2v_hand_points_inject!r}")
        hand_points_on = a2v_hand_points_inject != "none"
        point_xattn_on = is_xattn_mode(a2v_hand_points_inject)
        if hand_points_on:

            if point_xattn_on and a2v_action_inject != "shared_cross_attn":
                raise ValueError(
                    "xattn hand point modes require a2v_action_inject=shared_cross_attn "
                    "(points follow the clean a2v action context)")
            if len(tuple(axes_dims)) != 3:
                raise ValueError("hand point keys need a three-axis (t, h, w) RoPE")
        head_dim = hidden_size // num_attention_heads
        assert head_dim == sum(axes_dims), f"head_dim {head_dim} != sum(axes_dims) {sum(axes_dims)}"
        mlp_only_layers = tuple(mlp_only_layers)

        self.patch_embedder = nn.Linear(
            in_channels * math.prod(patch_size), hidden_size, bias=patch_embed_bias
        )
        self.time_proj = Timesteps(freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(
            freq_dim, hidden_size, act_fn="silu", sample_proj_bias=timestep_mlp_bias
        )
        self.time_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
        self.text_embedder = LingBotVideoTextEmbedder(text_dim, hidden_size)
        self.rope = LingBotVideoRotaryEmbedding(axes_dims, axes_lens, rope_theta)
        self.configure_video_rope_per_view(video_rope_per_view, video_rope_layout)
        self.blocks = nn.ModuleList(
            [
                LingBotVideoBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    intermediate_size=intermediate_size,
                    norm_eps=norm_eps,
                    qkv_bias=qkv_bias,
                    out_bias=out_bias,
                    num_experts=num_experts,
                    num_experts_per_tok=num_experts_per_tok,
                    moe_intermediate_size=moe_intermediate_size,
                    decoder_sparse_step=decoder_sparse_step,
                    mlp_only_layers=mlp_only_layers,
                    n_shared_experts=n_shared_experts,
                    score_func=score_func,
                    norm_topk_prob=norm_topk_prob,
                    n_group=n_group,
                    topk_group=topk_group,
                    routed_scaling_factor=routed_scaling_factor,
                    layer_idx=i,
                    action_cross_attn=action_cross_attn,
                    hand_point_cross_attn=point_xattn_on,
                )
                for i in range(depth)
            ]
        )
        if point_xattn_on:

            self.point_encoder = LingBotVideoHandPointEncoder(hidden_size)
        elif hand_points_on:

            injector_cls = get_hand_point_injector(a2v_hand_points_inject)
            setattr(self, HAND_INJECTOR_ATTR, injector_cls(
                hidden_size=hidden_size, num_layers=depth,
                num_heads=num_attention_heads, in_channels=in_channels,
                patch_size=tuple(patch_size),
                token_px=VAE_SPATIAL_COMPRESSION * int(tuple(patch_size)[1])))
        self.norm_out = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=norm_eps)
        self.norm_out_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.proj_out = nn.Linear(hidden_size, math.prod(patch_size) * out_channels)


        if action_target:
            if int(action_dim) <= 0:
                raise ValueError(
                    f"action_target requires positive action_dim, got {action_dim}"
                )


            #


            #


            self.num_embodiment_domains = int(num_embodiment_domains)
            if self.num_embodiment_domains > 0:
                self.action2llm = DomainAwareLinear(
                    int(action_dim), hidden_size, self.num_embodiment_domains)
                self.llm2action = DomainAwareLinear(
                    hidden_size, int(action_dim), self.num_embodiment_domains)
            else:
                self.action2llm = nn.Linear(int(action_dim), hidden_size, bias=True)
                self.llm2action = nn.Linear(hidden_size, int(action_dim), bias=True)


            #   action2llm / llm2action -> DomainAwareLinear.init_upstream_()
            #                              (trunc_normal std=1/sqrt(in), bias 0)
            #   action_modality_embed   -> trunc_normal(std=1/sqrt(hidden))
            self.action_modality_embed = nn.Parameter(torch.zeros(hidden_size))
        self.cp_joint = nn.Identity()
        self.cp_rotary = nn.Identity()
        self.cp_temb_input = nn.Identity()
        self.cp_temb6 = nn.Identity()
        self.cp_prope = nn.Identity()
        self.cp_out = nn.Identity()
        self._cp_plan = {
            "cp_joint": {
                "input": ContextParallelInput(split_dim=1, expected_dims=3),
            },
            "cp_rotary": {
                "input": ContextParallelInput(split_dim=1, expected_dims=3),
            },
            "cp_temb_input": {
                "input": ContextParallelInput(split_dim=1, expected_dims=3),
            },
            "cp_temb6": {
                "input": ContextParallelInput(split_dim=1, expected_dims=3),
            },
            "cp_prope": {
                "input": ContextParallelInput(split_dim=1, expected_dims=5),
            },
            "cp_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
        }

    def _action_domain_ids(self, action_domain_id, batch: int, device):
        """"""
        if getattr(self, "num_embodiment_domains", 0) <= 0:
            return None
        if action_domain_id is None:
            raise ValueError(
                "num_embodiment_domains="
                f"{self.num_embodiment_domains} means action2llm/llm2action are "
                "per-embodiment, but action_domain_id was not passed. There is "
                "no safe default: falling back to domain 0 would silently "
                "collapse every embodiment onto one weight row, which is "
                "exactly what this layer exists to prevent."
            )
        did = torch.as_tensor(action_domain_id, device=device).reshape(-1).long()
        if did.numel() == 1 and batch > 1:
            did = did.expand(batch)
        if did.numel() != batch:
            raise ValueError(
                f"action_domain_id has {did.numel()} entries but batch is {batch}"
            )
        return did

    def _action_proj_in(self, action_x_t, action_domain_id):
        """"""
        did = self._action_domain_ids(
            action_domain_id, action_x_t.shape[0], action_x_t.device)
        w = (self.action2llm.fc.weight if did is not None
             else self.action2llm.weight)
        x = action_x_t.to(w.dtype)
        return self.action2llm(x, did) if did is not None else self.action2llm(x)

    def _hand_point_block_inputs(self, *, mode, uv, state, pane, gt, gh, gw,
                                 n_kept, video_position_ids, rotary, joint_len,
                                 joint_dtype, device):
        """"""
        p_h, p_w = (int(v) for v in self.config.patch_size[1:])
        if p_h != p_w:
            raise ValueError("hand point keys assume square spatial patches")
        if int(rotary.shape[0]) != 1:
            raise ValueError("hand point branch requires batch size 1")
        token_px = VAE_SPATIAL_COMPRESSION * p_h
        given = uv is not None
        if not given:
            t_pix = (int(gt) - 1) * VAE_TEMPORAL_COMPRESSION + 1
            uv = torch.zeros((1, t_pix, HAND_POINT_SIDES, HAND_POINT_JOINTS, 2),
                             device=device, dtype=torch.float32)
            state = torch.full((1, t_pix, HAND_POINT_SIDES, HAND_POINT_JOINTS),
                               HAND_POINT_ABSENT, device=device, dtype=torch.long)
            pane = (0, 0, int(gw) * token_px, int(gh) * token_px)
        else:
            uv = torch.as_tensor(uv).to(device=device, dtype=torch.float32)
            state = torch.as_tensor(state).to(device=device, dtype=torch.long)
            if int(uv.shape[0]) != 1:
                raise ValueError("hand points require batch size 1")
        video_time = video_position_ids[:: int(gh) * int(gw), 0][: int(gt)]
        layout = hand_point_token_layout(
            uv, state, pane, latent_frames=int(gt), grid_hw=(int(gh), int(gw)),
            token_px=token_px, video_time=video_time.to(torch.float32), mode=mode)
        pts, null = self.point_encoder(
            layout["scalars"], layout["disp_valid"], layout["state_class"])
        ctx = torch.cat([pts, null], dim=1).to(joint_dtype)
        key_pos = layout["key_pos"]
        if video_position_ids.is_floating_point():
            k_rotary = self.rope(key_pos.to(video_position_ids.device))
        else:
            k_rotary = self.rope(key_pos.cpu())
        k_rotary = k_rotary.to(device).unsqueeze(0)
        if mode == "xattn_rope3d":
            q_rotary = rotary
        else:
            temporal_width = self.rope.axes_dims[0] // 2
            q_rotary = torch.cat([
                rotary[..., :temporal_width],
                torch.ones_like(rotary[..., temporal_width:]),
            ], dim=-1)
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        null_key_mask = torch.zeros(head_dim, device=device, dtype=torch.float32)
        null_key_mask[: int(self.rope.axes_dims[0])] = 1.0
        gate = torch.zeros((1, int(joint_len), 1), device=device, dtype=joint_dtype)
        gate[:, :n_kept] = float(given and bool(layout["present"].any()))
        return {
            "point_ctx": ctx,
            "point_ctx_gate": gate,
            "point_q_rotary": q_rotary,
            "point_k_rotary": k_rotary,
            "point_absent": layout["absent"],
            "point_null_key_mask": null_key_mask,
        }

    def attach_hand_inject_vae(self, encode_fn) -> None:
        """"""
        if encode_fn is not None and not callable(encode_fn):
            raise TypeError("attach_hand_inject_vae 要一个函数 pixels -> latents")
        self.__dict__["_hand_inject_vae"] = encode_fn

    def _hand_injector_prepare(self, injector, *, uv, state, pane, gt, gh, gw,
                               n_video, n_kept, keep_index, device):
        """"""
        p_h, p_w = (int(v) for v in self.config.patch_size[1:])
        token_px = VAE_SPATIAL_COMPRESSION * p_h
        t_pix = (int(gt) - 1) * VAE_TEMPORAL_COMPRESSION + 1
        given = uv is not None
        if not given:
            uv = torch.zeros((1, t_pix, HAND_POINT_SIDES, HAND_POINT_JOINTS, 2),
                             device=device, dtype=torch.float32)
            state = torch.full((1, t_pix, HAND_POINT_SIDES, HAND_POINT_JOINTS),
                               HAND_POINT_ABSENT, device=device, dtype=torch.long)
            pane = (0, 0, int(gw) * token_px, int(gh) * token_px)
        else:
            uv = torch.as_tensor(uv).to(device=device, dtype=torch.float32)
            state = torch.as_tensor(state).to(device=device, dtype=torch.long)
        if (uv.ndim != 5 or int(uv.shape[0]) != 1
                or tuple(uv.shape[1:]) != (t_pix, HAND_POINT_SIDES, HAND_POINT_JOINTS, 2)):
            raise ValueError(
                f"hand_points_uv must be (1, {t_pix}, 2, 21, 2) for {gt} latent frames, "
                f"got {tuple(uv.shape)}")
        if tuple(state.shape) != tuple(uv.shape[:4]):
            raise ValueError(
                f"hand_points_state {tuple(state.shape)} does not match uv {tuple(uv.shape)}")
        if not bool(torch.isfinite(uv).all()):
            raise ValueError("hand_points_uv must be finite (absent points use 0 placeholders)")
        known = ((state == HAND_POINT_IN_FRAME) | (state == HAND_POINT_OUT_OF_FRAME)
                 | (state == HAND_POINT_ABSENT) | (state == HAND_POINT_UNPROJECTABLE))
        if not bool(known.all()):
            raise ValueError("hand_points_state carries an unknown state code")
        x0, y0, pw, ph = (int(v) for v in pane)
        if pw <= 0 or ph <= 0 or x0 < 0 or y0 < 0 \
                or x0 + pw > int(gw) * token_px or y0 + ph > int(gh) * token_px:
            raise ValueError(
                f"hand point pane {tuple(pane)} must be a positive rectangle inside the "
                f"{int(gw) * token_px}x{int(gh) * token_px} canvas")
        present = bool(((state == HAND_POINT_IN_FRAME)
                        | (state == HAND_POINT_OUT_OF_FRAME)).any())
        vae = None
        if getattr(injector, "needs_vae", False):
            vae = self.__dict__.get("_hand_inject_vae")
            if vae is None:
                raise RuntimeError(
                    f"注入器 {type(injector).__name__} 要 VAE（needs_vae=True），而 transformer "
                    "没有挂编码函数：先调 attach_hand_inject_vae(make_vae_latent_encoder(...))")
        points = {"uv": uv, "state": state, "pane": (x0, y0, pw, ph), "given": given}
        canvas = {"hw": (int(gh) * token_px, int(gw) * token_px), "token_px": token_px,
                  "keep_index": keep_index, "n_video": int(n_video), "n_kept": int(n_kept)}
        ctx = injector.prepare(points, canvas, (int(gt), int(gh), int(gw)), int(gt), vae)
        if ctx is None:
            ctx = {}
        if not isinstance(ctx, dict):
            raise TypeError(f"{type(injector).__name__}.prepare 必须返回字典，收到 {type(ctx)}")
        gate = torch.full((1, 1, 1), bool(given and present), device=device, dtype=torch.bool)
        return ctx, gate

    def _prepare_causal_hand_points(self, *, uv, state, pane, frame_indices,
                                    gt, gh, gw, device):
        """Build SH heatmaps on their original timeline, then select causal rows.

        The per-latent presence gate uses that latent's sampled pixel frame.
        Future point availability therefore cannot open a past residual gate.
        The ordinary bidirectional preparation path remains unchanged.
        """
        mode = str(getattr(self.config, "a2v_hand_points_inject", "none"))
        given = (uv is not None, state is not None, pane is not None)
        if mode == "none":
            if any(given):
                raise ValueError("hand_points_* requires a2v_hand_points_inject != none")
            return None, None, None
        if mode != "heatmap_block_add":
            raise ValueError("causal hand points require heatmap_block_add")
        if any(given) and not all(given):
            raise ValueError("hand_points_uv, hand_points_state and hand_points_pane go together")
        if frame_indices is None:
            raise ValueError("causal heatmaps require hand_point_frame_indices")
        idx = torch.as_tensor(frame_indices, device=device)
        if idx.ndim != 1 or idx.numel() != int(gt) or idx.dtype not in (
                torch.int32, torch.int64):
            raise ValueError("hand_point_frame_indices must be one integer per input latent")
        idx = idx.to(torch.long)
        if bool((idx < 0).any()):
            raise ValueError("hand_point_frame_indices cannot be negative")
        source_gt = int(idx.max()) + 1
        if all(given):
            t_pix = int(torch.as_tensor(uv).shape[1])
            if t_pix < 1 or (t_pix - 1) % VAE_TEMPORAL_COMPRESSION:
                raise ValueError("causal hand points require a 4n+1 pixel timeline")
            source_gt = (t_pix - 1) // VAE_TEMPORAL_COMPRESSION + 1
            if bool((idx >= source_gt).any()):
                raise ValueError("hand_point_frame_indices exceed the source point timeline")
        injector = getattr(self, HAND_INJECTOR_ATTR)
        n_source = source_gt * int(gh) * int(gw)
        ctx, _ = self._hand_injector_prepare(
            injector, uv=uv, state=state, pane=pane, gt=source_gt, gh=gh, gw=gw,
            n_video=n_source, n_kept=n_source, keep_index=None, device=device)
        feat = ctx["feat"].reshape(1, source_gt, int(gh) * int(gw), -1)
        ctx = {"feat": feat.index_select(1, idx).flatten(1, 2),
               "source_rows": ctx["source_rows"].index_select(0, idx)}
        gate = torch.zeros((1, int(gt)), dtype=torch.bool, device=device)
        if all(given):
            source_state = torch.as_tensor(state, device=device)
            selected = source_state[:, idx * VAE_TEMPORAL_COMPRESSION]
            gate = ((selected == HAND_POINT_IN_FRAME)
                    | (selected == HAND_POINT_OUT_OF_FRAME)).any(dim=(-1, -2))
        gate = gate.repeat_interleave(int(gh) * int(gw), dim=1).unsqueeze(-1)
        return injector, ctx, gate

    def _action_proj_out(self, act_hidden, action_domain_id):
        """"""
        did = self._action_domain_ids(
            action_domain_id, act_hidden.shape[0], act_hidden.device)
        w = (self.llm2action.fc.weight if did is not None
             else self.llm2action.weight)
        x = act_hidden.to(w.dtype)
        return self.llm2action(x, did) if did is not None else self.llm2action(x)


    KV_CACHE_KEYS = ("k", "v", "global_end_index", "local_end_index",
                     "text_k", "text_v", "text_is_init", "frame_kind", "frame_block")

    def _forward_inference(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        encoder_attention_mask,
        return_dict,
        video_time_positions,
        prope_mats,
        action_x_t,
        action_timestep,
        action_domain_id,
        action_time_positions,
        video_keep_index,
        action_cross_values,
        action_cross_time_positions,
        causal_layout,
        kv_cache,
        crossattn_cache,
        current_start,
        kv_time_rows=None,
        hand_points_uv=None,
        hand_points_state=None,
        hand_points_pane=None,
        hand_point_frame_indices=None,
    ):
        """"""
        from lingbot_video.causal_layout import CLEAN

        B, C, T, H, W = hidden_states.shape
        pF, pH, pW = self.config.patch_size
        gt, gh, gw = T // pF, H // pH, W // pW
        P = gh * gw
        n_video = gt * P
        L = int(encoder_hidden_states.shape[1])
        device = hidden_states.device

        if B != 1 or getattr(self, "_parallel_config", None) is not None:
            raise ValueError("kv_cache requires batch size 1 and no context parallel")
        if (video_keep_index is not None or action_x_t is not None
                or action_timestep is not None or action_time_positions is not None
                or action_domain_id is not None):
            raise ValueError(
                "kv_cache 不支持 video_keep_index 与动作生成段（action_x_t 及其附属参数）")
        if encoder_attention_mask is not None and bool(
                (encoder_attention_mask.sum(dim=-1) < L).any()):
            raise ValueError("kv_cache requires unpadded text")
        if L < 1:
            raise ValueError("kv_cache 要求文本至少 1 个 token")
        if not isinstance(causal_layout, CausalLayout):
            raise TypeError("kv_cache 必须配 causal_layout（本次输入那几帧的布局）")
        if causal_layout.num_frames != gt:
            raise ValueError(
                f"causal_layout has {causal_layout.num_frames} frames, hidden_states has {gt}")
        if timestep.ndim != 2 or tuple(timestep.shape) != (B, gt):
            raise ValueError(
                f"kv_cache expects a per-frame timestep ({B}, {gt}), got {tuple(timestep.shape)}")
        if not isinstance(kv_cache, (list, tuple)) or len(kv_cache) != len(self.blocks):
            raise ValueError(f"kv_cache 必须是每层一个 dict 的列表（{len(self.blocks)} 层）")
        for c in kv_cache:
            missing = [k for k in self.KV_CACHE_KEYS if k not in c]
            if missing:
                raise KeyError(f"kv_cache 缺键 {missing}")
        # Cached K/V already carry RoPE. Never reuse them across a spatial
        # convention change, even if the new canvas has the same token count.
        rope_layout = (resolve_per_view_layout(self._video_rope_layout, gh, gw)[0]
                       if self._video_rope_per_view else "")
        rope_key = (self._video_rope_per_view, self._video_rope_layout, rope_layout,
                    gh, gw, getattr(self, "_video_rope_generation", 0))
        for c in kv_cache:
            fresh = (not c["text_is_init"] and not c["frame_kind"]
                     and int(c["global_end_index"].item()) == 0)
            saved = c.get("video_rope_key")
            if not fresh and (saved != rope_key if saved is not None else self._video_rope_per_view):
                raise ValueError("video RoPE configuration differs from the populated KV cache")
        for c in kv_cache:
            c["video_rope_key"] = rope_key
        if crossattn_cache is not None and (
                not isinstance(crossattn_cache, (list, tuple))
                or len(crossattn_cache) != len(self.blocks)):
            raise ValueError(f"crossattn_cache 必须是每层一个 dict 的列表（{len(self.blocks)} 层）")
        if current_start is None:
            raise ValueError("kv_cache 要给 current_start（本次视频 token 在缓存里的起点）")
        current_start = int(current_start)
        if current_start < 0 or current_start % P != 0:
            raise ValueError(f"current_start={current_start} 必须是每帧 token 数 {P} 的非负整数倍")


        meta = kv_cache[0]
        cached_kind = tuple(int(k) for k in meta["frame_kind"])
        cached_block = tuple(int(b) for b in meta["frame_block"])
        prefill = not bool(meta["text_is_init"])
        global_end = int(meta["global_end_index"].item())
        if int(meta["local_end_index"].item()) != global_end:
            raise RuntimeError("没有滑窗淘汰，local_end_index 必须等于 global_end_index")
        for c in kv_cache[1:]:
            if (tuple(c["frame_kind"]) != cached_kind or tuple(c["frame_block"]) != cached_block
                    or bool(c["text_is_init"]) != (not prefill)):
                raise RuntimeError("各层 KV 缓存的写入记录不一致")
        if global_end != len(cached_kind) * P:
            raise RuntimeError(
                f"缓存下标 global_end_index={global_end} 与记录的 {len(cached_kind)} 帧对不上")
        start_frame = current_start // P
        cur_kind = tuple(int(k) for k in causal_layout.frame_kind)
        cur_block = tuple(int(b) for b in causal_layout.frame_block)
        if len(set(cur_kind)) != 1 or len(set(cur_block)) != 1:
            raise ValueError(
                f"一次 KV 前向只放一块、一种 kind，收到 kind={cur_kind} block={cur_block}")
        if prefill:
            if start_frame != 0 or cur_kind[0] != CLEAN or cur_block[0] != 0:
                raise ValueError(
                    "第一次 KV 前向必须是锚帧（块 0、干净、current_start=0）加文本的预填充")
        elif cur_block[0] == 0:
            raise ValueError("块 0 只能在预填充那一次写入（文本 K/V 依赖完整的块 0）")
        if start_frame > len(cached_kind):
            raise ValueError(
                f"current_start={current_start} 越过缓存末尾 {global_end}，中间会留空洞")
        prev_kind = cached_kind[:start_frame]
        blocks_seq = cached_block[:start_frame] + cur_block
        if blocks_seq[0] != 0 or any(
                b1 - b0 not in (0, 1) for b0, b1 in zip(blocks_seq, blocks_seq[1:])):
            raise ValueError(f"缓存里的块号与本次块号拼起来不是从 0 起逐块递增：{blocks_seq}")
        virtual = CausalLayout(prev_kind + cur_kind, blocks_seq)
        n_virtual_video = virtual.num_frames * P
        sees_all = ((0, n_virtual_video + L),)
        for q0, q1, kr in build_attention_groups(virtual, P, L):
            is_current = prefill if q0 >= n_virtual_video else q1 > start_frame * P
            if is_current and tuple(kr) != sees_all:
                raise RuntimeError(
                    f"KV 缓存的内容与可见性规则不符：query [{q0}, {q1}) 按 build_attention_groups "
                    f"应看 {kr}，KV 路径会让它看 {sees_all}。缓存里在它之前的帧 kind={prev_kind} "
                    f"block={blocks_seq[:start_frame]}，本次 kind={cur_kind} block={cur_block}")

        n_text = L if prefill else 0

        patch_tokens = hidden_states.reshape(B, C, gt, pF, gh, pH, gw, pW)
        patch_tokens = patch_tokens.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(
            B, n_video, pF * pH * pW * C)
        x = self.patch_embedder(patch_tokens)
        hand_injector, hand_inject_ctx, hand_inject_gate = self._prepare_causal_hand_points(
            uv=hand_points_uv, state=hand_points_state, pane=hand_points_pane,
            frame_indices=hand_point_frame_indices, gt=gt, gh=gh, gw=gw, device=device)
        if prefill:
            joint = torch.cat([x, self.text_embedder(encoder_hidden_states)], dim=1)
        else:
            joint = x
        joint_seq_len = joint.shape[1]


        if video_time_positions is not None:
            tp = video_time_positions.reshape(-1).to(device=device, dtype=torch.float32)
            if tp.numel() != gt:
                raise ValueError(f"video_time_positions has {tp.numel()} entries, expected {gt}")
            video_time_indices = L + 1 + tp
        else:

            video_time_indices = (torch.arange(gt, device=device, dtype=torch.int32)
                                  + (start_frame + L + 1))
        rotary = self.rope(make_joint_position_ids(
            L, gt, gh, gw, device, video_time_indices=video_time_indices,
            video_rope_layout=self._video_rope_layout if self._video_rope_per_view else None))
        rotary = rotary[:joint_seq_len].unsqueeze(0)

        if prope_mats is not None:
            grouped_prope = prope_mats.ndim == 6
            expected_tail = (4, 3, 4, 4) if grouped_prope else (3, 4, 4)
            if prope_mats.ndim not in (5, 6) or prope_mats.shape[2:] != expected_tail:
                raise ValueError(
                    "prope_mats must be (B,S,3,4,4) or (B,S,4,3,4,4), "
                    f"with stack(P,P^T,P^-1), got {tuple(prope_mats.shape)}")
            if prope_mats.shape[0] != B or prope_mats.shape[1] != n_video + L:
                raise ValueError(
                    f"KV 路径的 prope_mats 覆盖 [本次视频 {n_video}; 文本 {L}] 共 "
                    f"{n_video + L} 个 token，收到 {tuple(prope_mats.shape)}")
            head_dim = self.config.hidden_size // self.config.num_attention_heads
            if (grouped_prope and head_dim % 16 != 0) or head_dim % 4 != 0:
                raise ValueError(f"PRoPE head_dim {head_dim} 不满足分组要求")
            prope_mats = prope_mats[:, :joint_seq_len]


        n_t = int(timestep.numel()) + 1
        n_rows = n_t if kv_time_rows is None else int(kv_time_rows)
        if n_rows < n_t:
            raise ValueError(f"kv_time_rows={n_rows} 少于本次的 {n_t} 行（本次帧数 + 1 行文本）")
        t_all = torch.cat([
            torch.zeros(n_rows - n_t, device=timestep.device, dtype=torch.float32),
            timestep.reshape(-1).float(),
            torch.zeros(1, device=timestep.device, dtype=torch.float32),
        ])
        all_emb = self.time_embedder(self.time_proj(t_all))[n_rows - n_t:]
        video_temb = all_emb[:-1].reshape(B, gt, -1).repeat_interleave(P, dim=1)
        if prefill:
            temb_input = torch.cat(
                [video_temb, all_emb[-1:].unsqueeze(0).expand(B, L, -1)], dim=1)
        else:
            temb_input = video_temb
        temb6 = self.time_modulation(temb_input.reshape(B * joint_seq_len, -1))


        shared_action_cross = self.config.a2v_action_inject == "shared_cross_attn"
        action_context = action_ctx_gate = action_q_rotary = action_k_rotary = None
        action_groups = None
        if shared_action_cross:
            present = action_cross_values is not None
            if present:
                if (action_cross_values.ndim != 3
                        or action_cross_values.shape[0] != B
                        or action_cross_values.shape[-1] != 66
                        or action_cross_values.shape[1] == 0):
                    raise ValueError("action_cross_values must have shape (1, La, 66), La>0")
                if action_cross_time_positions is None:
                    raise ValueError("action_cross_values requires action_cross_time_positions")
                values = action_cross_values.to(device=device)
                times = torch.as_tensor(
                    action_cross_time_positions, device=device, dtype=torch.float32)
                if times.ndim != 1 or times.numel() != values.shape[1]:
                    raise ValueError("action_cross_time_positions must have shape (La,)")
                if not bool(torch.isfinite(times).all()):
                    raise ValueError("action_cross_time_positions must be finite")
                if times.numel() > 1 and not bool((times[1:] >= times[:-1]).all()):
                    raise ValueError("action_cross_time_positions must be non-decreasing")
            else:
                if action_cross_time_positions is not None:
                    raise ValueError("action_cross_time_positions requires action_cross_values")
                values = torch.zeros((B, 1, 66), device=device, dtype=torch.float32)
                times = torch.zeros((1,), device=device, dtype=torch.float32)
            domain = torch.zeros((B,), device=device, dtype=torch.long)
            action_context = (
                self._action_proj_in(values, domain) + self.action_modality_embed
            ).to(joint.dtype)
            action_ctx_gate = torch.zeros(
                (B, joint_seq_len, 1), device=device, dtype=joint.dtype)
            action_ctx_gate[:, :n_video] = float(present)
            temporal_width = self.rope.axes_dims[0] // 2
            action_q_rotary = torch.cat([
                rotary[..., :temporal_width],
                torch.ones_like(rotary[..., temporal_width:]),
            ], dim=-1)
            key_positions = torch.stack([
                times + float(L + 1), torch.zeros_like(times), torch.zeros_like(times),
            ], dim=-1)
            action_k_rotary = self.rope(key_positions).unsqueeze(0)
            if present and causal_layout.frame_action_limit is not None:
                action_groups = build_action_groups(
                    causal_layout, P, n_text, int(values.shape[1]))
        elif action_cross_values is not None or action_cross_time_positions is not None:
            raise ValueError("action_cross_values requires a2v_action_inject=shared_cross_attn")
        if crossattn_cache is not None and action_context is None:
            raise ValueError("crossattn_cache 只给共享动作交叉注意力用")

        for i, block in enumerate(self.blocks):
            if hand_injector is not None:
                head = joint[:, :n_video]
                new_head = hand_injector.apply_block(i, head, hand_inject_ctx)
                joint = torch.cat([
                    torch.where(hand_inject_gate, new_head.to(joint.dtype), head),
                    joint[:, n_video:]], dim=1)
            joint = block(
                joint,
                temb6,
                rotary,
                None,
                None,
                prope_mats=prope_mats,
                action_ctx=action_context,
                action_ctx_gate=action_ctx_gate,
                action_q_rotary=action_q_rotary,
                action_k_rotary=action_k_rotary,
                action_groups=action_groups,
                kv_cache=kv_cache[i],
                crossattn_cache=None if crossattn_cache is None else crossattn_cache[i],
                current_start=current_start,
                kv_text_len=n_text,
            )

        new_kind = list(prev_kind + cur_kind)
        new_block = list(blocks_seq)
        for c in kv_cache:
            c["frame_kind"] = list(new_kind)
            c["frame_block"] = list(new_block)

        final_mod = self.norm_out_modulation(temb_input.reshape(B * joint_seq_len, -1))
        shift, scale = final_mod.reshape(B, joint_seq_len, -1).chunk(2, dim=-1)
        final_hidden = self.norm_out(joint) * (1.0 + scale) + shift
        projected = self.proj_out(final_hidden.to(self.proj_out.weight.dtype))
        x = projected[:, :n_video]
        Cout = self.config.out_channels
        x = x.reshape(B, gt, gh, gw, pF, pH, pW, Cout)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, Cout, T, H, W)
        if not return_dict:
            return (x,)
        return Transformer2DModelOutput(sample=x)

    def _forward_kv_batch(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        encoder_attention_mask,
        return_dict,
        video_time_positions,
        prope_mats,
        action_x_t,
        action_timestep,
        action_domain_id,
        action_time_positions,
        video_keep_index,
        action_cross_values,
        action_cross_time_positions,
        causal_layout,
        kv_cache,
        crossattn_cache,
        current_start,
        hand_points_uv=None,
        hand_points_state=None,
        hand_points_pane=None,
        hand_point_frame_indices=None,
    ):
        """"""
        from lingbot_video.causal_layout import CLEAN, NOISY

        B, C, T, H, W = hidden_states.shape
        pF, pH, pW = self.config.patch_size
        gt, gh, gw = T // pF, H // pH, W // pW
        P = gh * gw
        n_video = gt * P
        L = int(encoder_hidden_states.shape[1])
        device = hidden_states.device
        if B != 1 or getattr(self, "_parallel_config", None) is not None:
            raise ValueError("kv_batch requires batch size 1 and no context parallel")
        if pF != 1:
            raise ValueError(f"kv_batch 要求时间方向 patch=1，收到 {pF}")
        if (video_keep_index is not None or action_x_t is not None
                or action_timestep is not None or action_time_positions is not None
                or action_domain_id is not None):
            raise ValueError(
                "kv_batch 不支持 video_keep_index 与动作生成段（action_x_t 及其附属参数）")
        if encoder_attention_mask is not None and bool(
                (encoder_attention_mask.sum(dim=-1) < L).any()):
            raise ValueError("kv_batch requires unpadded text")
        if L < 1:
            raise ValueError("kv_batch 要求文本至少 1 个 token")
        if not isinstance(causal_layout, CausalLayout):
            raise TypeError("kv_batch 必须配 causal_layout（本次输入那几帧的布局）")
        if causal_layout.num_frames != gt:
            raise ValueError(
                f"causal_layout has {causal_layout.num_frames} frames, hidden_states has {gt}")
        if timestep.ndim != 2 or tuple(timestep.shape) != (B, gt):
            raise ValueError(
                f"kv_batch expects a per-frame timestep ({B}, {gt}), got {tuple(timestep.shape)}")
        if not isinstance(kv_cache, (list, tuple)) or len(kv_cache) != len(self.blocks):
            raise ValueError(f"kv_cache 必须是每层一个映射的列表（{len(self.blocks)} 层）")
        for c in kv_cache:
            missing = [k for k in self.KV_CACHE_KEYS if k not in c]
            if missing:
                raise KeyError(f"kv_cache 缺键 {missing}")
        rope_layout = (resolve_per_view_layout(self._video_rope_layout, gh, gw)[0]
                       if self._video_rope_per_view else "")
        rope_key = (self._video_rope_per_view, self._video_rope_layout, rope_layout,
                    gh, gw, getattr(self, "_video_rope_generation", 0))
        for c in kv_cache:
            saved = c.get("video_rope_key")
            if (saved != rope_key) if saved is not None else self._video_rope_per_view:
                raise ValueError("video RoPE configuration differs from the populated KV cache")
        if current_start is None:
            raise ValueError("kv_batch 要给 current_start（本次第一帧在缓存里的 token 起点）")
        current_start = int(current_start)
        if current_start < 0 or current_start % P != 0:
            raise ValueError(f"current_start={current_start} 必须是每帧 token 数 {P} 的非负整数倍")


        meta = kv_cache[0]
        cached_kind = tuple(int(k) for k in meta["frame_kind"])
        cached_block = tuple(int(b) for b in meta["frame_block"])
        if not bool(meta["text_is_init"]):
            raise RuntimeError("kv_batch 要求文本 K/V 已在缓存里（自回放的预填充写过）")
        global_end = int(meta["global_end_index"].item())
        if int(meta["local_end_index"].item()) != global_end:
            raise RuntimeError("没有滑窗淘汰，local_end_index 必须等于 global_end_index")
        if global_end != len(cached_kind) * P:
            raise RuntimeError(
                f"缓存下标 global_end_index={global_end} 与记录的 {len(cached_kind)} 帧对不上")
        for c in kv_cache[1:]:
            if (tuple(c["frame_kind"]) != cached_kind or tuple(c["frame_block"]) != cached_block
                    or not bool(c["text_is_init"])):
                raise RuntimeError("各层 KV 缓存的写入记录不一致")
        cur_kind = tuple(int(k) for k in causal_layout.frame_kind)
        cur_block = tuple(int(b) for b in causal_layout.frame_block)
        if any(k != NOISY for k in cur_kind):
            raise ValueError(f"kv_batch 只放加噪帧，收到 kind={cur_kind}")
        if cur_block[0] < 1 or any(b1 < b0 for b0, b1 in zip(cur_block, cur_block[1:])):
            raise ValueError(f"kv_batch 的块号必须 >= 1 且不降，收到 {cur_block}")
        start_frame = current_start // P
        runs = _runs_of(cur_block)


        f0_last = start_frame + runs[-1][0]
        if f0_last > len(cached_kind):
            raise RuntimeError(
                f"最后一块从第 {f0_last} 帧开始，缓存只写到 {len(cached_kind)} 帧，干净上下文不全")
        if any(k != CLEAN for k in cached_kind[:f0_last]):
            raise RuntimeError(
                f"kv_batch 只读干净上下文，要读的前 {f0_last} 帧里还有加噪帧：{cached_kind}")
        read_block = cached_block[:f0_last]
        if any(b1 - b0 not in (0, 1) for b0, b1 in zip(read_block, read_block[1:])) \
                or (read_block and read_block[0] != 0):
            raise RuntimeError(f"缓存里的块号不是从 0 起逐块递增：{cached_block}")
        groups = []
        for r0, r1 in runs:
            b = cur_block[r0]
            f0 = start_frame + r0


            if any(cb >= b for cb in cached_block[:f0]) or any(
                    cb < b for cb in cached_block[f0:f0_last]):
                raise RuntimeError(
                    f"块 {b} 的干净上下文不是缓存前 {f0} 帧：缓存块号 {cached_block}")
            groups.append((r0 * P, r1 * P, f0 * P))

            vkind = cached_kind[:f0] + cur_kind[r0:r1]
            vblock = cached_block[:f0] + cur_block[r0:r1]
            virtual = CausalLayout(vkind, vblock)
            want = ((0, (f0 + r1 - r0) * P + L),)
            for q0, q1, kr in build_attention_groups(virtual, P, L):
                if q0 >= f0 * P and q1 <= (f0 + r1 - r0) * P and tuple(kr) != want:
                    raise RuntimeError(
                        f"kv_batch 的分组与可见性规则不符：块 {b} 按 build_attention_groups "
                        f"应看 {kr}，这里会让它看 {want}")


        patch_tokens = hidden_states.reshape(B, C, gt, pF, gh, pH, gw, pW)
        patch_tokens = patch_tokens.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(
            B, n_video, pF * pH * pW * C)
        joint = self.patch_embedder(patch_tokens)
        hand_injector, hand_inject_ctx, hand_inject_gate = self._prepare_causal_hand_points(
            uv=hand_points_uv, state=hand_points_state, pane=hand_points_pane,
            frame_indices=hand_point_frame_indices, gt=gt, gh=gh, gw=gw, device=device)
        joint_seq_len = joint.shape[1]

        if video_time_positions is not None:
            tp = video_time_positions.reshape(-1).to(device=device, dtype=torch.float32)
            if tp.numel() != gt:
                raise ValueError(f"video_time_positions has {tp.numel()} entries, expected {gt}")
            video_time_indices = L + 1 + tp
        else:
            video_time_indices = (torch.arange(gt, device=device, dtype=torch.int32)
                                  + (start_frame + L + 1))
        rotary = self.rope(make_joint_position_ids(
            L, gt, gh, gw, device, video_time_indices=video_time_indices,
            video_rope_layout=self._video_rope_layout if self._video_rope_per_view else None))
        rotary = rotary[:joint_seq_len].unsqueeze(0)

        if prope_mats is not None:
            grouped_prope = prope_mats.ndim == 6
            expected_tail = (4, 3, 4, 4) if grouped_prope else (3, 4, 4)
            if prope_mats.ndim not in (5, 6) or prope_mats.shape[2:] != expected_tail:
                raise ValueError(
                    "prope_mats must be (B,S,3,4,4) or (B,S,4,3,4,4), "
                    f"with stack(P,P^T,P^-1), got {tuple(prope_mats.shape)}")
            if prope_mats.shape[0] != B or prope_mats.shape[1] != n_video + L:
                raise ValueError(
                    f"kv_batch 的 prope_mats 覆盖 [本次视频 {n_video}; 文本 {L}] 共 "
                    f"{n_video + L} 个 token，收到 {tuple(prope_mats.shape)}")
            head_dim = self.config.hidden_size // self.config.num_attention_heads
            if (grouped_prope and head_dim % 16 != 0) or head_dim % 4 != 0:
                raise ValueError(f"PRoPE head_dim {head_dim} 不满足分组要求")
            prope_mats = prope_mats[:, :joint_seq_len]


        t_all = torch.cat([
            timestep.reshape(-1).float(),
            torch.zeros(1, device=timestep.device, dtype=torch.float32),
        ])
        all_emb = self.time_embedder(self.time_proj(t_all))
        temb_input = all_emb[:-1].reshape(B, gt, -1).repeat_interleave(P, dim=1)
        temb6 = self.time_modulation(temb_input.reshape(B * joint_seq_len, -1))


        shared_action_cross = self.config.a2v_action_inject == "shared_cross_attn"
        action_context = action_ctx_gate = action_q_rotary = action_k_rotary = None
        action_groups = None
        if shared_action_cross:
            present = action_cross_values is not None
            if present:
                if (action_cross_values.ndim != 3
                        or action_cross_values.shape[0] != B
                        or action_cross_values.shape[-1] != 66
                        or action_cross_values.shape[1] == 0):
                    raise ValueError("action_cross_values must have shape (1, La, 66), La>0")
                if action_cross_time_positions is None:
                    raise ValueError("action_cross_values requires action_cross_time_positions")
                values = action_cross_values.to(device=device)
                times = torch.as_tensor(
                    action_cross_time_positions, device=device, dtype=torch.float32)
                if times.ndim != 1 or times.numel() != values.shape[1]:
                    raise ValueError("action_cross_time_positions must have shape (La,)")
            else:
                if action_cross_time_positions is not None:
                    raise ValueError("action_cross_time_positions requires action_cross_values")
                values = torch.zeros((B, 1, 66), device=device, dtype=torch.float32)
                times = torch.zeros((1,), device=device, dtype=torch.float32)
            if (not isinstance(crossattn_cache, (list, tuple))
                    or len(crossattn_cache) != len(self.blocks)
                    or not all(bool(c["is_init"]) for c in crossattn_cache)):
                raise ValueError(
                    "kv_batch 的动作 K/V 必须读自回放那一份已初始化的 crossattn_cache"
                    "（逐块带梯度走 KV 路径时动作 K/V 同样来自缓存）")
            domain = torch.zeros((B,), device=device, dtype=torch.long)


            action_context = (
                self._action_proj_in(values, domain) + self.action_modality_embed
            ).to(joint.dtype)
            action_ctx_gate = torch.zeros(
                (B, joint_seq_len, 1), device=device, dtype=joint.dtype)
            action_ctx_gate[:, :n_video] = float(present)
            temporal_width = self.rope.axes_dims[0] // 2
            action_q_rotary = torch.cat([
                rotary[..., :temporal_width],
                torch.ones_like(rotary[..., temporal_width:]),
            ], dim=-1)
            key_positions = torch.stack([
                times + float(L + 1), torch.zeros_like(times), torch.zeros_like(times),
            ], dim=-1)
            action_k_rotary = self.rope(key_positions).unsqueeze(0)
            if present and causal_layout.frame_action_limit is not None:
                action_groups = build_action_groups(
                    causal_layout, P, 0, int(values.shape[1]))
        elif action_cross_values is not None or action_cross_time_positions is not None:
            raise ValueError("action_cross_values requires a2v_action_inject=shared_cross_attn")
        elif crossattn_cache is not None:
            raise ValueError("crossattn_cache 只给共享动作交叉注意力用")

        groups = tuple(groups)
        for i, block in enumerate(self.blocks):
            if hand_injector is not None:
                head = joint[:, :n_video]
                new_head = hand_injector.apply_block(i, head, hand_inject_ctx)
                joint = torch.cat([
                    torch.where(hand_inject_gate, new_head.to(joint.dtype), head),
                    joint[:, n_video:]], dim=1)
            layer_cache = kv_cache[i]
            joint = block(
                joint,
                temb6,
                rotary,
                None,
                None,
                prope_mats=prope_mats,
                action_ctx=action_context,
                action_ctx_gate=action_ctx_gate,
                action_q_rotary=action_q_rotary,
                action_k_rotary=action_k_rotary,
                action_groups=action_groups,
                crossattn_cache=None if crossattn_cache is None else crossattn_cache[i],
                kv_batch=_ReadOnlyKV(
                    layer_cache["k"], layer_cache["v"], layer_cache["text_k"],
                    layer_cache["text_v"], groups),
            )

        final_mod = self.norm_out_modulation(temb_input.reshape(B * joint_seq_len, -1))
        shift, scale = final_mod.reshape(B, joint_seq_len, -1).chunk(2, dim=-1)
        final_hidden = self.norm_out(joint) * (1.0 + scale) + shift
        projected = self.proj_out(final_hidden.to(self.proj_out.weight.dtype))
        x = projected[:, :n_video]
        Cout = self.config.out_channels
        x = x.reshape(B, gt, gh, gw, pF, pH, pW, Cout)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, Cout, T, H, W)
        if not return_dict:
            return (x,)
        return Transformer2DModelOutput(sample=x)

    def forward(
        self,
        hidden_states: torch.Tensor,             # (B, C, T, H, W)
        timestep: torch.Tensor,                  # (B,) ∈ [0, 1000](= sigma*1000); or (B, T//pF) per latent frame
        encoder_hidden_states: torch.Tensor,     # (B, L, text_dim)
        encoder_attention_mask: Optional[torch.Tensor] = None,  # (B, L) 1=valid
        return_dict: bool = True,
        video_time_positions: Optional[torch.Tensor] = None,  # (grid_t,) float RoPE-unit times for the plain path
        prope_mats: Optional[torch.Tensor] = None,   # (B,S,3,4,4) full PRoPE or (B,S,4,3,4,4) grouped Q/K-only; one fullgraph-safe tensor
        action_x_t: Optional[torch.Tensor] = None,
        action_timestep: Optional[torch.Tensor] = None,
        action_domain_id: Optional[torch.Tensor] = None,
        action_time_positions: Optional[torch.Tensor] = None,
        video_keep_index: Optional[torch.Tensor] = None,
        action_cross_values: Optional[torch.Tensor] = None,
        action_cross_time_positions: Optional[torch.Tensor] = None,
        hand_points_uv: Optional[torch.Tensor] = None,
        hand_points_state: Optional[torch.Tensor] = None,
        hand_points_pane: Optional[Tuple[int, int, int, int]] = None,
        hand_point_frame_indices: Optional[torch.Tensor] = None,  # original latent row for each causal input row
        causal_layout: Optional[CausalLayout] = None,
        kv_cache: Optional[list] = None,
        crossattn_cache: Optional[list] = None,
        current_start: Optional[int] = None,
        kv_time_rows: Optional[int] = None,
        kv_batch: bool = False,
    ):
        if kv_batch:
            if kv_cache is None:
                raise ValueError("kv_batch=True 要同时给 kv_cache（自回放写好的干净缓存）")
            if kv_time_rows is not None:
                raise ValueError("kv_batch 不接 kv_time_rows")
            return self._forward_kv_batch(
                hidden_states, timestep, encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask, return_dict=return_dict,
                video_time_positions=video_time_positions, prope_mats=prope_mats,
                action_x_t=action_x_t, action_timestep=action_timestep,
                action_domain_id=action_domain_id,
                action_time_positions=action_time_positions,
                video_keep_index=video_keep_index,
                action_cross_values=action_cross_values,
                action_cross_time_positions=action_cross_time_positions,
                causal_layout=causal_layout, kv_cache=kv_cache,
                crossattn_cache=crossattn_cache, current_start=current_start,
                hand_points_uv=hand_points_uv, hand_points_state=hand_points_state,
                hand_points_pane=hand_points_pane,
                hand_point_frame_indices=hand_point_frame_indices)
        if kv_cache is not None:


            return self._forward_inference(
                hidden_states, timestep, encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask, return_dict=return_dict,
                video_time_positions=video_time_positions, prope_mats=prope_mats,
                action_x_t=action_x_t, action_timestep=action_timestep,
                action_domain_id=action_domain_id,
                action_time_positions=action_time_positions,
                video_keep_index=video_keep_index,
                action_cross_values=action_cross_values,
                action_cross_time_positions=action_cross_time_positions,
                causal_layout=causal_layout, kv_cache=kv_cache,
                crossattn_cache=crossattn_cache, current_start=current_start,
                kv_time_rows=kv_time_rows,
                hand_points_uv=hand_points_uv, hand_points_state=hand_points_state,
                hand_points_pane=hand_points_pane,
                hand_point_frame_indices=hand_point_frame_indices)
        if crossattn_cache is not None or current_start is not None or kv_time_rows is not None:
            raise ValueError("crossattn_cache/current_start/kv_time_rows 只能与 kv_cache 一起传")
        if hand_point_frame_indices is not None and causal_layout is None:
            raise ValueError("hand_point_frame_indices requires causal_layout")
        B, C, T, H, W = hidden_states.shape
        pF, pH, pW = self.config.patch_size
        gt, gh, gw = T // pF, H // pH, W // pW
        n_video = gt * gh * gw


        n_kept = n_video
        if video_keep_index is not None:
            keep = torch.as_tensor(video_keep_index)
            if keep.dtype == torch.bool:
                raise TypeError(
                    "video_keep_index 要的是递增的 long 下标,不是布尔掩码;"
                    "调用方用 prope.keep_index_from_mask 转一次")
            if keep.ndim != 1 or keep.numel() == 0:
                raise ValueError(
                    "video_keep_index 必须是非空的一维 long 张量,收到 "
                    f"{tuple(keep.shape)}")
            keep = keep.to(device=hidden_states.device, dtype=torch.long)
            if int(keep.min()) < 0 or int(keep.max()) >= n_video:
                raise ValueError(
                    f"video_keep_index 越界:[{int(keep.min())}, "
                    f"{int(keep.max())}] 不在 [0, {n_video}) 内"
                    f"(gt {gt} x gh {gh} x gw {gw})")
            if keep.numel() > 1 and not bool((keep[1:] > keep[:-1]).all()):


                raise ValueError("video_keep_index 必须严格递增且不重复")
            video_keep_index = keep
            n_kept = int(keep.numel())
        L = encoder_hidden_states.shape[1]
        device = hidden_states.device
        if encoder_attention_mask is not None:
            text_lens = encoder_attention_mask.sum(dim=-1).long()
        else:
            text_lens = torch.full((B,), L, dtype=torch.long, device=device)
        text_lens_list = [int(v) for v in text_lens.detach().cpu().tolist()]
        packed_batch = B > 1
        action_context = None
        shared_action_cross = self.config.a2v_action_inject == "shared_cross_attn"
        if shared_action_cross:
            if packed_batch or getattr(self, "_parallel_config", None) is not None:
                raise ValueError("shared_cross_attn requires batch size 1 and no context parallel")
            if action_cross_values is not None and action_x_t is not None:
                raise ValueError("clean action_cross_values cannot accompany action_x_t")
            if action_cross_values is None and action_cross_time_positions is not None:
                raise ValueError("action_cross_time_positions requires action_cross_values")
        elif action_cross_values is not None or action_cross_time_positions is not None:
            raise ValueError("action_cross_values requires a2v_action_inject=shared_cross_attn")


        hand_point_mode = str(getattr(self.config, "a2v_hand_points_inject", "none"))
        points_given = (hand_points_uv is not None or hand_points_state is not None
                        or hand_points_pane is not None)
        if hand_point_mode == "none":
            if points_given:
                raise ValueError(
                    "hand_points_* requires a2v_hand_points_inject != none")
        else:
            if points_given and (hand_points_uv is None or hand_points_state is None
                                 or hand_points_pane is None):
                raise ValueError(
                    "hand_points_uv, hand_points_state and hand_points_pane go together")
            if str(getattr(self.config, "a2v_action_inject", "none")) == "shared_cross_attn":
                if points_given and action_cross_values is None:
                    raise ValueError(
                        "hand points require the clean a2v action context "
                        "(action_cross_values): v2a and action-free passes must not "
                        "see any hand point")
                if action_cross_values is not None and not points_given:
                    raise ValueError(
                        "this model has a hand point branch: an a2v pass with "
                        "action_cross_values must also pass hand_points_* (all-absent "
                        "points are fine), otherwise the branch silently turns off")
            elif points_given and action_x_t is not None:


                raise ValueError(
                    "hand points must not be passed on a v2a pass (action_x_t present)")
        if video_keep_index is not None:


            if packed_batch:
                raise ValueError(
                    "video_keep_index is not supported on the packed-batch "
                    f"path (B={B}); the per-sample span bookkeeping there "
                    "assumes the full video grid")
            if getattr(self, "_parallel_config", None) is not None:
                raise ValueError(
                    "video_keep_index does not support context parallel")

        if causal_layout is not None:


            if not isinstance(causal_layout, CausalLayout):
                raise TypeError("causal_layout 必须是 CausalLayout")
            if packed_batch or getattr(self, "_parallel_config", None) is not None:
                raise ValueError("causal_layout requires batch size 1 and no context parallel")
            if video_keep_index is not None:
                raise ValueError("causal_layout does not support video_keep_index")
            if action_x_t is not None:
                raise ValueError("causal_layout does not support action_x_t (v2a stays bidirectional)")
            if encoder_attention_mask is not None and bool((text_lens < L).any()):
                raise ValueError("causal_layout requires unpadded text")
            if causal_layout.num_frames != gt:
                raise ValueError(
                    f"causal_layout has {causal_layout.num_frames} frames, hidden_states has {gt}")
            if timestep.ndim != 2 or tuple(timestep.shape) != (B, gt):
                raise ValueError(
                    f"causal_layout expects a per-frame timestep ({B}, {gt}), got {tuple(timestep.shape)}")


        action_seg_len = 0
        if action_x_t is not None:
            if not bool(getattr(self.config, "action_target", False)):
                raise ValueError(
                    "action_x_t passed but config.action_target is False -- "
                    "the model has no action2llm/llm2action modules"
                )
            if packed_batch:
                raise ValueError("action_x_t requires batch size 1")


            #

            if getattr(self, "_parallel_config", None) is not None:
                raise ValueError(
                    "action_x_t does not support context parallel"
                )
            if return_dict:
                raise ValueError(
                    "action_x_t requires return_dict=False (the forward "
                    "returns the (video, action_velocity) tuple)"
                )
            if encoder_attention_mask is not None and bool(
                (text_lens < L).any()
            ):
                raise ValueError(
                    "action_x_t requires unpadded text (the padding key_mask "
                    "does not account for the action segment)"
                )
            if (
                action_x_t.ndim != 3
                or action_x_t.shape[0] != B
                or action_x_t.shape[-1] != int(self.config.action_dim)
            ):
                raise ValueError(
                    f"action_x_t must be (B, La, {self.config.action_dim}), "
                    f"got {tuple(action_x_t.shape)}"
                )
            if action_time_positions is None and action_x_t.shape[1] != gt:


                raise ValueError(
                    f"action_x_t has {action_x_t.shape[1]} tokens, expected "
                    f"one per latent frame ({gt}); pass action_time_positions "
                    "for the frame-rate layout"
                )
            action_seg_len = int(action_x_t.shape[1])
            if action_time_positions is not None:
                atp = torch.as_tensor(action_time_positions)
                if atp.numel() != action_seg_len:
                    raise ValueError(
                        f"action_time_positions has {atp.numel()} entries but "
                        f"action_x_t has {action_seg_len} tokens"
                    )
        if action_timestep is not None and action_x_t is None:


            raise ValueError(
                "action_timestep requires action_x_t (there is no action "
                "segment to apply it to)"
            )

        # patchify: token order (f h w), feature order (pf ph pw c) -- matches patchify_and_embed
        patch_tokens = hidden_states.reshape(B, C, gt, pF, gh, pH, gw, pW)
        patch_tokens = patch_tokens.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(
            B,
            n_video,
            pF * pH * pW * C,
        )
        if packed_batch:
            packed_patch_tokens = patch_tokens.reshape(1, B * n_video, -1)
            x = torch.cat(
                [self.patch_embedder(patch_tokens[i : i + 1]) for i in range(B)],
                dim=1,
            )
        else:
            x = self.patch_embedder(patch_tokens)
            if video_keep_index is not None:


                x = x.index_select(1, video_keep_index)


        hand_injector = None
        hand_inject_ctx = hand_inject_gate = None
        if causal_layout is not None:
            hand_injector, hand_inject_ctx, hand_inject_gate = self._prepare_causal_hand_points(
                uv=hand_points_uv, state=hand_points_state, pane=hand_points_pane,
                frame_indices=hand_point_frame_indices, gt=gt, gh=gh, gw=gw, device=device)
        elif hand_point_mode != "none" and not is_xattn_mode(hand_point_mode):
            if packed_batch:
                raise ValueError("hand point injectors require batch size 1")
            hand_injector = getattr(self, HAND_INJECTOR_ATTR)
            hand_inject_ctx, hand_inject_gate = self._hand_injector_prepare(
                hand_injector, uv=hand_points_uv, state=hand_points_state,
                pane=hand_points_pane, gt=gt, gh=gh, gw=gw, n_video=n_video,
                n_kept=n_kept, keep_index=video_keep_index, device=device)
            if _injector_overrides(hand_injector, "apply_input"):
                new_x = hand_injector.apply_input(x, hand_inject_ctx)
                if tuple(new_x.shape) != tuple(x.shape):
                    raise ValueError(
                        f"apply_input 返回 {tuple(new_x.shape)}，应与输入 {tuple(x.shape)} 同形")
                x = torch.where(hand_inject_gate, new_x.to(x.dtype), x)

        if packed_batch:
            text_parts = [
                self.text_embedder(encoder_hidden_states[i : i + 1, : text_lens_list[i], :])
                for i in range(B)
            ]
            text = torch.cat(text_parts, dim=1)
            joint = _cat_interleave(
                x,
                [n_video] * B,
                text,
                text_lens_list,
            )
        else:
            text = self.text_embedder(encoder_hidden_states)
            if action_seg_len:


                act_tokens = (
                    self._action_proj_in(action_x_t, action_domain_id)
                    + self.action_modality_embed
                ).to(text.dtype)
                joint = torch.cat([x, act_tokens, text], dim=1)
            else:
                joint = torch.cat([x, text], dim=1)  # [video; text]
        joint_seq_len = joint.shape[1]

        tp = None
        if video_time_positions is not None:
            tp = video_time_positions.reshape(-1).to(device=device, dtype=torch.float32)
            if tp.numel() != gt:
                raise ValueError(
                    f"video_time_positions has {tp.numel()} entries, expected {gt}"
                )

        # Per-sample RoPE: video t-axis start = real text length of this sample + 1


        joint_position_ids = [
            make_joint_position_ids(
                text_lens_list[i], gt, gh, gw, device,
                video_time_indices=(
                    None if tp is None
                    else text_lens_list[i] + 1 + tp
                ),
                action_segment_len=action_seg_len,
                action_time_indices=action_time_positions,
                video_rope_layout=self._video_rope_layout if self._video_rope_per_view else None,
            )
            for i in range(B)
        ]
        rotary_parts = [self.rope(ids) for ids in joint_position_ids]
        if packed_batch:
            rotary = torch.cat(rotary_parts, dim=0).unsqueeze(0)
        else:
            rotary = torch.stack(rotary_parts, dim=0)  # (B, S, head_dim/2) complex64
        if video_keep_index is not None:


            _tail = torch.arange(
                n_video, rotary.shape[1], device=rotary.device,
                dtype=torch.long)
            rotary = rotary.index_select(
                1, torch.cat([video_keep_index, _tail]))

        if prope_mats is not None:
            grouped_prope = prope_mats.ndim == 6
            expected_tail = (4, 3, 4, 4) if grouped_prope else (3, 4, 4)
            if (prope_mats.ndim not in (5, 6)
                    or prope_mats.shape[2:] != expected_tail):
                raise ValueError(
                    "prope_mats must be (B,S,3,4,4) or (B,S,4,3,4,4), "
                    f"with stack(P,P^T,P^-1), got {tuple(prope_mats.shape)}"
                )
            if grouped_prope and prope_mats.shape[0] != B:
                raise ValueError("prope_mats batch dimension must match hidden_states")
            if packed_batch:


                raise ValueError(
                    "prope_mats is not supported on the packed-batch path "
                    f"(B={B}); per-token geometry has no per-sample span "
                    "bookkeeping there"
                )
            if prope_mats.shape[1] != joint_seq_len:


                raise ValueError(
                    f"prope_mats covers {prope_mats.shape[1]} tokens, expected "
                    f"the joint sequence length {joint_seq_len} "
                    f"(video={n_kept}"
                    + ("" if video_keep_index is None else
                       f" = {n_video} 满格减去 {n_video - n_kept} 个留空窗格")
                    + f" = gt {gt} x gh {gh} x gw {gw}, "
                    f"action={action_seg_len}, text={text_lens_list[0]})"
                )
            head_dim = self.config.hidden_size // self.config.num_attention_heads
            if grouped_prope and head_dim % 16 != 0:
                raise ValueError(
                    f"grouped PRoPE requires head_dim divisible by 16, got {head_dim}"
                )
            if head_dim % 4 != 0:
                raise ValueError(
                    f"PRoPE requires head_dim divisible by 4, got {head_dim}"
                )

        parallel_config = getattr(self, "_parallel_config", None)
        use_packed_attention = parallel_config is not None

        attention_mask = None
        moe_padding_mask = None
        packed_indices = None
        has_padding = encoder_attention_mask is not None and bool((text_lens < L).any())
        if packed_batch or use_packed_attention:
            sample_seq_lens = [n_video + text_len for text_len in text_lens_list]
            cu_seqlens = torch.zeros(B + 1, device=device, dtype=torch.int32)
            cu_seqlens[1:] = torch.cumsum(
                torch.tensor(sample_seq_lens, device=device, dtype=torch.int32),
                dim=0,
            )
            packed_indices = {
                "cu_seqlens_kv": cu_seqlens,
                "max_seqlen_in_batch_kv": max(sample_seq_lens),
            }
            has_padding = False
        if has_padding:
            key_mask = torch.cat(
                [torch.ones(B, n_kept, dtype=torch.bool, device=device),
                 encoder_attention_mask.bool()],
                dim=1,
            )
            attention_mask = key_mask[:, None, None, :]      # (B,1,1,S) → SDPA broadcast
            moe_padding_mask = key_mask.reshape(-1).float()  # (B*S,)
        packed_cp = packed_indices is not None and parallel_config is not None
        padding_size = 0
        if packed_cp:
            cp_config = parallel_config.context_parallel_config
            cp_world_size = int(getattr(cp_config, "ulysses_degree", getattr(cp_config, "_world_size", 1)))
            padding_size = (cp_world_size - (joint_seq_len % cp_world_size)) % cp_world_size
            if padding_size:
                joint = torch.cat(
                    [
                        joint,
                        torch.zeros(
                            joint.shape[0],
                            padding_size,
                            joint.shape[2],
                            device=joint.device,
                            dtype=joint.dtype,
                        ),
                    ],
                    dim=1,
                )
                rotary = torch.cat(
                    [
                        rotary,
                        torch.zeros(
                            rotary.shape[0],
                            padding_size,
                            rotary.shape[2],
                            device=rotary.device,
                            dtype=rotary.dtype,
                        ),
                    ],
                    dim=1,
                )
                if prope_mats is not None:
                    # Padding tokens form their own varlen segment; identity
                    # matrices make the transform an exact no-op on them.
                    prope_mats = torch.cat(
                        [
                            prope_mats,
                            torch.eye(
                                4,
                                device=prope_mats.device,
                                dtype=prope_mats.dtype,
                            ).expand(
                                prope_mats.shape[0], padding_size,
                                *prope_mats.shape[2:]
                            ),
                        ],
                        dim=1,
                    )
                if packed_indices is None:
                    raise RuntimeError("packed_indices must be initialized for packed context parallel.")
                packed_indices["cu_seqlens_kv"] = torch.cat(
                    [
                        packed_indices["cu_seqlens_kv"],
                        packed_indices["cu_seqlens_kv"][-1:] + padding_size,
                    ],
                    dim=0,
                )
                packed_indices["max_seqlen_in_batch_kv"] = max(
                    int(packed_indices["max_seqlen_in_batch_kv"]),
                    int(padding_size),
                )
                joint_seq_len = joint.shape[1]

        if action_seg_len and action_timestep is None:


            #


            if timestep.ndim != 1 or timestep.shape[0] != B:
                raise ValueError(
                    "action_x_t expects the ACTION timestep as shape "
                    f"({B},), got {tuple(timestep.shape)}"
                )
            t_pair = self.time_embedder(
                self.time_proj(
                    torch.cat(
                        [torch.zeros_like(timestep.float()), timestep.float()]
                    )
                )
            )                                                            # (2, D)
            video_temb = t_pair[0:1].unsqueeze(1).expand(B, n_kept, -1)
            cond_temb = t_pair[1:2].unsqueeze(1).expand(
                B, action_seg_len + L, -1
            )
            temb_input = torch.cat([video_temb, cond_temb], dim=1)       # (B, S, D)
            temb6 = self.time_modulation(
                temb_input.reshape(B * joint_seq_len, -1)
            )
            temb6 = temb6.reshape(B, joint_seq_len, -1)
            timestep_for_embed = None
        elif action_seg_len:


            if timestep.ndim != 1 or timestep.shape[0] != B:
                raise ValueError(
                    "fip expects the VIDEO timestep as shape "
                    f"({B},), got {tuple(timestep.shape)}"
                )
            if action_timestep.ndim != 1 or action_timestep.shape[0] != B:
                raise ValueError(
                    "fip expects the ACTION timestep as shape "
                    f"({B},), got {tuple(action_timestep.shape)}"
                )
            t_pair = self.time_embedder(
                self.time_proj(
                    torch.cat([timestep.float(), action_timestep.float()])
                )
            )                                                            # (2, D)
            video_temb = t_pair[0:1].unsqueeze(1).expand(B, n_kept, -1)
            act_temb = t_pair[1:2].unsqueeze(1).expand(B, action_seg_len, -1)
            text_temb = t_pair[0:1].unsqueeze(1).expand(B, L, -1)
            temb_input = torch.cat(
                [video_temb, act_temb, text_temb], dim=1
            )                                                            # (B, S, D)
            temb6 = self.time_modulation(
                temb_input.reshape(B * joint_seq_len, -1)
            )
            temb6 = temb6.reshape(B, joint_seq_len, -1)
            timestep_for_embed = None
        elif timestep.ndim == 2:


            if timestep.shape != (B, gt):
                raise ValueError(
                    f"per-frame timestep must be (B, {gt}), got {tuple(timestep.shape)}"
                )
            if packed_batch:
                raise ValueError("per-frame timestep only supports batch size 1")
            if causal_layout is not None:


                t_all = torch.cat([
                    timestep.reshape(-1).float(),
                    torch.zeros(1, device=timestep.device, dtype=torch.float32),
                ])
                all_emb = self.time_embedder(self.time_proj(t_all))
                frame_emb = all_emb[:-1].reshape(B, gt, -1)
                text_temb = all_emb[-1:].unsqueeze(0).expand(B, L, -1)
            else:
                frame_emb = self.time_embedder(
                    self.time_proj(timestep.reshape(-1).float())
                ).reshape(B, gt, -1)                                         # (B, gt, D)
                text_temb = frame_emb[:, -1:, :].expand(B, L, -1)
            video_temb = frame_emb.repeat_interleave(gh * gw, dim=1)         # (B, n_video, D)
            if video_keep_index is not None:
                video_temb = video_temb.index_select(1, video_keep_index)
            temb_input = torch.cat([video_temb, text_temb], dim=1)           # (B, S, D)
            temb6 = self.time_modulation(temb_input.reshape(B * joint_seq_len, -1))
            temb6 = temb6.reshape(B, joint_seq_len, -1)
            timestep_for_embed = None
        else:
            timestep_for_embed = timestep.float()
        if timestep_for_embed is not None:
            timestep_proj = self.time_proj(timestep_for_embed)
            t_emb = self.time_embedder(timestep_proj)                        # (B, D)
        if timestep_for_embed is None:
            pass  # per-frame branch above already built temb_input / temb6
        elif packed_batch:
            temb_input = torch.cat(
                [
                    t_emb[i : i + 1].unsqueeze(1).expand(1, n_video + text_lens_list[i], -1)
                    for i in range(B)
                ],
                dim=1,
            )
            if padding_size:
                temb_input = torch.cat(
                    [
                        temb_input,
                        torch.zeros(
                            temb_input.shape[0],
                            padding_size,
                            temb_input.shape[2],
                            device=temb_input.device,
                            dtype=temb_input.dtype,
                        ),
                    ],
                    dim=1,
                )
            temb6 = self.time_modulation(temb_input.reshape(joint_seq_len, -1))
            temb6 = temb6.reshape(1, joint_seq_len, -1)
        else:
            temb_input = t_emb.unsqueeze(1).expand(B, joint_seq_len, -1)       # (B, S, D)
            temb6 = self.time_modulation(temb_input.reshape(B * joint_seq_len, -1))
            temb6 = temb6.reshape(B, joint_seq_len, -1)                        # (B, S, 6D)

        joint = self.cp_joint(joint)
        rotary = self.cp_rotary(rotary)
        if packed_cp:
            temb_input = self.cp_temb_input(temb_input)
        temb6 = self.cp_temb6(temb6)
        temb6 = temb6.reshape(temb6.shape[0] * temb6.shape[1], -1)
        if prope_mats is not None:
            prope_mats = self.cp_prope(prope_mats)

        action_ctx_gate = action_q_rotary = action_k_rotary = None
        if shared_action_cross:
            present = action_cross_values is not None
            if present:
                if (action_cross_values.ndim != 3
                        or action_cross_values.shape[0] != B
                        or action_cross_values.shape[-1] != 66
                        or action_cross_values.shape[1] == 0):
                    raise ValueError("action_cross_values must have shape (1, La, 66), La>0")
                if action_cross_time_positions is None:
                    raise ValueError("action_cross_values requires action_cross_time_positions")
                values = action_cross_values.to(device=device)
                times = torch.as_tensor(
                    action_cross_time_positions, device=device, dtype=torch.float32)
                if times.ndim != 1 or times.numel() != values.shape[1]:
                    raise ValueError("action_cross_time_positions must have shape (La,)")
                if not bool(torch.isfinite(times).all()):
                    raise ValueError("action_cross_time_positions must be finite")
                if times.numel() > 1 and not bool((times[1:] >= times[:-1]).all()):
                    raise ValueError("action_cross_time_positions must be non-decreasing")
            else:
                # No clean target is exposed in v2a. The dummy only maintains
                # the same per-block operations and gradient presence.
                values = torch.zeros((B, 1, 66), device=device, dtype=torch.float32)
                times = torch.zeros((1,), device=device, dtype=torch.float32)
            domain = torch.zeros((B,), device=device, dtype=torch.long)
            action_context = (
                self._action_proj_in(values, domain) + self.action_modality_embed
            ).to(joint.dtype)


            action_ctx_gate = torch.zeros(
                (B, joint.shape[1], 1), device=device, dtype=joint.dtype)
            action_ctx_gate[:, :n_kept] = float(present)
            temporal_width = self.rope.axes_dims[0] // 2
            action_q_rotary = torch.cat([
                rotary[..., :temporal_width],
                torch.ones_like(rotary[..., temporal_width:]),
            ], dim=-1)
            key_positions = torch.stack([
                times + float(text_lens_list[0] + 1),
                torch.zeros_like(times), torch.zeros_like(times),
            ], dim=-1)
            action_k_rotary = self.rope(key_positions).unsqueeze(0)

        attn_groups = action_groups = None
        if causal_layout is not None:
            if int(text_lens_list[0]) < 1:
                raise ValueError("causal_layout 要求文本至少 1 个 token（分组注意力的最后一段固定是文本）")
            attn_groups = build_attention_groups(
                causal_layout, gh * gw, text_lens_list[0])
            if (shared_action_cross and action_cross_values is not None
                    and causal_layout.frame_action_limit is not None):
                action_groups = build_action_groups(
                    causal_layout, gh * gw, text_lens_list[0],
                    int(action_cross_values.shape[1]))

        if action_context is not None:


            action_context = action_context.to(joint.dtype)

        point_kwargs = {}
        if is_xattn_mode(hand_point_mode):
            point_kwargs = self._hand_point_block_inputs(
                mode=hand_point_mode, uv=hand_points_uv, state=hand_points_state,
                pane=hand_points_pane, gt=gt, gh=gh, gw=gw, n_kept=n_kept,
                video_position_ids=joint_position_ids[0][:n_video],
                rotary=rotary, joint_len=joint.shape[1], joint_dtype=joint.dtype,
                device=device,
            )

        inject_block_kwargs = {}
        inject_apply_block = False
        inject_block_ctx = False
        if hand_injector is not None:
            inject_apply_block = _injector_overrides(hand_injector, "apply_block")
            if _injector_overrides(hand_injector, "modulate_block"):

                inject_block_kwargs = {
                    "hand_injector": hand_injector,
                    "hand_inject_ctx": _HandInjectCtx(hand_inject_ctx),
                    "hand_inject_gate": hand_inject_gate.expand(1, n_kept, 1),
                }
                inject_block_ctx = _injector_overrides(hand_injector, "block_ctx")
        for block_idx, block in enumerate(self.blocks):
            if inject_apply_block:

                head = joint[:, :n_kept]
                new_head = hand_injector.apply_block(block_idx, head, hand_inject_ctx)
                if tuple(new_head.shape) != tuple(head.shape):
                    raise ValueError(
                        f"apply_block 返回 {tuple(new_head.shape)}，应与输入 {tuple(head.shape)} 同形")
                joint = torch.cat(
                    [torch.where(hand_inject_gate, new_head.to(joint.dtype), head),
                     joint[:, n_kept:]], dim=1)
            if inject_block_ctx:


                extra = hand_injector.block_ctx(block_idx, hand_inject_ctx)
                inject_block_kwargs["hand_inject_ctx"] = _HandInjectCtx({**hand_inject_ctx, **extra})
            joint = block(
                joint,
                temb6,
                rotary,
                attention_mask,
                moe_padding_mask,
                packed_indices=packed_indices,
                parallel_config=parallel_config,
                prope_mats=prope_mats,
                action_ctx=action_context,
                action_ctx_gate=action_ctx_gate,
                action_q_rotary=action_q_rotary,
                action_k_rotary=action_k_rotary,
                **point_kwargs,
                **inject_block_kwargs,
                attn_groups=attn_groups,
                action_groups=action_groups,
            )
        if not packed_cp:
            joint = self.cp_out(joint)

        final_mod = self.norm_out_modulation(temb_input.reshape(joint.shape[0] * joint.shape[1], -1))
        shift, scale = final_mod.reshape(joint.shape[0], joint.shape[1], -1).chunk(2, dim=-1)
        final_hidden = self.norm_out(joint) * (1.0 + scale) + shift
        projected = self.proj_out(final_hidden.to(self.proj_out.weight.dtype))
        if packed_cp:
            projected = self.cp_out(projected)
            if padding_size:
                projected = projected[:, :-padding_size, :]
        if packed_batch:
            split_lengths: list[int] = []
            for text_len in text_lens_list:
                split_lengths.extend([n_video, text_len])
            parts = torch.split(projected, split_lengths, dim=1)
            x = torch.cat(parts[::2], dim=1).reshape(B, n_video, -1)
        else:
            x = projected[:, :n_kept]
            if video_keep_index is not None:


                x = torch.zeros(
                    B, n_video, x.shape[-1], device=x.device, dtype=x.dtype
                ).index_copy(1, video_keep_index, x)

        action_velocity = None
        if action_seg_len:


            act_hidden = final_hidden[:, n_kept:n_kept + action_seg_len]
            action_velocity = self._action_proj_out(act_hidden, action_domain_id)

        # unpatchify (matches the rearrange in postprocess)
        Cout = self.config.out_channels
        x = x.reshape(B, gt, gh, gw, pF, pH, pW, Cout)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, Cout, T, H, W)

        if action_seg_len:

            return (x, action_velocity)
        if not return_dict:
            return (x,)
        return Transformer2DModelOutput(sample=x)

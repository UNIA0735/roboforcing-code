# -*- coding: utf-8 -*-
""""""

from __future__ import annotations

import torch
import torch.nn as nn

from lingbot_video.hand_point_inject import HandPointInjector, register_hand_point_injector
from lingbot_video.hand_point_maps import (
    HAND_POINT_CHANNELS,
    HAND_POINT_IN_FRAME,
    latent_frame_indices,
)


HAND_POINT_OUT_OF_FRAME = 1

EMBED_DIM = 256

INIT_STD = 0.02

STATE_IN, STATE_OUT = 0, 1


def bilinear_splat_weights(uv, state, pane_xywh, grid_hw, token_px, latent_frames):
    """"""
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    tp = float(token_px)
    x0, y0, pw, ph = (int(v) for v in pane_xywh)
    if pw < tp or ph < tp:
        raise ValueError(f"头部窗格 {pane_xywh} 小于一个 token（{tp:g} 像素），没有格子可以散布")
    if x0 < 0 or y0 < 0 or x0 + pw > gw * tp or y0 + ph > gh * tp:
        raise ValueError(f"窗格 {pane_xywh} 超出 {gw * tp:g}x{gh * tp:g} 的画布")
    B, T = int(uv.shape[0]), int(uv.shape[1])
    idx = latent_frame_indices(latent_frames, T, device=uv.device)
    G = int(idx.numel())
    uv_l = uv[:, idx].to(torch.float32).reshape(B, G, HAND_POINT_CHANNELS, 2)
    st_l = state[:, idx].reshape(B, G, HAND_POINT_CHANNELS)
    in_frame = st_l == HAND_POINT_IN_FRAME
    out_frame = st_l == HAND_POINT_OUT_OF_FRAME
    half = tp / 2.0
    px = (uv_l[..., 0] + float(x0)).clamp(float(x0) + half, float(x0 + pw) - half)
    py = (uv_l[..., 1] + float(y0)).clamp(float(y0) + half, float(y0 + ph) - half)
    col = px / tp - 0.5                                             # (B, G, 42)
    row = py / tp - 0.5
    kx = torch.arange(gw, device=uv.device, dtype=torch.float32)
    ky = torch.arange(gh, device=uv.device, dtype=torch.float32)
    wx = (1.0 - (kx - col[..., None]).abs()).clamp_min(0.0)        # (B, G, 42, gw)
    wy = (1.0 - (ky - row[..., None]).abs()).clamp_min(0.0)        # (B, G, 42, gh)
    w = wy[..., :, None] * wx[..., None, :]                         # (B, G, 42, gh, gw)
    present = (in_frame | out_frame).to(torch.float32)
    return w * present[..., None, None], in_frame, out_frame


@register_hand_point_injector("joint_id_scatter")
class JointIdentityScatter(HandPointInjector):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.joint_embed = nn.Parameter(torch.empty(HAND_POINT_CHANNELS, EMBED_DIM))
        self.state_embed = nn.Parameter(torch.empty(2, EMBED_DIM))
        self.input_out = nn.Linear(EMBED_DIM, self.hidden_size)
        self.block_out = nn.ModuleList(
            nn.Linear(EMBED_DIM, self.hidden_size) for _ in range(self.num_layers))

    def init_extra_parameters_(self):
        nn.init.normal_(self.joint_embed, mean=0.0, std=INIT_STD)
        nn.init.normal_(self.state_embed, mean=0.0, std=INIT_STD)

    def zero_init_output_(self):
        for m in (self.input_out, *self.block_out):
            m.weight.zero_()
            m.bias.zero_()

    def prepare(self, points, canvas, grid, latent_frames, vae=None):
        gt, gh, gw = (int(v) for v in grid)
        w, in_frame, out_frame = bilinear_splat_weights(
            points["uv"], points["state"], points["pane"], (gh, gw), canvas["token_px"],
            latent_frames)                                          # (1, G, 42, gh, gw)
        emb = self.joint_embed

        vec = (emb[None, None]
               + in_frame[..., None].to(emb.dtype) * self.state_embed[STATE_IN]
               + out_frame[..., None].to(emb.dtype) * self.state_embed[STATE_OUT])   # (1, G, 42, D)
        feat = torch.einsum("bgkhw,bgkd->bghwd", w.to(emb.dtype), vec)              # (1, G, gh, gw, D)
        return {"feat": self.grid_to_tokens(feat, canvas)}                           # (1, N, D)

    def apply_input(self, tokens, ctx):
        return tokens + self.input_out(ctx["feat"].to(self.input_out.weight.dtype))

    def apply_block(self, i, x, ctx):
        out = self.block_out[i]
        return x + out(ctx["feat"].to(out.weight.dtype))


__all__ = [
    "EMBED_DIM",
    "HAND_POINT_OUT_OF_FRAME",
    "INIT_STD",
    "JointIdentityScatter",
    "bilinear_splat_weights",
]

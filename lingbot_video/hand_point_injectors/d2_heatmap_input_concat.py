# -*- coding: utf-8 -*-
""""""

from __future__ import annotations

import torch
import torch.nn as nn

from lingbot_video.hand_point_inject import HandPointInjector, register_hand_point_injector
from lingbot_video.hand_point_maps import (
    HAND_POINT_CHANNELS,
    HAND_POINT_IN_FRAME,
    HAND_REGION_THRESHOLD,
    latent_frame_indices,
    token_heatmaps,
)


INJECT_MODE = "heatmap_input_concat"


SIGMA_TOKENS = 1.0

CELL_THRESHOLD = HAND_REGION_THRESHOLD

N_FEAT = HAND_POINT_CHANNELS + 2
CH_CELL = HAND_POINT_CHANNELS          # 42
CH_FRAME = HAND_POINT_CHANNELS + 1     # 43


def heatmap_input_features(uv, state, pane_xywh, grid, token_px, latent_frames,
                           sigma_tokens: float = SIGMA_TOKENS) -> torch.Tensor:
    """"""
    gt, gh, gw = (int(g) for g in grid)
    if int(latent_frames) != gt:
        raise ValueError(f"latent_frames {latent_frames} 与网格时间维 {gt} 不一致")
    hm = token_heatmaps(uv, state, pane_xywh, (gh, gw), token_px, gt, sigma_tokens)  # (B, G, 42, gh, gw)
    B = int(hm.shape[0])
    idx = latent_frame_indices(gt, int(uv.shape[1]), device=uv.device)
    on = (state[:, idx] == HAND_POINT_IN_FRAME)                            # (B, G, 2, 21)
    cell = (hm.amax(dim=2, keepdim=True) > CELL_THRESHOLD).to(torch.float32)  # (B, G, 1, gh, gw)
    frame = on.flatten(2).any(-1).to(torch.float32)                        # (B, G)
    frame = frame[:, :, None, None, None].expand(B, gt, 1, gh, gw)
    feat = torch.cat([hm, cell, frame], dim=2)                             # (B, G, 44, gh, gw)
    return feat.permute(0, 1, 3, 4, 2).contiguous()                        # (B, G, gh, gw, 44)


@register_hand_point_injector(INJECT_MODE)
class HeatmapInputConcat(HandPointInjector):
    """"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.proj = nn.Linear(N_FEAT, self.hidden_size)

    def zero_init_output_(self) -> None:
        self.proj.weight.zero_()
        self.proj.bias.zero_()

    def prepare(self, points, canvas, grid, latent_frames, vae=None):
        with torch.no_grad():
            feat = heatmap_input_features(points["uv"], points["state"], points["pane"], grid,
                                          canvas["token_px"], latent_frames)
        return {"feat": self.grid_to_tokens(feat, canvas)}                 # (1, N, 44)

    def apply_input(self, tokens, ctx):
        w = self.proj.weight
        return tokens + self.proj(ctx["feat"].to(w.dtype))


__all__ = [
    "CELL_THRESHOLD", "CH_CELL", "CH_FRAME", "HeatmapInputConcat", "INJECT_MODE", "N_FEAT", "SIGMA_TOKENS",
    "heatmap_input_features",
]

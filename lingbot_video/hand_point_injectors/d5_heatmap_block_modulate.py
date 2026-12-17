# -*- coding: utf-8 -*-
""""""

import torch
import torch.nn as nn
import torch.nn.functional as F

from lingbot_video.hand_point_inject import HandPointInjector, register_hand_point_injector
from lingbot_video.hand_point_maps import token_heatmaps

SIGMA_TOKENS = 1.0
FEAT_CHANNELS = 44
FEAT_DIM = 256


@register_hand_point_injector("heatmap_block_modulate")
class HeatmapBlockModulate(HandPointInjector):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.mlp = nn.Sequential(nn.Linear(FEAT_CHANNELS, FEAT_DIM), nn.GELU(),
                                 nn.Linear(FEAT_DIM, FEAT_DIM), nn.GELU())
        self.mod = nn.ModuleList(nn.Linear(FEAT_DIM, 2 * self.hidden_size)
                                 for _ in range(self.num_layers))

    def zero_init_output_(self):
        for m in self.mod:
            m.weight.zero_()
            m.bias.zero_()

    def prepare(self, points, canvas, grid, latent_frames, vae=None):

        gt, gh, gw = grid
        hm = token_heatmaps(points["uv"], points["state"], points["pane"], (gh, gw),
                            canvas["token_px"], latent_frames, SIGMA_TOKENS)      # (1, gt, 42, gh, gw)
        any_pt = (hm.amax(2, keepdim=True) > 0.1).float()
        frame = (hm.flatten(2).amax(-1) > 0).float()[..., None, None, None].expand_as(any_pt)
        feat = torch.cat([hm, any_pt, frame], 2).permute(0, 1, 3, 4, 2)             # (1, gt, gh, gw, 44)
        feat = self.grid_to_tokens(feat, canvas).to(self.mod[0].weight.dtype)
        return {"feat": self.mlp(feat)}

    def block_ctx(self, i, ctx):
        return {"mod_w": self.mod[i].weight, "mod_b": self.mod[i].bias}

    def modulate_block(self, i, normed_x, ctx):

        w, b = ctx["mod_w"], ctx["mod_b"]
        scale, shift = F.linear(ctx["feat"].to(w.dtype), w, b).chunk(2, dim=-1)                  
        x = normed_x.to(scale.dtype)
        return x * (1 + scale) + shift

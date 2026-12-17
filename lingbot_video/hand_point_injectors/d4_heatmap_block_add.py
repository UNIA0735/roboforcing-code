# lingbot_video/hand_point_injectors/d4_heatmap_block_add.py
import torch
import torch.nn as nn
from lingbot_video.hand_point_inject import HandPointInjector, register_hand_point_injector
from lingbot_video.hand_point_maps import token_heatmaps

SIGMA_TOKENS = 1.0

@register_hand_point_injector("heatmap_block_add")
class HeatmapBlockAdd(HandPointInjector):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.mlp = nn.Sequential(nn.Linear(44, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.out = nn.ModuleList(nn.Linear(256, self.hidden_size) for _ in range(self.num_layers))

    def zero_init_output_(self):
        for m in self.out:
            m.weight.zero_()
            m.bias.zero_()

    def prepare(self, points, canvas, grid, latent_frames, vae=None):
        gt, gh, gw = grid
        hm, source_rows = token_heatmaps(
            points["uv"], points["state"], points["pane"], (gh, gw),
            canvas["token_px"], latent_frames, SIGMA_TOKENS,
            return_frame_indices=True)      # (1, gt, 42, gh, gw)
        any_pt = (hm.amax(2, keepdim=True) > 0.1).float()
        frame = (hm.flatten(2).amax(-1) > 0).float()[..., None, None, None].expand_as(any_pt)
        feat = torch.cat([hm, any_pt, frame], 2).permute(0, 1, 3, 4, 2)             # (1, gt, gh, gw, 44)
        feat = self.grid_to_tokens(feat, canvas).to(self.out[0].weight.dtype)
        return {"feat": self.mlp(feat), "source_rows": source_rows}

    def apply_block(self, i, x, ctx):
        return x + self.out[i](ctx["feat"])

# -*- coding: utf-8 -*-
""""""

from __future__ import annotations

import torch
import torch.nn as nn

from lingbot_video.hand_point_inject import HandPointInjector, register_hand_point_injector
from lingbot_video.hand_point_maps import HAND_POINT_CHANNELS, LATENT_STRIDE, pixel_heatmaps


INJECT_MODE = "heatmap_encoder_input"

HEATMAP_DOWNSCALE = 2

SIGMA_PX = 2.0

HEATMAP_GAIN = 8.0

ENC_CHANNELS = (128, 128, 256, 256)


ENC_LAYOUT = (
    ((LATENT_STRIDE, 4, 4), (LATENT_STRIDE, 2, 2), (0, 1, 1), LATENT_STRIDE - 1),
    ((3, 4, 4), (1, 2, 2), (0, 1, 1), 2),
    ((3, 4, 4), (1, 2, 2), (0, 1, 1), 2),
    ((1, 3, 3), (1, 1, 1), (0, 1, 1), 0),
)

ENC_SPATIAL_STRIDE = 8


def causal_time_pad(x: torch.Tensor, n: int) -> torch.Tensor:
    """"""
    if int(n) == 0:
        return x
    return torch.cat([x[:, :, :1].expand(-1, -1, int(n), -1, -1), x], dim=2)


def latent_group_of_frame(f: int) -> int:
    """"""
    f = int(f)
    return 0 if f == 0 else (f + LATENT_STRIDE - 1) // LATENT_STRIDE


@register_hand_point_injector(INJECT_MODE)
class HeatmapEncoderInput(HandPointInjector):
    """"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.token_px != HEATMAP_DOWNSCALE * ENC_SPATIAL_STRIDE:
            raise ValueError(
                f"{INJECT_MODE} 的编码器总步长是 {HEATMAP_DOWNSCALE}x{ENC_SPATIAL_STRIDE} = "
                f"{HEATMAP_DOWNSCALE * ENC_SPATIAL_STRIDE} 画布像素，要求一个 token 正好这么大，"
                f"收到 token_px={self.token_px}")
        if self.patch_size[0] != 1:
            raise ValueError(
                f"{INJECT_MODE} 假定时间维 patch 为 1（一个潜变量帧一个 token 帧），收到 {self.patch_size}")
        chans = (HAND_POINT_CHANNELS,) + tuple(ENC_CHANNELS)
        self.enc = nn.ModuleList(
            nn.Conv3d(chans[i], chans[i + 1], kernel_size=k, stride=s, padding=p)
            for i, (k, s, p, _) in enumerate(ENC_LAYOUT))
        self.time_pads = tuple(int(lay[3]) for lay in ENC_LAYOUT)
        self.act = nn.SiLU()
        self.out = nn.Linear(ENC_CHANNELS[-1], self.hidden_size)


    def init_extra_parameters_(self) -> None:
        for conv in self.enc:
            nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(conv.bias)

    def zero_init_output_(self) -> None:
        self.out.weight.zero_()
        self.out.bias.zero_()


    @staticmethod
    def heatmaps(points: dict, canvas: dict) -> torch.Tensor:
        """"""
        H, W = (int(v) for v in canvas["hw"])
        ds = HEATMAP_DOWNSCALE
        if H % ds or W % ds:
            raise ValueError(f"画布 {H}x{W} 不能被 {ds} 整除")
        h, w = H // ds, W // ds
        uv = points["uv"].to(torch.float32)
        x0, y0 = float(points["pane"][0]), float(points["pane"][1])
        origin = torch.tensor([x0, y0], device=uv.device, dtype=torch.float32)
        uv_canvas = (uv + origin) / float(ds)
        hm = pixel_heatmaps(uv_canvas, points["state"], (0, 0, w, h), (h, w), SIGMA_PX)
        return hm.permute(0, 2, 1, 3, 4)                     # (1, 42, T, h, w)

    def encode(self, hm: torch.Tensor, *, return_all: bool = False):
        """"""
        T = int(hm.shape[2])
        if (T - 1) % LATENT_STRIDE:
            raise ValueError(f"热力图 {T} 帧不符合 1+{LATENT_STRIDE}k")
        x = hm.to(self.enc[0].weight.dtype) * HEATMAP_GAIN
        outs = []
        for conv, pad in zip(self.enc, self.time_pads):
            x = self.act(conv(causal_time_pad(x, pad)))
            outs.append(x)
        return outs if return_all else x


    def prepare(self, points, canvas, grid, latent_frames, vae=None):
        gt, gh, gw = (int(v) for v in grid)
        feat = self.encode(self.heatmaps(points, canvas))     # (1, C, gt, gh, gw)
        want = (int(feat.shape[0]), ENC_CHANNELS[-1], gt, gh, gw)
        if tuple(feat.shape) != want:
            raise ValueError(
                f"{INJECT_MODE} 编码器输出 {tuple(feat.shape)}，与视频 token 网格要求的 {want} 对不上")
        feat = self.grid_to_tokens(feat.permute(0, 2, 3, 4, 1), canvas)   # (1, N, C)
        return {"feat": feat}

    def apply_input(self, tokens, ctx):
        return tokens + self.out(ctx["feat"].to(self.out.weight.dtype))


__all__ = [
    "ENC_CHANNELS",
    "ENC_LAYOUT",
    "HEATMAP_DOWNSCALE",
    "HEATMAP_GAIN",
    "HeatmapEncoderInput",
    "INJECT_MODE",
    "SIGMA_PX",
    "causal_time_pad",
    "latent_group_of_frame",
]

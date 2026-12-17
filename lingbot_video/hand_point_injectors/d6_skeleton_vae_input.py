# -*- coding: utf-8 -*-
""""""
from __future__ import annotations

import torch
import torch.nn as nn

from lingbot_video.hand_point_inject import HandPointInjector, register_hand_point_injector
from lingbot_video.hand_point_maps import skeleton_video


SKELETON_THICKNESS = 1
SKELETON_JOINT_RADIUS = 2


def patchify_latent(latent: torch.Tensor, patch_size) -> torch.Tensor:
    """"""
    pF, pH, pW = (int(p) for p in patch_size)
    B, C, T, H, W = (int(v) for v in latent.shape)
    if T % pF or H % pH or W % pW:
        raise ValueError(f"潜变量 {tuple(latent.shape)} 不能被 patch {tuple(patch_size)} 整除")
    gt, gh, gw = T // pF, H // pH, W // pW
    x = latent.reshape(B, C, gt, pF, gh, pH, gw, pW)
    x = x.permute(0, 2, 4, 6, 3, 5, 7, 1)
    return x.reshape(B, gt, gh, gw, pF * pH * pW * C)


@register_hand_point_injector("skeleton_vae_input")
class SkeletonVaeInput(HandPointInjector):
    """"""

    needs_vae = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        pF, pH, pW = self.patch_size
        self.patch_dim = self.in_channels * pF * pH * pW
        self.proj = nn.Linear(self.patch_dim, self.hidden_size)

    def zero_init_output_(self) -> None:
        self.proj.weight.zero_()
        self.proj.bias.zero_()

    def prepare(self, points, canvas, grid, latent_frames, vae=None):
        gt, gh, gw = (int(v) for v in grid)
        pF, pH, pW = self.patch_size
        uv = points["uv"]
        if not points["given"]:

            n = int(canvas["n_kept"])
            return {"skel_tokens": torch.zeros((1, n, self.patch_dim), device=uv.device,
                                               dtype=torch.float32)}
        if vae is None:
            raise RuntimeError("skeleton_vae_input 要 VAE 编码函数（needs_vae=True），框架没给")
        state = points["state"]
        pane = tuple(int(v) for v in points["pane"])
        hw = tuple(int(v) for v in canvas["hw"])
        keep = canvas.get("keep_index")
        hit = self._cache_lookup(vae, uv, state, pane, hw, (gt, gh, gw), keep)
        if hit is not None:
            return {"skel_tokens": hit}
        with torch.no_grad():
            pixels = skeleton_video(uv, state, pane, hw,
                                    thickness=SKELETON_THICKNESS,
                                    joint_radius=SKELETON_JOINT_RADIUS)    # (1, 3, T, H, W)
            latent = vae(pixels)
        want = (1, self.in_channels, gt * pF, gh * pH, gw * pW)
        if tuple(latent.shape) != want:
            raise ValueError(
                f"骨架潜变量形状 {tuple(latent.shape)} 与视频潜变量 {want} 不同："
                f"骨架视频 {tuple(pixels.shape)}、token 网格 {(gt, gh, gw)}、patch {self.patch_size}")
        feat = patchify_latent(latent.to(torch.float32), self.patch_size)   # (1, gt, gh, gw, D)
        tokens = self.grid_to_tokens(feat, canvas)                          # (1, n_kept, D)
        self._skel_cache = {"vae": vae, "uv": uv.detach().clone(), "state": state.detach().clone(),
                            "pane": pane, "hw": hw, "grid": (gt, gh, gw),
                            "keep": None if keep is None else keep.detach().clone(),
                            "tokens": tokens}
        return {"skel_tokens": tokens}

    def _cache_lookup(self, vae, uv, state, pane, hw, grid, keep):
        """"""
        c = getattr(self, "_skel_cache", None)
        if c is None or c["vae"] is not vae or c["pane"] != pane or c["hw"] != hw \
                or c["grid"] != grid:
            return None
        if c["uv"].shape != uv.shape or c["uv"].device != uv.device \
                or c["state"].shape != state.shape:
            return None
        if (c["keep"] is None) != (keep is None):
            return None
        if keep is not None and (c["keep"].shape != keep.shape or not torch.equal(c["keep"], keep)):
            return None
        if not (torch.equal(c["uv"], uv) and torch.equal(c["state"], state)):
            return None
        return c["tokens"]

    def apply_input(self, tokens, ctx):
        z = ctx["skel_tokens"]
        return tokens + self.proj(z.to(self.proj.weight.dtype))

# -*- coding: utf-8 -*-
""""""

from __future__ import annotations

import importlib
import pkgutil
from typing import Callable, Optional

import torch
import torch.nn as nn


HAND_INJECTOR_ATTR = "hand_injector"

XATTN_INJECT_MODES = ("xattn_rope3d", "xattn_time_only")

INJECTOR_PACKAGE = "lingbot_video.hand_point_injectors"


HAND_POINT_INJECTORS: dict[str, type] = {}
_DISCOVERED = False


class HandInjectCtx:
    """"""

    def __init__(self, data: dict):
        self.data = data


class HandPointInjector(nn.Module):
    """"""


    needs_vae: bool = False

    def __init__(self, *, hidden_size: int, num_layers: int, num_heads: int,
                 in_channels: int, patch_size, token_px: int):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.in_channels = int(in_channels)
        self.patch_size = tuple(int(p) for p in patch_size)
        self.token_px = int(token_px)


    def prepare(self, points: dict, canvas: dict, grid: tuple, latent_frames: int,
                vae: Optional[Callable] = None) -> dict:
        """"""
        return {}

    def apply_input(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        return tokens

    def apply_block(self, i: int, x: torch.Tensor, ctx: dict) -> torch.Tensor:
        return x

    def modulate_block(self, i: int, normed_x: torch.Tensor, ctx: dict) -> torch.Tensor:
        return normed_x

    def block_ctx(self, i: int, ctx: dict) -> dict:
        """"""
        return {}


    def zero_init_output_(self) -> None:
        """"""
        if any(True for _ in self.parameters()):
            raise NotImplementedError(
                f"{type(self).__name__} defines parameters without overriding zero_init_output_.")

    def init_extra_parameters_(self) -> None:
        """"""

    @torch.no_grad()
    def init_weights(self, seed: int) -> None:
        """"""
        devices = sorted({p.device.index for p in self.parameters()
                          if p.device.type == "cuda" and p.device.index is not None})
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            for param in self.parameters():
                if param.is_floating_point():
                    param.fill_(float("nan"))
            for module in self.modules():
                if module is self:
                    continue
                reset = getattr(module, "reset_parameters", None)
                if callable(reset):
                    reset()
            self.init_extra_parameters_()
            self.zero_init_output_()
        left = [n for n, p in self.named_parameters()
                if p.is_floating_point() and not bool(torch.isfinite(p).all())]
        if left:
            raise RuntimeError(
                f"{type(self).__name__}.init_weights 之后这些参数还有 NaN（没人初始化）：{left[:8]}。"
                "直接挂在模块上的 nn.Parameter 要在 init_extra_parameters_ 里初始化")


    @staticmethod
    def grid_to_tokens(feat: torch.Tensor, canvas: dict) -> torch.Tensor:
        """"""
        if feat.ndim != 5:
            raise ValueError(f"grid_to_tokens 要 (B, gt, gh, gw, C)，收到 {tuple(feat.shape)}")
        out = feat.reshape(feat.shape[0], -1, feat.shape[-1])
        keep = canvas.get("keep_index")
        if keep is not None:
            out = out.index_select(1, keep)
        return out


def register_hand_point_injector(name: str):
    """"""
    name = str(name)
    if not name or not name.replace("_", "").isalnum() or not name[0].isalpha():
        raise ValueError(f"注入器名字只许字母、数字、下划线且以字母开头，收到 {name!r}")
    if name == "none" or name in XATTN_INJECT_MODES:
        raise ValueError(f"{name!r} 是保留的注入方式名")

    def deco(cls):
        if not (isinstance(cls, type) and issubclass(cls, HandPointInjector)):
            raise TypeError(f"{cls!r} 不是 HandPointInjector 的子类")
        old = HAND_POINT_INJECTORS.get(name)
        if old is not None and old is not cls:
            raise ValueError(f"注入器名字 {name!r} 已被 {old.__module__}.{old.__name__} 占用")
        HAND_POINT_INJECTORS[name] = cls
        return cls

    return deco


def discover_hand_point_injectors() -> dict:
    """"""
    global _DISCOVERED
    if not _DISCOVERED:
        pkg = importlib.import_module(INJECTOR_PACKAGE)
        for info in pkgutil.iter_modules(pkg.__path__):
            if info.name.startswith("_"):
                continue
            importlib.import_module(f"{INJECTOR_PACKAGE}.{info.name}")
        _DISCOVERED = True
    return HAND_POINT_INJECTORS


def hand_point_inject_modes() -> tuple:
    """"""
    return ("none",) + XATTN_INJECT_MODES + tuple(sorted(discover_hand_point_injectors()))


def is_xattn_mode(mode) -> bool:
    return str(mode) in XATTN_INJECT_MODES


def is_injector_mode(mode) -> bool:
    mode = str(mode)
    return mode not in ("none",) + XATTN_INJECT_MODES and mode in discover_hand_point_injectors()


def get_hand_point_injector(mode) -> type:
    mode = str(mode)
    reg = discover_hand_point_injectors()
    if mode not in reg:
        raise ValueError(
            f"注入器 {mode!r} 没登记；合法取值 {'|'.join(hand_point_inject_modes())}")
    return reg[mode]


def is_hand_injector_param(name: str) -> bool:
    """"""
    return HAND_INJECTOR_ATTR in str(name).split(".")


def overrides(injector: HandPointInjector, hook: str) -> bool:
    """"""
    return getattr(type(injector), hook) is not getattr(HandPointInjector, hook)


def make_vae_latent_encoder(vae, latents_mean, latents_std):
    """"""
    mean = torch.as_tensor(latents_mean).reshape(1, -1, 1, 1, 1)
    std = torch.as_tensor(latents_std).reshape(1, -1, 1, 1, 1)

    def encode(pixels: torch.Tensor) -> torch.Tensor:
        dev = next(vae.parameters()).device
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
            x = pixels.to(device=dev, dtype=torch.float32)
            lat = vae.encode(x).latent_dist.mode()
            return ((lat - mean.to(lat.device)) / std.to(lat.device)).float()

    return encode


__all__ = [
    "HAND_INJECTOR_ATTR",
    "HandInjectCtx",
    "HAND_POINT_INJECTORS",
    "HandPointInjector",
    "INJECTOR_PACKAGE",
    "XATTN_INJECT_MODES",
    "discover_hand_point_injectors",
    "get_hand_point_injector",
    "hand_point_inject_modes",
    "is_hand_injector_param",
    "is_injector_mode",
    "is_xattn_mode",
    "make_vae_latent_encoder",
    "overrides",
    "register_hand_point_injector",
]

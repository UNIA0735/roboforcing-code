# -*- coding: utf-8 -*-
""""""

from __future__ import annotations

import torch


HAND_POINT_IN_FRAME = 0
HAND_POINT_SIDES = 2
HAND_POINT_JOINTS = 21
HAND_POINT_CHANNELS = HAND_POINT_SIDES * HAND_POINT_JOINTS   # 42

LATENT_STRIDE = 4


MANO_FINGER_CHAINS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
MANO_BONES = tuple(
    (a, b, finger)
    for finger, chain in enumerate(MANO_FINGER_CHAINS)
    for a, b in zip((0,) + chain[:-1], chain)
)

MANO_JOINT_FINGER = tuple(
    [-1] + [f for f, chain in enumerate(MANO_FINGER_CHAINS) for _ in chain])


FINGER_RGB = (
    (1.00, 0.15, 0.15),
    (1.00, 0.75, 0.00),
    (0.15, 0.95, 0.15),
    (0.15, 0.55, 1.00),
    (0.80, 0.25, 1.00),
)
WRIST_RGB = (1.00, 1.00, 1.00)

SIDE_BRIGHTNESS = (1.00, 0.55)


HAND_REGION_SIGMA_TOKENS = 1.0
HAND_REGION_THRESHOLD = 0.1


def _check_points(uv, state):
    if uv.ndim != 5 or tuple(uv.shape[2:]) != (HAND_POINT_SIDES, HAND_POINT_JOINTS, 2):
        raise ValueError(f"uv 必须是 (B, T, 2, 21, 2)，收到 {tuple(uv.shape)}")
    if tuple(state.shape) != tuple(uv.shape[:4]):
        raise ValueError(f"state {tuple(state.shape)} 与 uv {tuple(uv.shape)} 对不上")
    if not bool(torch.isfinite(uv).all()):
        raise ValueError("uv 必须全是有限值（缺席的点填 0 占位）")


def _pane_origin(pane_xywh):
    x0, y0, pw, ph = (int(v) for v in pane_xywh)
    if pw <= 0 or ph <= 0 or x0 < 0 or y0 < 0:
        raise ValueError(f"头部窗格必须是正矩形，收到 {pane_xywh}")
    return float(x0), float(y0), pw, ph


def latent_frame_indices(latent_frames: int, num_frames: int, device=None):
    """"""
    G = int(latent_frames)
    if int(num_frames) != (G - 1) * LATENT_STRIDE + 1:
        raise ValueError(
            f"点覆盖 {num_frames} 帧，{G} 个潜变量帧要求 {(G - 1) * LATENT_STRIDE + 1} 帧")
    return torch.arange(G, device=device) * LATENT_STRIDE


def _gauss_1d(centers, n, sigma, offset):
    """"""
    grid = torch.arange(n, device=centers.device, dtype=torch.float32) + float(offset)
    d = grid - centers[..., None].to(torch.float32)
    return torch.exp(-(d * d) / (2.0 * float(sigma) ** 2))


def token_heatmaps(uv, state, pane_xywh, grid_hw, token_px, latent_frames, sigma_tokens,
                   *, return_frame_indices=False):
    """"""
    _check_points(uv, state)
    if not float(sigma_tokens) > 0.0:
        raise ValueError(f"sigma_tokens 必须为正，收到 {sigma_tokens}")
    gh, gw = (int(grid_hw[0]), int(grid_hw[1]))
    tp = float(token_px)
    x0, y0, pw, ph = _pane_origin(pane_xywh)
    if x0 + pw > gw * tp or y0 + ph > gh * tp:
        raise ValueError(f"窗格 {pane_xywh} 超出 {gw * tp:g}x{gh * tp:g} 的画布")
    B, T = int(uv.shape[0]), int(uv.shape[1])
    idx = latent_frame_indices(latent_frames, T, device=uv.device)
    uv_l = uv[:, idx].to(torch.float32)                         # (B, G, 2, 21, 2)
    on = (state[:, idx] == HAND_POINT_IN_FRAME)                 # (B, G, 2, 21)
    col = (uv_l[..., 0] + x0) / tp - 0.5
    row = (uv_l[..., 1] + y0) / tp - 0.5
    gx = _gauss_1d(col, gw, sigma_tokens, 0.0)                  # (B, G, 2, 21, gw)
    gy = _gauss_1d(row, gh, sigma_tokens, 0.0)                  # (B, G, 2, 21, gh)
    maps = gy[..., :, None] * gx[..., None, :]                  # (B, G, 2, 21, gh, gw)
    maps = maps * on[..., None, None].to(maps.dtype)
    G = int(idx.numel())
    maps = maps.reshape(B, G, HAND_POINT_CHANNELS, gh, gw)
    # Optional provenance is the very index used above, not a reconstructed timeline.
    return (maps, idx) if return_frame_indices else maps


def pixel_heatmaps(uv, state, pane_xywh, canvas_hw, sigma_px):
    """"""
    _check_points(uv, state)
    if not float(sigma_px) > 0.0:
        raise ValueError(f"sigma_px 必须为正，收到 {sigma_px}")
    H, W = (int(canvas_hw[0]), int(canvas_hw[1]))
    x0, y0, pw, ph = _pane_origin(pane_xywh)
    if x0 + pw > W or y0 + ph > H:
        raise ValueError(f"窗格 {pane_xywh} 超出 {W}x{H} 的画布")
    B, T = int(uv.shape[0]), int(uv.shape[1])
    on = (state == HAND_POINT_IN_FRAME)
    px = uv[..., 0].to(torch.float32) + x0
    py = uv[..., 1].to(torch.float32) + y0
    gx = _gauss_1d(px, W, sigma_px, 0.5)                        # (B, T, 2, 21, W)
    gy = _gauss_1d(py, H, sigma_px, 0.5)                        # (B, T, 2, 21, H)
    gx = gx * on[..., None].to(gx.dtype)
    maps = gy[..., :, None] * gx[..., None, :]                  # (B, T, 2, 21, H, W)
    return maps.reshape(B, T, HAND_POINT_CHANNELS, H, W)


def _joint_rgb(side: int, finger: int):
    rgb = WRIST_RGB if finger < 0 else FINGER_RGB[finger]
    s = SIDE_BRIGHTNESS[side]
    return tuple(c * s for c in rgb)


def skeleton_video(uv, state, pane_xywh, canvas_hw, *, thickness: int = 1,
                   joint_radius: int = 2):
    """"""
    _check_points(uv, state)
    H, W = (int(canvas_hw[0]), int(canvas_hw[1]))
    x0, y0, pw, ph = _pane_origin(pane_xywh)
    if x0 + pw > W or y0 + ph > H:
        raise ValueError(f"窗格 {pane_xywh} 超出 {W}x{H} 的画布")
    B, T = int(uv.shape[0]), int(uv.shape[1])
    dev = uv.device
    on = (state == HAND_POINT_IN_FRAME)
    px = uv[..., 0].to(torch.float32) + x0                       # (B, T, 2, 21)
    py = uv[..., 1].to(torch.float32) + y0

    canvas = torch.zeros((3, B * T * H * W), device=dev, dtype=torch.float32)
    rad = int(thickness)
    offs = torch.arange(-rad, rad + 1, device=dev)
    ox, oy = torch.meshgrid(offs, offs, indexing="xy")
    ox, oy = ox.reshape(-1), oy.reshape(-1)
    jr = int(joint_radius)
    joffs = torch.arange(-jr, jr + 1, device=dev)
    jx, jy = torch.meshgrid(joffs, joffs, indexing="xy")
    jx, jy = jx.reshape(-1), jy.reshape(-1)
    bt = torch.arange(B * T, device=dev).reshape(B, T)

    def _splat(xs, ys, keep, frame_ids, rgb, dx, dy):

        xi = torch.floor(xs)[..., None].long() + dx
        yi = torch.floor(ys)[..., None].long() + dy
        ok = keep[..., None] & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        flat = (frame_ids[..., None] * H + yi.clamp(0, H - 1)) * W + xi.clamp(0, W - 1)
        flat = flat[ok]
        if flat.numel() == 0:
            return
        for ch in range(3):
            val = torch.full((flat.numel(),), float(rgb[ch]), device=dev)
            canvas[ch].scatter_reduce_(0, flat, val, reduce="amax", include_self=True)

    n_samp = int(max(H, W) * 2) + 1
    s = torch.linspace(0.0, 1.0, n_samp, device=dev)
    for side in range(HAND_POINT_SIDES):
        for a, b, finger in MANO_BONES:
            keep = on[:, :, side, a] & on[:, :, side, b]            # (B, T)
            if not bool(keep.any()):
                continue
            xa, ya = px[:, :, side, a], py[:, :, side, a]
            xb, yb = px[:, :, side, b], py[:, :, side, b]
            xs = xa[..., None] + (xb - xa)[..., None] * s           # (B, T, n)
            ys = ya[..., None] + (yb - ya)[..., None] * s
            k = keep[..., None].expand_as(xs)
            f = bt[..., None].expand_as(xs)
            _splat(xs, ys, k, f, _joint_rgb(side, finger), ox, oy)
        for j in range(HAND_POINT_JOINTS):
            keep = on[:, :, side, j]
            if not bool(keep.any()):
                continue
            _splat(px[:, :, side, j], py[:, :, side, j], keep, bt,
                   _joint_rgb(side, MANO_JOINT_FINGER[j]), jx, jy)
    video = canvas.reshape(3, B, T, H, W).permute(1, 0, 2, 3, 4)
    return video * 2.0 - 1.0


def hand_region_token_mask(uv, state, pane_xywh, grid_hw, token_px, latent_frames,
                           *, sigma_tokens: float = HAND_REGION_SIGMA_TOKENS,
                           threshold: float = HAND_REGION_THRESHOLD):
    """"""
    maps = token_heatmaps(uv, state, pane_xywh, grid_hw, token_px, latent_frames,
                          sigma_tokens)
    return maps.amax(dim=2) > float(threshold)


__all__ = [
    "FINGER_RGB",
    "HAND_POINT_CHANNELS",
    "HAND_REGION_SIGMA_TOKENS",
    "HAND_REGION_THRESHOLD",
    "MANO_BONES",
    "MANO_FINGER_CHAINS",
    "SIDE_BRIGHTNESS",
    "hand_region_token_mask",
    "latent_frame_indices",
    "pixel_heatmaps",
    "skeleton_video",
    "token_heatmaps",
]

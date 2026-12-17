"""PRoPE (projective RoPE) token matrices for multi-view LingBot training.

PRoPE is a parameter-free positional encoding: every attention applies P^T to
Q, P^{-1} to K/V and P to its output, with P = lift(K_norm) @ viewmat per
token, so the checkpoint key set never changes. This module owns the fp32
NUMERICAL ASSEMBLY only (pure functions, CPU-testable); the model applies the
finished matrices in its bulk compute dtype.

Numerical provenance: the mosaic production stack -- prope_attention.py's
"full" head_dim tiling (every four-vector of head_dim gets the token's 4x4)
and wan_video.py's fp32 composition with the principal-point-PRESERVING
intrinsic normalization (fx/W, fy/H, cx/W-0.5, cy/H-0.5), plus world
recentering + linear trans_scale before bf16 handoff.
"""

from __future__ import annotations

import math

import torch

# Multi-view canvas layouts, keyed by the config knob lingbot.prope_layout.
# A layout maps every latent-patch token (gh x gw per latent frame) to the
# camera of the view rendered in that region of the training canvas.

# tri_view_368x416 -- 416x368 pixel canvas (VAE 8x spatial stride x 2x2
# patchify => 26x23 tokens per frame): main view 416x240 on top, left wrist
# 208x128 bottom-left, right wrist 208x128 bottom-right. region_wh is each
# view's REGION pixel size (width, height) for intrinsic normalization;
# regions are (view, row_start, row_end, col_start, col_end) in token units.
PROPE_LAYOUTS = {
    "tri_view_368x416": {
        "height": 368,
        "width": 416,
        "gh": 23,
        "gw": 26,
        "num_views": 3,
        "regions": (
            (0, 0, 15, 0, 26),
            (1, 15, 23, 0, 13),
            (2, 15, 23, 13, 26),
        ),
        "region_wh": ((416, 240), (208, 128), (208, 128)),
    },


    #


    #


    "head_wrist_720x832": {
        "height": 720,
        "width": 832,
        "gh": 45,
        "gw": 52,
        "num_views": 3,
        "regions": (
            (0, 0, 30, 0, 52),
            (1, 30, 45, 0, 26),
            (2, 30, 45, 26, 52),
        ),
        "region_wh": ((832, 480), (416, 240), (416, 240)),
        "encoding": "gta",
        "recenter": False,
    },


    #


    #

    "head_wrist_720x832_fixedk": {
        "height": 720,
        "width": 832,
        "gh": 45,
        "gw": 52,
        "num_views": 3,
        "regions": (
            (0, 0, 30, 0, 52),
            (1, 30, 45, 0, 26),
            (2, 30, 45, 26, 52),
        ),
        "region_wh": ((832, 480), (416, 240), (416, 240)),
        "encoding": "prope_fixed_k",
        "recenter": False,
    },

    #


    #


    #


    #


    #


    "head_wrist_480x416_single": {
        "height": 480,
        "width": 416,
        "gh": 30,
        "gw": 26,
        "num_views": 2,
        "regions": (
            (0, 0, 15, 0, 26),
            (1, 15, 30, 0, 26),
        ),
        "region_wh": ((416, 240), (416, 240)),
        "encoding": "prope_fixed_k",
        "recenter": False,
    },

    #


    #


    #


    #


    #


    "head_only_480x832": {
        "height": 480,
        "width": 832,
        "gh": 30,
        "gw": 52,
        "num_views": 1,
        "regions": (
            (0, 0, 30, 0, 52),
        ),
        "region_wh": ((832, 480),),
        "encoding": "prope_fixed_k",
        "recenter": False,
    },


    #


    #


    #


    #


    "head_wrist_720x416_tri": {
        "height": 720,
        "width": 416,
        "gh": 45,
        "gw": 26,
        "num_views": 3,
        "regions": (
            (0, 0, 15, 0, 26),
            (1, 15, 30, 0, 26),
            (2, 30, 45, 0, 26),
        ),
        "region_wh": ((416, 240), (416, 240), (416, 240)),
        "encoding": "prope_fixed_k",
        "recenter": False,
    },
    # ------------------------------------------------------------------

    #


    #


    #


    # ------------------------------------------------------------------

    #


    #


    "head_only_240x416": {
        "height": 240,
        "width": 416,
        "gh": 15,
        "gw": 26,
        "num_views": 1,
        "regions": (
            (0, 0, 15, 0, 26),
        ),
        "region_wh": ((416, 240),),
        "encoding": "prope_fixed_k",
        "recenter": False,
    },


    #


    #


    "head_wrist_368x416_fixedk": {
        "height": 368,
        "width": 416,
        "gh": 23,
        "gw": 26,
        "num_views": 3,
        "regions": (
            (0, 0, 15, 0, 26),
            (1, 15, 23, 0, 13),
            (2, 15, 23, 13, 26),
        ),
        "region_wh": ((416, 240), (208, 128), (208, 128)),
        "encoding": "prope_fixed_k",
        "recenter": False,
    },
    # Exact half-size pixels, followed by eight bottom padding rows. A spatial
    # token spans 16x16 pixels: y=120 and x=104 cannot carry one camera ID.
    # Pixel rectangles remain exact; PRoPE must reject these layouts.
    "head_only_128x208": {
        "height": 128, "width": 208, "gh": 8, "gw": 13,
        "num_views": 1, "regions": (),
        "pixel_regions": ((0, 0, 120, 0, 208),),
        "valid_hw": (120, 208),
        "region_wh": ((208, 120),),
        "encoding": "canvas_only", "recenter": False,
    },
    "head_wrist_192x208_fixedk": {
        "height": 192, "width": 208, "gh": 12, "gw": 13,
        "num_views": 3, "regions": (),
        "pixel_regions": ((0, 0, 120, 0, 208),
                          (1, 120, 184, 0, 104),
                          (2, 120, 184, 104, 208)),
        "valid_hw": (184, 208),
        "region_wh": ((208, 120), (104, 64), (104, 64)),
        "encoding": "canvas_only", "recenter": False,
    },


    "head_wrist_192x208_a": {
        "height": 192, "width": 208, "gh": 12, "gw": 13,
        "num_views": 3, "regions": (),
        "pixel_regions": ((0, 0, 120, 0, 208),
                          (1, 128, 192, 0, 96),
                          (2, 128, 192, 112, 208)),
        "pad_regions": ((120, 128, 0, 208), (128, 192, 96, 112)),
        "valid_hw": (192, 208),
        "region_wh": ((208, 120), (96, 64), (96, 64)),
        "encoding": "canvas_only", "recenter": False,
    },


    "dual_view_side_by_side_480x1216": {
        "height": 480, "width": 1216, "gh": 30, "gw": 76,
        "num_views": 2,
        "regions": ((0, 0, 30, 0, 38), (1, 0, 30, 38, 76)),
        "region_wh": ((608, 480), (608, 480)),
        "encoding": "prope_dataset_calibrated", "recenter": False,
    },


    #


    #


    "dual_view_side_by_side_240x608": {
        "height": 240, "width": 608, "gh": 15, "gw": 38,
        "num_views": 2,
        "regions": ((0, 0, 15, 0, 19), (1, 0, 15, 19, 38)),
        "region_wh": ((304, 240), (304, 240)),
        "encoding": "prope_dataset_calibrated", "recenter": False,
    },
    "dual_view_side_by_side_256x640": {
        "height": 256,
        "width": 640,
        "gh": 16,
        "gw": 40,
        "num_views": 2,
        "regions": (
            (0, 0, 16, 0, 20),
            (1, 0, 16, 20, 40),
        ),
        "region_wh": ((320, 256), (320, 256)),
        "encoding": "dual_view_unqualified",
        "recenter": False,
    },
}

# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------


TIER_HEAD_ONLY = "head_only"
TIER_HEAD_WRIST = "head_wrist"
TIER_HEAD_WRIST_TRI = "head_wrist_tri"
TIER_DUAL_VIEW = "dual_view_side_by_side"


LAYOUT_HEAD_ONLY = "head_only_480x832"
LAYOUT_HEAD_WRIST = "head_wrist_480x416_single"
LAYOUT_HEAD_WRIST_TRI = "head_wrist_720x416_tri"


LAYOUT_HEAD_WRIST_720 = "head_wrist_720x832_fixedk"


LAYOUT_HEAD_ONLY_240 = "head_only_240x416"
LAYOUT_HEAD_WRIST_368 = "head_wrist_368x416_fixedk"
LAYOUT_HEAD_ONLY_128 = "head_only_128x208"
LAYOUT_HEAD_WRIST_192 = "head_wrist_192x208_fixedk"
LAYOUT_HEAD_WRIST_192A = "head_wrist_192x208_a"
LAYOUT_DUAL_VIEW = "dual_view_side_by_side_256x640"
LAYOUT_DUAL_VIEW_832 = "dual_view_side_by_side_480x1216"

LAYOUT_DUAL_VIEW_608 = "dual_view_side_by_side_240x608"


CALIBRATED_DUAL_VIEW_LAYOUTS = (LAYOUT_DUAL_VIEW_832, LAYOUT_DUAL_VIEW_608)
DUAL_VIEW_LAYOUTS = (LAYOUT_DUAL_VIEW,) + CALIBRATED_DUAL_VIEW_LAYOUTS


MIXED_LAYOUT_SETS = {
    "mixed_head832_wrist720fk_dualview480x1216": (
        LAYOUT_HEAD_ONLY, LAYOUT_HEAD_WRIST_720, LAYOUT_DUAL_VIEW_832,
    ),
    "mixed_head832_wrist416": (LAYOUT_HEAD_ONLY, LAYOUT_HEAD_WRIST),
    "mixed_head832_wrist416_tri": (LAYOUT_HEAD_ONLY, LAYOUT_HEAD_WRIST,
                                   LAYOUT_HEAD_WRIST_TRI),


    "mixed_head832_wrist720fk": (LAYOUT_HEAD_ONLY, LAYOUT_HEAD_WRIST_720),


    "mixed_head416_wrist368fk": (LAYOUT_HEAD_ONLY_240, LAYOUT_HEAD_WRIST_368),
    "mixed_head208_wrist192fk": (LAYOUT_HEAD_ONLY_128, LAYOUT_HEAD_WRIST_192),

    "mixed_head208_wrist192a": (LAYOUT_HEAD_ONLY_128, LAYOUT_HEAD_WRIST_192A),
    "mixed_head416_wrist368fk_dualview256x640": (
        LAYOUT_HEAD_ONLY_240, LAYOUT_HEAD_WRIST_368, LAYOUT_DUAL_VIEW,
    ),


    "mixed_head416_wrist368fk_dualview240x608": (
        LAYOUT_HEAD_ONLY_240, LAYOUT_HEAD_WRIST_368, LAYOUT_DUAL_VIEW_608,
    ),


    #


    "mixed_head416_wrist368fk_headall": (
        LAYOUT_HEAD_ONLY_240, LAYOUT_HEAD_WRIST_368,
    ),
}


MIXED_TIER_POLICY = {
    "mixed_head832_wrist720fk_dualview480x1216": {
        "head_pool": "no_wrist", "wrist_min_panes": 1,
    },
    "mixed_head832_wrist416": {"head_pool": "all", "wrist_min_panes": 2},
    "mixed_head832_wrist416_tri": {"head_pool": "all", "wrist_min_panes": 2},
    "mixed_head832_wrist720fk": {"head_pool": "no_wrist", "wrist_min_panes": 1},


    "mixed_head416_wrist368fk": {"head_pool": "no_wrist", "wrist_min_panes": 1},
    "mixed_head208_wrist192fk": {"head_pool": "no_wrist", "wrist_min_panes": 1},
    "mixed_head208_wrist192a": {"head_pool": "no_wrist", "wrist_min_panes": 1},
    "mixed_head416_wrist368fk_dualview256x640": {
        "head_pool": "no_wrist", "wrist_min_panes": 1,
    },


    "mixed_head416_wrist368fk_dualview240x608": {
        "head_pool": "no_wrist", "wrist_min_panes": 1,
    },


    "mixed_head416_wrist368fk_headall": {
        "head_pool": "all", "wrist_min_panes": 1,
    },
}


def tier_policy(name: str) -> dict:
    """"""
    key = str(name)
    if key not in MIXED_TIER_POLICY:
        raise KeyError(
            f"混合档 {key!r} 没登记分池策略，MIXED_TIER_POLICY 只有 "
            f"{sorted(MIXED_TIER_POLICY)}")
    return dict(MIXED_TIER_POLICY[key])


LAYOUT_TIER = {
    LAYOUT_HEAD_ONLY: TIER_HEAD_ONLY,
    LAYOUT_HEAD_WRIST: TIER_HEAD_WRIST,
    LAYOUT_HEAD_WRIST_TRI: TIER_HEAD_WRIST_TRI,


    LAYOUT_HEAD_WRIST_720: TIER_HEAD_WRIST_TRI,


    LAYOUT_HEAD_ONLY_240: TIER_HEAD_ONLY,
    LAYOUT_HEAD_WRIST_368: TIER_HEAD_WRIST_TRI,
    LAYOUT_HEAD_ONLY_128: TIER_HEAD_ONLY,
    LAYOUT_HEAD_WRIST_192: TIER_HEAD_WRIST_TRI,
    LAYOUT_HEAD_WRIST_192A: TIER_HEAD_WRIST_TRI,
    LAYOUT_DUAL_VIEW: TIER_DUAL_VIEW,
    LAYOUT_DUAL_VIEW_832: TIER_DUAL_VIEW,
    LAYOUT_DUAL_VIEW_608: TIER_DUAL_VIEW,
}


def resolve_layout_set(name: str) -> tuple:
    """"""
    key = str(name)
    if key in MIXED_LAYOUT_SETS:
        return MIXED_LAYOUT_SETS[key]
    if key in PROPE_LAYOUTS:
        return (key,)
    raise KeyError(
        f"未知的布局名 {key!r}：具体布局只有 {sorted(PROPE_LAYOUTS)}，"
        f"混合档只有 {sorted(MIXED_LAYOUT_SETS)}")


def layout_canvas_bounds(name: str) -> tuple[int, int]:
    """Configuration H/W from the shared registry; samples keep their own size.

    Legacy layouts retain the maximum-area rule. A set containing the UMI
    side-by-side layout uses the componentwise envelope of its real canvases.
    For example, mixed_head832_wrist416_tri stays (480, 832), rather than
    the componentwise (720, 832). The UMI mixed set returns (368, 640),
    rather than its largest-area canvas (256, 640); its calibrated half-size
    sibling mixed_head416_wrist368fk_dualview240x608 returns (368, 608).
    Dataset construction, preflight and evaluation must all call this
    function.
    """
    names = resolve_layout_set(name)
    sizes = [(int(layout_spec(n)["height"]), int(layout_spec(n)["width"]))
             for n in names]
    if any(n in DUAL_VIEW_LAYOUTS for n in names):
        return max(hw[0] for hw in sizes), max(hw[1] for hw in sizes)
    return max(sizes, key=lambda hw: hw[0] * hw[1])


def layout_tier(name: str) -> str:
    """"""
    key = str(name)
    if key not in LAYOUT_TIER:
        raise KeyError(
            f"布局 {key!r} 没有登记档位；登记过的只有 {sorted(LAYOUT_TIER)}。"
            "只有参与融合线分档抽签的布局才有档位，别的布局不该问到这里。")
    return LAYOUT_TIER[key]


def validate_layout_registry() -> None:
    """"""
    for name, spec in PROPE_LAYOUTS.items():
        nv = int(spec["num_views"])
        if len(spec["region_wh"]) != nv:
            raise ValueError(
                f"布局 {name!r}: num_views={nv} 而 region_wh 有 "
                f"{len(spec['region_wh'])} 项，两者必须相等")
        regions = spec.get("pixel_regions", spec["regions"])
        used = sorted({int(r[0]) for r in regions})
        if used != list(range(nv)):
            raise ValueError(
                f"布局 {name!r}: num_views={nv}，而 regions 实际用到的 view 号是 "
                f"{used}，必须恰好是 {list(range(nv))}。少用一个视图是完全静默的"
                "错误：那一路相机被造出来、被传进来，然后没有任何 token 消费它。")
        if "pixel_regions" in spec:
            h, w = (int(v) for v in spec["valid_hw"])
            if (int(spec["height"]), int(spec["width"])) != (16 * int(spec["gh"]), 16 * int(spec["gw"])):
                raise ValueError(f"{name}: padded canvas must use a 16-pixel token grid")
            coverage = torch.zeros((h, w), dtype=torch.int8)
            for _v, y0, y1, x0, x1 in regions:
                if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
                    raise ValueError(f"{name}: pixel region exceeds valid content")
                coverage[y0:y1, x0:x1] += 1


            for y0, y1, x0, x1 in spec.get("pad_regions", ()):
                if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
                    raise ValueError(f"{name}: pad region exceeds valid content")
                coverage[y0:y1, x0:x1] += 1
            if not bool((coverage == 1).all()):
                raise ValueError(f"{name}: pixel regions (plus pad regions) must partition valid content")
            if "pad_regions" in spec:


                for rect in list(regions) + [(-1,) + tuple(r) for r in spec["pad_regions"]]:
                    if any(int(v) % 8 for v in rect[1:]):
                        raise ValueError(f"{name}: with pad_regions every rectangle must align to 8-pixel subcells")
                cell = torch.full((h // 8, w // 8), -1, dtype=torch.long)
                for v, y0, y1, x0, x1 in regions:
                    cell[y0 // 8:y1 // 8, x0 // 8:x1 // 8] = int(v)
                tok = cell.reshape(h // 16, 2, w // 16, 2).permute(0, 2, 1, 3).reshape(-1, 4)
                cams = torch.where(tok >= 0, tok, torch.full_like(tok, 10 ** 6))
                if bool(((tok.max(dim=1).values) != cams.min(dim=1).values).logical_and(tok.max(dim=1).values >= 0).logical_and(cams.min(dim=1).values < 10 ** 6).any()):
                    raise ValueError(f"{name}: a 16-pixel token must not contain two different cameras")


validate_layout_registry()


def layout_spec(layout: str) -> dict:
    """Resolve a layout name, failing loud on an unknown knob value."""
    if layout not in PROPE_LAYOUTS:
        raise ValueError(
            f"unknown prope layout {layout!r}; expected one of "
            f"{sorted(PROPE_LAYOUTS)}"
        )
    return PROPE_LAYOUTS[layout]


def validate_head_dim(head_dim: int) -> None:
    """PRoPE consumes head_dim as D//4 four-vectors; anything else is a
    silent-corruption hazard, so refuse it at startup."""
    if int(head_dim) % 4 != 0:
        raise ValueError(
            f"PRoPE requires head_dim divisible by 4, got {head_dim}"
        )


def region_view_index(gh: int, gw: int, layout: str) -> torch.Tensor:
    """Per-spatial-token view id, shape (gh*gw,), token order (h, w).

    The latent grid must match the layout exactly: regions must tile the grid
    with no gap and no overlap, else the token->camera assignment would be
    silently wrong for part of the canvas.
    """
    spec = layout_spec(layout)
    if "pixel_regions" in spec:
        raise ValueError(
            f"{layout}: exact half-size pane boundaries cross spatial tokens; PRoPE must be disabled")
    if (gh, gw) != (spec["gh"], spec["gw"]):
        raise ValueError(
            f"latent grid {gh}x{gw} does not match layout {layout!r} "
            f"({spec['gh']}x{spec['gw']})"
        )
    view = torch.full((gh, gw), -1, dtype=torch.long)
    for v, r0, r1, c0, c1 in spec["regions"]:
        if not (0 <= r0 < r1 <= gh and 0 <= c0 < c1 <= gw):
            raise ValueError(
                f"layout {layout!r} region {(v, r0, r1, c0, c1)} exceeds the "
                f"{gh}x{gw} grid"
            )
        if bool((view[r0:r1, c0:c1] != -1).any()):
            raise ValueError(
                f"layout {layout!r} region {(v, r0, r1, c0, c1)} overlaps an "
                "earlier region"
            )
        view[r0:r1, c0:c1] = v
    if bool((view == -1).any()):
        raise ValueError(
            f"layout {layout!r} regions do not cover the {gh}x{gw} grid"
        )
    return view.reshape(-1)


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------


def blank_token_index(layout: str, blanked, gt: int) -> torch.Tensor:
    """"""
    spec = layout_spec(layout)
    gh, gw = int(spec["gh"]), int(spec["gw"])
    gt = int(gt)
    if layout in DUAL_VIEW_LAYOUTS and tuple(bool(b) for b in (blanked or ())):
        raise ValueError(
            f"{layout} 的两路都是真实视角，prope_blanked 必须为空元组")
    if gt <= 0:
        raise ValueError(f"gt must be positive, got {gt}")
    flags = tuple(bool(b) for b in (blanked or ()))
    n_wrist = int(spec["num_views"]) - 1
    if flags and len(flags) != n_wrist:


        raise ValueError(
            f"布局 {layout!r} 有 {n_wrist} 个腕格，而 blanked 给了 "
            f"{len(flags)} 项（{flags!r}）。空元组表示「什么都不丢」，"
            "非空时必须逐格给全。")
    drop_views = sorted(i + 1 for i, b in enumerate(flags) if b)
    if not drop_views:
        return torch.ones(gt * gh * gw, dtype=torch.bool)
    if "pixel_regions" in spec:
        # Drop only complete tokens inside an empty pane. A token crossing a
        # real pane boundary, or the eight padding rows, retains real pixels.
        y0 = torch.arange(gh).reshape(-1, 1) * 16
        x0 = torch.arange(gw).reshape(1, -1) * 16
        drop = torch.zeros((gh, gw), dtype=torch.bool)
        for v, ry0, ry1, rx0, rx1 in spec["pixel_regions"]:
            if v in drop_views:
                drop |= ((y0 >= ry0) & (y0 + 16 <= ry1)
                         & (x0 >= rx0) & (x0 + 16 <= rx1))
        return (~drop).reshape(-1).repeat(gt).contiguous()
    view_idx = region_view_index(gh, gw, layout)
    drop = torch.zeros_like(view_idx, dtype=torch.bool)
    for v in drop_views:
        drop |= view_idx == int(v)
    keep_hw = ~drop
    if not bool(keep_hw.any()):
        raise ValueError(
            f"布局 {layout!r} 的 blanked={flags!r} 会把整帧 token 丢光；"
            "头部窗格不该出现在留空之列。")

    return keep_hw.repeat(gt).contiguous()


def keep_index_from_mask(mask: torch.Tensor) -> torch.Tensor:
    """"""
    m = torch.as_tensor(mask)
    if m.dtype != torch.bool:
        raise TypeError(f"keep 掩码必须是布尔张量，收到 {m.dtype}")
    if m.ndim != 1:
        raise ValueError(f"keep 掩码必须是一维，收到 {tuple(m.shape)}")
    return torch.nonzero(m, as_tuple=True)[0].to(torch.long)


def blank_latent_keep_mask(layout: str, blanked, patch_hw) -> torch.Tensor:
    """"""
    spec = layout_spec(layout)
    gh, gw = int(spec["gh"]), int(spec["gw"])
    ph, pw = (int(v) for v in patch_hw)
    if ph <= 0 or pw <= 0:
        raise ValueError(f"patch_hw 必须为正，收到 {patch_hw!r}")
    keep = blank_token_index(layout, blanked, gt=1).reshape(gh, gw)
    return keep.repeat_interleave(ph, dim=0).repeat_interleave(pw, dim=1)


def normalize_Ks(Ks_px: torch.Tensor, region_wh) -> torch.Tensor:
    """Normalize per-view REGION-pixel intrinsics (V, 3, 3) -> (V, 3, 3).

    Principal-point-preserving form (the mosaic production convention, NOT the
    cx/cy-zeroing simplification): fx/W, fy/H, cx/W-0.5, cy/H-0.5, [2,2]=1.
    Off-diagonal skew is dropped, matching the reference composition.
    """
    Ks_px = torch.as_tensor(Ks_px, dtype=torch.float32)
    if Ks_px.ndim != 3 or Ks_px.shape[-2:] != (3, 3):
        raise ValueError(f"Ks_px must be (V, 3, 3), got {tuple(Ks_px.shape)}")
    if len(region_wh) != Ks_px.shape[0]:
        raise ValueError(
            f"{Ks_px.shape[0]} intrinsics but {len(region_wh)} region sizes"
        )
    out = torch.zeros_like(Ks_px)
    for v, (w, h) in enumerate(region_wh):
        w = float(w)
        h = float(h)
        if w <= 0 or h <= 0:
            raise ValueError(f"region_wh[{v}]=({w}, {h}) must be positive")
        out[v, 0, 0] = Ks_px[v, 0, 0] / w
        out[v, 1, 1] = Ks_px[v, 1, 1] / h
        out[v, 0, 2] = Ks_px[v, 0, 2] / w - 0.5
        out[v, 1, 2] = Ks_px[v, 1, 2] / h - 0.5
        out[v, 2, 2] = 1.0
    return out


def invert_se3(transforms: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of (..., 4, 4) rigid transforms (R^T, -R^T t)."""
    if transforms.shape[-2:] != (4, 4):
        raise ValueError(
            f"invert_se3 expects (..., 4, 4), got {tuple(transforms.shape)}"
        )
    r_inv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms)
    out[..., :3, :3] = r_inv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", r_inv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def lift_k(intrinsics: torch.Tensor) -> torch.Tensor:
    """Embed (..., 3, 3) intrinsics into (..., 4, 4) with a unit last row."""
    if intrinsics.shape[-2:] != (3, 3):
        raise ValueError(
            f"lift_k expects (..., 3, 3), got {tuple(intrinsics.shape)}"
        )
    out = torch.zeros(
        intrinsics.shape[:-2] + (4, 4),
        device=intrinsics.device,
        dtype=intrinsics.dtype,
    )
    out[..., :3, :3] = intrinsics
    out[..., 3, 3] = 1.0
    return out


def invert_k(intrinsics: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of the diagonal + principal-point intrinsic form."""
    if intrinsics.shape[-2:] != (3, 3):
        raise ValueError(
            f"invert_k expects (..., 3, 3), got {tuple(intrinsics.shape)}"
        )
    out = torch.zeros_like(intrinsics)
    out[..., 0, 0] = 1.0 / intrinsics[..., 0, 0]
    out[..., 1, 1] = 1.0 / intrinsics[..., 1, 1]
    out[..., 0, 2] = -intrinsics[..., 0, 2] / intrinsics[..., 0, 0]
    out[..., 1, 2] = -intrinsics[..., 1, 2] / intrinsics[..., 1, 1]
    out[..., 2, 2] = 1.0
    return out


PROPE_TRANS_MODES = ("linear", "log", "logd4", "tanh")


def apply_trans_scale(t: torch.Tensor, trans_scale: float,
                      mode: str = "linear") -> torch.Tensor:
    """"""
    mode = str(mode).strip().lower()
    scale = float(trans_scale)
    if mode == "linear":
        return t / scale
    if mode not in PROPE_TRANS_MODES:
        raise ValueError(
            f"prope_trans_mode must be one of {PROPE_TRANS_MODES}, got {mode!r}")
    norm = t.norm(dim=-1, keepdim=True)
    denom = norm.clamp_min(1e-8)
    if mode == "log":
        factor = torch.log1p(norm) / denom
    elif mode == "logd4":
        factor = torch.log1p(norm) / denom / 4.0
    else:  # tanh
        factor = torch.tanh(norm) / denom
    return t * factor / scale


def _head_view_deviation(w2c: torch.Tensor, world_anchor: str):
    """"""
    head = w2c[:, 0] if world_anchor == "per_frame" else w2c[0:1, 0]
    eye4 = torch.eye(4, dtype=head.dtype, device=head.device).expand_as(head)
    return float((head - eye4).abs().max()), int(head.shape[0])


def build_token_projmats(
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    *,
    layout: str,
    gt: int,
    gh: int,
    gw: int,
    text_len: int,
    action_len: int = 0,
    trans_scale: float = 50.0,
    world_anchor: str = "per_frame",
    keep_index=None,
    trans_mode: str = "linear",
) -> torch.Tensor:
    """"""
    spec = layout_spec(layout)
    if "pixel_regions" in spec:
        raise ValueError(
            f"{layout}: exact half-size pane boundaries cross spatial tokens; PRoPE must be disabled")
    if layout == LAYOUT_DUAL_VIEW:
        raise ValueError(
            "dual_view_side_by_side_256x640 没有已核实的跨相机几何，"
            "PRoPE 不可用于此布局")
    num_views = spec["num_views"]
    gt = int(gt)
    text_len = int(text_len)
    action_len = int(action_len)
    if action_len < 0:
        raise ValueError(f"action_len must be >= 0, got {action_len}")
    if gt <= 0:
        raise ValueError(f"gt must be positive, got {gt}")
    if text_len < 0:
        raise ValueError(f"text_len must be >= 0, got {text_len}")
    if not (math.isfinite(float(trans_scale)) and float(trans_scale) > 0):
        raise ValueError(
            f"trans_scale must be finite and positive, got {trans_scale}"
        )


    if world_anchor not in ("per_frame", "window_first"):
        raise ValueError(
            f"world_anchor 只能是 'per_frame' 或 'window_first'，收到 "
            f"{world_anchor!r}")
    viewmats = torch.as_tensor(viewmats, dtype=torch.float32)
    Ks = torch.as_tensor(Ks, dtype=torch.float32)
    if viewmats.shape != (gt, num_views, 4, 4):
        raise ValueError(
            f"viewmats must be ({gt}, {num_views}, 4, 4) for layout "
            f"{layout!r}, got {tuple(viewmats.shape)}"
        )
    if Ks.shape != (num_views, 3, 3):
        raise ValueError(
            f"Ks must be ({num_views}, 3, 3) for layout {layout!r}, got "
            f"{tuple(Ks.shape)}"
        )
    if not bool(torch.isfinite(viewmats).all()):
        raise ValueError("viewmats contains a non-finite value")
    if not bool(torch.isfinite(Ks).all()):
        raise ValueError("Ks contains a non-finite value")
    encoding = str(spec.get("encoding", "prope"))
    if encoding not in ("prope", "gta", "prope_fixed_k"):
        raise ValueError(
            f"layout {layout!r} has unknown encoding {encoding!r}; expected "
            "'prope'(逐源真内参+外参)、'gta'(只烙外参) 或 "
            "'prope_fixed_k'(全局固定内参+外参)")
    if encoding == "prope" and not bool((Ks[..., 0, 0].abs() > 1e-8).all()
                                        and (Ks[..., 1, 1].abs() > 1e-8).all()):


        raise ValueError("Ks has a zero focal length")
    bottom = viewmats[..., 3, :]
    expected_bottom = torch.tensor([0.0, 0.0, 0.0, 1.0])
    if not bool(torch.allclose(bottom, expected_bottom.expand_as(bottom))):
        raise ValueError("viewmats bottom rows are not (0, 0, 0, 1)")

    # World recentering: shift the origin to the mean camera position, then
    # apply the linear trans_scale. Same algebra as the mosaic reference:
    # for w2c = [R | t], the camera center is C = -R^T t and a world shift by
    # c_ref turns t into t + R c_ref.
    #


    w2c = viewmats.clone()
    if bool(spec.get("recenter", True)):
        centers = invert_se3(w2c)[..., :3, 3]
        c_ref = centers.reshape(-1, 3).mean(dim=0)
        w2c[..., :3, 3] = w2c[..., :3, 3] + torch.einsum(
            "tvij,j->tvi", w2c[..., :3, :3], c_ref
        )
    w2c[..., :3, 3] = apply_trans_scale(
        w2c[..., :3, 3], float(trans_scale), trans_mode)

    if encoding == "gta":


        dev, n_checked = _head_view_deviation(w2c, world_anchor)
        if dev > 1e-3:
            raise ValueError(
                f"layout {layout!r} 是 GTA 口径，要求头部视图（view 0）是绝对"
                f"单位阵，实测与单位阵的最大偏差 {dev:.3e} 超过 1e-3"
                f"（world_anchor={world_anchor!r}，查了前 {n_checked} 帧，"
                f"共 {int(w2c.shape[0])} 帧）。"
                "数据侧应当把世界系钉在头相机上并把 view0 直接赋值成单位阵；"
                "偏差这么大说明那一步没做或者外参本身坏了。")

        P = w2c
        P_T = w2c.transpose(-1, -2)
        P_inv = invert_se3(w2c)
    elif encoding == "prope_fixed_k":


        #


        dev, n_checked = _head_view_deviation(w2c, world_anchor)
        if dev > 1e-3:
            raise ValueError(
                f"layout {layout!r} 要求头部视图（view 0）是绝对单位阵，实测与"
                f"单位阵的最大偏差 {dev:.3e} 超过 1e-3"
                f"（world_anchor={world_anchor!r}，查了前 {n_checked} 帧，"
                f"共 {int(w2c.shape[0])} 帧）。世界系应当钉在头相机上并把 view0 "
                "直接赋值成单位阵。")


        #


        _f = torch.stack([Ks[..., 0, 0], Ks[..., 1, 1]])
        if float(_f.min()) < 0.05:
            raise ValueError(
                f"layout {layout!r} 收到退化内参：归一化焦距最小 "
                f"{float(_f.min()):.4f} 小于 0.05。占位单位阵归一化之后正是这个"
                "量级，说明数据侧没给这个源填逐本体固定内参。")
        P = torch.einsum("vij,tvjk->tvik", lift_k(Ks), w2c)
        P_T = P.transpose(-1, -2)
        P_inv = torch.einsum(
            "tvij,vjk->tvik", invert_se3(w2c), lift_k(invert_k(Ks)))
    else:
        # fp32 composition of the three per-(frame, view) matrices.
        P = torch.einsum("vij,tvjk->tvik", lift_k(Ks), w2c)
        P_T = P.transpose(-1, -2)
        P_inv = torch.einsum(
            "tvij,vjk->tvik", invert_se3(w2c), lift_k(invert_k(Ks)))

    # (t, h, w) token order: gather each spatial token's view, tile over gt.
    view_idx = region_view_index(gh, gw, layout)
    video = torch.stack(
        [
            P[:, view_idx].reshape(-1, 4, 4),
            P_T[:, view_idx].reshape(-1, 4, 4),
            P_inv[:, view_idx].reshape(-1, 4, 4),
        ],
        dim=1,
    )  # (gt*gh*gw, 3, 4, 4)
    if keep_index is not None:

        idx = torch.as_tensor(keep_index)
        if idx.dtype == torch.bool:
            if idx.numel() != video.shape[0]:
                raise ValueError(
                    f"keep 掩码有 {idx.numel()} 项，而视频段是 "
                    f"{video.shape[0]} 个 token（gt {gt} x gh {gh} x gw {gw}）")
            idx = keep_index_from_mask(idx)
        else:
            idx = idx.to(torch.long).reshape(-1)
            if idx.ndim != 1:
                raise ValueError(
                    f"keep 下标必须是一维，收到 {tuple(idx.shape)}")
            if idx.numel() and (int(idx.min()) < 0
                                or int(idx.max()) >= video.shape[0]):
                raise ValueError(
                    f"keep 下标越界：[{int(idx.min())}, {int(idx.max())}] 不在 "
                    f"[0, {video.shape[0]}) 内")
        if idx.numel() == 0:
            raise ValueError("keep 索引是空的：整段视频 token 都被丢掉了")


        if idx.numel() > 1 and not bool((idx[1:] > idx[:-1]).all()):
            raise ValueError("keep 下标必须严格递增且不重复")
        video = video.index_select(0, idx.to(video.device))
    eye = torch.eye(4, dtype=torch.float32).reshape(1, 1, 4, 4)


    #


    action = eye.expand(action_len, 3, 4, 4)
    text = eye.expand(text_len, 3, 4, 4)
    return torch.cat([video, action, text], dim=0).unsqueeze(0).contiguous()


def grouped_identity_mats(total: int, device=None) -> torch.Tensor:
    """Same P1 tensor shape for active, invalid, v2a and critic forwards."""
    total = int(total)
    if total < 0:
        raise ValueError("grouped PRoPE token count must be nonnegative")
    return torch.eye(4, dtype=torch.float32, device=device).expand(
        1, total, 4, 3, 4, 4
    ).contiguous()


def _grouped_view_index(layout: str, gh: int, gw: int) -> torch.Tensor:
    """(h*w, 4) view IDs at the four 8-pixel subcells; -1 means padding."""
    spec = layout_spec(layout)
    if (gh, gw) != (int(spec["gh"]), int(spec["gw"])):
        raise ValueError(f"grouped PRoPE grid {gh}x{gw} does not match layout {layout!r}")
    if str(spec.get("encoding", "")) in ("dual_view", "dual_view_unqualified"):
        raise ValueError("grouped PRoPE requires calibrated camera views")
    if "pixel_regions" not in spec:
        return region_view_index(gh, gw, layout)[:, None].expand(-1, 4)
    # Every half-canvas boundary is aligned to a VAE cell, even when it cuts
    # through a 2x2 patch. Never round the pixel rectangles to patch boundaries.
    view = torch.full((gh * 2, gw * 2), -1, dtype=torch.long)
    for vi, y0, y1, x0, x1 in spec["pixel_regions"]:
        if (not 0 <= int(vi) < int(spec["num_views"])
                or any(int(n) % 8 for n in (y0, y1, x0, x1))
                or not (0 <= y0 < y1 <= gh * 16 and 0 <= x0 < x1 <= gw * 16)):
            raise ValueError(f"{layout}: camera rectangle must align to 8-pixel subcells")
        target = view[y0 // 8:y1 // 8, x0 // 8:x1 // 8]
        if bool((target != -1).any()):
            raise ValueError(f"{layout}: overlapping camera rectangles")
        target.fill_(int(vi))
    vh, vw = spec.get("valid_hw", (gh * 16, gw * 16))
    if any(int(n) % 8 for n in (vh, vw)) or not (0 < vh <= gh * 16 and 0 < vw <= gw * 16):
        raise ValueError(f"{layout}: valid canvas must align to 8-pixel subcells")
    valid = torch.zeros_like(view, dtype=torch.bool)
    valid[:vh // 8, :vw // 8] = True


    for y0, y1, x0, x1 in spec.get("pad_regions", ()):
        if any(int(n) % 8 for n in (y0, y1, x0, x1)):
            raise ValueError(f"{layout}: pad rectangle must align to 8-pixel subcells")
        if bool((view[y0 // 8:y1 // 8, x0 // 8:x1 // 8] != -1).any()):
            raise ValueError(f"{layout}: pad rectangle overlaps a camera rectangle")
        valid[y0 // 8:y1 // 8, x0 // 8:x1 // 8] = False
    if not torch.equal(view >= 0, valid):
        raise ValueError(f"{layout}: camera rectangles must cover exactly the valid canvas")
    return view.reshape(gh, 2, gw, 2).permute(0, 2, 1, 3).reshape(gh * gw, 4)


def build_grouped_token_projmats(
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    *,
    layout: str,
    gt: int,
    gh: int,
    gw: int,
    text_len: int,
    action_len: int = 0,
    trans_scale: float = 1.0,
    keep_index=None,
    blanked=(),
    trans_mode: str = "linear",
) -> torch.Tensor:
    """P1 matrices (1,S,4,3,4,4), consumed only on Q/K by the model.

    Inputs are condition-derived world-to-camera SE3s and already normalized
    intrinsics. There is no GT trajectory lookup, recentering or head-motion
    selection here. Each subcell has stack(P, P.T, P^-1), with P=lift(K)@V;
    translation is divided by the one shared meter scale. Padding, blank
    wrist panes, actions and text get identity. The CPU result is detached.
    """
    gt, gh, gw, text_len, action_len = map(int, (gt, gh, gw, text_len, action_len))
    if gt <= 0 or text_len < 0 or action_len < 0:
        raise ValueError("grouped PRoPE requires gt>0 and nonnegative text/action lengths")
    if not math.isfinite(float(trans_scale)) or float(trans_scale) <= 0:
        raise ValueError("grouped PRoPE trans_scale must be finite and positive")
    spec = layout_spec(layout)
    views = int(spec["num_views"])
    index = _grouped_view_index(layout, gh, gw)
    if len(blanked) not in (0, views - 1):
        raise ValueError("blanked must contain one flag per wrist pane")
    vm = torch.as_tensor(viewmats, dtype=torch.float32).detach().to("cpu").clone()
    ks = torch.as_tensor(Ks, dtype=torch.float32).detach().to("cpu").clone()
    if vm.shape != (gt, views, 4, 4) or ks.shape != (views, 3, 3):
        raise ValueError(
            f"grouped PRoPE needs viewmats {(gt, views, 4, 4)} and Ks {(views, 3, 3)}"
        )
    for vi, is_blank in enumerate(blanked, start=1):
        if is_blank:
            index = torch.where(index == vi, -1, index)
            # Missing camera assets in explicitly blank panes are not read.
            vm[:, vi] = torch.eye(4)
            ks[vi] = torch.eye(3)
    if not bool(torch.isfinite(vm).all()) or not bool(torch.isfinite(ks).all()):
        raise ValueError("grouped PRoPE camera inputs must be finite")
    if not torch.allclose(vm[..., 3, :], torch.tensor([0., 0., 0., 1.]).expand(gt, views, 4), atol=1e-5, rtol=0):
        raise ValueError("grouped PRoPE viewmats must be homogeneous SE3 transforms")
    r = vm[..., :3, :3]
    if (not torch.allclose(r @ r.transpose(-1, -2), torch.eye(3).expand_as(r), atol=1e-3, rtol=0)
            or bool((torch.linalg.det(r) <= 0).any())):
        raise ValueError("grouped PRoPE viewmats must have proper rotations")
    allowed_k = torch.zeros_like(ks)
    allowed_k[:, 0, 0] = ks[:, 0, 0]
    allowed_k[:, 1, 1] = ks[:, 1, 1]
    allowed_k[:, :2, 2] = ks[:, :2, 2]
    allowed_k[:, 2, 2] = 1
    if (not torch.equal(ks, allowed_k)
            or bool((ks[:, (0, 1), (0, 1)] <= 0).any())):
        raise ValueError("grouped PRoPE Ks must have positive focal lengths and normalized intrinsic form")
    vm[..., :3, 3] = apply_trans_scale(vm[..., :3, 3], float(trans_scale), trans_mode)
    p = lift_k(ks)[None] @ vm
    matrices = torch.stack((p, p.transpose(-1, -2), torch.linalg.inv(p)), dim=2)
    # Append an identity view for subcells outside the valid image or in a
    # blank camera pane; -1 selects this final entry using normal indexing.
    matrices = torch.cat((matrices, torch.eye(4).expand(gt, 1, 3, 4, 4)), dim=1)
    video = matrices[:, index].reshape(gt * gh * gw, 4, 3, 4, 4)
    if keep_index is not None:
        keep = torch.as_tensor(keep_index).detach().to("cpu")
        if keep.dtype == torch.bool:
            if keep.numel() != video.shape[0]:
                raise ValueError("grouped PRoPE keep mask has the wrong video length")
            keep = keep_index_from_mask(keep)
        elif keep.dtype.is_floating_point or keep.dtype.is_complex:
            raise ValueError("grouped PRoPE keep indices must be integers")
        if keep.ndim != 1 or keep.numel() == 0:
            raise ValueError("grouped PRoPE keep indices must be nonempty and one-dimensional")
        keep = keep.to(torch.long)
        if int(keep.min()) < 0 or int(keep.max()) >= video.shape[0]:
            raise ValueError("grouped PRoPE keep indices are outside the video sequence")
        if keep.numel() > 1 and not bool((keep[1:] > keep[:-1]).all()):
            raise ValueError("grouped PRoPE keep indices must be strictly increasing")
        video = video.index_select(0, keep)
    tail = grouped_identity_mats(action_len + text_len)[0]
    return torch.cat((video, tail), dim=0).unsqueeze(0).contiguous()

"""Local spatial RoPE coordinates from the registered camera rectangles.

No frequency or position cache is kept here. Time, token order and PRoPE
matrices are independent of this spatial-coordinate transform.
"""
from __future__ import annotations

import torch


def validate_per_view_layout(layout_name: str) -> tuple:
    """Return validated (name, height_tokens, width_tokens, rectangles) entries.

    Each rectangle is (view_id, row_start, row_end, col_start, col_end).
    Every token must belong to exactly one complete camera rectangle.
    """
    from lingbot_video.prope import layout_spec, resolve_layout_set

    if not isinstance(layout_name, str) or not layout_name:
        raise ValueError("per-view video RoPE requires a registered layout name")
    entries = []
    grids = set()
    for name in resolve_layout_set(layout_name):
        spec = layout_spec(name)
        gh, gw = spec['gh'], spec['gw']
        if (spec['height'], spec['width']) != (gh * 16, gw * 16):
            raise ValueError(f"{name}: canvas must align to the 16-pixel token grid")
        if 'pixel_regions' in spec or spec.get('pad_regions'):
            raise ValueError(f"{name}: mixed-token or padding layouts are unsupported for per-view RoPE")
        regions = tuple(tuple(r) for r in spec['regions'])
        if len(regions) != spec['num_views']:
            raise ValueError(f"{name}: expected one rectangle per camera view")
        views = set()
        area = 0
        for i, region in enumerate(regions):
            if len(region) != 5 or any(type(v) is not int for v in region):
                raise ValueError(f"{name}: camera rectangles must use integer token coordinates")
            view, r0, r1, c0, c1 = region
            if not (0 <= view < spec['num_views'] and 0 <= r0 < r1 <= gh and 0 <= c0 < c1 <= gw):
                raise ValueError(f"{name}: camera rectangle exceeds its registered grid")
            if view in views:
                raise ValueError(f"{name}: duplicate camera view")
            views.add(view)
            for _, a0, a1, b0, b1 in regions[:i]:
                if max(r0, a0) < min(r1, a1) and max(c0, b0) < min(c1, b1):
                    raise ValueError(f"{name}: overlapping camera rectangles")
            area += (r1 - r0) * (c1 - c0)
        if area != gh * gw:
            raise ValueError(f"{name}: camera rectangles do not cover the complete grid")
        if (gh, gw) in grids:
            raise ValueError(f"{layout_name}: ambiguous layouts for grid {gh}x{gw}")
        grids.add((gh, gw))
        entries.append((name, gh, gw, regions))
    return tuple(entries)


def resolve_per_view_layout(layout_name: str, grid_h: int, grid_w: int) -> tuple:
    """Resolve a specific or mixed registered layout to (name, rectangles)."""
    for name, gh, gw, regions in validate_per_view_layout(layout_name):
        if (grid_h, grid_w) == (gh, gw):
            return name, regions
    raise ValueError(f"grid {grid_h}x{grid_w} does not match per-view layout {layout_name!r}")


def reset_video_spatial_positions(
    position_ids: torch.Tensor, grid_t: int, grid_h: int, grid_w: int,
    layout_name: str,
) -> torch.Tensor:
    """Reset only video h/w coordinates; input contains the full video grid."""
    _, regions = resolve_per_view_layout(layout_name, grid_h, grid_w)
    if grid_t <= 0 or tuple(position_ids.shape) != (grid_t * grid_h * grid_w, 3):
        raise ValueError("per-view position ids must cover the full video grid")
    if all(r0 == 0 and c0 == 0 for _, r0, _, c0, _ in regions):
        return position_ids
    out = position_ids.clone().reshape(grid_t, grid_h, grid_w, 3)
    for _, r0, r1, c0, c1 in regions:
        if r0:
            out[:, r0:r1, c0:c1, 1] -= r0
        if c0:
            out[:, r0:r1, c0:c1, 2] -= c0
    return out.reshape(-1, 3)

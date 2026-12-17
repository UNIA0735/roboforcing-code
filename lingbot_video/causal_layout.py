""""""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch

CLEAN = 0
NOISY = 1

Range = Tuple[int, int]
AttnGroup = Tuple[int, int, Tuple[Range, ...]]   # (q0, q1, key ranges)
XAttnGroup = Tuple[int, int, int]


@dataclass(frozen=True)
class CausalLayout:
    """"""

    frame_kind: Tuple[int, ...]
    frame_block: Tuple[int, ...]
    frame_action_limit: Optional[Tuple[int, ...]] = None

    def __post_init__(self):
        n = len(self.frame_kind)
        if n == 0 or len(self.frame_block) != n:
            raise ValueError(
                f"frame_kind 与 frame_block 长度必须相等且非空，收到 "
                f"{len(self.frame_kind)} / {len(self.frame_block)}")
        if any(k not in (CLEAN, NOISY) for k in self.frame_kind):
            raise ValueError(f"frame_kind 只能取 {CLEAN}/{NOISY}: {self.frame_kind}")
        if any(int(b) < 0 for b in self.frame_block):
            raise ValueError(f"frame_block 不能为负: {self.frame_block}")
        if (self.frame_action_limit is not None
                and len(self.frame_action_limit) != n):
            raise ValueError(
                f"frame_action_limit 长度 {len(self.frame_action_limit)} 与帧数 {n} 不符")

    @property
    def num_frames(self) -> int:
        return len(self.frame_kind)


def _runs(keys: Sequence) -> list[Tuple[int, int]]:
    """"""
    runs = []
    start = 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] != keys[start]:
            runs.append((start, i))
            start = i
    return runs


def _merge(ranges: Sequence[Range]) -> Tuple[Range, ...]:
    out: list[list[int]] = []
    for a, b in sorted(r for r in ranges if r[1] > r[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return tuple((a, b) for a, b in out)


def frame_visible(layout: CausalLayout, i: int, j: int) -> bool:
    """"""
    ki, bi = layout.frame_kind[i], layout.frame_block[i]
    kj, bj = layout.frame_kind[j], layout.frame_block[j]
    if kj == CLEAN:
        return bj < bi or (bj == bi and ki == CLEAN)
    return ki == NOISY and bj == bi


def text_sees_frame(layout: CausalLayout, j: int) -> bool:
    return layout.frame_kind[j] == CLEAN and layout.frame_block[j] == 0


def build_attention_groups(
    layout: CausalLayout, tokens_per_frame: int, text_len: int,
) -> Tuple[AttnGroup, ...]:
    """"""
    P = int(tokens_per_frame)
    if P <= 0 or text_len < 0:
        raise ValueError(f"tokens_per_frame={P} text_len={text_len} 非法")
    n = layout.num_frames
    n_video = n * P
    text_range = (n_video, n_video + int(text_len))
    groups: list[AttnGroup] = []
    pairs = list(zip(layout.frame_kind, layout.frame_block))
    for f0, f1 in _runs(pairs):
        vis = [j for j in range(n) if frame_visible(layout, f0, j)]
        ranges = [(j * P, (j + 1) * P) for j in vis] + [text_range]
        groups.append((f0 * P, f1 * P, _merge(ranges)))
    if text_len > 0:
        vis = [j for j in range(n) if text_sees_frame(layout, j)]
        ranges = [(j * P, (j + 1) * P) for j in vis] + [text_range]
        groups.append((text_range[0], text_range[1], _merge(ranges)))
    _check_cover(groups, n_video + int(text_len))
    return tuple(groups)


def build_action_groups(
    layout: CausalLayout, tokens_per_frame: int, text_len: int, num_actions: int,
) -> Tuple[XAttnGroup, ...]:
    """"""
    if layout.frame_action_limit is None:
        raise ValueError("layout 没有 frame_action_limit，不能构造动作分组")
    P = int(tokens_per_frame)
    La = int(num_actions)
    lim = layout.frame_action_limit
    if any(int(x) < 0 or int(x) >= La for x in lim):
        raise ValueError(f"frame_action_limit {lim} 超出动作行数 {La}")
    groups: list[XAttnGroup] = []
    for f0, f1 in _runs(list(lim)):
        groups.append((f0 * P, f1 * P, int(lim[f0]) + 1))
    n_video = layout.num_frames * P
    if text_len > 0:
        groups.append((n_video, n_video + int(text_len), 0))
    _check_cover([(a, b, ()) for a, b, _ in groups], n_video + int(text_len))
    return tuple(groups)


def _check_cover(groups, total: int) -> None:
    pos = 0
    for q0, q1, _ in groups:
        if q0 != pos or q1 <= q0:
            raise RuntimeError(f"分组没有首尾相接覆盖序列: {[(g[0], g[1]) for g in groups]}")
        pos = q1
    if pos != total:
        raise RuntimeError(f"分组覆盖到 {pos}，序列长 {total}")


def dense_reference_mask(
    layout: CausalLayout, tokens_per_frame: int, text_len: int,
) -> torch.Tensor:
    """"""
    P = int(tokens_per_frame)
    n = layout.num_frames
    S = n * P + int(text_len)
    m = torch.zeros(S, S, dtype=torch.bool)
    for i in range(n):
        for j in range(n):
            if frame_visible(layout, i, j):
                m[i * P:(i + 1) * P, j * P:(j + 1) * P] = True
        m[i * P:(i + 1) * P, n * P:] = True
    for j in range(n):
        if text_sees_frame(layout, j):
            m[n * P:, j * P:(j + 1) * P] = True
    m[n * P:, n * P:] = True
    return m


def teacher_forcing_layout(
    num_latents: int, n_anchor: int, block_latents: int,
    action_rows: Optional[int] = None, frames_per_latent: int = 4,
) -> CausalLayout:
    """"""
    block = latent_blocks(num_latents, n_anchor, block_latents)
    kinds = (CLEAN,) * num_latents + (NOISY,) * num_latents
    blocks = tuple(block) + tuple(block)
    limits = None
    if action_rows is not None:
        per = block_action_limits(block, frames_per_latent, action_rows)
        limits = tuple(per) + tuple(per)
    return CausalLayout(kinds, blocks, limits)


def latent_blocks(num_latents: int, n_anchor: int, block_latents: int) -> list[int]:
    if num_latents <= 0 or n_anchor < 1 or n_anchor >= num_latents or block_latents < 1:
        raise ValueError(
            f"num_latents={num_latents} n_anchor={n_anchor} block_latents={block_latents} 非法："
            "锚帧至少 1 个且不能占满整段")
    block = [0] * n_anchor
    for m in range(n_anchor, num_latents):
        block.append(1 + (m - n_anchor) // block_latents)
    return block


def block_action_limits(
    block: Sequence[int], frames_per_latent: int, action_rows: int,
) -> list[int]:
    """"""
    expected = frames_per_latent * (len(block) - 1) + 1
    if int(action_rows) != expected:
        raise ValueError(
            f"动作行数 {action_rows} 与 {len(block)} 个 latent 的帧率密度 "
            f"{expected} 行对不上（只支持每帧一行、第 k 行对第 k 帧）")
    last_latent = {}
    for m, b in enumerate(block):
        last_latent[b] = m
    return [frames_per_latent * last_latent[b] for b in block]

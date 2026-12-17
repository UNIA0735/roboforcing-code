""""""

from __future__ import annotations

import math

import torch
from torch import nn


class DomainAwareLinear(nn.Module):
    """"""

    def __init__(self, input_size: int, output_size: int, num_domains: int = 32) -> None:
        super().__init__()
        if input_size <= 0 or output_size <= 0:
            raise ValueError(
                f"input_size/output_size must be positive, got {input_size}/{output_size}"
            )
        if num_domains <= 0:
            raise ValueError(f"num_domains must be positive, got {num_domains}")
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.num_domains = int(num_domains)


        self.fc = nn.Embedding(self.num_domains, self.output_size * self.input_size)
        self.bias = nn.Embedding(self.num_domains, self.output_size)


        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.bias.weight)

    def extra_repr(self) -> str:
        return (
            f"input_size={self.input_size}, output_size={self.output_size}, "
            f"num_domains={self.num_domains}"
        )

    @torch.no_grad()
    def init_upstream_(self) -> None:
        """"""
        std = 1.0 / math.sqrt(self.input_size)
        nn.init.trunc_normal_(self.fc.weight, std=std, a=-3 * std, b=3 * std)
        nn.init.zeros_(self.bias.weight)

    @torch.no_grad()
    def copy_from_linear(self, linear: nn.Linear, domains=None) -> None:
        """"""
        if linear.in_features != self.input_size or linear.out_features != self.output_size:
            raise ValueError(
                f"linear is {linear.in_features}->{linear.out_features}, "
                f"expected {self.input_size}->{self.output_size}"
            )
        rows = range(self.num_domains) if domains is None else domains
        flat = linear.weight.t().reshape(-1)
        bias = (
            linear.bias
            if linear.bias is not None
            else torch.zeros(self.output_size, dtype=linear.weight.dtype)
        )
        for d in rows:
            if not 0 <= int(d) < self.num_domains:
                raise IndexError(f"domain {d} out of range [0, {self.num_domains})")
            self.fc.weight[int(d)].copy_(flat.to(self.fc.weight.dtype))
            self.bias.weight[int(d)].copy_(bias.to(self.bias.weight.dtype))

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:
        """"""
        if x.shape[-1] != self.input_size:
            raise ValueError(
                f"expected last dim {self.input_size}, got {tuple(x.shape)}"
            )
        if domain_id.ndim != 1:
            raise ValueError(f"domain_id must be 1-D, got {tuple(domain_id.shape)}")
        if domain_id.shape[0] != x.shape[0]:
            raise ValueError(
                f"domain_id has {domain_id.shape[0]} entries but x has "
                f"{x.shape[0]} rows; upstream packs one domain_id per token "
                "(cosmos3_vfm_network.py:426-431), so these must match"
            )


        if self.num_domains == 1:
            domain_id = torch.zeros_like(domain_id)


        if domain_id.numel():
            lo, hi = int(domain_id.min()), int(domain_id.max())
            if lo < 0 or hi >= self.num_domains:
                raise IndexError(
                    f"domain_id range [{lo}, {hi}] outside [0, {self.num_domains})"
                )

        B = domain_id.shape[0]
        W = self.fc(domain_id).view(B, self.input_size, self.output_size)
        b = self.bias(domain_id).view(B, self.output_size)
        if x.dim() == 2:
            return torch.bmm(x.unsqueeze(1), W).squeeze(1) + b
        return torch.bmm(x, W) + b.unsqueeze(1)


def is_domain_aware(module: nn.Module) -> bool:
    """"""
    return isinstance(module, DomainAwareLinear)

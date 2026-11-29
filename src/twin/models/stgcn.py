"""Spatio-temporal graph convolutional network with quantile outputs.

Encoder: STGCN-style "sandwich" blocks (gated temporal conv -> Chebyshev graph conv ->
gated temporal conv) over the last day of history, with dilations so that the
receptive field covers the whole day.

Decoder: for each of the 96 future slots, the encoded stop state is combined with a
learnable stop embedding (as in Graph WaveNet) and the known-future covariates, mixed
spatially with another graph convolution and mapped to monotone quantiles.

References: Yu et al. 2018 (STGCN), Wu et al. 2019 (Graph WaveNet).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def cheb_polynomials(w: np.ndarray, k: int) -> torch.Tensor:
    """Chebyshev polynomials T_0..T_{k-1} of the scaled normalised Laplacian."""
    n = w.shape[0]
    d = w.sum(1)
    d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    lap = np.eye(n) - d_inv_sqrt[:, None] * w * d_inv_sqrt[None, :]
    lam_max = np.linalg.eigvalsh(lap).max()
    lt = 2.0 * lap / lam_max - np.eye(n)
    polys = [np.eye(n), lt]
    for _ in range(2, k):
        polys.append(2 * lt @ polys[-1] - polys[-2])
    return torch.tensor(np.stack(polys[:k]), dtype=torch.float32)


class ChebConv(nn.Module):
    """x: (B, C, N, T) -> (B, C_out, N, T)."""

    def __init__(self, c_in: int, c_out: int, k: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, c_in, c_out))
        self.bias = nn.Parameter(torch.zeros(c_out))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, cheb: torch.Tensor) -> torch.Tensor:
        xk = torch.einsum("kmn,bcnt->bkcmt", cheb, x)
        out = torch.einsum("bkcmt,kco->bomt", xk, self.weight)
        return out + self.bias[None, :, None, None]


class TemporalGLU(nn.Module):
    """Causal dilated temporal convolution with a gated linear unit and residual."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv2d(c_in, 2 * c_out, (1, kernel), dilation=(1, dilation))
        self.res = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(F.pad(x, (self.pad, 0)))
        p, q = h.chunk(2, dim=1)
        return (p + self.res(x)) * torch.sigmoid(q)


class STBlock(nn.Module):
    def __init__(self, c: int, k: int, dilations=(1, 2), dropout: float = 0.1):
        super().__init__()
        self.t1 = TemporalGLU(c, c, dilation=dilations[0])
        self.g = ChebConv(c, c, k)
        self.t2 = TemporalGLU(c, c, dilation=dilations[1])
        self.norm = nn.LayerNorm(c)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cheb):
        h = self.t1(x)
        h = F.relu(self.g(h, cheb))
        h = self.t2(h)
        h = self.norm((h + x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.drop(h)


class STQuantileNet(nn.Module):
    def __init__(self, n_nodes: int, c_enc: int, c_dec: int, cheb: torch.Tensor,
                 quantiles=(0.1, 0.5, 0.9), hidden: int = 48, node_emb: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.register_buffer("cheb", cheb)
        k = cheb.shape[0]
        self.quantiles = list(quantiles)
        self.mid = self.quantiles.index(0.5)
        self.inp = nn.Conv2d(c_enc, hidden, 1)
        self.blocks = nn.ModuleList([
            STBlock(hidden, k, (1, 2), dropout),
            STBlock(hidden, k, (4, 8), dropout),
            STBlock(hidden, k, (16, 32), dropout),
        ])
        self.enc_out = nn.Linear(2 * hidden, hidden)
        self.emb = nn.Parameter(torch.randn(n_nodes, node_emb) * 0.1)
        self.dec_in = nn.Linear(hidden + node_emb + c_dec, hidden)
        self.dec_g = ChebConv(hidden, hidden, k)
        self.dec_mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, len(self.quantiles)))

    def forward(self, enc: torch.Tensor, dec: torch.Tensor) -> torch.Tensor:
        """enc: (B, C_enc, N, T_in); dec: (B, N, H, C_dec) -> (B, N, H, Q) (scaled units)."""
        h = self.inp(enc)
        for blk in self.blocks:
            h = blk(h, self.cheb)
        state = self.enc_out(torch.cat([h[..., -1], h.mean(-1)], 1).transpose(1, 2))  # (B,N,D)
        B, N, H, _ = dec.shape
        z = torch.cat([state[:, :, None, :].expand(B, N, H, -1),
                       self.emb[None, :, None, :].expand(B, N, H, -1), dec], -1)
        z = F.relu(self.dec_in(z))  # (B,N,H,D)
        g = F.relu(self.dec_g(z.permute(0, 3, 1, 2), self.cheb)).permute(0, 2, 3, 1)
        raw = self.dec_mlp(torch.cat([z, g], -1))
        return monotone_quantiles(raw, self.mid)


def monotone_quantiles(raw: torch.Tensor, mid: int) -> torch.Tensor:
    """Turn unconstrained outputs into non-crossing quantiles around the median."""
    centre = raw[..., mid: mid + 1]
    lower = [centre]
    for i in range(mid - 1, -1, -1):
        lower.insert(0, lower[0] - F.softplus(raw[..., i: i + 1]))
    upper = []
    prev = centre
    for i in range(mid + 1, raw.shape[-1]):
        prev = prev + F.softplus(raw[..., i: i + 1])
        upper.append(prev)
    return torch.cat(lower + upper, -1)


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, quantiles, weight=None) -> torch.Tensor:
    """pred (..., Q), target (...)."""
    q = torch.tensor(quantiles, device=pred.device, dtype=pred.dtype)
    diff = target.unsqueeze(-1) - pred
    loss = torch.maximum(q * diff, (q - 1) * diff)
    if weight is not None:
        loss = loss * weight.unsqueeze(-1)
        return loss.sum() / (weight.sum() * len(quantiles)).clamp_min(1.0)
    return loss.mean()

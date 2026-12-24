"""Experiment 7 models.

LearnableBands (approach A, learnable filter bank): the three band filters of the formula (theta, alpha, beta) are zero-phase
    band-pass filters whose lower and upper edge (in Hz) are LEARNED from data, starting from deliberately wrong edges.  Band power is
    the variance that passes the filter.  Spectral and wavelet entropy come from the exact feature layer.  The Focus formula is fixed.
    It answers: can the model discover the formula's bands from the EEG alone, and how close does it get?
RestDiff (approach D): the input is the window's log-spectrum MINUS the person's own resting log-spectrum (plus the resting spectrum
    itself), and the network predicts the eight baseline-normalised z-scores directly.  The Focus formula (fixed weights) turns them
    into the score, so the baseline is handled by the input, not by running the network on resting windows.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .common import M6, f3

W = M6.W


class LearnableBands(nn.Module):
    NAMES = ("theta", "alpha", "beta")

    def __init__(self, xf, T: int = 640, fs: int = 160, init=((3.0, 9.0), (7.0, 14.0), (12.0, 28.0)), softness: float = 0.4):
        super().__init__()
        self.edges = nn.Parameter(torch.tensor(init, dtype=torch.float32))            # K x 2 (low, high) in Hz
        self.log_gain = nn.Parameter(torch.zeros(len(init)))
        self.register_buffer("f", torch.tensor(np.fft.rfftfreq(T, 1 / fs)[1:], dtype=torch.float32))
        self.T, self.s, self.xf = T, softness, xf

    def mask(self):
        lo, hi = self.edges[:, 0:1], self.edges[:, 1:2]
        return torch.sigmoid((self.f - lo) / self.s) * torch.sigmoid((hi - self.f) / self.s)       # K x F

    def forward(self, x: torch.Tensor, sw: torch.Tensor) -> torch.Tensor:
        """x: N x 2 x T (µV), sw: N x 2 (exact spectral and wavelet entropy). Returns the eight raw features (N x 8)."""
        X = torch.fft.rfft(x - x.mean(-1, keepdim=True), dim=-1)[..., 1:]
        P = (X.real ** 2 + X.imag ** 2) * 2.0 / self.T ** 2                           # variance per frequency bin
        tot = P.sum(-1)
        bp = torch.einsum("ncf,kf->nck", P, self.mask()) * torch.exp(self.log_gain)    # N x 2 x K (theta, alpha, beta)
        avg, rel = bp.mean(1), (bp / tot[..., None]).mean(1)
        th, al, be = avg[:, 0], avg[:, 1], avg[:, 2]
        return torch.stack([be / (al + th), th / be, rel[:, 0] / rel[:, 1], al, be, th, sw[:, 0], sw[:, 1]], 1)

    def learned_edges(self) -> dict:
        return {n: [float(a), float(b)] for n, (a, b) in zip(self.NAMES, self.edges.detach().numpy())}


class RestDiff(nn.Module):
    def __init__(self, n_in: int, hidden=(128, 64), dropout: float = 0.1):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]; d = h
        self.body, self.out = nn.Sequential(*layers), nn.Linear(d, 8)
        self.register_buffer("wn", W.abs() / W.abs().max())

    def z(self, x):
        return 5.0 * torch.tanh(self.out(self.body(x)) / 5.0)

    def forward(self, x, ext=None):
        z = self.z(x)
        return 100 * torch.sigmoid((z * W).sum(1)), z * self.wn          # second output is trained against true z * wn (weighted by importance)


def rest_diff_inputs(sp: np.ndarray, rest_sp: dict, pid: np.ndarray) -> np.ndarray:
    med = {p: np.median(r, 0) for p, r in rest_sp.items()}
    m = np.stack([med[p] for p in pid])
    return np.concatenate([sp - m, m], 1)

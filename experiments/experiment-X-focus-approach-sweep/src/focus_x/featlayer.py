"""The eight Focus features computed from raw EEG windows in torch (differentiable), following the CalmSync pipeline used in
Experiments 3-6 exactly: Welch spectrum (1 s Hann segments, 50 % overlap, per-segment mean removed), band powers by the
trapezoid rule, relative powers, spectral entropy over 0.5-45 Hz, Haar wavelet entropy (4 levels, Fp1).

Because every step is differentiable, parts of it (for example the filter that picks out a band) can later be learned
while the formula itself stays fixed.  Windows are N x 2 x T (Fp1, Fp2) in microvolts.  Wavelet entropy needs T divisible by 16.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import signal as sg

EPS = 1e-12


class FeatureLayer(torch.nn.Module):
    def __init__(self, cfg: dict, fs: int = 160):
        super().__init__()
        self.fs = fs
        sp = cfg["spectrum"]
        self.nper = int(round(sp["welch_segment_s"] * fs))
        self.step = self.nper - int(round(self.nper * sp["welch_overlap"]))
        w = sg.get_window(sp["welch_window"], self.nper)                 # periodic Hann, as scipy.welch
        self.register_buffer("win", torch.tensor(w, dtype=torch.float64))
        self.scale = 1.0 / (fs * float((w ** 2).sum()))
        self.f = np.fft.rfftfreq(self.nper, 1 / fs)
        self.bands = cfg["bands_hz"]; self.total = cfg["total_hz"]; self.levels = cfg["wavelet"]["levels"]

    def psd(self, x: torch.Tensor) -> torch.Tensor:
        """x: N x C x T -> N x C x F power spectral density (same numbers as scipy.signal.welch)."""
        seg = x.unfold(-1, self.nper, self.step)                          # N x C x S x nper
        seg = seg - seg.mean(-1, keepdim=True)
        spec = torch.fft.rfft(seg * self.win, dim=-1)
        p = (spec.real ** 2 + spec.imag ** 2) * self.scale
        p[..., 1:-1 if self.nper % 2 == 0 else None] *= 2.0              # one-sided density
        return p.mean(-2)

    def trapz(self, p: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        m = np.where((self.f >= lo) & (self.f <= hi))[0]
        f = torch.tensor(self.f[m], dtype=p.dtype, device=p.device)
        return torch.trapezoid(p[..., m], f, dim=-1)

    def spectral_entropy(self, p: torch.Tensor) -> torch.Tensor:
        m = np.where((self.f >= self.total[0]) & (self.f <= self.total[1]))[0]
        q = p[..., m]; q = q / q.sum(-1, keepdim=True).clamp_min(EPS)
        return -(q * torch.log2(q.clamp_min(EPS))).sum(-1) / math.log2(len(m))

    def wavelet_entropy(self, x: torch.Tensor) -> torch.Tensor:
        a, e = x, []
        for _ in range(self.levels):
            d = (a[..., 0::2] - a[..., 1::2]) / math.sqrt(2.0); a = (a[..., 0::2] + a[..., 1::2]) / math.sqrt(2.0)
            e.append((d ** 2).sum(-1))
        e.append((a ** 2).sum(-1)); e = torch.stack(e, -1)
        q = e / e.sum(-1, keepdim=True).clamp_min(EPS)
        return -(q * torch.log2(q.clamp_min(EPS))).sum(-1) / math.log2(self.levels + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """N x 2 x T -> N x 8 in f3.NAMES order: EI, TBR, MWI, alpha, beta, theta, spectral_entropy, wavelet_entropy."""
        x = x.double(); p = self.psd(x)
        bp = {k: self.trapz(p, *self.bands[k]) for k in ("theta", "alpha", "beta")}
        tot = self.trapz(p, *self.total)
        avg = {k: v.mean(-1) for k, v in bp.items()}
        rel = {k: (v / tot).mean(-1) for k, v in bp.items()}
        ei = avg["beta"] / (avg["alpha"] + avg["theta"]); tbr = avg["theta"] / avg["beta"]; mwi = rel["theta"] / rel["alpha"]
        se = self.spectral_entropy(p).mean(-1); we = self.wavelet_entropy(x)[:, 0]
        return torch.stack([ei, tbr, mwi, avg["alpha"], avg["beta"], avg["theta"], se, we], -1)

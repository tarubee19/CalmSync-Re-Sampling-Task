"""Braindecode EEGNet / ShallowFBCSPNet / Deep4Net for two-channel, 4 s Focus regression.

Only changes to the published structures (all documented in the report):
  * one output, scaled to 0-100 with 100*sigmoid (as the LSTMs);
  * ``head="LA"`` (length-agnostic): the final convolution has kernel length 1 and its per-time-step outputs are averaged
    over time, so one set of weights accepts any window length. ``head="fixed"`` is the published structure
    (final convolution spanning every remaining time step; only valid for the training length, 640 samples).
"""
from __future__ import annotations

import warnings

import torch
from torch import nn

warnings.filterwarnings("ignore", message=".*final_layer_with_constraint.*")
from braindecode.models import Deep4Net, EEGNet, ShallowFBCSPNet  # noqa: E402

ARCHS = {"EEGNet": EEGNet, "ShallowFBCSPNet": ShallowFBCSPNet, "Deep4Net": Deep4Net}
N_TIMES = 640
LSTM_ARCHS = {"LSTM1": dict(hidden=64, layers=2), "LSTM2": dict(hidden=32, layers=1)}   # Experiment 3 sizes (LSTM 1 / compact LSTM 2)


class LSTMTrunk(nn.Module):
    """Experiment 3 LSTM body ([B, 2, T] -> n_out). Mean and SD pooling over time, so any window length works."""

    def __init__(self, n_out: int, hidden: int, layers: int, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_out))

    def forward(self, x):
        h, _ = self.lstm(x.transpose(1, 2))
        return self.out(torch.cat([h.mean(1), h.std(1)], 1))


def make_trunk(arch: str, head: str, n_out: int, n_times: int = N_TIMES) -> nn.Module:
    assert head in ("fixed", "LA")
    if arch in LSTM_ARCHS:
        return LSTMTrunk(n_out, **LSTM_ARCHS[arch])
    return ARCHS[arch](n_chans=2, n_outputs=n_out, n_times=n_times,
                       final_conv_length="auto" if head == "fixed" else 1)


def _pool_time(y: torch.Tensor) -> torch.Tensor:
    return y.mean(-1) if y.ndim == 3 else y            # (B, n_out, L) -> (B, n_out); fixed head is already (B, n_out)


class FocusNet(nn.Module):
    """[batch, 2, time] -> Focus 0..100."""
    paired = False

    def __init__(self, arch: str, head: str):
        super().__init__()
        self.trunk = make_trunk(arch, head, 1)

    def forward(self, x):
        return 100.0 * torch.sigmoid(_pool_time(self.trunk(x)).squeeze(1))


class PairedNet(nn.Module):
    """Baseline-assisted (B2). The same published trunk embeds a task window and the participant's clean R01 windows;
    the head sees [task embedding, task embedding - mean baseline embedding]. Length-agnostic by construction."""
    paired = True

    def __init__(self, arch: str, embed_dim: int = 8, head_hidden: int = 16):
        super().__init__()
        self.trunk = make_trunk(arch, "LA", embed_dim)
        self.head = nn.Sequential(nn.Linear(2 * embed_dim, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))

    def embed(self, x):
        return _pool_time(self.trunk(x))

    def forward(self, x, base_emb):
        e = self.embed(x)
        return 100.0 * torch.sigmoid(self.head(torch.cat([e, e - base_emb], 1)).squeeze(1))


def build(spec: dict, paired_cfg: dict) -> nn.Module:
    if spec["variant"] == "B2":
        return PairedNet(spec["arch"], paired_cfg["embed_dim"], paired_cfg["head_hidden"])
    return FocusNet(spec["arch"], spec["head"])


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

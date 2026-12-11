import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parents[1] / "src"))   # calmsync_sr (Experiment 1, unchanged)

from upsampling_sr.extract import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "config" / "experiment.yaml")


def _pad(s, n):
    return str(s).encode("ascii")[:n].ljust(n)


def write_edf(path, data_uv, fs=160, labels=None, n_total=65):
    """Write a tiny EDF with ``n_total - 1`` EEG signals + annotations, int16, 1 s records."""
    n_eeg = n_total - 1
    labels = labels or [f"Ch{i}." for i in range(n_eeg)]
    n = data_uv.shape[-1] // fs * fs
    nrec = n // fs
    sigs = []
    full = np.zeros((n_eeg, n))
    full[: data_uv.shape[0]] = data_uv[:, :n]
    ns = n_eeg + 1
    h = _pad("0", 8) + _pad("X", 80) + _pad("X", 80) + _pad("01.01.01", 8) + _pad("00.00.00", 8)
    h += _pad(256 * (ns + 1), 8) + _pad("EDF+C", 44) + _pad(nrec, 8) + _pad("1", 8) + _pad(ns, 4)
    allv = lambda f: b"".join(f(i) for i in range(ns))
    lab = labels + ["EDF Annotations"]
    h = h.encode("ascii") if isinstance(h, str) else h
    hb = (_pad("0", 8) + _pad("X", 80) + _pad("X", 80) + _pad("01.01.01", 8) + _pad("00.00.00", 8)
          + _pad(256 * (ns + 1), 8) + _pad("EDF+C", 44) + _pad(nrec, 8) + _pad("1", 8) + _pad(ns, 4))
    hb += allv(lambda i: _pad(lab[i], 16)) + allv(lambda i: _pad("", 80))
    hb += allv(lambda i: _pad("uV" if i < n_eeg else "", 8))
    hb += allv(lambda i: _pad(-3276.8 if i < n_eeg else -1, 8)) + allv(lambda i: _pad(3276.7 if i < n_eeg else 1, 8))
    hb += allv(lambda i: _pad(-32768, 8)) + allv(lambda i: _pad(32767, 8))
    hb += allv(lambda i: _pad("", 80)) + allv(lambda i: _pad(fs if i < n_eeg else 60, 8)) + allv(lambda i: _pad("", 32))
    dig = np.clip(np.round(full / 0.1), -32768, 32767).astype("<i2")
    with open(path, "wb") as fh:
        fh.write(hb)
        for r in range(nrec):
            for i in range(n_eeg):
                fh.write(dig[i, r * fs:(r + 1) * fs].tobytes())
            fh.write(b"\x00" * 120)
    return path


def synth(n_s, fs=160, seed=0):
    """Pink-ish noise plus an 10 Hz alpha rhythm, two channels, µV."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(n_s * fs)) / fs
    x = np.cumsum(rng.standard_normal((2, t.size)), axis=1)
    x -= np.array([np.convolve(c, np.ones(fs) / fs, "same") for c in x])
    x = 2 * x / x.std() + 6 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6, (2, 1)))
    return x + 1.5 * rng.standard_normal(x.shape)


def eeg64(x):
    """Place a 2-channel signal in the last two (Fp1, Fp2) rows of a 64-channel array."""
    full = np.random.default_rng(0).standard_normal((64, x.shape[1]))
    full[62:] = x
    return full

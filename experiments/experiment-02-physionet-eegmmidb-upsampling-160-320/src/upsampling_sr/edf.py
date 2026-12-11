"""Minimal EDF reader for the EEGMMIDB recordings (no third-party dependency).

Reads the fixed-width EDF header and the int16 data records, converts to physical units and
returns selected channels in microvolts. The "EDF Annotations" signal is skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class EdfHeader:
    n_signals: int
    n_records: int
    record_duration_s: float
    labels: list[str]
    dimensions: list[str]
    phys_min: np.ndarray
    phys_max: np.ndarray
    dig_min: np.ndarray
    dig_max: np.ndarray
    samples_per_record: np.ndarray
    start_date: str
    start_time: str

    def fs(self, i: int) -> float:
        return float(self.samples_per_record[i] / self.record_duration_s)

    @property
    def duration_s(self) -> float:
        return self.n_records * self.record_duration_s


def _field(b: bytes, start: int, width: int, count: int) -> list[str]:
    return [b[start + i * width: start + (i + 1) * width].decode("ascii", "replace").strip()
            for i in range(count)]


def read_header(path: Path) -> EdfHeader:
    with open(path, "rb") as fh:
        main = fh.read(256)
        if main[:8].decode("ascii", "replace").strip() != "0":
            raise ValueError(f"{Path(path).name}: not an EDF file (version field)")
        ns = int(main[252:256])
        rest = fh.read(256 * ns)
    n_records = int(main[236:244])
    rec_dur = float(main[244:252])
    p = 0
    labels = _field(rest, p, 16, ns); p += 16 * ns
    p += 80 * ns                               # transducer
    dims = _field(rest, p, 8, ns); p += 8 * ns
    pmin = np.array(_field(rest, p, 8, ns), float); p += 8 * ns
    pmax = np.array(_field(rest, p, 8, ns), float); p += 8 * ns
    dmin = np.array(_field(rest, p, 8, ns), float); p += 8 * ns
    dmax = np.array(_field(rest, p, 8, ns), float); p += 8 * ns
    p += 80 * ns                               # prefiltering
    spr = np.array(_field(rest, p, 8, ns), int)
    return EdfHeader(ns, n_records, rec_dur, labels, dims, pmin, pmax, dmin, dmax, spr,
                     main[168:176].decode("ascii", "replace").strip(),
                     main[176:184].decode("ascii", "replace").strip())


_TO_UV = {"uv": 1.0, "µv": 1.0, "mv": 1e3, "v": 1e6}


def read_channels(path: Path, wanted: list[str]) -> tuple[np.ndarray, float, EdfHeader, dict[str, str]]:
    """Return (channels x samples in µV, sampling rate, header, {requested name: EDF label}).

    A requested name matches an EDF label case-insensitively after stripping trailing dots and
    spaces. Raises if a name matches no label or more than one.
    """
    h = read_header(path)
    norm = [l.rstrip(". ").lower() for l in h.labels]
    idx, mapping = [], {}
    for name in wanted:
        hits = [i for i, l in enumerate(norm) if l == name.lower()]
        if len(hits) != 1:
            raise ValueError(f"{Path(path).name}: channel {name!r} matches {len(hits)} labels")
        idx.append(hits[0]); mapping[name] = h.labels[hits[0]]
    rates = {h.fs(i) for i in idx}
    if len(rates) != 1:
        raise ValueError(f"{Path(path).name}: requested channels have different rates {rates}")
    spr = h.samples_per_record
    rec_len = int(spr.sum())
    raw = np.fromfile(path, dtype="<i2", offset=256 * (h.n_signals + 1))
    if raw.size < rec_len * h.n_records:
        raise ValueError(f"{Path(path).name}: truncated data ({raw.size} < {rec_len * h.n_records} samples)")
    raw = raw[: rec_len * h.n_records].reshape(h.n_records, rec_len)
    offs = np.concatenate([[0], np.cumsum(spr)])
    out = []
    for i in idx:
        dig = raw[:, offs[i]:offs[i + 1]].reshape(-1).astype(float)
        gain = (h.phys_max[i] - h.phys_min[i]) / (h.dig_max[i] - h.dig_min[i])
        phys = (dig - h.dig_min[i]) * gain + h.phys_min[i]
        unit = h.dimensions[i].strip().lower()
        if unit not in _TO_UV:
            raise ValueError(f"{Path(path).name}: unknown physical dimension {h.dimensions[i]!r}")
        out.append(phys * _TO_UV[unit])
    return np.vstack(out), rates.pop(), h, mapping

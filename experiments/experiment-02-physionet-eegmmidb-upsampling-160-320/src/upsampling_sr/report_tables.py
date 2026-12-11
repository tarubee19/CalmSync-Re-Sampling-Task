"""Static tables for the report: filter response, Haar level mapping, feature status at both rates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

from . import extract, preprocess as pp


def haar_mapping() -> pd.DataFrame:
    rows = pp.haar_levels(160) + pp.haar_levels(320)
    return pd.DataFrame(rows).rename(columns={"set": "coefficient_set"})


def status_table(cfg: dict) -> pd.DataFrame:
    s0, s1 = extract.feature_status(160, cfg), extract.feature_status(320, cfg)
    return pd.DataFrame({"feature": list(s0), "status_160": list(s0.values()), "status_320": [s1[k] for k in s0]})


def filter_response(cfg: dict) -> pd.DataFrame:
    u = cfg["upsampling"]
    h = pp.anti_imaging_fir(cfg["rates"]["reference_hz"], cfg["rates"]["up"],
                            u["passband_edge_frac_of_source_nyquist"], u["atten_db"])
    w, resp = signal.freqz(h, worN=4096, fs=cfg["rates"]["reference_hz"] * cfg["rates"]["up"])
    return pd.DataFrame({"freq_hz": w, "gain_db": 20 * np.log10(np.maximum(np.abs(resp), 1e-12))})

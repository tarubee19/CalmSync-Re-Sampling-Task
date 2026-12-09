"""Signal integrity, rank and reference diagnostics on unmodified recordings.

Nothing here filters, re-references, resamples or otherwise changes data.
All statistics are computed on the samples exactly as stored, in microvolts.

Interpretation limits (also printed in the report)
--------------------------------------------------
* Rank: a candidate rank deficit means some spatial directions carry almost
  no variance. Possible causes include removal of ICA or PCA components,
  re-referencing that keeps all channels (e.g. average reference), channel
  interpolation, and duplicated or flat channels. A deficit does not prove
  ICA removal and says nothing about what the removed components were.
* Reference: the common-mode ratio and the FCz-distance correlation are
  consistent or inconsistent with a given reference; they do not identify it.
"""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd

from . import headers

BYTES_PER_SAMPLE = {"IEEE_FLOAT_32": 4, "INT_16": 2, "INT_32": 4, "UINT_16": 2}


def longest_identical_run(x: np.ndarray) -> int:
    """Longest run of exactly equal consecutive samples (flat or clipped segments)."""
    if x.size == 0:
        return 0
    change = np.flatnonzero(np.diff(x) != 0)
    edges = np.concatenate(([-1], change, [x.size - 1]))
    return int(np.diff(edges).max())


def standard_positions() -> dict:
    """Standard 10-05 template positions (not this dataset's digitisation)."""
    names = mne.channels.get_builtin_montages()
    kind = "colin27_1005" if "colin27_1005" in names else "standard_1005"
    return mne.channels.make_standard_montage(kind).get_positions()["ch_pos"]


def load_raw(vhdr: Path) -> mne.io.BaseRaw:
    return mne.io.read_raw_brainvision(vhdr, preload=True, verbose="error")


def channel_stats(data_uv: np.ndarray, names: list[str], thr: dict) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(names):
        x = data_uv[i]
        finite = np.isfinite(x)
        xf = x[finite]
        sd = float(xf.std()) if xf.size else float("nan")
        run = longest_identical_run(xf)
        rows.append({
            "channel": name,
            "n_nonfinite": int((~finite).sum()),
            "mean_uv": float(xf.mean()) if xf.size else float("nan"),
            "sd_uv": sd,
            "median_abs_dev_uv": float(np.median(np.abs(xf - np.median(xf)))) if xf.size else float("nan"),
            "min_uv": float(xf.min()) if xf.size else float("nan"),
            "max_uv": float(xf.max()) if xf.size else float("nan"),
            "longest_identical_run": run,
            "flag_flat": bool(sd < thr["flat_sd_uv"]),
            "flag_high_sd": bool(sd > thr["high_sd_uv"]),
            "flag_identical_run": bool(run >= thr["identical_run_samples"]),
            "flag_nonfinite": bool((~finite).any()),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Rank
# --------------------------------------------------------------------------

def singular_values(data_uv: np.ndarray) -> np.ndarray:
    """Singular values of the channel-demeaned data (float64), largest first,
    scaled to RMS units (divided by sqrt(n_samples))."""
    x = data_uv - data_uv.mean(axis=1, keepdims=True)
    x = x[:, np.all(np.isfinite(x), axis=0)]
    return np.linalg.svd(x / np.sqrt(x.shape[1]), compute_uv=False)


def rank_from_spectrum(s: np.ndarray, cfg: dict) -> dict:
    """Two estimates of the number of near-empty dimensions.

    * gap method (primary): look for the largest drop between consecutive
      singular values among the smallest ``rank_max_deficit_considered``. A
      candidate deficit k is reported only if that drop is at least
      ``rank_gap_min_ratio`` and every value below it is under
      ``rank_floor_rel`` of the largest. Data stored as 32-bit floats leave
      removed dimensions near float precision, far below real EEG dimensions,
      so a genuine deficit shows as a large isolated gap.
    * fixed threshold (secondary, for reference only): count of values below
      ``rank_rel_tol`` of the largest. Sensitive to scale and offsets.
    """
    n = len(s)
    r = s / s[0]
    k_max = min(cfg["rank_max_deficit_considered"], n - 1)
    with np.errstate(divide="ignore"):
        log_r = np.log10(np.maximum(r, 1e-300))
    gaps = log_r[:-1] - log_r[1:]          # gaps[i] = drop between s[i] and s[i+1]
    tail = np.arange(n - 1 - k_max, n - 1)
    i = int(tail[np.argmax(gaps[tail])])
    gap_ratio = float(10 ** gaps[i])
    below = r[i + 1:]
    is_gap = gap_ratio >= cfg["rank_gap_min_ratio"] and float(below.max()) < cfg["rank_floor_rel"]
    return {
        "n_channels": int(n),
        "candidate_rank_deficit": int(n - 1 - i) if is_gap else 0,
        "largest_tail_gap_ratio": gap_ratio,
        "largest_tail_gap_after_index": i + 1,  # 1-based position of the last value above the gap
        "max_rel_sv_below_gap": float(below.max()),
        "smallest_rel_sv": float(r[-1]),
        "fixed_threshold_rank_deficit": int((r <= cfg["rank_rel_tol"]).sum()),
    }


# --------------------------------------------------------------------------
# Reference
# --------------------------------------------------------------------------

def reference_diagnostics(data_uv: np.ndarray, names: list[str]) -> dict:
    """Common-mode ratio and FCz-distance correlation (see module docstring)."""
    x = data_uv - data_uv.mean(axis=1, keepdims=True)
    x = x[:, np.all(np.isfinite(x), axis=0)]
    sd = x.std(axis=1)
    cmr = float(x.mean(axis=0).std() / np.median(sd))
    lookup = {k.lower(): v for k, v in standard_positions().items()}
    rho, n_used = float("nan"), 0
    fcz = lookup.get("fcz")
    if fcz is not None:
        d, v = [], []
        for name, s_ch in zip(names, sd):
            p = lookup.get(name.lower())
            if p is not None:
                d.append(np.linalg.norm(p - fcz))
                v.append(s_ch)
        n_used = len(d)
        if n_used > 5:
            rho = float(pd.Series(d).corr(pd.Series(v), method="spearman"))
    return {"common_mode_ratio": cmr, "fcz_distance_spearman": rho,
            "fcz_distance_channels_used": n_used}


def reference_consistency(sidecar_ref: str | None, header_ref_fields: list[str],
                          comment_ref_lines: list[str]) -> str:
    """Compare what the sidecar and header say about the reference."""
    hdr_named = sorted({r for r in header_ref_fields if r})
    if not hdr_named and not comment_ref_lines:
        return f"sidecar: {sidecar_ref or 'not stated'}; header: not stated"
    if hdr_named and sidecar_ref and hdr_named == [sidecar_ref]:
        return f"consistent: sidecar and header both name {sidecar_ref}"
    return (f"check: sidecar {sidecar_ref or 'not stated'}; header fields {hdr_named or 'empty'}; "
            f"header comment lines {comment_ref_lines or 'none'}")


# --------------------------------------------------------------------------
# One recording
# --------------------------------------------------------------------------

def validate_recording(vhdr: Path, sidecar: dict, channels_tsv: pd.DataFrame,
                       events_tsv: pd.DataFrame | None, expected: dict, thr: dict,
                       header: dict | None = None) -> tuple[dict, pd.DataFrame, np.ndarray]:
    """Validate one recording. Raises on unreadable data; the caller records the error."""
    stem = vhdr.name[: -len("_eeg.vhdr")]
    h = header or headers.parse_vhdr(vhdr)
    ptr = headers.check_pointers(vhdr, h, stem)

    # Completeness: binary size must equal channels x samples x bytes per sample.
    eeg_path = vhdr.parent / (h["data_file"] or f"{stem}_eeg.eeg")
    bps = BYTES_PER_SAMPLE.get(h["binary_format"] or "")
    eeg_bytes = eeg_path.stat().st_size if eeg_path.exists() else -1
    n_ch_hdr = h["number_of_channels"]
    whole = bps is not None and n_ch_hdr > 0 and eeg_bytes > 0 and eeg_bytes % (bps * n_ch_hdr) == 0
    samples_from_size = eeg_bytes // (bps * n_ch_hdr) if bps and n_ch_hdr and eeg_bytes > 0 else None

    raw = load_raw(vhdr)
    names = raw.ch_names
    data_uv = raw.get_data() * 1e6  # MNE returns volts
    sfreq = raw.info["sfreq"]
    duration = raw.n_times / sfreq
    stats = channel_stats(data_uv, names, thr)
    s = singular_values(data_uv)
    rank = rank_from_spectrum(s, thr)
    ref = reference_diagnostics(data_uv, names)
    filt = headers.filter_documentation(h)
    tsv_names = list(channels_tsv["name"])
    annotations = raw.annotations.description.tolist()
    side_dur = sidecar.get("RecordingDuration")
    side_ref = sidecar.get("EEGReference")
    n_events = int(len(events_tsv)) if events_tsv is not None else None

    summary = {
        "file": vhdr.name,
        # pointers and completeness
        **ptr,
        "binary_format": h["binary_format"],
        "eeg_bytes": eeg_bytes,
        "binary_size_whole_samples": bool(whole),
        "samples_from_file_size": samples_from_size,
        "n_times": raw.n_times,
        "samples_match_file_size": samples_from_size == raw.n_times,
        # rate, channels, duration
        "sfreq": sfreq,
        "sfreq_header_hz": h["sampling_frequency_hz"],
        "sfreq_sidecar_hz": sidecar.get("SamplingFrequency"),
        "sfreq_ok": sfreq == expected["sampling_frequency_hz"] == sidecar.get("SamplingFrequency"),
        "n_channels": len(names),
        "n_channels_ok": len(names) == expected["eeg_channel_count"] == h["number_of_channels"],
        "names_match_channels_tsv": names == tsv_names,
        "names_match_header": names == h["channel_names"],
        "has_Fp1": "Fp1" in names,
        "has_Fp2": "Fp2" in names,
        "has_FCz_channel": "FCz" in names,
        "channel_types": ",".join(sorted(set(raw.get_channel_types()))),
        "duration_s": duration,
        "sidecar_duration_s": side_dur,
        "duration_ok": side_dur is not None and abs(duration - float(side_dur)) <= thr["duration_tolerance_s"],
        # units and reference
        "header_units": ";".join(h["channel_units_interpreted"]),
        "channels_tsv_units": ";".join(sorted(set(channels_tsv.get("units", [])))),
        "sidecar_reference": side_ref,
        "header_reference_fields": ";".join(h["channel_reference_fields"]) or "empty",
        "reference_consistency": reference_consistency(side_ref, h["channel_reference_fields"],
                                                       h["comment_reference_lines"]),
        # filters: documentation status, and MNE's values labelled by source
        "hardware_filter_documentation": filt["hardware_filters"],
        "software_filter_documentation": filt["software_filters"],
        "sidecar_software_filters": str(sidecar.get("SoftwareFilters", "absent")),
        "sidecar_hardware_filters": str(sidecar.get("HardwareFilters", "absent")),
        "mne_highpass_hz": raw.info["highpass"],
        "mne_lowpass_hz": raw.info["lowpass"],
        "mne_filter_values_source": ("header amplifier table" if h["amplifier_table_found"]
                                     else "MNE software defaults (header has no filter information); "
                                          "not acquisition settings"),
        # events
        "n_events_tsv": n_events,
        "n_annotations": len(annotations),
        "n_boundary_annotations": sum("boundary" in a.lower() for a in annotations),
        # integrity
        "n_channels_flagged": int(stats[[c for c in stats if c.startswith("flag_")]].any(axis=1).sum()),
        "fp1_sd_uv": float(stats.loc[stats.channel == "Fp1", "sd_uv"].iloc[0]) if "Fp1" in names else None,
        "fp2_sd_uv": float(stats.loc[stats.channel == "Fp2", "sd_uv"].iloc[0]) if "Fp2" in names else None,
        "median_channel_sd_uv": float(stats["sd_uv"].median()),
        "max_abs_uv": float(np.nanmax(np.abs(data_uv))),
        "writer_hints": ";".join(h["writer_hints"]),
        **rank,
        **ref,
    }
    summary["structurally_valid"] = bool(
        summary["data_file_pointer_ok"] and summary["marker_file_pointer_ok"]
        and summary["samples_match_file_size"] and summary["sfreq_ok"] and summary["n_channels_ok"]
        and summary["names_match_channels_tsv"] and summary["has_Fp1"] and summary["has_Fp2"]
        and summary["duration_ok"])
    return summary, stats, s


def participant_rank_table(summary: pd.DataFrame, focus_task: str = "eyesopen") -> pd.DataFrame:
    """Within-participant comparison of candidate deficits: focus task vs the others."""
    if summary.empty or "candidate_rank_deficit" not in summary:
        return pd.DataFrame()
    piv = summary.pivot_table(index="subject", columns="task", values="candidate_rank_deficit",
                              aggfunc="first")
    others = [c for c in piv.columns if c != focus_task]
    out = piv.copy()
    if focus_task in piv.columns and others:
        out["others_median"] = piv[others].median(axis=1)
        out["others_max"] = piv[others].max(axis=1)
        out[f"{focus_task}_minus_others_median"] = piv[focus_task] - out["others_median"]
        out[f"{focus_task}_exceeds_all_others"] = piv[focus_task] > out["others_max"]
    return out.reset_index()

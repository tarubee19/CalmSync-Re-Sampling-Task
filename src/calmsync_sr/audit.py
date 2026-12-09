"""Metadata audit of every ds004148 recording, without signal data.

Reads the BIDS sidecars (``*_eeg.json``, ``*_channels.tsv``, ``*_events.tsv``)
from the metadata mirror and the reference size of each ``.eeg`` binary from
its git-annex key. Signal-level facts (binary format, actual duration) are
confirmed later from the downloaded pilot headers.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

RECORDING = re.compile(r"(?P<sub>sub-\d+)_(?P<ses>ses-[^_]+)_task-(?P<task>[^_]+)_eeg\.json$")


def _channels(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def audit_recordings(mirror: Path, index: pd.DataFrame, expected: dict) -> pd.DataFrame:
    sizes = index.set_index("rel_path")["size"]
    rows = []
    for js in sorted(mirror.glob("sub-*/ses-*/eeg/*_eeg.json")):
        m = RECORDING.search(js.name)
        if not m:
            continue
        side = json.loads(js.read_text(encoding="utf-8"))
        stem = js.name[: -len("_eeg.json")]
        folder = js.parent
        rel_eeg = (folder / f"{stem}_eeg.eeg").relative_to(mirror).as_posix()
        ch_path = folder / f"{stem}_channels.tsv"
        ev_path = folder / f"{stem}_events.tsv"

        ch = _channels(ch_path) if ch_path.exists() else pd.DataFrame()
        names = list(ch["name"]) if "name" in ch else []
        ev = pd.read_csv(ev_path, sep="\t", dtype=str) if ev_path.exists() else pd.DataFrame()

        n_ch = len(names)
        size = int(sizes.get(rel_eeg, -1))
        fs = side.get("SamplingFrequency")
        # Duration implied by the binary size under the two BrainVision formats.
        # Which one applies is settled from the .vhdr header in the pilot.
        dur_f32 = size / (n_ch * 4 * fs) if size > 0 and n_ch and fs else None
        dur_i16 = size / (n_ch * 2 * fs) if size > 0 and n_ch and fs else None
        last_onset = pd.to_numeric(ev.get("onset"), errors="coerce").max() if len(ev) else None

        rows.append({
            "subject": m["sub"], "session": m["ses"], "task": m["task"],
            "sampling_frequency": fs,
            "recording_duration_sidecar": side.get("RecordingDuration"),
            "eeg_reference": side.get("EEGReference"),
            "eeg_channel_count_sidecar": side.get("EEGChannelCount"),
            "power_line_hz": side.get("PowerLineFrequency"),
            "software_filters": json.dumps(side.get("SoftwareFilters")),
            "hardware_filters": json.dumps(side.get("HardwareFilters")),
            "n_channels_tsv": n_ch,
            "channel_set_sha1": hashlib.sha1(",".join(names).encode()).hexdigest()[:12],
            "channel_types": ",".join(sorted(set(ch.get("type", [])))),
            "channel_units": ",".join(sorted(set(ch.get("units", [])))),
            "channel_fs_values": ",".join(sorted(set(ch.get("sampling_frequency", [])))),
            "has_Fp1": "Fp1" in names, "has_Fp2": "Fp2" in names,
            "has_FCz": "FCz" in names,
            "eeg_bytes": size,
            "implied_duration_float32_s": dur_f32,
            "implied_duration_int16_s": dur_i16,
            "n_events": len(ev),
            "event_types": ",".join(sorted(set(ev.get("type", [])))) if len(ev) else "",
            "last_event_onset_s": last_onset,
        })
    df = pd.DataFrame(rows)
    df["matches_expected_fs"] = df["sampling_frequency"] == expected["sampling_frequency_hz"]
    df["matches_expected_nch"] = df["n_channels_tsv"] == expected["eeg_channel_count"]
    return df


def condition_order(mirror: Path) -> pd.DataFrame:
    """Order of the five conditions in each session, from participants.tsv."""
    p = pd.read_csv(mirror / "participants.tsv", sep="\t", dtype=str)
    label = {"EO": "eyesopen", "EC": "eyesclosed", "Music": "music",
             "Memory": "memory", "Subtraction": "mathematic"}
    rows = []
    for _, r in p.iterrows():
        for s in (1, 2, 3):
            for key, task in label.items():
                col = f"{key}_order_session{s}"
                if col in p.columns:
                    rows.append({"subject": r["participant_id"], "session": f"ses-session{s}",
                                 "task": task, "order": pd.to_numeric(r[col], errors="coerce")})
    return pd.DataFrame(rows)


def summarise(audit: pd.DataFrame, n_participants_tsv: int) -> dict:
    a = audit
    short = a[a["implied_duration_float32_s"] < a["recording_duration_sidecar"] - 1]
    return {
        "n_recordings": int(len(a)),
        "n_subjects": int(a["subject"].nunique()),
        "n_participants_tsv": int(n_participants_tsv),
        "sessions": sorted(a["session"].unique().tolist()),
        "tasks": a["task"].value_counts().to_dict(),
        "sampling_frequency_values": a["sampling_frequency"].value_counts().to_dict(),
        "n_channels_values": a["n_channels_tsv"].value_counts().to_dict(),
        "distinct_channel_sets": int(a["channel_set_sha1"].nunique()),
        "all_have_Fp1_Fp2": bool((a["has_Fp1"] & a["has_Fp2"]).all()),
        "any_has_FCz_channel": bool(a["has_FCz"].any()),
        "reference_values": a["eeg_reference"].value_counts().to_dict(),
        "power_line_values": a["power_line_hz"].value_counts().to_dict(),
        "software_filters_values": a["software_filters"].value_counts().to_dict(),
        "hardware_filters_values": a["hardware_filters"].value_counts().to_dict(),
        "channel_units": a["channel_units"].value_counts().to_dict(),
        "recording_duration_sidecar_values": a["recording_duration_sidecar"].value_counts().to_dict(),
        "total_eeg_gb": round(a["eeg_bytes"].sum() / 1e9, 3),
        "recordings_shorter_than_sidecar_if_float32": short[
            ["subject", "session", "task", "implied_duration_float32_s"]].to_dict("records"),
    }

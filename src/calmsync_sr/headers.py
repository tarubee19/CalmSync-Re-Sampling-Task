"""Parse BrainVision header (.vhdr) and marker (.vmrk) files as text.

What a header can and cannot tell us
------------------------------------
Files saved by BrainVision Recorder carry, in the [Comment] section, an
amplifier setup table with each channel's hardware low cutoff, high cutoff
and notch, and a "Software Filters" block. Files rewritten by analysis
software (FieldTrip, EEGLAB, MNE, pybv) usually carry neither. When they are
absent, the acquisition filters are **not documented** in the file. That is
not evidence that no filtering took place.

Units: the low-cutoff column is a time constant in seconds in classic
Recorder headers ("Low Cutoff [s]") and a frequency in newer ones
("Low Cutoff [Hz]"). The column heading is parsed and the value converted only
when its unit is known.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

AMP_ROW = re.compile(
    r"^\s*(?P<num>\d+)\s+(?P<name>\S+)\s+(?P<phys>\d+)\s+(?P<res>[\d.]+)\s*(?P<unit>\S*V)\s+"
    r"(?P<low>\S+)\s+(?P<high>\S+)\s+(?P<notch>\S+)")
AMP_HEAD = re.compile(r"Low\s+Cutoff\s*\[(?P<low>[^\]]+)\].*High\s+Cutoff\s*\[(?P<high>[^\]]+)\]"
                      r"(?:.*Notch\s*\[(?P<notch>[^\]]+)\])?", re.I)
SPACED_HEADING = re.compile(r"^(?:[A-Za-z] ){3,}[A-Za-z]")  # e.g. "S o f t w a r e  F i l t e r s"
WRITERS = ("FieldTrip", "EEGLAB", "BrainVision Recorder", "Brain Vision Recorder",
           "MNE", "pybv", "BrainVision Analyzer", "Vision Analyzer")


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def sections(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"_preamble": []}
    current = "_preamble"
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            current = s[1:-1]
            out.setdefault(current, [])
        else:
            out.setdefault(current, []).append(line)
    return out


def _kv(lines: list[str]) -> dict[str, str]:
    d = {}
    for line in lines:
        if "=" in line and not line.lstrip().startswith(";"):
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip()
    return d


def cutoff_to_hz(value: str, unit: str | None) -> float | None:
    """Convert a low-cutoff entry to Hz. 's' = time constant tau, f = 1/(2*pi*tau)."""
    try:
        x = float(value)
    except ValueError:
        return None  # e.g. "DC", "Off"
    if unit is None:
        return None
    u = unit.strip().lower()
    if u == "s":
        return None if x <= 0 else 1.0 / (2 * math.pi * x)
    if u == "hz":
        return x
    return None


def _software_filter_block(comment: list[str]) -> list[str]:
    """Lines under the 'S o f t w a r e  F i l t e r s' heading, up to the next heading."""
    out, inside = [], False
    for line in comment:
        if "S o f t w a r e" in line and "F i l t e r s" in line:
            inside = True
            continue
        if inside:
            s = line.strip()
            if SPACED_HEADING.match(s) and "F i l t e r s" not in s:
                break
            if s and not set(s) <= {"=", "-"}:
                out.append(s)
    return out


def parse_vhdr(path: Path) -> dict:
    text = read_text(path)
    sec = sections(text)
    common = _kv(sec.get("Common Infos", []))
    binary = _kv(sec.get("Binary Infos", []))
    chans = _kv(sec.get("Channel Infos", []))

    ch_rows = []
    for key, val in chans.items():
        if key.startswith("Ch") and key[2:].isdigit():
            parts = val.split(",")
            ch_rows.append({"index": int(key[2:]), "name": parts[0],
                            "reference": parts[1].strip() if len(parts) > 1 else "",
                            "resolution": parts[2].strip() if len(parts) > 2 else "",
                            "unit": parts[3].strip() if len(parts) > 3 else ""})
    channels = pd.DataFrame(ch_rows).sort_values("index") if ch_rows else pd.DataFrame(
        columns=["index", "name", "reference", "resolution", "unit"])

    comment = sec.get("Comment", [])
    head_units = None
    amp_rows = []
    for line in comment:
        hm = AMP_HEAD.search(line)
        if hm:
            head_units = {k: (v.strip() if v else None) for k, v in hm.groupdict().items()}
            continue
        m = AMP_ROW.match(line)
        if m:
            low_unit = head_units["low"] if head_units else None
            amp_rows.append({"name": m["name"], "low_cutoff_raw": m["low"],
                             "low_cutoff_unit": low_unit or "unknown",
                             "highpass_hz": cutoff_to_hz(m["low"], low_unit),
                             "high_cutoff_raw": m["high"],
                             "high_cutoff_unit": (head_units or {}).get("high") or "unknown",
                             "notch_raw": m["notch"]})
    amp = pd.DataFrame(amp_rows)
    sw_block = _software_filter_block(comment)
    writer_hits = sorted({w for w in WRITERS if w.lower() in text.lower()})

    units = sorted(set(channels["unit"])) if len(channels) else []
    try:
        sampling_interval_us = float(common.get("SamplingInterval", "nan"))
    except ValueError:
        sampling_interval_us = float("nan")
    sfreq = 1e6 / sampling_interval_us if sampling_interval_us == sampling_interval_us and sampling_interval_us > 0 else None

    return {
        "file": path.name,
        "first_line": text.splitlines()[0] if text else "",
        "data_file": common.get("DataFile", ""),
        "marker_file": common.get("MarkerFile", ""),
        "data_format": common.get("DataFormat"),
        "data_orientation": common.get("DataOrientation"),
        "binary_format": binary.get("BinaryFormat"),
        "sampling_interval_us": sampling_interval_us,
        "sampling_frequency_hz": sfreq,
        "number_of_channels": int(common.get("NumberOfChannels", "0") or 0),
        "n_channel_entries": int(len(channels)),
        "codepage": common.get("Codepage"),
        "channels": channels,
        "channel_names": list(channels["name"]),
        "channel_reference_fields": sorted(set(channels["reference"])) if len(channels) else [],
        "channel_units_raw": units,
        # BrainVision: an empty unit field means the default unit, microvolts.
        "channel_units_interpreted": sorted({u if u else "not stated (BrainVision default: µV)" for u in units}),
        "channel_resolutions": sorted(set(channels["resolution"])) if len(channels) else [],
        "has_comment_section": "Comment" in sec,
        "comment_line_count": len(comment),
        "amplifier_table_found": len(amp) > 0,
        "amplifier_table": amp,
        "amplifier_column_units": head_units,
        "software_filter_block_found": bool(sw_block) or any("S o f t w a r e" in ln for ln in comment),
        "software_filter_block_text": " | ".join(sw_block),
        "comment_reference_lines": [ln.strip() for ln in comment if "eferenc" in ln][:5],
        "writer_hints": writer_hits,
        "raw_text": text,
    }


def filter_documentation(h: dict) -> dict:
    """What the header says about acquisition and software filters, in plain categories."""
    if h["amplifier_table_found"]:
        hw = "documented_in_header"
    else:
        hw = "not_documented_in_header"
    if h["software_filter_block_found"]:
        sw = "documented_in_header: " + (h["software_filter_block_text"] or "(empty block)")
    else:
        sw = "not_documented_in_header"
    return {"hardware_filters": hw, "software_filters": sw}


def check_pointers(vhdr: Path, h: dict, expected_stem: str) -> dict:
    """Check that DataFile/MarkerFile point to the BIDS-named files next to the header,
    and that the marker file points back to the same data file."""
    folder = vhdr.parent
    exp_data, exp_mrk = f"{expected_stem}_eeg.eeg", f"{expected_stem}_eeg.vmrk"
    data_ok = h["data_file"] == exp_data and (folder / h["data_file"]).exists()
    mrk_ok = h["marker_file"] == exp_mrk and (folder / h["marker_file"]).exists()
    vmrk_data = ""
    mrk_path = folder / h["marker_file"] if h["marker_file"] else None
    if mrk_path is not None and mrk_path.exists():
        vmrk_data = _kv(sections(read_text(mrk_path)).get("Common Infos", [])).get("DataFile", "")
    return {"data_file_pointer": h["data_file"], "marker_file_pointer": h["marker_file"],
            "vmrk_data_file_pointer": vmrk_data,
            "data_file_pointer_ok": bool(data_ok), "marker_file_pointer_ok": bool(mrk_ok),
            "vmrk_points_to_same_data": vmrk_data == h["data_file"] and bool(vmrk_data)}


def parse_vmrk(path: Path) -> pd.DataFrame:
    rows = []
    for key, val in _kv(sections(read_text(path)).get("Marker Infos", [])).items():
        if key.startswith("Mk"):
            p = val.split(",")
            rows.append({"marker": int(key[2:]), "type": p[0],
                         "description": p[1] if len(p) > 1 else "",
                         "position": int(p[2]) if len(p) > 2 and p[2].strip().isdigit() else None,
                         "length": int(p[3]) if len(p) > 3 and p[3].strip().isdigit() else None,
                         "channel": p[4] if len(p) > 4 else "",
                         "date": p[5] if len(p) > 5 else ""})
    return pd.DataFrame(rows, columns=["marker", "type", "description", "position",
                                       "length", "channel", "date"])


def marker_summary(mk: pd.DataFrame) -> dict:
    if mk.empty:
        return {"n_markers": 0, "marker_types": {}, "n_new_segment": 0, "n_boundary": 0,
                "first_position": None, "last_position": None, "has_recording_date": False}
    desc = mk["description"].fillna("").str.lower()
    typ = mk["type"].fillna("").str.lower()
    return {
        "n_markers": int(len(mk)),
        "marker_types": mk["type"].value_counts().to_dict(),
        "n_new_segment": int((typ == "new segment").sum()),
        # EEGLAB/FieldTrip write 'boundary' where data were cut and joined.
        "n_boundary": int((desc.str.contains("boundary") | (typ == "boundary")).sum()),
        "first_position": int(mk["position"].min()) if mk["position"].notna().any() else None,
        "last_position": int(mk["position"].max()) if mk["position"].notna().any() else None,
        "has_recording_date": bool((mk["date"].fillna("").str.len() > 0).any()),
    }

"""Phase 1 pipeline: dataset verification and pilot validation.

Every run writes to its own folder, ``results/phase1/runs/<run_id>/``. At the
start of a run, ``results/phase1/phase1_report.md`` is overwritten with an
"in progress" notice, so an older report can never be mistaken for the
current one. The finished report is written to the run folder and copied
over that notice.

Failures are recorded, not hidden:
* a failure in one file or recording is logged against it and the run goes on;
* a failure of a whole step is logged, later steps that depend on it are
  skipped with a reason, and the report is still produced.

Steps (called from the Colab notebook (experiments/…/notebooks)):
  environment_step, code_tests_step, metadata_step, acquisition_step,
  reverify_step, header_step, signal_step, report_step
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import audit, environment, headers, openneuro, validation
from .config import ProjectPaths

# Counts for the approved pilot. The code derives expected counts from
# configs/pilot.yaml; tests check that the approved config gives exactly these.
APPROVED_PILOT_RECORDINGS = 50
APPROVED_PILOT_FILES = 315
FROZEN_MANIFEST = "pilot_manifest_v1.0.1.csv"


def expected_counts(pilot_cfg: dict) -> tuple[int, int]:
    p = pilot_cfg["pilot"]
    n_ses = len(p["subjects"]) * len(p["sessions"])
    n_rec = n_ses * len(p["tasks"])
    n_files = (len(p["top_level_files"]) + n_ses * len(p["per_session_files"])
               + n_rec * len(p["recording_suffixes"]))
    return n_rec, n_files


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def package_version(paths: ProjectPaths) -> str:
    p = paths.root / "PACKAGE_VERSION"
    return p.read_text(encoding="utf-8").strip() if p.exists() else "unknown"


# ---------------------------------------------------------------------------
# Run bookkeeping
# ---------------------------------------------------------------------------

@dataclass
class Run:
    paths: ProjectPaths
    cfg: dict
    run_id: str
    origin: str
    out: Path
    steps: dict[str, str] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    base: Path | None = None  # folder holding LATEST_RUN.json; defaults to results/phase1

    def _append(self, name: str, entry: dict) -> None:
        with open(self.out / name, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")

    def log(self, step: str, **details) -> None:
        self._append("run_log.jsonl", {"utc": utc_now(), "step": step, **details})

    def error(self, step: str, item: str, exc: BaseException) -> str:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        msg = f"{type(exc).__name__}: {exc}"
        self._append("errors.jsonl", {"utc": utc_now(), "step": step, "item": item,
                                      "error": msg, "traceback_tail": tb[-2000:]})
        return msg

    def write_status(self, status: str) -> None:
        info = {"run_id": self.run_id, "origin": self.origin, "status": status,
                "updated_utc": utc_now(), "package_version": package_version(self.paths),
                "steps": self.steps}
        (self.out / "RUN_STATUS.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        ((self.base or self.paths.results_phase1) / "LATEST_RUN.json").write_text(
            json.dumps({**info, "folder": f"runs/{self.run_id}"}, indent=2), encoding="utf-8")

    def step(self, name: str, fn: Callable, *args, requires: tuple[str, ...] = (), **kwargs):
        """Run a step. Exceptions are logged and the step marked failed;
        steps whose prerequisites did not succeed are skipped with a reason."""
        missing = [r for r in requires if self.steps.get(r) != "ok"]
        if missing:
            self.steps[name] = f"skipped: prerequisite {', '.join(missing)} did not succeed"
            self.log(name, status=self.steps[name])
            self.write_status("in_progress")
            return None
        try:
            result = fn(self, *args, **kwargs)
            self.steps[name] = "ok"
            return result
        except Exception as exc:
            self.steps[name] = "failed: " + self.error(name, "(step)", exc)
            return None
        finally:
            self.log(name, status=self.steps.get(name))
            self.write_status("in_progress")


def start_run(paths: ProjectPaths, cfg: dict, origin: str) -> Run:
    paths.ensure()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = paths.results_phase1 / "runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    run = Run(paths, cfg, run_id, origin, out)
    (paths.results_phase1 / "phase1_report.md").write_text(
        f"# Phase 1 report: run {run_id} IN PROGRESS\n\n"
        "This is not a result. A run started at the time above and has not finished.\n"
        f"If this notice remains, the run stopped early: see `runs/{run_id}/errors.jsonl` "
        f"and `runs/{run_id}/RUN_STATUS.json`.\n", encoding="utf-8")
    run.write_status("in_progress")
    run.log("start", origin=origin, package_version=package_version(paths))
    return run


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def environment_step(run: Run, install_info: dict | None = None) -> dict:
    seed = run.cfg["study"]["study"]["random_seed"]
    environment.set_seeds(seed)
    return environment.record_environment(
        run.out / "environment.json", seed,
        {"run_id": run.run_id, "origin": run.origin,
         "dataset_version": run.cfg["dataset"]["dataset"]["version"],
         "package_version": package_version(run.paths), "install": install_info or {}})


def code_tests_step(run: Run) -> dict:
    """Run the synthetic-data tests and store their results. Raises if any fail."""
    d = run.out / "code_tests"
    d.mkdir(exist_ok=True)
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           f"--junitxml={d / 'junit.xml'}", "tests"],
                          cwd=run.paths.root, capture_output=True, text=True)
    (d / "pytest_output.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    summary = {"returncode": proc.returncode, "tests": 0, "failures": 0, "errors": 0,
               "skipped": 0, "note": "Synthetic BrainVision and synthetic-mirror tests. "
                                     "They check the code, not the dataset."}
    if (d / "junit.xml").exists():
        root = ET.parse(d / "junit.xml").getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        for k in ("tests", "failures", "errors", "skipped"):
            summary[k] = int(suite.get(k, 0))
    (d / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run.data["code_tests"] = summary
    if proc.returncode != 0:
        raise RuntimeError(f"Code tests failed (returncode {proc.returncode}); "
                           f"see {d / 'pytest_output.txt'}")
    return summary


def metadata_step(run: Run, mirror_dir: str | Path | None = None) -> dict:
    """Clone and verify the v1.0.1 mirror, index it, audit all 900 recordings,
    build the pilot manifest and compare it with the frozen manifest."""
    cfg, out = run.cfg, run.out / "metadata"
    out.mkdir(exist_ok=True)
    src = cfg["dataset"]["sources"]
    mirror = openneuro.clone_metadata_mirror(
        src["metadata_mirror"], src["metadata_mirror_tag"], src["metadata_mirror_commit"],
        Path(mirror_dir or cfg["pilot"]["download"]["mirror_dir"]))
    index = openneuro.build_file_index(mirror)
    index.to_csv(out / "file_index.csv", index=False)
    desc = json.loads((mirror / "dataset_description.json").read_text(encoding="utf-8"))
    (out / "dataset_description_snapshot.json").write_text(json.dumps(desc, indent=2), encoding="utf-8")

    rec = audit.audit_recordings(mirror, index, cfg["dataset"]["expected"])
    rec.to_csv(out / "metadata_audit.csv", index=False)
    order = audit.condition_order(mirror)
    order.to_csv(out / "condition_order.csv", index=False)
    summary = audit.summarise(rec, len(pd.read_csv(mirror / "participants.tsv", sep="\t")))
    summary.update(licence=desc.get("License"), dataset_doi=desc.get("DatasetDOI"),
                   dataset_type=desc.get("DatasetType"), mirror_commit=src["metadata_mirror_commit"],
                   n_files_in_index=int(len(index)),
                   derivatives_gb=round(index.loc[index.rel_path.str.startswith("derivatives/"),
                                                  "size"].sum() / 1e9, 3))

    manifest = openneuro.pilot_manifest(index, cfg["pilot"])
    manifest.to_csv(out / "pilot_manifest.csv", index=False)
    frozen_path = run.paths.configs / FROZEN_MANIFEST
    diffs = (openneuro.check_manifest_against_expected(manifest, pd.read_csv(frozen_path, dtype=str))
             if frozen_path.exists() else ["frozen manifest missing"])
    n_rec = int((manifest.kind == "eeg.vhdr").sum())
    exp_rec, exp_files = expected_counts(cfg["pilot"])
    summary.update(pilot_files=int(len(manifest)), pilot_recordings=n_rec,
                   pilot_gb=round(manifest["size"].sum() / 1e9, 3),
                   manifest_matches_frozen=not diffs, manifest_differences=diffs[:20])
    (out / "metadata_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    run.data.update(mirror=mirror, index=index, manifest=manifest, metadata=summary, order=order)
    if len(manifest) != exp_files or n_rec != exp_rec:
        raise RuntimeError(f"Pilot manifest has {len(manifest)} files / {n_rec} recordings; "
                           f"expected {exp_files} / {exp_rec}.")
    if diffs:
        raise RuntimeError(f"Pilot manifest differs from configs/{FROZEN_MANIFEST}: {diffs[:3]}")
    return summary


def acquisition_step(run: Run, fetch: Callable | None = None) -> dict:
    """Bring files to scratch and verify; copy verified files to data/raw and verify."""
    cfg, out = run.cfg, run.out / "acquisition"
    out.mkdir(exist_ok=True)
    man, mirror = run.data["manifest"], run.data["mirror"]
    scratch = Path(cfg["pilot"]["download"]["scratch_dir"])
    acq = openneuro.acquire_manifest(man, mirror, cfg["dataset"]["sources"]["file_base_url"],
                                     scratch, fetch=fetch, retries=cfg["pilot"]["download"]["retries"])
    acq.to_csv(out / "scratch_acquisition.csv", index=False)
    cp = openneuro.copy_verified(man, acq, scratch, run.paths.raw)
    cp.to_csv(out / "raw_copy.csv", index=False)
    recs = openneuro.recording_table(man, cp, "final_verified")
    recs.to_csv(out / "recordings_after_copy.csv", index=False)
    run.data.update(acquisition=acq, raw_copy=cp, recordings=recs)
    for r in acq[~acq.verified].itertuples():
        run._append("errors.jsonl", {"utc": utc_now(), "step": "acquisition", "item": r.rel_path,
                                     "error": f"{r.status}: {r.reason} {r.errors}".strip()})
    for r in cp[~cp.final_verified & (cp.action != "not_copied_source_unverified")].itertuples():
        run._append("errors.jsonl", {"utc": utc_now(), "step": "raw_copy", "item": r.rel_path,
                                     "error": f"{r.action}: {r.reason}"})
    res = {"scratch_verified": int(acq.verified.sum()), "raw_verified": int(cp.final_verified.sum()),
           "recordings_complete": int(recs.complete.sum())}
    run.log("acquisition_counts", **res)
    return res


def reverify_step(run: Run, label: str) -> dict:
    """Re-hash every raw file (e.g. after remounting Drive) and update recording status."""
    man = run.data["manifest"]
    ver = openneuro.verify_tree(man, run.paths.raw)
    ver.to_csv(run.out / "acquisition" / f"raw_reverify_{label}.csv", index=False)
    recs = openneuro.recording_table(man, ver, "verified")
    recs.to_csv(run.out / "acquisition" / "recordings.csv", index=False)
    run.data["recordings"] = recs
    run.data.setdefault("reverify", {})[label] = ver
    # Log files that were verified on Drive after copying but fail now; files never
    # copied are already logged by the acquisition step.
    copied_ok = set(run.data["raw_copy"].loc[run.data["raw_copy"].final_verified, "rel_path"]) \
        if "raw_copy" in run.data else set(man.rel_path)
    for r in ver[~ver.verified & ver.rel_path.isin(copied_ok)].itertuples():
        run._append("errors.jsonl", {"utc": utc_now(), "step": f"reverify_{label}",
                                     "item": r.rel_path, "error": r.reason})
    return {"verified": int(ver.verified.sum()), "recordings_complete": int(recs.complete.sum())}


def _recordings(run: Run) -> pd.DataFrame:
    recs = run.data.get("recordings")
    if recs is None:
        raise RuntimeError("No recording table: acquisition did not run.")
    return recs


def header_step(run: Run) -> dict:
    out = run.out / "headers"
    (out / "text").mkdir(parents=True, exist_ok=True)
    rows, amp_tables, status = [], [], []
    for r in _recordings(run).itertuples():
        item = f"{r.subject}/{r.task}"
        if not r.complete:
            status.append({"subject": r.subject, "task": r.task, "header_status": "skipped",
                           "header_error": f"files not verified: {r.missing_or_invalid}"})
            continue
        try:
            vhdr = run.paths.raw / r.vhdr
            stem = vhdr.name[: -len("_eeg.vhdr")]
            h = headers.parse_vhdr(vhdr)
            ptr = headers.check_pointers(vhdr, h, stem)
            mk_path = vhdr.parent / (h["marker_file"] or f"{stem}_eeg.vmrk")
            ms = headers.marker_summary(headers.parse_vmrk(mk_path)) if mk_path.exists() else {}
            (out / "text" / f"{vhdr.name}.txt").write_text(h["raw_text"], encoding="utf-8")
            if mk_path.exists():
                (out / "text" / f"{mk_path.name}.txt").write_text(headers.read_text(mk_path), encoding="utf-8")
            if h["amplifier_table_found"]:
                t = h["amplifier_table"].copy()
                t.insert(0, "file", vhdr.name)
                amp_tables.append(t)
            flat = {k: (";".join(map(str, v)) if isinstance(v, list) else
                        json.dumps(v) if isinstance(v, dict) else v)
                    for k, v in h.items() if k not in ("channels", "amplifier_table", "raw_text",
                                                       "channel_names")}
            flat.update(ptr)
            flat.update({f"marker_{k}": (json.dumps(v) if isinstance(v, dict) else v) for k, v in ms.items()})
            flat.update(headers.filter_documentation(h))
            flat.update(subject=r.subject, task=r.task)
            rows.append(flat)
            status.append({"subject": r.subject, "task": r.task, "header_status": "ok", "header_error": ""})
        except Exception as exc:
            status.append({"subject": r.subject, "task": r.task, "header_status": "error",
                           "header_error": run.error("headers", item, exc)})
    hdr = pd.DataFrame(rows)
    hdr.to_csv(out / "header_summary.csv", index=False)
    amp = pd.concat(amp_tables, ignore_index=True) if amp_tables else pd.DataFrame()
    amp.to_csv(out / "hardware_filters_from_headers.csv", index=False)
    st = pd.DataFrame(status)
    st.to_csv(out / "header_status.csv", index=False)
    run.data.update(headers=hdr, amplifier=amp, header_status=st)
    return {"parsed": len(hdr), "errors": int((st.header_status == "error").sum()) if len(st) else 0}


def signal_step(run: Run) -> dict:
    out = run.out / "signals"
    out.mkdir(exist_ok=True)
    thr, expected = run.cfg["pilot"]["validation"], run.cfg["dataset"]["expected"]
    summaries, stats_all, spectra, status = [], [], [], []
    for r in _recordings(run).itertuples():
        item = f"{r.subject}/{r.task}"
        if not r.complete:
            status.append({"subject": r.subject, "task": r.task, "signal_status": "skipped",
                           "signal_error": f"files not verified: {r.missing_or_invalid}"})
            continue
        try:
            vhdr = run.paths.raw / r.vhdr
            stem = vhdr.name[: -len("_eeg.vhdr")]
            side = json.loads((vhdr.parent / f"{stem}_eeg.json").read_text(encoding="utf-8"))
            ch = pd.read_csv(vhdr.parent / f"{stem}_channels.tsv", sep="\t", dtype=str)
            ev_path = vhdr.parent / f"{stem}_events.tsv"
            ev = pd.read_csv(ev_path, sep="\t", dtype=str) if ev_path.exists() else None
            s, st, sv = validation.validate_recording(vhdr, side, ch, ev, expected, thr)
            s.update(subject=r.subject, task=r.task)
            st.insert(0, "file", vhdr.name)
            summaries.append(s)
            stats_all.append(st)
            spectra.append({"subject": r.subject, "task": r.task,
                            **{f"sv{i + 1:02d}_rel": float(v) for i, v in enumerate(sv / sv[0])}})
            status.append({"subject": r.subject, "task": r.task,
                           "signal_status": "ok" if s["structurally_valid"] else "check",
                           "signal_error": "" if s["structurally_valid"] else "one or more structural checks failed"})
        except Exception as exc:
            status.append({"subject": r.subject, "task": r.task, "signal_status": "error",
                           "signal_error": run.error("signals", item, exc)})
    summ = pd.DataFrame(summaries)
    summ.to_csv(out / "signal_validation.csv", index=False)
    (pd.concat(stats_all, ignore_index=True) if stats_all else pd.DataFrame()).to_csv(
        out / "channel_stats.csv", index=False)
    pd.DataFrame(spectra).to_csv(out / "singular_value_spectra.csv", index=False)
    part = validation.participant_rank_table(summ)
    part.to_csv(out / "rank_by_participant.csv", index=False)
    st = pd.DataFrame(status)
    st.to_csv(out / "signal_status.csv", index=False)
    run.data.update(signals=summ, rank_by_participant=part, signal_status=st,
                    channel_stats=pd.concat(stats_all, ignore_index=True) if stats_all else pd.DataFrame())
    return {"validated": len(summ), "errors": int((st.signal_status == "error").sum()) if len(st) else 0}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

KNOWN_LIMITATIONS = [
    "Resampling a 500 Hz recording is not the same as recording with a device at a lower rate "
    "(different analogue anti-alias filter, ADC and noise floor).",
    "Lab gel cap with 61 channels referenced to FCz, versus two dry forehead electrodes on the device.",
    "Participants aged 18–28 (mean 20.0), recorded at one university.",
    "Published methods state that ICA with ICLabel was used to remove eye-movement components from "
    "eyes-open data during file preparation; eyes-open files may therefore not be raw.",
    "Memory, music and subtraction were performed with eyes closed.",
    "Rest always precedes the tasks; in session 1, 58 of 60 participants did music, memory, subtraction "
    "in that order.",
    "No post-task rest, so res_theta, rTR_theta and rTR_alpha cannot be computed.",
    "Two EOG channels were recorded but are not in the shared files.",
    "Hardware filter settings are not stated in the sidecars or the data paper.",
    "Four recordings outside the pilot are shorter than the documented 300 s.",
    "Session-to-session differences are test–retest variability (state change plus measurement "
    "variability), not a pure noise floor.",
]

STATIC_UNRESOLVED = [
    "Acquisition (hardware) filters, unless an amplifier table is found in the headers.",
    "Ground electrode (not stated in the paper or sidecars).",
    "Meaning of the published 'channels reconstructed as 62' when 61 are stored. "
    "The hypothesis 61 stored + implicit FCz reference = 62 is not verifiable from the files.",
    "Whether any channel was interpolated before sharing.",
    "Whether, and how many, components were removed from eyes-open data, and of what kind. "
    "Rank diagnostics cannot establish what removed components represented.",
    "The CalmSync device's own reference electrode (not documented).",
]


def _vc(series: pd.Series) -> str:
    if series is None or len(series) == 0:
        return "none"
    return ", ".join(f"{k} (n={v})" for k, v in series.fillna("(missing)").astype(str).value_counts().items())


def _table(df: pd.DataFrame, max_rows: int | None = None, csv_name: str = "") -> str:
    if not len(df):
        return "_none_"
    if max_rows and len(df) > max_rows:
        return (df.head(max_rows).to_markdown(index=False)
                + f"\n\n_{len(df) - max_rows} more rows in `{csv_name}`._")
    return df.to_markdown(index=False)


def report_step(run: Run) -> Path:
    d, L = run.data, []
    exp_rec, _ = expected_counts(run.cfg["pilot"])
    md, steps = d.get("metadata"), run.steps
    recs = d.get("recordings")
    sig = d.get("signals", pd.DataFrame())
    n_valid = int(sig["structurally_valid"].sum()) if len(sig) else 0
    all_ok = all(v == "ok" for v in steps.values())
    status = ("complete" if all_ok and n_valid == exp_rec else
              "complete_with_failures" if all_ok and n_valid > 0 else "incomplete")

    L += [f"# Phase 1 validation report — run {run.run_id}", "",
          f"- **Run status: {status.upper()}**",
          f"- Origin: {run.origin}; generated {utc_now()}; package {package_version(run.paths)}",
          f"- Dataset: ds004148 v{run.cfg['dataset']['dataset']['version']}, mirror commit "
          f"{run.cfg['dataset']['sources']['metadata_mirror_commit']}",
          f"- Run folder: `results/phase1/runs/{run.run_id}/`", "",
          "> **Real data vs code tests.** Sections 2–6 report real ds004148 files obtained in this run. "
          "Section 7 reports tests on synthetic data, which check the code only and say nothing about "
          "the dataset. Outputs in `results/phase1/workspace_preview_*/` were produced outside Colab "
          "before this run and are not used here.", ""]

    L += ["## 1. Steps", "", _table(pd.DataFrame(
        [{"step": k, "status": v} for k, v in steps.items()])), ""]

    # 2. Acquisition -------------------------------------------------------
    L += ["## 2. Data acquisition and checksums", ""]
    man = d.get("manifest")
    if man is not None:
        br = man.groupby(["kind", "source"]).size().reset_index(name="files")
        br["obtained_from"] = br.source.map({"annex": "OpenNeuro S3, checked against git-annex MD5 key",
                                             "git": "v1.0.1 mirror, checked against git blob SHA-1 and MD5"})
        L += [f"Pilot manifest: {len(man)} files, {int((man.kind == 'eeg.vhdr').sum())} recordings, "
              f"{man['size'].sum() / 1e9:.3f} GB. Matches frozen manifest: "
              f"{md.get('manifest_matches_frozen') if md else 'n/a'}.", "", _table(br), ""]
    acq, cp = d.get("acquisition"), d.get("raw_copy")
    if acq is not None:
        L += [f"- Scratch acquisition status: {_vc(acq.status)}",
              f"- Verified in scratch: {int(acq.verified.sum())} of {len(acq)}"]
    if cp is not None:
        L += [f"- Copy to data/raw: {_vc(cp.action)}",
              f"- Verified after copy: {int(cp.final_verified.sum())} of {len(cp)}",
              f"- Read-only bit kept by filesystem: {int(cp.read_only_bit_set.sum())} of {len(cp)}. "
              "This does not protect files on Google Drive: they stay editable in the Drive web "
              "interface and other clients. Integrity rests on the checksums, which later phases re-check."]
    for label, ver in d.get("reverify", {}).items():
        L += [f"- Re-verification `{label}`: {int(ver.verified.sum())} of {len(ver)} verified"]
    if acq is not None:
        bad = acq[~acq.verified][["rel_path", "status", "reason", "errors"]]
        L += ["", f"Files that failed acquisition ({len(bad)}):", "",
              _table(bad, 20, "acquisition/scratch_acquisition.csv")]
    L += [""]

    # 3. Metadata -----------------------------------------------------------
    L += [f"## 3. Dataset metadata (all {md['n_recordings'] if md else '?'} recordings, from the v1.0.1 mirror; no signal data)", ""]
    if md:
        L += [_table(pd.DataFrame([
            ("Licence", md["licence"]), ("Dataset DOI", md["dataset_doi"]),
            ("Recordings / subjects", f"{md['n_recordings']} / {md['n_subjects']}"),
            ("Sampling rate (sidecars)", md["sampling_frequency_values"]),
            ("EEG channels (channels.tsv)", f"{md['n_channels_values']}; {md['distinct_channel_sets']} distinct list(s)"),
            ("Fp1 and Fp2 in every recording", md["all_have_Fp1_Fp2"]),
            ("FCz stored as a channel", md["any_has_FCz_channel"]),
            ("Reference (sidecars, declared)", md["reference_values"]),
            ("SoftwareFilters (sidecars)", md["software_filters_values"]),
            ("HardwareFilters (sidecars)", md["hardware_filters_values"]),
            ("Recordings shorter than 300 s (not in pilot)", len(md["recordings_shorter_than_sidecar_if_float32"])),
        ], columns=["item", "value"])), ""]

    # 4. Recordings ---------------------------------------------------------
    L += ["## 4. Recording completeness", ""]
    if recs is not None:
        merged = recs[["subject", "task", "files_verified", "files_expected", "complete"]].copy()
        for key in ("header_status", "signal_status"):
            if key in d:
                merged = merged.merge(d[key], on=["subject", "task"], how="left")
        if len(sig):
            merged = merged.merge(sig[["subject", "task", "structurally_valid"]], on=["subject", "task"], how="left")
        merged.to_csv(run.out / "recording_status.csv", index=False)
        valid = (merged["structurally_valid"].fillna(False).astype(bool)
                 if "structurally_valid" in merged else pd.Series(False, index=merged.index))
        L += [f"- Recordings with all files verified: {int(recs.complete.sum())} of {exp_rec}",
              f"- Recordings passing all structural checks: {n_valid} of {exp_rec}", "",
              "Recordings not fully validated (failed, skipped or with a failed check):", "",
              _table(merged[~valid], 20, "recording_status.csv"), ""]

    # 5. Headers ------------------------------------------------------------
    L += ["## 5. Header validation", ""]
    h = d.get("headers")
    if h is not None and len(h):
        L += [f"- Headers parsed: {len(h)}",
              f"- Writer evidence in header text: {_vc(h.writer_hints.replace('', 'none found'))}",
              f"- Binary format: {_vc(h.binary_format)}",
              f"- Sampling rate from header (Hz): {_vc(h.sampling_frequency_hz)}",
              f"- Channels declared / channel entries: {_vc(h.number_of_channels)} / {_vc(h.n_channel_entries)}",
              f"- DataFile pointer correct: {int(h.data_file_pointer_ok.sum())} of {len(h)}; "
              f"MarkerFile pointer correct: {int(h.marker_file_pointer_ok.sum())} of {len(h)}; "
              f".vmrk points back to the same data file: {int(h.vmrk_points_to_same_data.sum())} of {len(h)}",
              f"- Channel units in header: {_vc(h.channel_units_interpreted)}",
              f"- Per-channel reference fields: {_vc(h.channel_reference_fields.replace('', 'empty'))}",
              f"- [Comment] section present: {int(h.has_comment_section.sum())} of {len(h)}",
              f"- 'New Segment' markers per file: {_vc(h.marker_n_new_segment)}; "
              f"'boundary' markers per file: {_vc(h.marker_n_boundary)}", ""]

        hw_doc = h.hardware_filters.eq("documented_in_header").any()
        amp = d.get("amplifier", pd.DataFrame())
        hw_values = (f"low cutoff {_vc(amp.low_cutoff_raw + ' ' + amp.low_cutoff_unit)}; "
                     f"high cutoff {_vc(amp.high_cutoff_raw + ' ' + amp.high_cutoff_unit)}; "
                     f"notch {_vc(amp.notch_raw)}") if len(amp) else ""
        mne_src = _vc(sig.mne_filter_values_source) if len(sig) else "not run"
        mne_vals = (f"highpass {_vc(sig.mne_highpass_hz)} Hz, lowpass {_vc(sig.mne_lowpass_hz)} Hz"
                    if len(sig) else "not run")
        filt = pd.DataFrame([
            ("Sidecar SoftwareFilters", md["software_filters_values"] if md else "n/a",
             "Curators' declaration (in BIDS, 'n/a' declares that no software filters were applied). Not independently verified."),
            ("Sidecar HardwareFilters", md["hardware_filters_values"] if md else "n/a",
             "Absent: hardware filters not documented."),
            ("Data paper (Wang et al. 2022)", "not stated", "Hardware filters not documented."),
            ("Header amplifier table", f"found in {int(h.amplifier_table_found.sum())} of {len(h)}",
             hw_values or "Absent: acquisition filters are UNKNOWN. Absence is not evidence that no filter was applied."),
            ("Header software-filter block", _vc(h.software_filters), "Recorded as written."),
            ("MNE info highpass/lowpass", mne_vals, f"Source: {mne_src}."),
        ], columns=["source", "what it says", "interpretation"])
        L += ["### Filter documentation", "", _table(filt), "",
              f"**Conclusion: acquisition filters are {'documented in the headers (see table)' if hw_doc else 'UNKNOWN'}.**", ""]
    else:
        L += ["_Header step did not produce results._", ""]

    # 6. Signals ------------------------------------------------------------
    L += ["## 6. Signal diagnostics (unmodified data)", ""]
    if len(sig):
        checks = pd.DataFrame([
            (c, f"{int(sig[c].fillna(False).astype(bool).sum())} of {len(sig)}") for c in
            ["data_file_pointer_ok", "marker_file_pointer_ok", "samples_match_file_size", "sfreq_ok",
             "n_channels_ok", "names_match_channels_tsv", "names_match_header", "has_Fp1", "has_Fp2",
             "duration_ok", "structurally_valid"]], columns=["check", "passed"])
        L += [f"Checks on the {len(sig)} recordings that loaded (failed and skipped recordings are listed in section 4).", "",
              _table(checks), "",
              f"- FCz stored as a channel: {_vc(sig.has_FCz_channel)}",
              f"- Duration (s): {_vc(sig.duration_s.round(3))}",
              f"- Recordings with any flagged channel (inspect, not reject): {int((sig.n_channels_flagged > 0).sum())}",
              f"- Reference: {_vc(sig.reference_consistency)}", ""]

        L += ["### Rank diagnostics", "",
              "Primary method: largest gap among the smallest singular values (≥ "
              f"{run.cfg['pilot']['validation']['rank_gap_min_ratio']:g}× drop, values below it < "
              f"{run.cfg['pilot']['validation']['rank_floor_rel']:g} of the largest). "
              "The fixed-threshold count is shown for reference only. Full spectra: "
              "`signals/singular_value_spectra.csv`.", ""]
        by_task = sig.groupby("task").agg(
            recordings=("candidate_rank_deficit", "size"),
            with_candidate_deficit=("candidate_rank_deficit", lambda x: int((x > 0).sum())),
            median_deficit=("candidate_rank_deficit", "median"),
            median_largest_gap=("largest_tail_gap_ratio", "median"),
            median_smallest_rel_sv=("smallest_rel_sv", "median"),
            fixed_threshold_median=("fixed_threshold_rank_deficit", "median")).reset_index()
        for c in ("median_largest_gap", "median_smallest_rel_sv"):
            by_task[c] = by_task[c].map(lambda v: f"{v:.2e}")
        L += [_table(by_task), "", "Within-participant comparison (candidate deficit):", "",
              _table(d.get("rank_by_participant", pd.DataFrame())), "",
              "Interpretation limits: a candidate deficit means some spatial directions carry almost no "
              "variance. Possible causes include removal of ICA or PCA components, re-referencing that keeps "
              "all channels, channel interpolation, and duplicated or flat channels. A deficit confined to "
              "eyes-open within participants would be consistent with the published eyes-open ICA step but "
              "would not prove it, and rank says nothing about whether removed components were eye-related. "
              "A deficit in all conditions would point to a step applied to every file.", ""]

        ref = sig.groupby("task").agg(median_common_mode_ratio=("common_mode_ratio", "median"),
                                      median_fcz_distance_spearman=("fcz_distance_spearman", "median")).reset_index()
        L += ["### Reference diagnostics", "", _table(ref.round(3)), "",
              "Common-mode ratio near 0 would mean the channels sum to about zero (as after an average "
              "reference). A clearly non-zero value is consistent with a single-electrode reference. A "
              "positive FCz-distance correlation (template positions) is consistent with a reference near "
              "FCz. These are consistency checks; the declared FCz reference is not proven by them.", ""]
    else:
        L += ["_Signal step did not produce results._", ""]

    # 7. Code tests ---------------------------------------------------------
    L += ["## 7. Synthetic code tests (not dataset results)", ""]
    ct = d.get("code_tests")
    L += [f"- pytest: {ct['tests']} tests, {ct['failures']} failures, {ct['errors']} errors, "
          f"{ct['skipped']} skipped (return code {ct['returncode']}). {ct['note']}" if ct else
          "- Code tests did not run in this run.", ""]

    # 8–9. Limitations and open questions ----------------------------------
    L += ["## 8. Known dataset limitations", ""] + [f"- {x}" for x in KNOWN_LIMITATIONS] + [""]
    dyn = []
    if h is not None and len(h) and not h.hardware_filters.eq("documented_in_header").any():
        dyn.append("No header documents acquisition filters: they remain unknown. Ask the dataset authors.")
    if len(sig):
        eo = sig[sig.task == "eyesopen"].candidate_rank_deficit
        if len(eo) and (eo > 0).any():
            dyn.append(f"{int((eo > 0).sum())} eyes-open recordings show a candidate rank deficit; "
                       "decide in Phase 2 how to treat eyes-open data (proposal P1).")
    if n_valid < exp_rec:
        dyn.append(f"{exp_rec - n_valid} of {exp_rec} recordings were not validated (section 4); "
                   "re-run after resolving the listed errors.")
    failed = [k for k, v in steps.items() if v != "ok"]
    if failed:
        dyn.append(f"Steps not completed: {', '.join(failed)}.")
    L += ["## 9. Unresolved questions", ""] + [f"- {x}" for x in dyn + STATIC_UNRESOLVED] + [""]

    text = "\n".join(L)
    path = run.out / "phase1_report.md"
    path.write_text(text, encoding="utf-8")
    shutil.copyfile(path, run.paths.results_phase1 / "phase1_report.md")
    run.write_status(status)
    run.log("report", status=status)
    return path


def run_pipeline(run: Run, fetch: Callable | None = None,
                 before_reverify: Callable[[], None] | None = None,
                 install_info: dict | None = None) -> Path:
    """The Phase 1 sequence used by the notebook and by the end-to-end tests.
    ``before_reverify`` lets the notebook remount Google Drive so the final
    checksums are read back through a fresh mount."""
    run.step("environment", environment_step, install_info)
    run.step("metadata", metadata_step)
    run.step("acquisition", acquisition_step, fetch=fetch, requires=("metadata",))
    label = "after_copy"
    if before_reverify is not None:
        run.step("drive_remount", lambda r: before_reverify(), requires=("acquisition",))
        if run.steps.get("drive_remount") == "ok":
            label = "after_remount"
    run.step("reverify", reverify_step, label, requires=("acquisition",))
    run.step("headers", header_step, requires=("reverify",))
    run.step("signals", signal_step, requires=("reverify",))
    return final_report(run)


def final_report(run: Run) -> Path:
    """Always leave a report. If building the full report fails, write a minimal one."""
    try:
        return report_step(run)
    except Exception as exc:
        msg = run.error("report", "(report)", exc)
        text = "\n".join([f"# Phase 1 validation report — run {run.run_id}", "",
                          "- **Run status: REPORT FAILED**", f"- Error: {msg}", "",
                          "## Steps", ""] + [f"- {k}: {v}" for k, v in run.steps.items()])
        path = run.out / "phase1_report.md"
        path.write_text(text, encoding="utf-8")
        shutil.copyfile(path, run.paths.results_phase1 / "phase1_report.md")
        run.write_status("report_failed")
        return path

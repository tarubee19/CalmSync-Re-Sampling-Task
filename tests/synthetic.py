"""Synthetic data for the Phase 1 tests.

* ``simulate`` makes spatially smooth EEG-like signals on the real ds004148
  channel list plus FCz, so reference and rank diagnostics have known answers.
* ``write_bv`` writes BrainVision files (32-bit float, like ds004148).
* ``SyntheticDataset`` builds a small git repository laid out like the
  OpenNeuro mirror: sidecars stored in git, .vhdr/.vmrk/.eeg as git-annex-style
  symlinks whose names carry size and MD5, and a separate "remote" holding the
  annexed content, served by a fake fetch function in place of S3.

Nothing here touches the network or real data.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pybv

from calmsync_sr import validation

CHANNELS = ("Fp1 AF3 AF7 Fz F1 F3 F5 F7 FC1 FC3 FC5 FT7 Cz C1 C3 C5 T7 CP1 CP3 CP5 TP7 TP9 "
            "Pz P1 P3 P5 P7 PO3 PO7 Oz O1 Fpz Fp2 AF4 AF8 F2 F4 F6 F8 FC2 FC4 FC6 FT8 C2 "
            "C4 C6 T8 CPz CP2 CP4 CP6 TP8 TP10 P2 P4 P6 P8 POz PO4 PO8 O2").split()
FS = 500
TASKS = ["eyesopen", "eyesclosed", "mathematic", "memory", "music"]


def simulate(seconds: float = 20.0, seed: int = 0) -> np.ndarray:
    """Signals at the 61 channels plus FCz (last row), in µV, with broad spatial spread."""
    rng = np.random.default_rng(seed)
    pos = validation.standard_positions()
    lk = {k.lower(): v for k, v in pos.items()}
    xyz = np.array([lk[c.lower()] for c in CHANNELS + ["FCz"]])
    src = rng.normal(size=(200, 3))
    src = src / np.linalg.norm(src, axis=1, keepdims=True) * 0.09
    mix = np.exp(-(np.linalg.norm(xyz[:, None] - src[None], axis=2) / 0.07) ** 2)
    t = int(seconds * FS)
    return mix @ (rng.normal(size=(200, t)) * 20) + rng.normal(size=(len(xyz), t)) * 2


def fcz_referenced(seconds: float = 20.0, seed: int = 0) -> np.ndarray:
    full = simulate(seconds, seed)
    return full[:-1] - full[-1]


def remove_components(x: np.ndarray, idx: list[int]) -> np.ndarray:
    u, s, vt = np.linalg.svd(x - x.mean(axis=1, keepdims=True), full_matrices=False)
    s[idx] = 0
    return (u * s) @ vt + x.mean(axis=1, keepdims=True)


def write_bv(folder: Path, base: str, data_uv: np.ndarray) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    pybv.write_brainvision(data=data_uv * 1e-6, sfreq=FS, ch_names=CHANNELS, fname_base=base,
                           folder_out=str(folder), unit="µV", fmt="binary_float32", overwrite=True)
    return folder / f"{base}.vhdr"


def _md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def _git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True,
                          env=env).stdout


class SyntheticDataset:
    """A miniature ds004148 mirror plus remote, for end-to-end tests."""

    def __init__(self, root: Path, subjects: list[str], seconds: float = 20.0,
                 bad_pointer: set[str] = frozenset(), eyesopen_removed: int = 2):
        self.root = root
        self.repo = root / "origin_repo"
        self.repo.mkdir(parents=True)
        self.remote: dict[str, bytes] = {}
        self.fetched: list[str] = []
        stage = Path(tempfile.mkdtemp(dir=root))
        _git(self.repo, "init", "-q")

        def put_git(rel: str, text: str) -> None:
            p = self.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")

        def put_annex(rel: str, content: bytes) -> None:
            p = self.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            ext = Path(rel).suffix
            key = f"MD5E-s{len(content)}--{_md5(content)}{ext}"
            os.symlink(f"../../../.git/annex/objects/aa/bb/{key}/{key}", p)
            self.remote[rel] = content

        put_git("dataset_description.json", json.dumps(
            {"Name": "synthetic", "License": "CC0", "DatasetDOI": "doi:synthetic.v1.0.1",
             "DatasetType": "raw", "BIDSVersion": "1.2"}))
        rows = ["participant_id\t" + "\t".join(
            f"{k}_order_session1" for k in ("EO", "EC", "Music", "Memory", "Subtraction"))]
        rows += [f"{s}\t1\t2\t3\t4\t5" for s in subjects]
        put_git("participants.tsv", "\n".join(rows) + "\n")
        put_git("participants.json", "{}")
        put_git("README", "synthetic\n")
        put_git("CHANGES", "1.0.1 synthetic\n")

        for si, sub in enumerate(subjects):
            base_dir = f"{sub}/ses-session1/eeg"
            put_git(f"{base_dir}/{sub}_ses-session1_electrodes.tsv", "name\tx\ty\tz\n")
            for ti, task in enumerate(TASKS):
                stem = f"{sub}_ses-session1_task-{task}"
                x = fcz_referenced(seconds, seed=si * 10 + ti)
                if task == "eyesopen" and eyesopen_removed:
                    x = remove_components(x, list(range(5, 5 + eyesopen_removed)))
                vhdr = write_bv(stage, f"{stem}_eeg", x)
                if stem in bad_pointer:
                    t = vhdr.read_text(encoding="utf-8").replace(f"DataFile={stem}_eeg.eeg",
                                                                 "DataFile=missing_file.eeg")
                    vhdr.write_text(t, encoding="utf-8")
                for ext in (".vhdr", ".vmrk", ".eeg"):
                    put_annex(f"{base_dir}/{stem}_eeg{ext}", (stage / f"{stem}_eeg{ext}").read_bytes())
                put_git(f"{base_dir}/{stem}_eeg.json", json.dumps(
                    {"SamplingFrequency": FS, "EEGReference": "FCz", "RecordingDuration": seconds,
                     "SoftwareFilters": "n/a", "PowerLineFrequency": 50, "EEGChannelCount": 61}))
                put_git(f"{base_dir}/{stem}_channels.tsv",
                        "name\ttype\tunits\tsampling_frequency\n"
                        + "".join(f"{c}\tEEG\tuV\t{FS}\n" for c in CHANNELS))
                put_git(f"{base_dir}/{stem}_events.tsv",
                        "onset\tduration\tsample\ttype\tvalue\n0\t0.002\t1\tStimulus\tS 1\n")
        put_git("derivatives/README", "not part of the pilot\n")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "v1.0.1")
        _git(self.repo, "tag", "1.0.1")
        self.commit = _git(self.repo, "rev-parse", "HEAD").strip()
        self.url = f"file://{self.repo}"
        # What the fake S3 serves. Tests may change it to simulate stale or corrupt objects.
        self.served = dict(self.remote)
        self.served["dataset_description.json"] = b'{"DatasetDOI": "doi:synthetic.v1.0.0"}'

    def fetch(self, url: str, dest: Path) -> None:
        rel = url.split("/synthetic-s3/", 1)[1]
        self.fetched.append(rel)
        if rel not in self.served:
            raise FileNotFoundError(f"404 {rel}")
        dest.write_bytes(self.served[rel])

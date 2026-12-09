"""Access to ds004148 v1.0.1: metadata mirror, checksum index, pilot acquisition.

Reference checksums
-------------------
OpenNeuro publishes each dataset version as a commit of a git-annex
repository on GitHub (OpenNeuroDatasets/<id>, tag = version). Two kinds of
file exist in that commit:

* **annex files** (EEG binaries, .vhdr, .vmrk): git stores a symlink whose
  target encodes the file's size and MD5 (``MD5E-s<size>--<md5>``). The content
  is fetched from OpenNeuro's public S3 bucket and accepted only if size and
  MD5 equal the key.
* **git files** (JSON and TSV sidecars, README, CHANGES, participants files):
  the content itself is in the commit, identified by its git blob SHA-1
  (``git ls-tree``). These are taken from the commit-verified mirror and
  accepted only if their blob SHA-1 matches the commit. They are not taken
  from S3: the S3 bucket holds a single current copy without versions, and in
  October 2026 it still served the v1.0.0 ``dataset_description.json``.

Both checks are against values fixed by the v1.0.1 commit
(f3ce98fa8e907b2498ebd359a1ea12f911a0964c), not against anything computed
from the downloaded data.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

ANNEX_KEY = re.compile(r"MD5E-s(?P<size>\d+)--(?P<md5>[0-9a-f]{32})")
RECORDING_SUFFIXES = ("_eeg.vhdr", "_eeg.vmrk", "_eeg.eeg", "_eeg.json",
                      "_channels.tsv", "_events.tsv")


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------

def md5_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """Git's object id for a file's content: sha1(b"blob <size>\\0" + content)."""
    h = hashlib.sha1()
    h.update(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_file(path: Path, row) -> tuple[bool, str]:
    """Check a file against its reference row (size, md5 and, for git files, blob SHA-1)."""
    if not path.exists():
        return False, "missing"
    size = path.stat().st_size
    if size != int(row.size):
        return False, f"size {size} != {row.size}"
    md5 = md5_file(path)
    if md5 != row.md5:
        return False, f"md5 {md5} != {row.md5}"
    if row.source == "git":
        blob = git_blob_sha1(path)
        if blob != row.git_blob:
            return False, f"git blob {blob} != {row.git_blob}"
    return True, ""


# --------------------------------------------------------------------------
# Metadata mirror
# --------------------------------------------------------------------------

def _git(args: list[str], cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout


def clone_metadata_mirror(url: str, tag: str, commit: str, dest: Path) -> Path:
    """Shallow-clone the mirror at ``tag`` (annexed content is not fetched) and
    check that HEAD is the expected commit and the working tree is unmodified."""
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-c", "advice.detachedHead=false", "clone", "--quiet",
                        "--depth", "1", "--branch", tag, url, str(dest)], check=True,
                       env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"))
    head = _git(["rev-parse", "HEAD"], dest).strip()
    if head != commit:
        raise RuntimeError(f"Mirror at {dest} is at {head}, expected {commit} (tag {tag}).")
    dirty = _git(["status", "--porcelain"], dest).strip()
    if dirty:
        raise RuntimeError(f"Mirror working tree at {dest} is modified:\n{dirty[:500]}")
    return dest


def build_file_index(mirror: Path) -> pd.DataFrame:
    """One row per file in the commit with its reference size, MD5 and source.

    Uses ``git ls-tree`` so only files in the verified commit are listed.
    Every git-stored file's blob SHA-1 is recomputed from disk and must match.
    """
    out = _git(["ls-tree", "-r", "-z", "--full-tree", "HEAD"], mirror)
    rows = []
    for entry in filter(None, out.split("\0")):
        meta, rel = entry.split("\t", 1)
        mode, kind, blob = meta.split()
        if kind != "blob":
            continue
        path = mirror / rel
        if mode == "120000":  # symlink -> git-annex key
            m = ANNEX_KEY.search(os.readlink(path))
            if not m:
                raise ValueError(f"Unrecognised annex link for {rel}")
            rows.append({"rel_path": rel, "size": int(m["size"]), "md5": m["md5"],
                         "source": "annex", "git_blob": ""})
        else:
            actual = git_blob_sha1(path)
            if actual != blob:
                raise RuntimeError(f"{rel}: blob {actual} != commit {blob}")
            rows.append({"rel_path": rel, "size": path.stat().st_size,
                         "md5": md5_file(path), "source": "git", "git_blob": blob})
    return pd.DataFrame(rows).sort_values("rel_path", ignore_index=True)


# --------------------------------------------------------------------------
# Pilot selection
# --------------------------------------------------------------------------

def pilot_manifest(index: pd.DataFrame, pilot_cfg: dict) -> pd.DataFrame:
    """Files needed for the pilot, in a fixed order. Fails if any is missing."""
    p = pilot_cfg["pilot"]
    rows = [(f, "top_level", "", "", "") for f in p["top_level_files"]]
    for sub in p["subjects"]:
        for ses in p["sessions"]:
            base = f"{sub}/{ses}/eeg/{sub}_{ses}"
            rows += [(f"{base}{s}", s.lstrip("_"), sub, ses, "") for s in p["per_session_files"]]
            for task in p["tasks"]:
                rows += [(f"{base}_task-{task}{s}", s.lstrip("_"), sub, ses, task)
                         for s in p["recording_suffixes"]]
    wanted = pd.DataFrame(rows, columns=["rel_path", "kind", "subject", "session", "task"])
    idx = index.set_index("rel_path")
    missing = [w for w in wanted.rel_path if w not in idx.index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} pilot files absent from the mirror, e.g. {missing[:3]}")
    man = wanted.join(idx, on="rel_path")
    if man.rel_path.str.startswith("derivatives/").any():
        raise AssertionError("Derivatives must not be part of the pilot.")
    return man.reset_index(drop=True)


def check_manifest_against_expected(manifest: pd.DataFrame, expected: pd.DataFrame) -> list[str]:
    """Compare the rebuilt manifest with the frozen one shipped in configs/."""
    cols = ["rel_path", "size", "md5", "source", "git_blob"]
    a = manifest[cols].fillna("").astype(str).reset_index(drop=True)
    b = expected[cols].fillna("").astype(str).reset_index(drop=True)
    if len(a) != len(b):
        return [f"row count {len(a)} != expected {len(b)}"]
    diff = (a != b).any(axis=1)
    return [f"{a.rel_path[i]} differs from the frozen manifest" for i in a.index[diff]]


# --------------------------------------------------------------------------
# Acquisition (to local scratch)
# --------------------------------------------------------------------------

def http_fetch(url: str, dest: Path, chunk: int = 8 << 20, timeout: float = 120) -> None:
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for block in r.iter_content(chunk_size=chunk):
                fh.write(block)


def _quarantine(path: Path) -> str:
    """Move a file that failed verification aside (never into the raw folder)."""
    if not path.exists():
        return ""
    target = path.with_name(path.name + f".rejected-{int(time.time())}")
    os.replace(path, target)
    return target.name


def acquire_manifest(manifest: pd.DataFrame, mirror: Path, base_url: str, scratch: Path,
                     fetch: Callable[[str, Path], None] | None = None,
                     retries: int = 3) -> pd.DataFrame:
    """Bring every manifest file to ``scratch`` and verify it. Never raises for
    a single file: failures are recorded in the returned log."""
    fetch = fetch or http_fetch
    log = []
    for row in manifest.itertuples(index=False):
        dest = scratch / row.rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        origin = "github_mirror_v1.0.1" if row.source == "git" else "openneuro_s3"
        ok, reason = verify_file(dest, row)
        status, errors, rejected = ("already_verified" if ok else "pending"), [], ""
        attempts = 0
        while not ok and attempts < retries:
            attempts += 1
            tmp = dest.with_name(dest.name + ".part")
            try:
                if row.source == "git":
                    shutil.copyfile(mirror / row.rel_path, tmp)
                else:
                    fetch(f"{base_url}/{row.rel_path}", tmp)
                ok, reason = verify_file(tmp, row)
                if ok:
                    os.replace(tmp, dest)
                    status = "verified"
                else:
                    rejected = _quarantine(tmp)
                    status = "checksum_mismatch"
                    errors.append(f"attempt {attempts}: {reason}")
                    if row.source == "git":
                        break  # the mirror copy will not change on retry
            except Exception as exc:
                status = "error"
                errors.append(f"attempt {attempts}: {type(exc).__name__}: {exc}")
                if attempts < retries:
                    time.sleep(min(2 * attempts, 10))
        log.append({"rel_path": row.rel_path, "kind": row.kind, "source": row.source,
                    "origin": origin, "status": status, "verified": ok,
                    "attempts": attempts, "reason": "" if ok else reason,
                    "rejected_copy": rejected, "errors": " | ".join(errors)})
    return pd.DataFrame(log)


# --------------------------------------------------------------------------
# Copy to permanent raw folder (Google Drive)
# --------------------------------------------------------------------------

def _try_read_only(path: Path) -> bool:
    """Clear write bits and report whether the filesystem kept the change.

    On Google Drive's Colab mount this may be ignored, and it never stops edits
    through the Drive web interface or other clients. Checksums, not
    permissions, are the integrity guarantee.
    """
    try:
        path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        return not (path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    except OSError:
        return False


def copy_verified(manifest: pd.DataFrame, acquisition: pd.DataFrame, scratch: Path,
                  raw_root: Path) -> pd.DataFrame:
    """Copy each scratch-verified file to ``raw_root`` and verify the copy.

    * existing and valid  -> kept
    * existing and invalid -> replaced via a verified temporary copy
    * missing              -> copied via a verified temporary copy
    The final file is always re-verified. Unverified sources are never copied.
    """
    verified = set(acquisition.loc[acquisition.verified, "rel_path"])
    out = []
    for row in manifest.itertuples(index=False):
        dst = raw_root / row.rel_path
        rec = {"rel_path": row.rel_path, "action": "", "final_verified": False,
               "reason": "", "read_only_bit_set": False}
        existing_ok, existing_reason = verify_file(dst, row)
        if existing_ok:
            rec["action"] = "kept_existing_verified"
        elif row.rel_path not in verified:
            rec["action"] = ("existing_invalid_source_unverified" if dst.exists()
                             else "not_copied_source_unverified")
            rec["reason"] = existing_reason
            out.append(rec)
            continue
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            shutil.copyfile(scratch / row.rel_path, tmp)
            tmp_ok, tmp_reason = verify_file(tmp, row)
            if not tmp_ok:
                rec.update(action="copy_failed_verification", reason=tmp_reason)
                _quarantine(tmp)
                out.append(rec)
                continue
            if dst.exists():
                try:
                    dst.chmod(stat.S_IRUSR | stat.S_IWUSR)
                except OSError:
                    pass
                rec["action"] = "replaced_invalid_existing"
                rec["replaced_reason"] = existing_reason
            else:
                rec["action"] = "copied"
            os.replace(tmp, dst)
        final_ok, final_reason = verify_file(dst, row)
        rec.update(final_verified=final_ok, reason=final_reason,
                   read_only_bit_set=_try_read_only(dst) if final_ok else False)
        out.append(rec)
    return pd.DataFrame(out)


def verify_tree(manifest: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Re-hash every manifest file under ``root``."""
    rows = []
    for row in manifest.itertuples(index=False):
        ok, reason = verify_file(root / row.rel_path, row)
        rows.append({"rel_path": row.rel_path, "verified": ok, "reason": reason})
    return pd.DataFrame(rows)


def recording_table(manifest: pd.DataFrame, file_status: pd.DataFrame,
                    ok_column: str = "final_verified") -> pd.DataFrame:
    """One row per recording: complete only if all six of its files verified,
    plus the per-session electrodes file."""
    ok = file_status.set_index("rel_path")[ok_column]
    rec = manifest[manifest.task != ""]
    rows = []
    for (sub, ses, task), grp in rec.groupby(["subject", "session", "task"], sort=True):
        flags = ok.reindex(grp.rel_path).fillna(False)
        elec = f"{sub}/{ses}/eeg/{sub}_{ses}_electrodes.tsv"
        rows.append({
            "subject": sub, "session": ses, "task": task,
            "vhdr": next(p for p in grp.rel_path if p.endswith("_eeg.vhdr")),
            "files_expected": len(grp), "files_verified": int(flags.sum()),
            "electrodes_verified": bool(ok.get(elec, False)),
            "complete": bool(flags.all()),
            "missing_or_invalid": ", ".join(k for k, f in zip(grp.kind, flags) if not f),
        })
    return pd.DataFrame(rows)

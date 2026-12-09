"""Load YAML configs and resolve project paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def raw(self) -> Path:
        """Pilot files exactly as downloaded. Never modified."""
        return self.root / "data" / "raw" / "ds004148"

    @property
    def external(self) -> Path:
        """Metadata mirror (sidecars and checksum keys)."""
        return self.root / "data" / "external"

    @property
    def interim(self) -> Path:
        return self.root / "data" / "interim"

    @property
    def results_phase1(self) -> Path:
        return self.root / "results" / "phase1"

    def ensure(self) -> None:
        for p in (self.raw, self.external, self.interim, self.results_phase1):
            p.mkdir(parents=True, exist_ok=True)


def project_paths(root: str | os.PathLike | None = None) -> ProjectPaths:
    """Resolve the project root from the argument, $CALMSYNC_ROOT, or this file."""
    if root is None:
        root = os.environ.get("CALMSYNC_ROOT")
    if root is None:
        root = Path(__file__).resolve().parents[2]
    return ProjectPaths(Path(root).resolve())


def load_config(paths: ProjectPaths, name: str) -> dict:
    with open(paths.configs / f"{name}.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_all(paths: ProjectPaths) -> dict:
    return {n: load_config(paths, n) for n in ("dataset", "pilot", "study")}

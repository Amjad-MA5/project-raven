"""Load the YAML config and resolve paths relative to the repo root."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    raw: dict
    root: Path

    def __getitem__(self, key):
        return self.raw[key]

    @property
    def raw_dir(self) -> Path:
        return self.root / self.raw["paths"]["raw"]

    @property
    def derived_dir(self) -> Path:
        p = self.root / self.raw["paths"]["derived"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def outputs_dir(self) -> Path:
        p = self.root / self.raw["paths"]["outputs"]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def dates(self) -> list[str]:
        return [f["date"] for f in self.raw["flights"]]

    def flight(self, date: str) -> dict:
        return next(f for f in self.raw["flights"] if f["date"] == date)

    def intervals(self) -> list[tuple[str, str]]:
        d = self.dates
        return list(zip(d[:-1], d[1:]))


def load_config(path: str | Path = "config/raven.yaml") -> Config:
    path = Path(path).resolve()
    root = path.parent.parent if path.parent.name == "config" else Path.cwd()
    with open(path) as fh:
        return Config(yaml.safe_load(fh), root)

"""JSON serialisation for Configuration records; float repr round-trips exactly."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..combinatorics import OrientedComplex
from .configuration import Configuration

SCHEMA_VERSION = 1


def _to_dict(cfg: Configuration) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "label": cfg.label,
        "source": cfg.source,
        "volume": cfg.volume,
        "d": cfg.d,
        "n": cfg.n,
        "points": cfg.points.tolist(),
        "facets": [list(f) for f in cfg.complex.facets],
        "metadata": cfg.metadata,
    }


def _from_dict(data: dict) -> Configuration:
    version = data.get("schema_version", 0)
    if version > SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {version}")
    points = np.asarray(data["points"], dtype=float)
    facets = tuple(tuple(int(v) for v in f) for f in data["facets"])
    cx = OrientedComplex(d=int(data["d"]), n=int(data["n"]), facets=facets)
    return Configuration(
        points=points,
        complex=cx,
        volume=float(data["volume"]),
        label=data.get("label", ""),
        source=data.get("source", "manual"),
        metadata=data.get("metadata", {}),
    )


def save(cfg: Configuration, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_dict(cfg), indent=2))
    return path


def load(path: str | Path) -> Configuration:
    return _from_dict(json.loads(Path(path).read_text()))


def save_many(configs: list[Configuration], directory: str | Path) -> list[Path]:
    directory = Path(directory)
    paths = []
    for i, cfg in enumerate(configs):
        stem = cfg.label or f"config-{i}"
        candidate = directory / f"{stem}.json"
        if candidate in paths:
            candidate = directory / f"{stem}-{i}.json"
        paths.append(candidate)
        save(cfg, candidate)
    return paths


def load_many(directory: str | Path) -> list[Configuration]:
    directory = Path(directory)
    return [load(p) for p in sorted(directory.glob("*.json"))]

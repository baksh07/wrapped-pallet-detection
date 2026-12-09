"""Config loading. Every path in the YAML is resolved against the repo root."""
from __future__ import annotations
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = resolve(cfg.get("output_dir", "results"))
    out.mkdir(parents=True, exist_ok=True)
    cfg["output_dir"] = out
    return cfg

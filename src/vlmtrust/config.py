"""Config loading and project paths."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
PROMPT_DIR = CONFIG_DIR / "prompts"
MANIFEST_DIR = ROOT / "manifests"


def data_dir() -> Path:
    """Raw + processed data. Overridable (Colab points it at local disk)."""
    import os

    return Path(os.environ.get("VLMTRUST_DATA", ROOT / "data"))


def results_dir() -> Path:
    """Outputs. Colab points this at Google Drive so runs survive disconnects."""
    import os

    return Path(os.environ.get("VLMTRUST_RESULTS", ROOT / "results"))


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_experiment() -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "experiment.yaml")


def load_models() -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "models.yaml")


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def stable_seed(*parts: Any, namespace: str | None = None) -> int:
    """Deterministic 63-bit seed from arbitrary parts (independent of run order and platform)."""
    if namespace is None:
        namespace = load_experiment()["seed_namespace"]
    key = "|".join([namespace, *[str(p) for p in parts]])
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") >> 1

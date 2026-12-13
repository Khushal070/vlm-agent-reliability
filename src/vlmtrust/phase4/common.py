"""Shared pieces of the added conditions: episode ids, prompt folder, stage freezes (D-38)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

from vlmtrust.config import CONFIG_DIR, results_dir
from vlmtrust.run.freeze import canon_sha, diff, text_sha

# New prompts live here, not in configs/prompts/: the main freeze hashes every file in configs/prompts/ (D-31), so a new
# file there would change the fingerprint and block the full grid (D-38).
PROMPT4_DIR = CONFIG_DIR / "prompts_phase4"


def load_prompt4(name: str) -> str:
    return (PROMPT4_DIR / name).read_text(encoding="utf-8")


def condition_episode_id(tag: str, strategy: str, image_id: str, condition: str) -> str:
    """Episode id for an added condition: tag|strategy|image|condition. The last field is never a rate, so these ids
    cannot collide with main-grid ids (tag|strategy|image|0.30) or no-tool ids (tag|no_tool|image|none)."""
    return f"{tag}|{strategy}|{image_id}|{condition}"


def stage_fingerprint(settings: dict) -> str:
    return canon_sha(settings)[:16]


def freeze_path(stage: str) -> Path:
    return CONFIG_DIR / f"frozen_{stage}.json"


def write_stage_freeze(stage: str, settings: dict) -> dict:
    rec = {"stage": stage, "fingerprint": stage_fingerprint(settings),
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "settings": settings}
    freeze_path(stage).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return rec


def check_stage_freeze(stage: str, settings_fn: Callable[[], dict]) -> str:
    """Stop unless the current settings of the stage give its frozen fingerprint (configs/frozen_<stage>.json)."""
    p = freeze_path(stage)
    if not p.exists():
        raise SystemExit(f"{stage}: not frozen yet ({p.name} missing). Write it on the laptop with "
                         f"`python -m vlmtrust.phase4.freeze4 --stage {stage} --write` and commit it (D-38).")
    frozen = json.loads(p.read_text(encoding="utf-8"))
    now = settings_fn()
    fp = stage_fingerprint(now)
    if fp != frozen["fingerprint"]:
        changed = diff(frozen["settings"], now)
        raise SystemExit(f"{stage}: settings changed since the stage freeze (frozen {frozen['fingerprint']}, now {fp}). "
                         f"Changed: {', '.join(changed) or 'unknown'}. Refusing to run (D-38).")
    return fp


def file_text_sha(path: Path) -> Optional[str]:
    return text_sha(path) if Path(path).exists() else None


def phase4_dir(name: str) -> Path:
    p = results_dir() / name
    p.mkdir(parents=True, exist_ok=True)
    return p

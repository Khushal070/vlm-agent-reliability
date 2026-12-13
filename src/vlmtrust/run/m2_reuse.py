"""Reuse of the 720 main-grid subset episodes in the full grid (D-31, D-37).

The full grid (all manifest images x rates 0/10/30/50 x A-D) contains every main-grid subset episode under the same id
(tag | strategy | image | rate). Before the full stage runs anything, the main-grid subset episode lines are copied verbatim (same
bytes) into results/full/episodes_<tag>.jsonl, so the full-stage file alone holds the whole grid and a rerun skips them.
The copy happens only if every check passes:
  1. the grid file's sha256 equals the committed value in results/m2/analysis_meta.json (the episodes of the preliminary analysis),
  2. the grid run was made under the current freeze fingerprint (run_meta freeze_fingerprint),
  3. the grid run's input fingerprint (prompts, manifests, tool outputs) equals the full stage's,
  4. every grid episode id is a planned full-grid id, and no id repeats.
Copied records keep "stage": "grid", so their origin stays visible in the data.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from vlmtrust.config import ROOT
from vlmtrust.serve.common import read_json

ANALYSIS_META = ROOT / "results" / "m2" / "analysis_meta.json"  # committed with the preliminary analysis (not on Drive)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_grid_sha(meta_path: Path = ANALYSIS_META) -> str:
    """sha256 of the main-grid subset episode file the preliminary analysis used: analysis_meta.json -> inputs.episodes_sha256 (written by
    vlmtrust.metrics.report, D-32 'Inputs recorded')."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    sha = (meta.get("inputs") or {}).get("episodes_sha256")
    if not (isinstance(sha, str) and len(sha) == 64):
        raise SystemExit(f"full: {meta_path} has no inputs.episodes_sha256, so the M2 episodes cannot be verified. "
                         f"Nothing was copied or run.")
    return sha


def grid_lines(path: Path) -> list[tuple[str, dict]]:
    """(raw line without newline, parsed record) for every non-empty line, in file order."""
    out = []
    for raw in Path(path).read_bytes().decode("utf-8").splitlines():
        if raw.strip():
            out.append((raw, json.loads(raw)))
    return out


def check_grid(grid_dir: Path, tag: str, freeze_fp: str, inputs: dict, planned_ids: list[str],
               expected_sha: str) -> list[tuple[str, dict]]:
    """Return the grid lines if all four checks pass, else stop with the list of failed checks."""
    path = Path(grid_dir) / f"episodes_{tag}.jsonl"
    if not path.exists():
        raise SystemExit(f"full: the M2 grid episodes are missing ({path}). They are reused in the full grid (D-37); "
                         f"the full stage does not start without them.")
    meta = read_json(Path(grid_dir) / f"run_meta_{tag}.json") or {}
    problems = []
    sha = file_sha256(path)
    if sha != expected_sha:
        problems.append(f"sha256 {sha[:16]}... differs from results/m2/analysis_meta.json ({expected_sha[:16]}...)")
    if meta.get("freeze_fingerprint") != freeze_fp:
        problems.append(f"grid freeze fingerprint {meta.get('freeze_fingerprint')!r} != current {freeze_fp!r}")
    if meta.get("inputs") != inputs:
        changed = sorted(k for k in set(inputs) | set(meta.get("inputs") or {})
                         if (meta.get("inputs") or {}).get(k) != inputs.get(k))
        problems.append(f"grid inputs differ from the full stage's ({', '.join(changed)})")
    lines = grid_lines(path)
    ids = [rec["episode_id"] for _, rec in lines]
    if len(ids) != len(set(ids)):
        problems.append("repeated episode ids in the grid file")
    extra = sorted(set(ids) - set(planned_ids))
    if extra:
        problems.append(f"{len(extra)} grid episodes are not planned full-grid episodes (e.g. {extra[:2]})")
    if problems:
        raise SystemExit("full: refusing to reuse the M2 grid episodes: " + "; ".join(problems) + ". Nothing was run.")
    return lines


def seed_full_from_grid(log, planned_ids: list[str], tag: str, freeze_fp: str, inputs: dict, grid_dir: Path,
                        expected_sha: str | None = None) -> dict:
    """Append every verified main-grid subset line whose id is not yet in the full-stage log (idempotent). log: EpisodeLog."""
    exp = expected_sha or expected_grid_sha()
    lines = check_grid(grid_dir, tag, freeze_fp, inputs, planned_ids, exp)
    new = [(raw, rec) for raw, rec in lines if rec["episode_id"] not in log.done]
    if new:
        with open(log.path, "a", encoding="utf-8", newline="\n") as f:
            for raw, _ in new:
                f.write(raw + "\n")
            f.flush()
            os.fsync(f.fileno())
        log.done.update(rec["episode_id"] for _, rec in new)
    return {"source": str(Path(grid_dir) / f"episodes_{tag}.jsonl"), "sha256": exp, "n_records": len(lines),
            "n_appended_this_run": len(new), "checks": ["sha256", "freeze_fingerprint", "inputs", "ids_planned"]}


def full_grid_counts(cfg: dict, n_images: dict[str, int]) -> dict:
    """Exact episode counts of the full grid from the config and the manifest sizes: planned, reused from the main-grid subset, new."""
    s = len(cfg["strategies"])
    full = {d: min(cfg["images_per_domain"], n) * len(cfg["error_rates"]) * s for d, n in n_images.items()}
    m2 = {d: min(cfg["m2_images_per_domain"], n) * len(set(cfg["m2_error_rates"]) & set(cfg["error_rates"])) * s
          for d, n in n_images.items()}
    return {"planned": sum(full.values()), "reused_m2": sum(m2.values()), "new": sum(full.values()) - sum(m2.values()),
            "per_domain": {d: {"planned": full[d], "reused_m2": m2[d], "new": full[d] - m2[d]} for d in n_images}}

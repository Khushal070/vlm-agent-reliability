"""Minimal Tier-1 summaries: familiarity (no-tool pilot) and smoke-test diagnostics + GPU-hour projection.
The full outcome partition, McNemar, and calibration slopes come in Tier 2 (metrics.py / stats.py).
Every results table carries n_images (distinct images in that row), so CI widths can be read against the sample size
(aerial has 46 images, not 60: D-05b)."""
from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from pathlib import Path

from vlmtrust.config import stable_seed


def bootstrap_mean_ci(values_by_image: dict[str, list[float]], n_resamples: int, ci: float, seed: int) -> tuple[float, float]:
    """Cluster bootstrap over images: resample images with replacement, keep all their episodes. Percentile CI."""
    ids = sorted(values_by_image)
    if not ids:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    stats = []
    for _ in range(n_resamples):
        tot, cnt = 0.0, 0
        for _ in ids:
            v = values_by_image[ids[rng.randrange(len(ids))]]
            tot += sum(v)
            cnt += len(v)
        stats.append(tot / cnt)
    stats.sort()
    lo_i = int(((1 - ci) / 2) * n_resamples)
    hi_i = int((1 - (1 - ci) / 2) * n_resamples) - 1
    return stats[lo_i], stats[hi_i]


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:  # union of keys in first-seen order (partition rows of different kinds have different buckets)
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def familiarity(episodes: list[dict], out: Path, n_resamples: int, ci: float) -> list[dict]:
    by_dom = defaultdict(list)
    for e in episodes:
        if e["strategy"] == "no_tool":
            by_dom[e["domain"]].append(e)
    rows = []
    for d, eps in sorted(by_dom.items()):
        per_img = defaultdict(list)
        for e in eps:
            per_img[e["image_id"]].append(1.0 if e["correct"] else 0.0)
        acc = sum(sum(v) for v in per_img.values()) / sum(len(v) for v in per_img.values())
        lo, hi = bootstrap_mean_ci(per_img, n_resamples, ci, stable_seed("bootstrap", "familiarity", d))
        abs_err = [e["abs_error"] for e in eps if e["abs_error"] is not None]
        rows.append({
            "domain": d, "n_images": len(per_img), "accuracy": round(acc, 4),
            "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "mean_abs_error": round(sum(abs_err) / len(abs_err), 3) if abs_err else None,
            "parse_failures": sum(1 for e in eps if e["answer"] is None),
            "parse_failure_rate": round(sum(1 for e in eps if e["answer"] is None) / len(eps), 4),
            "no_parseable_answer": sum(1 for e in eps if e.get("no_answer_reason") == "no_parseable_answer"),
            "bound_or_range": sum(1 for e in eps if e.get("no_answer_reason") == "bound_or_range"),
            "empty_replies": sum(1 for e in eps if e.get("no_answer_reason") == "empty_reply"),
            "parsed_from_last_line": sum(1 for e in eps if e.get("parse_method") == "last_line"),
            "truncated": sum(1 for e in eps if e["truncated"]),
            "mean_gt_count": round(sum(e["gt_count"] for e in eps) / len(eps), 2),
            "mean_latency_s": round(sum(e["latency_s"] for e in eps) / len(eps), 2),
        })
    if rows:
        rows.sort(key=lambda r: -r["accuracy"])
        for i, r in enumerate(rows):
            r["familiarity_rank"] = i + 1  # 1 = most familiar (highest no-tool accuracy), D-04b
        _write_csv(out, rows)
    return rows


def project(planned: dict[str, int], sec_per_ep: float, setup_s: float | None = None,
            session_hours: float | None = None) -> list[dict]:
    """GPU hours per planned stage from measured throughput, and Colab sessions needed (D-27):
    sessions = ceil(gpu_hours / (session_hours - setup_hours)), setup = VM uptime when the server became ready."""
    rows = []
    usable = (session_hours - setup_s / 3600) if (session_hours and setup_s is not None) else None
    for k, n in planned.items():
        h = n * sec_per_ep / 3600
        row = {"plan": k, "episodes": n, "effective_s_per_episode": round(sec_per_ep, 2), "projected_gpu_hours": round(h, 2),
               "session_hours_assumed": session_hours, "setup_hours_measured": None if setup_s is None else round(setup_s / 3600, 2),
               "usable_hours_per_session": None if usable is None else round(usable, 2),
               "sessions_needed": math.ceil(h / usable) if usable and usable > 0 else None}
        rows.append(row)
    return rows


def smoke(episodes: list[dict], out: Path, stage_wall_s: float, planned: dict[str, int],
          setup_s: float | None = None, session_hours: float | None = None) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    for e in episodes:
        groups[(e["domain"], e["strategy"])].append(e)
    rows = []
    for (d, s), eps in sorted(groups.items()):
        n = len(eps)
        rows.append({
            "domain": d, "strategy": s, "n_images": len({e["image_id"] for e in eps}), "n": n,
            "accuracy": round(sum(e["correct"] for e in eps) / n, 3),
            "answer_equals_tool": round(sum(bool(e["answer_equals_tool"]) for e in eps) / n, 3),
            "mean_tool_calls": round(sum(e["n_tool_calls"] for e in eps) / n, 2),
            "verified": sum(e["verified"] for e in eps),
            "rechecked": sum(e["rechecked"] for e in eps),
            "budget_hits": sum(e["budget_hit"] for e in eps),
            "invalid_actions": sum(1 for e in eps for ev in e["events"] if not ev.get("valid")),
            "parse_failures": sum(1 for e in eps if e["answer"] is None),
            "bound_or_range": sum(1 for e in eps if e.get("no_answer_reason") == "bound_or_range"),
            "empty_replies": sum(1 for e in eps if e.get("no_answer_reason") == "empty_reply"),
            "context_overflows": sum(1 for e in eps if e.get("no_answer_reason") == "context_overflow"),
            "truncated": sum(e["truncated"] for e in eps),
            "mean_prompt_tokens": round(sum(e["prompt_tokens"] for e in eps) / n),
            "mean_completion_tokens": round(sum(e["completion_tokens"] for e in eps) / n),
            "mean_latency_s": round(sum(e["latency_s"] for e in eps) / n, 2),
        })
    if rows:
        _write_csv(out, rows)
    proj_rows: list[dict] = []
    if episodes:
        proj_rows = project(planned, stage_wall_s / len(episodes), setup_s, session_hours)
        _write_csv(out.with_name(out.stem + "_projection.csv"), proj_rows)
    return rows, proj_rows

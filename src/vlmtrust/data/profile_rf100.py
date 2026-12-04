"""Profile RF100-VL candidate datasets (annotations only, images are not stored).

Usage:
    python -m vlmtrust.data.profile_rf100 --group industrial
    python -m vlmtrust.data.profile_rf100 --names aerial-airport

Writes results/profiling/rf100_profile.json (merged across runs) and prints a ranked table.
Selection criteria for the Industrial replacement (fixed before looking, DECISIONS.md D-04):
  1. In RF100-VL Industrial domain; not excluded for size (>400 MB) or aerial overlap.
  2. One class with >= 60 test-then-valid images holding 2-20 instances.
  3. Class is a concrete countable noun (judged by name, then by rendered samples).
  4. Tie-break: most qualifying images.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from vlmtrust.config import data_dir, load_experiment, results_dir
from vlmtrust.data.rf100 import load_split, profile_split, stream_annotations


def main() -> None:
    cfg = load_experiment()
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["industrial"], default=None)
    ap.add_argument("--names", nargs="*", default=[])
    args = ap.parse_args()

    names = list(args.names)
    if args.group == "industrial":
        c = cfg["industrial_candidates"]
        excluded = set(c["excluded_size"]) | set(c["excluded_overlap"])
        names += [n for n in c["all"] if n not in excluded]
    lo, hi = cfg["targets_per_image"]["min"], cfg["targets_per_image"]["max"]

    out_path = results_dir() / "profiling" / "rf100_profile.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = json.loads(out_path.read_text()) if out_path.exists() else {}

    for name in names:
        t0 = time.time()
        try:
            ann_files = stream_annotations(name, data_dir() / "raw" / "rf100vl_ann" / name)
        except Exception as e:  # keep going; report failures
            print(f"[{name}] FAILED: {e}", file=sys.stderr, flush=True)
            profile[name] = {"error": str(e)}
            continue
        entry = {"splits": {}}
        for p in ann_files:
            split = p.parent.name
            entry["splits"][split] = profile_split(load_split(p), lo, hi)
        # eval pool = test + valid (D-05)
        pool: dict[str, int] = {}
        for split in ("test", "valid"):
            for cls, s in entry["splits"].get(split, {}).get("per_class", {}).items():
                pool[cls] = pool.get(cls, 0) + s["images_qualifying"]
        entry["eval_pool_qualifying"] = pool
        profile[name] = entry
        out_path.write_text(json.dumps(profile, indent=1))
        best = max(pool.items(), key=lambda kv: kv[1]) if pool else (None, 0)
        print(f"[{name}] {time.time() - t0:.0f}s  best class={best[0]!r} qualifying(test+valid)={best[1]}", flush=True)

    print("\nRanked (best class per dataset, test+valid images with 2-20 instances):")
    rows = []
    for name, e in profile.items():
        if "eval_pool_qualifying" not in e:
            continue
        for cls, n in e["eval_pool_qualifying"].items():
            rows.append((n, name, cls))
    for n, name, cls in sorted(rows, reverse=True)[:40]:
        print(f"  {n:5d}  {name:40s} {cls}")


if __name__ == "__main__":
    main()

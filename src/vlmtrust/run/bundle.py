"""Package result files as one zip in the results folder (on Colab, the Google Drive folder) for download.

    python -m vlmtrust.run.bundle --name <zip name> --items <paths or globs under results/>
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from vlmtrust.config import results_dir

DEFAULT_ITEMS = ["pilot", "smoke", "grid", "checks", "tool_outputs", "detector_cache", "logs", "gdino_conf_stats.json",
                 "swap_labels.json", "colab_versions.txt", "sessions.jsonl", "serving_lock_*.json"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="send_back")
    ap.add_argument("--items", nargs="*", default=DEFAULT_ITEMS)
    a = ap.parse_args()
    root = results_dir()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / a.name
        stage.mkdir()
        got = []
        for pattern in a.items:
            for src in sorted(root.glob(pattern)):
                if src.is_dir():
                    shutil.copytree(src, stage / src.name)
                    got.append(src.name + "/")
                else:
                    shutil.copy2(src, stage / src.name)
                    got.append(src.name)
        out = shutil.make_archive(str(root / a.name), "zip", stage)
    size_mb = Path(out).stat().st_size / 1e6
    print(f"included: {', '.join(got)}")
    print(f"Send back: {out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()

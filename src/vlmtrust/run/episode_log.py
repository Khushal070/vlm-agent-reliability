"""Append-only JSONL episode log with resume. One record per episode; a crash mid-write leaves at most one
truncated last line, which is ignored on read. Failed episodes go to a separate errors file and are retried."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # truncated last line after a disconnect
    return out


class EpisodeLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.err_path = self.path.with_name(self.path.stem + "_errors.jsonl")
        self.done = {r["episode_id"] for r in read_jsonl(self.path)}
        self._lock = threading.Lock()
        self._fix_trailing_newline()

    def _fix_trailing_newline(self) -> None:
        # if the file ends mid-line (killed during write), start the next record on a fresh line
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                last = f.read(1)
            if last != b"\n":
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write("\n")

    def _append(self, path: Path, rec: dict) -> None:
        with self._lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def write(self, rec: dict) -> None:
        self._append(self.path, rec)
        self.done.add(rec["episode_id"])

    def write_error(self, episode_id: str, error: str) -> None:
        self._append(self.err_path, {"episode_id": episode_id, "error": error})

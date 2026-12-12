"""Helpers shared by the server start script and the episode runner: server probing, GPU name, session log,
and the serving lock that keeps every episode of a model tag on one checkpoint + engine (D-20)."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from vlmtrust.config import results_dir

LOCK_KEYS = ("model_id", "engine", "engine_version")


def server_root(base_url: str) -> str:
    return base_url.rsplit("/v1", 1)[0]


def probe_model(base_url: str, timeout: float = 5.0) -> Optional[str]:
    """Id of the model the server at base_url serves, or None if nothing answers."""
    import requests

    try:
        r = requests.get(f"{base_url}/models", timeout=timeout)
        if r.ok:
            return r.json()["data"][0]["id"]
    except Exception:
        pass
    return None


def serving_info(base_url: str) -> dict:
    """Engine name + version from GET /version. vLLM answers {"version": ...}; our HF server adds "engine"."""
    import requests

    try:
        v = requests.get(f"{server_root(base_url)}/version", timeout=10).json()
    except Exception:
        v = {}
    return {"engine": v.get("engine", "vllm" if v else None), "engine_version": v.get("version"), "version_info": v}


def gpu_name() -> Optional[str]:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                      text=True, timeout=20)
        return out.strip().splitlines()[0]
    except Exception:
        return None


def vm_uptime_s() -> Optional[float]:
    """Seconds since the VM booted (Linux). On Colab this is the time since the session started."""
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except Exception:
        return None


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sessions_path() -> Path:
    return results_dir() / "sessions.jsonl"


def write_json_atomic(path: Path, obj: dict) -> None:
    """Write to a temp file and rename, so a disconnect never leaves half a JSON file on Drive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    for attempt in range(20):  # Windows: a scanner can hold the target for a moment (laptop runs, D-40); Linux: 1 try
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.1)


def read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        bad = path.with_name(f"{path.name}.corrupt-{int(time.time())}")
        os.replace(path, bad)
        print(f"WARNING: {path.name} was unreadable; moved to {bad.name} and starting a new one")
        return None


def lock_path(tag: str) -> Path:
    return results_dir() / f"serving_lock_{tag}.json"


class ServingMismatch(RuntimeError):
    pass


def check_lock(tag: str, serving: dict, allow_change: bool = False, write: bool = True) -> dict:
    """The first real run of a model tag writes the lock; every later run must match it on model, engine and
    engine version. A different GPU only warns (logged per episode). allow_change=True overrides, and is logged."""
    p = lock_path(tag)
    lock = read_json(p)
    now = {k: serving.get(k) for k in LOCK_KEYS}
    if lock is None:
        if write:
            write_json_atomic(p, {**now, "gpu_first": serving.get("gpu"), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "overrides": []})
        return now
    diff = {k: (lock.get(k), now[k]) for k in LOCK_KEYS if lock.get(k) != now[k]}
    if diff:
        msg = "; ".join(f"{k}: locked {a!r}, now {b!r}" for k, (a, b) in diff.items())
        if not allow_change:
            raise ServingMismatch(
                f"Serving differs from {p.name} ({msg}). Every {tag} episode must come from one checkpoint and engine "
                f"(D-20). Start the locked engine, or pass --allow-serving-change if this is a deliberate, logged change.")
        lock.setdefault("overrides", []).append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "diff": msg})
        if write:
            write_json_atomic(p, lock)
        print(f"WARNING: serving change allowed by flag and logged in {p.name}: {msg}")
    if serving.get("gpu") and lock.get("gpu_first") and serving["gpu"] != lock["gpu_first"]:
        print(f"NOTE: GPU differs from the first run ({lock['gpu_first']} -> {serving['gpu']}); recorded per episode.")
    return now

"""Start the Qwen server for this session in the background and wait until it answers (Colab or any Linux GPU VM).

    python -m vlmtrust.serve.start                # vLLM (default)
    python -m vlmtrust.serve.start --engine hf    # fallback: same AWQ checkpoint in HF transformers (D-20)

- If a server already answers on the port, it is reused; if one is still starting, the script waits for it.
  So re-running the notebook cell is safe.
- Refuses to start an engine that differs from results/serving_lock_<tag>.json (one engine per study, D-20).
- vLLM only, at most 3 launches: if vLLM rejects --mm-processor-kwargs, retry without it (inputs are already inside
  those pixel bounds); if startup runs out of GPU memory, retry with --enforce-eager (no CUDA graphs). Both are logged.
- Then one self-test request on a manifest image. The reply is printed and checked for garbage output.
- Appends one record per start to results/sessions.jsonl. VM uptime at ready is the session's setup time (D-27).
Server output: results/logs/server_<engine>_<time>.log (on Drive). The script returns right after the self-test; the
server keeps running detached in the background (own session, stdin from /dev/null, output only to the log file).
Holding no file descriptor of the notebook's terminal is what lets the Colab cell finish (D-27).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import time
from pathlib import Path

from vlmtrust.config import ROOT, load_experiment, load_models, results_dir
from vlmtrust.serve.common import (ServingMismatch, append_jsonl, gpu_name, lock_path, probe_model, read_json,
                                   serving_info, sessions_path, vm_uptime_s)

OOM_MARKERS = ("out of memory", "outofmemoryerror", "no available memory for the cache blocks")
MM_KWARG_MARKERS = ("mm_processor_kwargs", "min_pixels", "max_pixels")
SERVER_PATTERNS = ("vllm serve", "vlmtrust.serve.hf_server")


def vllm_cmd(m: dict, extra: list[str], mm_kwargs: bool = True) -> list[str]:
    v = m["vllm"]
    cmd = ["vllm", "serve", m["model_id"],
           "--revision", m["revision"], "--tokenizer-revision", m["revision"],  # pinned Hub commit (D-31)
           "--dtype", v["dtype"],
           "--max-model-len", str(m["max_model_len"]),
           "--gpu-memory-utilization", str(v["gpu_memory_utilization"]),
           "--max-num-seqs", str(v["max_num_seqs"]),
           "--limit-mm-per-prompt", json.dumps({"image": v["limit_images_per_prompt"]})]
    if mm_kwargs:
        cmd += ["--mm-processor-kwargs", json.dumps(v["mm_processor_kwargs"])]
    return cmd + ["--seed", str(v["seed"]), "--port", str(m["port"])] + extra


def server_pids() -> list[int]:
    """Server processes already alive on this VM (e.g. still starting from an earlier run of the cell). Linux only."""
    pids = []
    for pat in SERVER_PATTERNS:
        try:
            out = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True, timeout=10).stdout
            pids += [int(x) for x in out.split()]
        except Exception:
            pass
    return sorted(set(pids))


def launch(cmd: list[str], log_path: Path) -> subprocess.Popen:
    """Start the server fully detached from this process and from the notebook's terminal.

    stdin must not be inherited: Colab's `!` runs a command on a pseudo-terminal and the cell only finishes when every
    process holding that terminal has closed it. A server that inherits stdin keeps it open forever, so the cell hangs
    after the self-test (Phase-1 bug). stdout/stderr go to the log file; start_new_session=True puts the server in its
    own session, so interrupting the cell does not kill it. Nothing here changes what the server computes.
    """
    with open(log_path, "w", encoding="utf-8") as logf:
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                start_new_session=True, close_fds=True)


def hf_cmd(m: dict) -> list[str]:
    return [sys.executable, "-m", "vlmtrust.serve.hf_server", "--model", m["model_id"], "--revision", m["revision"],
            "--port", str(m["port"]),
            "--dtype", m["hf"]["dtype"], "--attn", m["hf"]["attn_implementation"],
            "--max-model-len", str(m["max_model_len"])]


def ensure_hf_deps() -> None:
    try:
        import gptqmodel  # noqa: F401
    except ImportError:
        print("Installing the HF fallback stack (requirements-hf.txt). This replaces vLLM's torch in this VM.", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "-r", str(ROOT / "requirements-hf.txt")])


def tail(path: Path, n: int = 60) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except FileNotFoundError:
        return ""


def last_line(path: Path) -> str:
    lines = [ln for ln in tail(path, 5).splitlines() if ln.strip()]
    return lines[-1][:200] if lines else ""


def wait_ready(proc: subprocess.Popen, base_url: str, timeout: float, log_path: Path) -> str:
    t0 = last_print = time.time()
    while time.time() - t0 < timeout:
        if probe_model(base_url):
            return "ready"
        if proc.poll() is not None:
            return "exited"
        if time.time() - last_print >= 60:
            print(f"  ... {time.time() - t0:.0f}s: {last_line(log_path)}", flush=True)
            last_print = time.time()
        time.sleep(5)
    return "timeout"


def looks_degenerate(text: str) -> bool:
    """Empty, mostly non-letters (e.g. '!!!!!!'), or one or two distinct characters."""
    t = text.strip()
    if not t:
        return True
    letters = sum(ch.isalpha() for ch in t)
    return letters < 0.5 * len(t) or len(set(t)) <= 2


def self_test(base_url: str, model: str, cfg: dict) -> dict:
    import requests
    from PIL import Image

    content = []
    try:
        from vlmtrust.data.build_manifest import image_path, load_manifest

        img = Image.open(image_path(load_manifest("coco")[0])).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        content.append({"type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}})
        q = "Describe this image in one sentence."
    except Exception as e:  # images not prepared yet (cell 3)
        print(f"  (self-test without image: {type(e).__name__})")
        q = "Say hello in one sentence."
    content.append({"type": "text", "text": q})
    # same request shape as an episode turn (temperature, seed, penalty, stop), so a parameter the server rejects
    # fails here, before any episode, instead of in every episode
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0.0,
            "max_tokens": 64, "seed": cfg["agent"]["seed"], "repetition_penalty": cfg["agent"]["repetition_penalty"],
            "stop": ["Observation:"]}
    t0 = time.time()
    r = requests.post(f"{base_url}/chat/completions", json=body, timeout=600)
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"] or ""
    return {"question": q, "reply": text, "latency_s": round(time.time() - t0, 1), "ok": not looks_degenerate(text),
            "with_image": len(content) == 2}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--model", default="qwen", choices=["qwen"])
    ap.add_argument("--allow-serving-change", action="store_true", help="start an engine that differs from the lock")
    args = ap.parse_args()
    cfg = load_experiment()
    m = load_models()[args.model]
    base = m["base_url"]
    engine_name = {"vllm": "vllm", "hf": "transformers"}[args.engine]

    lock = read_json(lock_path(m["tag"]))
    if lock and lock.get("engine") != engine_name and not args.allow_serving_change:
        raise SystemExit(f"The study is locked to engine {lock.get('engine')!r} ({lock_path(m['tag']).name}); "
                         f"refusing to start {engine_name!r}. All {m['tag']} episodes must come from one engine (D-20).")

    running = probe_model(base)
    t_launch = time.time()
    extra: list[str] = []
    mm_kwargs = True
    log_path = None
    if not running and server_pids():
        # an earlier run of the cell started a server that is still loading: wait for it, never start a second one
        print(f"A server process is already starting (pids {server_pids()}); waiting for it.", flush=True)
        while not probe_model(base) and server_pids() and time.time() - t_launch < m["startup_timeout_s"]:
            time.sleep(10)
        running = probe_model(base)
        if not running:
            raise SystemExit("That server never became ready. Restart the runtime (Runtime > Restart session), "
                             "re-run cells 1, 2, 6, and send me the newest file in results/logs/.")
    if running:
        print(f"Server already running: {running}")
        if running != m["model_id"]:
            raise SystemExit(f"It serves {running!r}, not {m['model_id']!r}. Restart the runtime and re-run this cell.")
    else:
        if args.engine == "hf":
            ensure_hf_deps()
        status = "not started"
        for _ in range(1 if args.engine == "hf" else 3):
            stamp = time.strftime("%Y%m%d-%H%M%S")
            log_path = results_dir() / "logs" / f"server_{args.engine}_{stamp}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = vllm_cmd(m, extra, mm_kwargs) if args.engine == "vllm" else hf_cmd(m)
            print("$ " + " ".join(cmd), flush=True)
            print(f"  log: {log_path}", flush=True)
            proc = launch(cmd, log_path)
            status = wait_ready(proc, base, m["startup_timeout_s"], log_path)
            if status == "ready":
                break
            if proc.poll() is None:
                proc.terminate()
            log_tail = tail(log_path)
            print(f"\nServer {status}. Last log lines:\n{log_tail}\n", flush=True)
            low = log_tail.lower()
            if status != "exited" or args.engine != "vllm":
                break
            if mm_kwargs and any(k in low for k in MM_KWARG_MARKERS):
                # the pixel bounds only size vLLM's memory profiling; inputs are already inside them (D-20)
                print("vLLM rejected --mm-processor-kwargs: retrying without it (inputs unchanged).", flush=True)
                mm_kwargs = False
            elif "--enforce-eager" not in extra and any(k in low for k in OOM_MARKERS):
                print("Out of GPU memory at startup: retrying with --enforce-eager (no CUDA graphs).", flush=True)
                extra = extra + ["--enforce-eager"]
            else:
                break
            time.sleep(10)  # let the GPU memory free up
        if status != "ready":
            if args.engine == "vllm":
                print("vLLM did not start on this GPU. If the log shows an out-of-memory error (even with "
                      "--enforce-eager) or an unsupported GPU / kernel error, switch to the fallback: set ENGINE = 'hf' "
                      "in cell 6 and re-run it. Do this only before any episode has run (the first stage run locks "
                      "the engine). Send me the log file above either way.")
            else:
                print("The HF fallback did not start either. Send me the log file above.")
            sys.exit(1)
        print(f"READY after {time.time() - t_launch:.0f}s: {probe_model(base)}", flush=True)

    info = serving_info(base)
    st = self_test(base, m["model_id"], cfg)
    print(f"Self-test ({st['latency_s']}s): {st['question']!r} -> {st['reply']!r}")
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "engine": info["engine"], "engine_version": info["engine_version"],
           "model_id": m["model_id"], "gpu": gpu_name(), "reused_running_server": bool(running),
           "server_startup_s": None if running else round(time.time() - t_launch, 1),
           # setup time is only measured when this run brought the server up (a reused server would inflate it)
           "vm_uptime_at_ready_s": None if running else vm_uptime_s(), "vm_uptime_now_s": vm_uptime_s(),
           "extra_args": extra, "mm_processor_kwargs_used": mm_kwargs if args.engine == "vllm" and not running else None,
           "log": str(log_path) if log_path else None, "self_test": st}
    append_jsonl(sessions_path(), rec)
    up = rec["vm_uptime_at_ready_s"]
    print(f"GPU: {rec['gpu']}; engine: {info['engine']} {info['engine_version']}"
          + (f"; VM up for {up / 60:.1f} min (session setup time)" if up else ""))
    if not st["ok"]:
        print("WARNING: the self-test reply looks like garbage (empty or mostly non-letters). Do NOT run episodes. "
              "Send me the reply and the server log.")
        sys.exit(2)
    pids = server_pids()
    print(f"Server is running in the background (pids {pids or 'unknown'}); log: {rec['log'] or 'see earlier session'}. "
          f"This cell is done. To stop the server: !pkill -f 'vllm serve'")


if __name__ == "__main__":
    try:
        main()
    except ServingMismatch as e:
        raise SystemExit(str(e))
    sys.stdout.flush()

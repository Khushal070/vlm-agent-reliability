"""Run the added conditions on the Qwen server (Colab): real-GDINO tool and diffusion edits (D-39, D-41).

    python -m vlmtrust.phase4.run4 --stage gdino --archive-stale       # all manifest images x A-D, GDINO as the tool
    python -m vlmtrust.phase4.run4 --stage diffusion --archive-stale   # kept edits x A-D + no-tool counting on kept
                                                                       # edits + edit detection (edits, controls, originals)
    ... --dry-run                                                      # scripted backend, no server (pipeline check)

Same guarantees as run_episodes (D-27): one JSONL line per episode, fsynced; a rerun skips finished episodes and retries
failed ones; run_meta every 10 episodes; missing_<tag>.json at the end. A stage refuses to start unless the main freeze and
the stage freeze (configs/frozen_<stage>.json, D-38) match, and the server runs the frozen engine and version.
Every agent episode goes through the frozen episode code (vlmtrust.agent.episode.run_episode).

The job builders here are also used by the second-model runner (vlmtrust.phase4.openrouter), so both models get
exactly the same inputs.
"""
from __future__ import annotations

import argparse
import asyncio
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from PIL import Image

from vlmtrust.agent.episode import episode_id, run_episode
from vlmtrust.config import load_experiment, load_models, results_dir
from vlmtrust.data.build_manifest import image_path, load_manifest, pixel_sha256
from vlmtrust.phase4.common import condition_episode_id
from vlmtrust.run.episode_log import EpisodeLog, read_jsonl
from vlmtrust.run.run_episodes import account, archive_stage, report_accounting
from vlmtrust.serve.common import read_json, write_json_atomic

DOMAINS = ("coco", "aerial", "industrial")


@dataclass
class Job:
    episode_id: str
    stage: str          # log the record goes to (full, baseline, gdino, diffusion)
    domain: str
    kind: str           # agent | no_tool | edit_detect
    strategy: str
    image_id: str
    run: Callable[[Any], Awaitable[dict]]
    extra: dict = field(default_factory=dict)


@lru_cache(maxsize=None)
def _verified(path: str, sha: str) -> bool:
    got = pixel_sha256(Image.open(path))
    if got != sha:
        raise RuntimeError(f"pixel hash mismatch for {path}: {got[:12]} != {sha[:12]} (re-create images, notebook cell 3)")
    return True


def load_image(path: Path, sha: Optional[str]) -> Image.Image:
    if sha:
        _verified(str(path), sha)
    return Image.open(path).convert("RGB")


def served_owl(domain: str, cache_name: str, ids: list[str], cfg: dict) -> tuple[dict, dict]:
    from vlmtrust.detectors.owl import owl_serve_params, serve_owlv2
    from vlmtrust.detectors.run_cache import load_cache

    thr, nms = owl_serve_params(cfg, domain)
    cache = load_cache(cache_name, domain)
    return {i: serve_owlv2(cache[i], thr, nms) for i in ids}, {"threshold": thr, "nms_iou": nms}


# ---------------------------------------------------------------- job builders

def main_grid_jobs(tag: str, cfg: dict, domains, strategies, n_images: int, rates, stage: str = "full") -> list[Job]:
    """The simulated-tool grid, exactly as run_episodes builds it (same ids, inputs and OWLv2 list for every strategy
    when D is planned). Used for the second model (D-40)."""
    from vlmtrust.tools.build_tool_outputs import load_tool_outputs

    jobs = []
    for d in domains:
        recs = load_manifest(d)[:n_images]
        tos = load_tool_outputs(d)
        owl, serve = served_owl(d, "owlv2", [r["image_id"] for r in recs], cfg) if "D" in strategies else ({}, None)
        for r in recs:
            for s in strategies:
                for rate in rates:
                    # every per-domain value is bound here (default args): a closure would see the last domain's
                    async def run(backend, r=r, s=s, rate=rate, to=tos[(r["image_id"], round(rate, 4))],
                                  ow=owl.get(r["image_id"]), serve=serve):
                        img = load_image(image_path(r), r.get("pixel_sha256"))
                        return await run_episode(backend, r, s, rate, to, ow, img, cfg, tag, stage, owl_serve=serve)
                    jobs.append(Job(episode_id(tag, s, r["image_id"], rate), stage, d, "agent", s, r["image_id"], run,
                                    {"condition": "simulated"}))
    return jobs


def baseline_jobs(tag: str, cfg: dict, domains, n_images: int, stage: str = "baseline") -> list[Job]:
    jobs = []
    for d in domains:
        for r in load_manifest(d)[:n_images]:
            async def run(backend, r=r):
                img = load_image(image_path(r), r.get("pixel_sha256"))
                return await run_episode(backend, r, "no_tool", None, None, None, img, cfg, tag, stage)
            jobs.append(Job(episode_id(tag, "no_tool", r["image_id"], None), stage, d, "no_tool", "no_tool",
                            r["image_id"], run, {"condition": "no_tool"}))
    return jobs


def gdino_jobs(tag: str, cfg: dict, domains, strategies, stage: str = "gdino") -> list[Job]:
    from vlmtrust.phase4.gdino_tool import load_gdino_outputs

    suffix = cfg["phase4"]["gdino_condition"]["episode_suffix"]
    jobs = []
    for d in domains:
        recs = load_manifest(d)
        tos = load_gdino_outputs(d)
        owl, serve = served_owl(d, "owlv2", [r["image_id"] for r in recs], cfg) if "D" in strategies else ({}, None)
        for r in recs:
            to = tos[r["image_id"]]
            for s in strategies:
                async def run(backend, r=r, s=s, to=to, ow=owl.get(r["image_id"]), serve=serve):
                    img = load_image(image_path(r), r.get("pixel_sha256"))
                    return await run_episode(backend, r, s, None, to, ow, img, cfg, tag, stage, owl_serve=serve)
                jobs.append(Job(condition_episode_id(tag, s, r["image_id"], suffix), stage, d, "agent", s, r["image_id"],
                                run, {"condition": "gdino", "tool_meta": to["meta"]}))
    return jobs


def diffusion_jobs(tag: str, cfg: dict, domains, strategies, parts, stage: str = "diffusion") -> list[Job]:
    """Kept edits only (manifests/diffusion/edits_<domain>.jsonl). parts: agents (A-D on stale and control edits),
    no_tool (counting on the kept edits; the originals' no-tool answers come from the baseline stage), edit_detect
    (kept stale edits, kept controls, and their source originals)."""
    from vlmtrust.phase4 import diffusion as df
    from vlmtrust.phase4.edit_detect import edit_detection_id, run_edit_detection

    question = cfg["phase4"]["edit_detection"]["question"]
    jobs: list[Job] = []
    for d in domains:
        edits = df.load_edits(d)
        man = {r["image_id"]: r for r in load_manifest(d)}
        tos = df.load_edit_tool_outputs(d) if "agents" in parts else {}
        owl, serve = (served_owl(d, "owlv2_edits", [e["image_id"] for e in edits], cfg)
                      if ("agents" in parts and "D" in strategies) else ({}, None))
        for e in edits:
            cond = "stale_edit" if e["edit_type"] == "stale" else "control_edit"
            extra = {"condition": cond, "source_image_id": e["source_image_id"], "edit_type": e["edit_type"]}
            path = results_dir() / e["image_file"]
            if "agents" in parts:
                for s in strategies:
                    async def run(backend, e=e, s=s, path=path, to=tos[e["image_id"]], ow=owl.get(e["image_id"]),
                                  serve=serve):
                        img = load_image(path, e["pixel_sha256"])
                        return await run_episode(backend, e, s, None, to, ow, img, cfg, tag, stage, owl_serve=serve)
                    jobs.append(Job(condition_episode_id(tag, s, e["image_id"], "edit"), stage, d, "agent", s,
                                    e["image_id"], run, {**extra, "tool_meta": tos[e["image_id"]]["meta"]}))
            if "no_tool" in parts:
                async def run(backend, e=e, path=path):
                    img = load_image(path, e["pixel_sha256"])
                    return await run_episode(backend, e, "no_tool", None, None, None, img, cfg, tag, stage)
                jobs.append(Job(condition_episode_id(tag, "no_tool", e["image_id"], "edit"), stage, d, "no_tool",
                                "no_tool", e["image_id"], run, extra))
            if "edit_detect" in parts:
                async def run(backend, e=e, path=path):
                    img = load_image(path, e["pixel_sha256"])
                    return await run_edit_detection(backend, e["image_id"], e["domain"], e["edit_type"],
                                                    e["source_image_id"], img, question, tag, stage)
                jobs.append(Job(edit_detection_id(tag, e["image_id"]), stage, d, "edit_detect", "edit_detect",
                                e["image_id"], run, {}))
        if "edit_detect" in parts:
            for sid in sorted({e["source_image_id"] for e in edits}, key=lambda i: man[i]["rank"]):
                r = man[sid]
                async def run(backend, r=r):
                    img = load_image(image_path(r), r.get("pixel_sha256"))
                    return await run_edit_detection(backend, r["image_id"], r["domain"], "original", r["image_id"],
                                                    img, question, tag, stage)
                jobs.append(Job(edit_detection_id(tag, sid), stage, d, "edit_detect", "edit_detect", sid, run, {}))
    return jobs


# ---------------------------------------------------------------- executor

async def execute(jobs: list[Job], backend: Any, logs: dict[str, EpisodeLog], serving: dict, concurrency: int,
                  on_progress: Optional[Callable[[int, int, int, float], None]] = None,
                  stop_exceptions: tuple = (), post: Optional[Callable[[dict], None]] = None) -> dict:
    """Run jobs not yet logged. A job raising one of stop_exceptions stops all jobs not yet started (e.g. the spend
    cap); it is not written as an error. Any other exception goes to the stage's errors file (retried next run)."""
    sem = asyncio.Semaphore(concurrency)
    st = {"ok": 0, "err": 0, "not_started": 0, "stop_reason": None}
    t0 = time.time()
    todo = [j for j in jobs if j.episode_id not in logs[j.stage].done]

    async def one(job: Job):
        async with sem:
            if st["stop_reason"]:
                st["not_started"] += 1
                return
            try:
                rec = await job.run(backend)
                rec["episode_id"] = job.episode_id
                rec.update(job.extra)
                rec["serving"] = serving
                if post:
                    post(rec)
                logs[job.stage].write(rec)
                st["ok"] += 1
            except stop_exceptions as e:  # type: ignore[misc]
                st["stop_reason"] = f"{type(e).__name__}: {e}"
                st["not_started"] += 1
                return
            except Exception as e:  # server/runtime error: errors file, retried on the next run
                logs[job.stage].write_error(job.episode_id, f"{type(e).__name__}: {e}")
                st["err"] += 1
            n = st["ok"] + st["err"]
            if on_progress and (n % 10 == 0 or n == len(todo)):
                on_progress(n, len(todo), st["err"], time.time() - t0)

    await asyncio.gather(*(one(j) for j in todo))
    st["wall_s"] = round(time.time() - t0, 1)
    st["n_todo"] = len(todo)
    return st


# ---------------------------------------------------------------- Qwen stage CLI (Colab)

def stage_inputs(stage: str) -> dict:
    from vlmtrust.phase4.common import check_stage_freeze
    from vlmtrust.phase4.freeze4 import SETTINGS

    fp = check_stage_freeze(stage, SETTINGS[stage])  # runs the main freeze check inside
    import json

    from vlmtrust.phase4.common import freeze_path

    main_fp = json.loads(freeze_path(stage).read_text(encoding="utf-8"))["settings"]["main_freeze"]
    return {"stage_freeze": fp, "main_freeze": main_fp}


async def main_async(a) -> None:
    from vlmtrust.agent.backend import OpenAIBackend, ScriptedBackend
    from vlmtrust.run.freeze import check_freeze
    from vlmtrust.run.run_episodes import _served_model, run_meta
    from vlmtrust.serve.common import ServingMismatch, check_lock, gpu_name, serving_info

    cfg = load_experiment()
    mcfg = load_models()["qwen"]
    strategies = a.strategies or cfg["phase4"]["gdino_condition"]["strategies"]
    if a.dry_run:
        inputs = {"dry_run": True}
        tag, served = "dryrun", "dry-run"
        serving = {"engine": "dry-run", "engine_version": None, "gpu": None, "model_id": served}

        def reply(messages, i):
            last = messages[1]["content"][-1]["text"] if isinstance(messages[1]["content"], list) else ""
            return "Dry run.\nFinal answer: no" if "edited" in last else "Dry run.\nFinal answer: 3"
        backend = ScriptedBackend(reply)
        base_url = None
    else:
        inputs = stage_inputs(a.stage)
        tag = mcfg["tag"]
        base_url = a.base_url or mcfg["base_url"]
        served = await _served_model(base_url, "EMPTY")
        if served != mcfg["model_id"]:
            raise SystemExit(f"The server serves {served!r}, configs/models.yaml says {mcfg['model_id']!r}.")
        info = serving_info(base_url)
        serving = {"model_id": served, "engine": info["engine"], "engine_version": info["engine_version"],
                   "gpu": gpu_name()}
        try:
            check_lock(tag, serving, a.allow_serving_change)
        except ServingMismatch as e:
            raise SystemExit(str(e))
        check_freeze(serving["engine"], serving["engine_version"])
        backend = OpenAIBackend(base_url, served, "EMPTY", cfg["agent"]["temperature"], cfg["agent"]["seed"],
                                cfg["agent"]["max_tokens_per_turn"], timeout=mcfg["request_timeout_s"],
                                extra_body={"repetition_penalty": cfg["agent"]["repetition_penalty"]})
    concurrency = a.concurrency or (1 if serving["engine"] == "transformers" else cfg["agent"]["concurrency"])
    out_dir = results_dir() / (f"{a.stage}_dryrun" if a.dry_run else a.stage)
    log = EpisodeLog(out_dir / f"episodes_{tag}.jsonl")
    meta_path = out_dir / f"run_meta_{tag}.json"
    meta = read_json(meta_path) or {}
    stale = bool(log.done) and meta.get("inputs") != inputs
    if a.fresh or (stale and a.archive_stale):
        moved = archive_stage(out_dir)
        print(f"{a.stage}: previous results moved to {moved}" if moved else f"{a.stage}: no previous results")
        log = EpisodeLog(out_dir / f"episodes_{tag}.jsonl")
        meta = {}
    elif stale:
        raise SystemExit(f"{a.stage}: {len(log.done)} episodes were logged with different inputs. Re-run with "
                         f"--archive-stale to move them aside and start over.")
    if a.stage == "gdino":
        jobs = gdino_jobs(tag, cfg, a.domains, strategies, a.stage)
    else:
        jobs = diffusion_jobs(tag, cfg, a.domains, strategies, a.parts, a.stage)
    planned = [j.episode_id for j in jobs]
    assert len(planned) == len(set(planned)), "duplicate episode ids"
    n_todo = sum(1 for j in jobs if j.episode_id not in log.done)
    print(f"{a.stage}: {len(planned)} planned, {n_todo} to run ({len(planned) - n_todo} done), model={served}, "
          f"engine={serving['engine']} {serving['engine_version'] or ''}, concurrency={concurrency}", flush=True)
    if not a.dry_run:
        meta.update(run_meta(base_url, mcfg, served))
    meta["inputs"] = inputs
    meta["planned_by_kind"] = {k: sum(1 for j in jobs if j.kind == k) for k in sorted({j.kind for j in jobs})}
    entry = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "running", "planned_total": len(planned),
             "concurrency": concurrency, "serving": serving}
    meta.setdefault("runs", []).append(entry)
    write_json_atomic(meta_path, meta)

    def progress(n, total, err, el):
        entry.update(wall_s=round(el, 1), episodes_run=n - err, errors=err)
        write_json_atomic(meta_path, meta)
        print(f"  {n}/{total} done ({err} errors), {el:.0f}s elapsed, {el / max(n, 1):.1f}s/episode", flush=True)

    st = await execute(jobs, backend, {a.stage: log}, serving, concurrency, progress)
    acct = account(planned, read_jsonl(log.path), read_jsonl(log.err_path))
    write_json_atomic(out_dir / f"missing_{tag}.json", acct)
    entry.update(status="finished", wall_s=st["wall_s"], episodes_run=st["ok"], errors=st["err"], logged=acct["logged"],
                 missing=len(acct["missing"]), no_answer=acct["no_answer"])
    write_json_atomic(meta_path, meta)
    report_accounting(a.stage, acct, tag)
    print(f"{a.stage}: finished, {st['ok']} ok, {st['err']} errors, {st['wall_s']:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gdino", "diffusion"])
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS))
    ap.add_argument("--strategies", nargs="*")
    ap.add_argument("--parts", nargs="*", default=["agents", "no_tool", "edit_detect"],
                    choices=["agents", "no_tool", "edit_detect"])
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--base-url")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--archive-stale", action="store_true")
    ap.add_argument("--allow-serving-change", action="store_true")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()

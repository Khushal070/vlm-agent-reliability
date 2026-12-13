"""Run a stage of episodes against an OpenAI-compatible server (resumable).

    python -m vlmtrust.run.run_episodes --stage pilot            # no-tool, first 30 images/domain
    python -m vlmtrust.run.run_episodes --stage smoke            # A-D, first 3 images/domain, 30% error
    python -m vlmtrust.run.run_episodes --stage grid             # main-grid subset: A-D, first 20 images, rates 0/30/50
                                                                 # (grid/full/baseline refuse to run unless the config
                                                                 #  matches the main freeze, configs/frozen_m2.json, D-31)

Output: results/{stage}/episodes_{model_tag}.jsonl (+ _errors.jsonl), results/{stage}/run_meta_{model_tag}.json
Saving: each episode is appended + fsynced as soon as it finishes; run_meta is rewritten (atomically) every 10
episodes. A rerun skips finished episodes, so a disconnect loses at most the episodes in flight.
Resume guard: run_meta stores a fingerprint of what the model sees (prompts, manifests, tool outputs). A rerun whose
fingerprint differs refuses to resume, so a stage never mixes episodes made with different inputs. --fresh moves the
old stage folder to results/{stage}_superseded_<time>/ (kept, never deleted) and starts over.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from vlmtrust.agent.backend import OpenAIBackend
from vlmtrust.agent.episode import episode_id, run_episode
from vlmtrust.config import CONFIG_DIR, ROOT, load_experiment, load_models, results_dir
from vlmtrust.data.build_manifest import image_path, load_manifest
from vlmtrust.metrics.summaries import familiarity, smoke
from vlmtrust.run.episode_log import EpisodeLog, read_jsonl
from vlmtrust.run.freeze import FROZEN_STAGES, check_freeze
from vlmtrust.serve.common import (ServingMismatch, check_lock, gpu_name, read_json, serving_info, sessions_path,
                                   write_json_atomic)


def stage_plan(stage: str, cfg: dict) -> dict:
    if stage == "pilot":
        return {"strategies": ["no_tool"], "n_images": cfg["pilot_images_per_domain"], "rates": [None]}
    if stage == "smoke":
        return {"strategies": cfg["strategies"], "n_images": cfg["smoke_images_per_domain"], "rates": [cfg["smoke_error_rate"]]}
    if stage == "grid":
        return {"strategies": cfg["strategies"], "n_images": cfg["m2_images_per_domain"], "rates": cfg["m2_error_rates"]}
    if stage == "full":
        return {"strategies": cfg["strategies"], "n_images": cfg["images_per_domain"], "rates": cfg["error_rates"]}
    if stage == "baseline":
        return {"strategies": ["no_tool"], "n_images": cfg["images_per_domain"], "rates": [None]}
    raise ValueError(stage)


def _sha_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def input_fingerprint(domains: list[str], needs_tool: bool) -> dict:
    """Hashes of everything that changes what the model sees in an episode."""
    from vlmtrust.config import MANIFEST_DIR

    fp = {"prompts_sha": _sha_files(list((CONFIG_DIR / "prompts").glob("*"))),
          "manifests_sha": _sha_files([MANIFEST_DIR / f"{d}.jsonl" for d in domains])}
    if needs_tool:
        fp["tool_outputs_sha"] = _sha_files([results_dir() / "tool_outputs" / f"{d}.jsonl" for d in domains])
    return fp


def resume_conflict(meta: dict, fingerprint: dict, n_logged: int) -> list[str]:
    """Inputs that differ between the logged episodes and now ([] = safe to resume). Logged episodes without a stored
    fingerprint (made before it existed) always conflict."""
    if n_logged == 0:
        return []
    old = meta.get("inputs")
    if not old:
        return ["no fingerprint stored"]
    return [k for k in fingerprint if old.get(k) != fingerprint[k]]


def check_resume(meta: dict, fingerprint: dict, n_logged: int, stage: str) -> None:
    """A stage with logged episodes may only resume with the same inputs (prompts, manifests, tool outputs)."""
    diff = resume_conflict(meta, fingerprint, n_logged)
    if diff:
        raise SystemExit(f"{stage}: {n_logged} episodes were logged with different inputs ({', '.join(diff)}). "
                         f"Refusing to mix them. Re-run with --archive-stale (or --fresh) to move the old results to "
                         f"{stage}_superseded_<time>/ and start this stage over.")


def archive_stage(out_dir: Path) -> Path | None:
    """--fresh: move an existing stage folder aside (never deleted) so the stage starts from scratch."""
    if not out_dir.exists() or not any(out_dir.iterdir()):
        return None
    dst = out_dir.with_name(f"{out_dir.name}_superseded_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.rename(dst)
    return dst


def run_meta(base_url: str, model_cfg: dict, served: str) -> dict:
    import requests

    meta = {"model_id": model_cfg["model_id"], "served_model": served, "base_url": base_url,
            "python": sys.version.split()[0], "platform": platform.platform(),
            "config_sha": _sha_files(list(CONFIG_DIR.glob("*.yaml"))),
            "prompts_sha": _sha_files(list((CONFIG_DIR / "prompts").glob("*")))}
    try:
        meta["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        meta["git_commit"] = None
    try:
        root = base_url.rsplit("/v1", 1)[0]
        meta["server_version"] = requests.get(f"{root}/version", timeout=10).json()
    except Exception:
        meta["server_version"] = None
    try:
        from huggingface_hub import model_info

        meta["model_revision_sha"] = model_info(model_cfg["model_id"]).sha
    except Exception:
        meta["model_revision_sha"] = None
    try:
        import importlib.metadata as md

        meta["packages"] = {p: md.version(p) for p in ("vllm", "transformers", "torch", "gptqmodel", "accelerate",
                                                       "langgraph", "openai", "pillow") if _has(md, p)}
    except Exception:
        pass
    return meta


def _has(md, p: str) -> bool:
    try:
        md.version(p)
        return True
    except Exception:
        return False


async def _served_model(base_url: str, api_key: str) -> str:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    models = await client.models.list()
    return models.data[0].id


async def main_async(args) -> None:
    cfg = load_experiment()
    mcfg = load_models()[args.model]
    plan = stage_plan(args.stage, cfg)
    if args.strategies:
        plan["strategies"] = args.strategies
    if args.n_images:
        plan["n_images"] = args.n_images
    if args.rates:
        plan["rates"] = [float(r) for r in args.rates]

    if args.model == "openrouter" and not args.dry_run:
        # the second model runs only through the spend-capped runner (D-40)
        raise SystemExit("OpenRouter episodes run only through `python -m vlmtrust.phase4.openrouter`, which enforces "
                         "the spend cap (D-40).")
    base_url = args.base_url or mcfg["base_url"]
    api_key = os.environ.get(mcfg["api_key_env"], "") if mcfg.get("api_key_env") else "EMPTY"
    tag = mcfg["tag"]
    local_server = args.model == "qwen"
    if args.dry_run:
        # pipeline check without a server: a scripted model that always answers 3 (no tool calls)
        from vlmtrust.agent.backend import ScriptedBackend

        served, tag = "dry-run", "dryrun"
        serving = {"engine": "dry-run", "engine_version": None, "gpu": None, "model_id": served}
        backend = ScriptedBackend(lambda m, i: "Dry run.\nFinal answer: 3")
    else:
        served = args.served_model or (await _served_model(base_url, api_key) if local_server else mcfg["model_id"])
        if served != mcfg["model_id"]:
            raise SystemExit(f"The server serves {served!r}, but configs/models.yaml says {mcfg['model_id']!r}. "
                             f"Start the configured model (notebook cell 6).")
        info = serving_info(base_url) if local_server else {"engine": "api", "engine_version": None}
        serving = {"model_id": served, "engine": info["engine"], "engine_version": info["engine_version"],
                   "gpu": gpu_name() if local_server else None}
        if local_server:
            try:
                check_lock(tag, serving, args.allow_serving_change)
            except ServingMismatch as e:
                raise SystemExit(str(e))
        backend = OpenAIBackend(base_url, served, api_key, cfg["agent"]["temperature"], cfg["agent"]["seed"],
                                cfg["agent"]["max_tokens_per_turn"], timeout=mcfg["request_timeout_s"],
                                extra_body={"repetition_penalty": cfg["agent"]["repetition_penalty"]})
    # frozen stages (D-31): main-grid subset episodes are reused in the full grid, so the grid, full and baseline stages only run on
    # the frozen episode config (configs/frozen_m2.json) and the frozen engine version
    freeze_fp = None
    if args.stage in FROZEN_STAGES and args.model == "qwen" and not args.dry_run:
        freeze_fp = check_freeze(serving["engine"], serving["engine_version"])
        print(f"{args.stage}: episode config matches the M2 freeze ({freeze_fp})", flush=True)
    # the HF fallback server answers one request at a time; parallel requests would only queue and time out (D-16)
    concurrency = args.concurrency or (1 if serving["engine"] == "transformers" else cfg["agent"]["concurrency"])

    # dry runs live in their own folder, so archiving or resuming them can never touch real episodes
    out_dir = results_dir() / (f"{args.stage}_dryrun" if args.dry_run else args.stage)
    log = EpisodeLog(out_dir / f"episodes_{tag}.jsonl")
    meta_path = out_dir / f"run_meta_{tag}.json"
    fingerprint = input_fingerprint(args.domains, any(s != "no_tool" for s in plan["strategies"]))
    conflict = resume_conflict(read_json(meta_path) or {}, fingerprint, len(log.done))
    if args.fresh or (conflict and args.archive_stale):
        why = "--fresh" if args.fresh else f"inputs changed ({', '.join(conflict)})"
        moved = archive_stage(out_dir)
        print(f"{why}: previous {args.stage} results moved to {moved}" if moved else f"{why}: no previous results")
        log = EpisodeLog(out_dir / f"episodes_{tag}.jsonl")
    else:
        check_resume(read_json(meta_path) or {}, fingerprint, len(log.done), args.stage)

    jobs, planned_ids = [], []
    tool_outputs, owl, owl_serve = {}, {}, {}
    for d in args.domains:
        recs = load_manifest(d)[: plan["n_images"]]
        needs_tool = any(s != "no_tool" for s in plan["strategies"])
        if needs_tool:
            from vlmtrust.tools.build_tool_outputs import load_tool_outputs

            tool_outputs[d] = load_tool_outputs(d)
        if "D" in plan["strategies"]:
            from vlmtrust.detectors.owl import owl_serve_params, serve_owlv2
            from vlmtrust.detectors.run_cache import load_cache

            thr, nms = owl_serve_params(cfg, d)  # frozen per-domain threshold + class-wise NMS (D-29)
            owl_serve[d] = {"threshold": thr, "nms_iou": nms}
            cache = load_cache("owlv2", d)
            owl[d] = {r["image_id"]: serve_owlv2(cache[r["image_id"]], thr, nms) for r in recs}
        for r in recs:
            for s in plan["strategies"]:
                for rate in (plan["rates"] if s != "no_tool" else [None]):
                    eid = episode_id(tag, s, r["image_id"], rate)
                    planned_ids.append(eid)
                    if eid not in log.done:
                        jobs.append((d, r, s, rate))
    total_planned = len(planned_ids)
    reuse = None
    if args.stage == "full" and args.model == "qwen" and not args.dry_run and cfg["phase4"]["full_grid"]["reuse_m2_grid"]:
        # the 720 main-grid subset episodes are part of the full grid: copied verbatim after four checks, then skipped (D-37)
        from vlmtrust.run.m2_reuse import seed_full_from_grid

        reuse = seed_full_from_grid(log, planned_ids, tag, freeze_fp, fingerprint, results_dir() / "grid")
        jobs = [j for j in jobs if episode_id(tag, j[2], j[1]["image_id"], j[3]) not in log.done]
        print(f"full: {reuse['n_records']} M2 episodes reused ({reuse['n_appended_this_run']} copied now, sha256 "
              f"{reuse['sha256'][:16]}... verified)", flush=True)
    print(f"{args.stage}: {len(jobs)} episodes to run ({total_planned - len(jobs)} already done), model={served}, "
          f"engine={serving['engine']} {serving['engine_version'] or ''}, gpu={serving['gpu']}, concurrency={concurrency}",
          flush=True)

    # run_meta is saved before the first episode and every 10 episodes, so a disconnect keeps the timing so far
    meta = read_json(meta_path) or {}
    meta.update(run_meta(base_url, mcfg, served) if not args.dry_run else {"dry_run": True})
    meta["inputs"] = fingerprint
    if freeze_fp:
        meta["freeze_fingerprint"] = freeze_fp
    if reuse:
        meta["reused_from_grid"] = reuse
    t_start = time.time()
    run_entry = {"started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t_start)), "status": "running",
                 "wall_s": 0.0, "episodes_run": 0, "errors": 0, "concurrency": concurrency,
                 "planned_total": total_planned, "serving": serving}
    meta.setdefault("runs", []).append(run_entry)
    write_json_atomic(meta_path, meta)

    sem = asyncio.Semaphore(concurrency)
    n_ok = n_err = 0

    async def one(d, r, s, rate):
        nonlocal n_ok, n_err
        async with sem:
            eid = episode_id(tag, s, r["image_id"], rate)
            try:
                img = Image.open(image_path(r)).convert("RGB")
                primary = tool_outputs[d][(r["image_id"], round(rate, 4))] if rate is not None else None
                rec = await run_episode(backend, r, s, rate, primary, owl.get(d, {}).get(r["image_id"]),
                                        img, cfg, tag, args.stage, owl_serve=owl_serve.get(d))
                rec["serving"] = serving
                log.write(rec)
                n_ok += 1
            except Exception as e:  # server/runtime error: errors file, retried on the next run, reported as missing
                log.write_error(eid, f"{type(e).__name__}: {e}")
                n_err += 1
            done = n_ok + n_err
            if done % 10 == 0 or done == len(jobs):
                el = time.time() - t_start
                run_entry.update(wall_s=round(el, 1), episodes_run=n_ok, errors=n_err)
                write_json_atomic(meta_path, meta)
                print(f"  {done}/{len(jobs)} done ({n_err} errors), {el:.0f}s elapsed, {el / max(done, 1):.1f}s/episode", flush=True)

    await asyncio.gather(*(one(*j) for j in jobs))
    wall = time.time() - t_start
    eps = read_jsonl(log.path)
    acct = account(planned_ids, eps, read_jsonl(log.err_path))
    write_json_atomic(out_dir / f"missing_{tag}.json", acct)
    run_entry.update(status="finished", wall_s=round(wall, 1), episodes_run=n_ok, errors=n_err,
                     logged=acct["logged"], missing=len(acct["missing"]), no_answer=acct["no_answer"])
    write_json_atomic(meta_path, meta)
    report_accounting(args.stage, acct, tag)
    if args.stage in ("pilot", "baseline"):
        rows = familiarity(eps, out_dir / "familiarity.csv", cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"])
        for r in rows:
            print(r)
        report_parse_check(rows, cfg["checks"]["max_parse_failure_rate"])
    if args.stage == "smoke":
        planned = planned_episodes(cfg, {d: len(load_manifest(d)) for d in args.domains})
        run_walls = [x for x in meta["runs"] if x["episodes_run"] > 0]
        wall_total = sum(x["wall_s"] for x in run_walls)
        n_total = sum(x["episodes_run"] for x in run_walls)
        setup_s = latest_setup_s()
        rows, proj = smoke(eps, out_dir / "smoke_summary.csv", wall_total * len(eps) / max(n_total, 1), planned,
                           setup_s=setup_s, session_hours=cfg["compute"]["session_hours"])
        for r in rows:
            print(r)
        print("\nProjection (smoke_summary_projection.csv):")
        for p in proj:
            print(p)
    print(f"{args.stage}: finished, {n_ok} ok, {n_err} errors, {wall:.0f}s")


def account(planned_ids: list[str], eps: list[dict], errors: list[dict]) -> dict:
    """Planned vs logged episodes of this stage. Nothing is dropped silently: an episode is either in the log (with
    no_answer_reason if it has no answer) or listed here as missing with its last error (retried on the next run)."""
    planned = set(planned_ids)
    logged = {e["episode_id"]: e for e in eps if e["episode_id"] in planned}
    last_err = {r["episode_id"]: r["error"] for r in errors}
    reasons = Counter(e.get("no_answer_reason") for e in logged.values())
    return {"planned": len(planned), "logged": len(logged),
            "missing": [{"episode_id": i, "last_error": last_err.get(i)} for i in sorted(planned - set(logged))],
            "no_answer": {k: v for k, v in sorted(reasons.items(), key=lambda kv: str(kv[0])) if k},
            "empty_turns": sum(e.get("n_empty_turns", 0) for e in logged.values())}


def report_accounting(stage: str, acct: dict, tag: str) -> None:
    na = acct["no_answer"]
    print(f"{stage}: {acct['planned']} planned, {acct['logged']} logged, {len(acct['missing'])} missing.")
    if na:
        print(f"  No parsed answer in {sum(na.values())} logged episodes ({', '.join(f'{k} {v}' for k, v in na.items())}). "
              f"They stay in the data, count as wrong, and are reported by reason.")
    if acct["missing"]:
        print(f"  WARNING: {len(acct['missing'])} planned episodes are not in the log (server or runtime errors). "
              f"Re-run this cell to retry them. Last errors: {stage}/missing_{tag}.json")


def report_parse_check(rows: list[dict], max_rate: float) -> bool:
    """Pilot acceptance (D-28): parse failures below max_rate in every domain."""
    bad = [r for r in rows if r["parse_failure_rate"] >= max_rate]
    for r in rows:
        print(f"  parse check {r['domain']}: {r['parse_failures']}/{r['n_images']} failures "
              f"({r['parse_failure_rate']:.1%}) -> {'FAIL' if r in bad else 'PASS'} (limit < {max_rate:.0%})")
    if bad:
        print("PARSE CHECK FAILED. Do not run the grid. Read the unparsed replies in results/pilot/ first.")
    return not bad


def planned_episodes(cfg: dict, n_images: dict[str, int]) -> dict[str, int]:
    """Episode counts of the stages still to run, from each domain's actual manifest size (aerial has fewer than 60,
    D-05b). The 40-image row is the cut rule (60 -> 40 before any condition)."""
    s = len(cfg["strategies"])
    cap = lambda k: sum(min(cfg[k], n) for n in n_images.values())  # noqa: E731
    full = cap("images_per_domain") * len(cfg["error_rates"]) * s
    m2 = cap("m2_images_per_domain") * len(cfg["m2_error_rates"]) * s
    overlap = sum(min(cfg["m2_images_per_domain"], cfg["images_per_domain"], n) for n in n_images.values()) * \
        len(set(cfg["m2_error_rates"]) & set(cfg["error_rates"])) * s
    return {
        "m2_grid": m2,
        "full_grid": full,
        "full_grid_if_m2_episodes_reused": full - overlap,
        "full_grid_40_images": cap("images_per_domain_if_too_slow") * len(cfg["error_rates"]) * s,
        "no_tool_baseline_60": cap("images_per_domain"),
    }


def latest_setup_s() -> float | None:
    """VM uptime when the server became ready in the most recent session (results/sessions.jsonl)."""
    recs = [r for r in read_jsonl(sessions_path()) if r.get("vm_uptime_at_ready_s")]
    return recs[-1]["vm_uptime_at_ready_s"] if recs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pilot", "smoke", "grid", "full", "baseline"])
    ap.add_argument("--model", default="qwen", choices=["qwen", "openrouter"])
    ap.add_argument("--domains", nargs="*", default=["coco", "aerial", "industrial"])
    ap.add_argument("--strategies", nargs="*")
    ap.add_argument("--n-images", type=int)
    ap.add_argument("--rates", nargs="*")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--base-url")
    ap.add_argument("--served-model")
    ap.add_argument("--dry-run", action="store_true", help="scripted backend, no server (pipeline check)")
    ap.add_argument("--fresh", action="store_true",
                    help="move results/<stage>/ to results/<stage>_superseded_<time>/ and start the stage over")
    ap.add_argument("--archive-stale", action="store_true",
                    help="like --fresh, but only if the logged episodes were made with different inputs; otherwise "
                         "resume (safe to re-run after a disconnect)")
    ap.add_argument("--allow-serving-change", action="store_true",
                    help="run even if the server differs from results/serving_lock_<tag>.json (logged in the lock)")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()

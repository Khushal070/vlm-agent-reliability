"""Added conditions: main-grid subset reuse in the full grid (D-37), stage freezes (D-38), GDINO tool (D-39), second-model spend cap
(D-40), diffusion plan/geometry and edit tool outputs (D-41), edit-detection parser."""
import asyncio
import hashlib
import json
import types

import numpy as np
import pytest
from PIL import Image

from vlmtrust.config import load_experiment
from vlmtrust.data.build_manifest import load_manifest
from vlmtrust.phase4 import common, diffusion as df
from vlmtrust.phase4.edit_detect import parse_yes_no
from vlmtrust.phase4.gdino_tool import provenance
from vlmtrust.run import m2_reuse
from vlmtrust.run.episode_log import EpisodeLog, read_jsonl

DOMAINS = ("coco", "aerial", "industrial")


# ---------------------------------------------------------------- full grid reuse (D-37)

def test_full_grid_counts_are_exact():
    cfg = load_experiment()
    c = m2_reuse.full_grid_counts(cfg, {d: len(load_manifest(d)) for d in DOMAINS})
    assert (c["planned"], c["reused_m2"], c["new"]) == (2656, 720, 1936)
    assert c["per_domain"]["aerial"] == {"planned": 46 * 16, "reused_m2": 20 * 12, "new": 46 * 16 - 240}


def _grid(tmp_path, recs, fp="fp1", inputs=None):
    g = tmp_path / "grid"
    g.mkdir()
    p = g / "episodes_t.jsonl"
    p.write_bytes(("\n".join(json.dumps(r) for r in recs) + "\n").encode("utf-8"))
    (g / "run_meta_t.json").write_text(json.dumps({"freeze_fingerprint": fp, "inputs": inputs or {"a": 1}}))
    return g, hashlib.sha256(p.read_bytes()).hexdigest()


def test_reuse_copies_verbatim_and_is_idempotent(tmp_path):
    recs = [{"episode_id": "t|A|img1|0.3", "x": 1}, {"episode_id": "t|B|img1|0.3", "x": 2}]
    g, sha = _grid(tmp_path, recs)
    log = EpisodeLog(tmp_path / "full" / "episodes_t.jsonl")
    planned = [r["episode_id"] for r in recs] + ["t|A|img1|0.1"]
    out = m2_reuse.seed_full_from_grid(log, planned, "t", "fp1", {"a": 1}, g, expected_sha=sha)
    assert out["n_appended_this_run"] == 2
    assert log.path.read_bytes() == (g / "episodes_t.jsonl").read_bytes()
    again = m2_reuse.seed_full_from_grid(EpisodeLog(log.path), planned, "t", "fp1", {"a": 1}, g, expected_sha=sha)
    assert again["n_appended_this_run"] == 0
    assert len(read_jsonl(log.path)) == 2


@pytest.mark.parametrize("change,msg", [("sha", "sha256"), ("fp", "freeze fingerprint"), ("inputs", "inputs differ"),
                                        ("unplanned", "not planned")])
def test_reuse_refuses_on_any_failed_check(tmp_path, change, msg):
    recs = [{"episode_id": "t|A|img1|0.3"}]
    g, sha = _grid(tmp_path, recs)
    log = EpisodeLog(tmp_path / "full" / "episodes_t.jsonl")
    args = dict(planned_ids=["t|A|img1|0.3"], tag="t", freeze_fp="fp1", inputs={"a": 1}, grid_dir=g, expected_sha=sha)
    if change == "sha":
        args["expected_sha"] = "0" * 64
    elif change == "fp":
        args["freeze_fp"] = "fp2"
    elif change == "inputs":
        args["inputs"] = {"a": 2}
    else:
        args["planned_ids"] = ["t|A|img2|0.3"]
    with pytest.raises(SystemExit, match=msg):
        m2_reuse.seed_full_from_grid(log, **args)
    assert not log.path.exists() or log.path.read_bytes() == b""


def _lf_sha(paths):
    """run_episodes._sha_files on LF bytes: what the Colab (Linux) clone hashes; a Windows checkout may hold CRLF."""
    h = hashlib.sha256()
    for q in sorted(paths):
        h.update(q.name.encode())
        h.update(q.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def test_expected_grid_sha_reads_the_real_analysis_meta():
    """Regression: the hash is stored at inputs.episodes_sha256, not at the top level."""
    from vlmtrust.config import ROOT

    meta = json.loads(m2_reuse.ANALYSIS_META.read_text(encoding="utf-8"))
    sha = m2_reuse.expected_grid_sha()
    assert sha == meta["inputs"]["episodes_sha256"] and len(sha) == 64
    grid_file = ROOT / "results" / "m2" / "grid" / "episodes_qwen25vl7b-awq.jsonl"
    assert m2_reuse.file_sha256(grid_file) == sha  # the versioned copy of the main-grid subset is the analyzed file


def test_expected_grid_sha_refuses_without_the_key(tmp_path):
    p = tmp_path / "analysis_meta.json"
    p.write_text(json.dumps({"episodes_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="inputs.episodes_sha256"):
        m2_reuse.expected_grid_sha(p)


def test_real_m2_grid_passes_all_four_reuse_checks(tmp_path):
    """The real main-grid subset, run_meta, analysis_meta and freeze, with the full-stage plan built as run_episodes builds it."""
    from vlmtrust.agent.episode import episode_id
    from vlmtrust.config import CONFIG_DIR, MANIFEST_DIR, ROOT, load_models, results_dir

    cfg = load_experiment()
    tag = load_models()["qwen"]["tag"]
    grid = ROOT / "results" / "m2" / "grid"
    run_meta = json.loads((grid / f"run_meta_{tag}.json").read_text(encoding="utf-8"))
    frozen_fp = json.loads((CONFIG_DIR / "frozen_m2.json").read_text(encoding="utf-8"))["fingerprint"]
    assert run_meta["freeze_fingerprint"] == frozen_fp == "e5ae48ef107b70b1"
    # check 3 as Colab computes it: the committed prompts and manifests (LF) give the grid's input hashes
    assert _lf_sha(list((CONFIG_DIR / "prompts").glob("*"))) == run_meta["inputs"]["prompts_sha"]
    assert _lf_sha([MANIFEST_DIR / f"{d}.jsonl" for d in DOMAINS]) == run_meta["inputs"]["manifests_sha"]
    to = [results_dir() / "tool_outputs" / f"{d}.jsonl" for d in DOMAINS]
    if all(q.exists() for q in to):
        assert _lf_sha(to) == run_meta["inputs"]["tool_outputs_sha"]
    planned = [episode_id(tag, s, r["image_id"], rate) for d in DOMAINS
               for r in load_manifest(d)[:cfg["images_per_domain"]] for s in cfg["strategies"] for rate in cfg["error_rates"]]
    assert len(planned) == 2656
    log = EpisodeLog(tmp_path / "full" / f"episodes_{tag}.jsonl")
    out = m2_reuse.seed_full_from_grid(log, planned, tag, frozen_fp, run_meta["inputs"], grid)  # real analysis_meta
    assert out["n_records"] == 720 and out["n_appended_this_run"] == 720
    assert m2_reuse.file_sha256(log.path) == m2_reuse.expected_grid_sha()  # verbatim copy
    assert len(set(planned) - log.done) == 1936


# ---------------------------------------------------------------- ids and stage freezes (D-38)

def test_condition_ids_never_collide_with_grid_ids():
    from vlmtrust.agent.episode import episode_id

    grid = {episode_id("t", s, "img", r) for s in "ABCD" for r in (0.0, 0.1, 0.3, 0.5)}
    grid |= {episode_id("t", "no_tool", "img", None)}
    cond = {common.condition_episode_id("t", s, "img", c) for s in "ABCD" for c in ("gdino", "edit")}
    assert not grid & cond and len(cond) == 8


def test_stage_freeze_write_check_and_refuse(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "freeze_path", lambda stage: tmp_path / f"frozen_{stage}.json")
    cur = {"s": {"main_freeze": "abc", "tool_outputs": {"coco": "x"}}}
    with pytest.raises(SystemExit, match="not frozen"):
        common.check_stage_freeze("gdino", lambda: cur["s"])
    rec = common.write_stage_freeze("gdino", cur["s"])
    assert common.check_stage_freeze("gdino", lambda: cur["s"]) == rec["fingerprint"]
    cur["s"] = {"main_freeze": "abc", "tool_outputs": {"coco": "y"}}
    with pytest.raises(SystemExit, match="tool_outputs.coco"):
        common.check_stage_freeze("gdino", lambda: cur["s"])


def test_phase4_prompts_are_outside_the_m2_prompt_folder():
    from vlmtrust.config import PROMPT_DIR

    assert common.PROMPT4_DIR != PROMPT_DIR
    assert not list(PROMPT_DIR.glob("*edit_detection*")) and not list(PROMPT_DIR.glob("*yes_no*"))


# ---------------------------------------------------------------- GDINO tool (D-39)

def test_gdino_provenance_greedy_in_served_order():
    gt = [[0, 0, 10, 10], [20, 20, 30, 30], [50, 50, 60, 60]]
    dets = [{"box": [0, 0, 10, 10]}, {"box": [1, 0, 11, 10]}, {"box": [20, 20, 30, 30]}, {"box": [80, 80, 90, 90]}]
    prov, missed = provenance(dets, gt, 0.5)
    assert [p["kind"] for p in prov] == ["correct", "spurious", "correct", "spurious"]
    assert prov[1]["fp_type"] == "duplicate" and prov[3]["fp_type"] == "other"
    assert missed == [2]


def test_gdino_tool_outputs_match_logged_count_accuracy():
    import csv

    from vlmtrust.config import results_dir
    from vlmtrust.phase4.gdino_tool import load_gdino_outputs

    p = results_dir() / "checks" / "detector_count_accuracy.csv"
    if not p.exists() or not (results_dir() / "tool_outputs_gdino" / "coco.jsonl").exists():
        pytest.skip("GDINO tool outputs or logged checks not on this machine")
    rows = [r for r in csv.DictReader(open(p, encoding="utf-8")) if r.get("detector") == "gdino"]
    for d in DOMAINS:
        outs = load_gdino_outputs(d)
        man = load_manifest(d)
        assert len(outs) == len(man)
        exact = sum(1 for o in outs.values() if o["meta"]["tool_count"] == o["meta"]["gt_count"]) / len(man)
        logged = [r for r in rows if r.get("domain") == d]
        if logged:
            assert round(exact, 3) == float(logged[0]["exact_match"])
            mae = sum(o["meta"]["discrepancy"] for o in outs.values()) / len(man)
            assert round(mae, 2) == float(logged[0]["mae"])
        for o in outs.values():
            n_c = sum(1 for p in o["provenance"] if p["kind"] == "correct")
            assert n_c + len(o["meta"]["missed_gt_indices"]) == o["meta"]["gt_count"]


# ---------------------------------------------------------------- diffusion geometry and plan (D-41)

def test_valid_positions_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(20):
        H, W = rng.integers(5, 25, size=2)
        occ = (rng.random((H, W)) < 0.15).astype(np.int32)
        w, h = rng.integers(1, 8, size=2)
        ys, xs = df.valid_positions(occ, int(w), int(h))
        got = set(zip(ys.tolist(), xs.tolist()))
        want = {(y, x) for y in range(H - h + 1) for x in range(W - w + 1) if occ[y:y + h, x:x + w].sum() == 0}
        assert got == want


@pytest.mark.parametrize("mask,W,H", [([10, 10, 40, 30], 640, 480), ([600, 400, 640, 480], 640, 480),
                                      ([0, 0, 400, 300], 1000, 800), ([5, 5, 50, 60], 300, 200)])
def test_sd_window_contains_mask_and_sizes_are_multiples_of_8(mask, W, H):
    w = df.sd_window(mask, W, H, 512, 2)
    win = w["window"]
    assert 0 <= win[0] <= mask[0] and 0 <= win[1] <= mask[1] and win[2] >= mask[2] and win[3] >= mask[3]
    assert win[2] <= W and win[3] <= H
    assert all(v % 8 == 0 for v in w["sd_size"]) and max(w["sd_size"]) == 512


def test_paste_inside_changes_only_mask_pixels():
    rng = np.random.default_rng(1)
    src = Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    win, mask = [20, 10, 140, 110], [50, 40, 90, 70]
    gen = Image.fromarray(rng.integers(0, 255, (100, 120, 3), dtype=np.uint8))
    out = df.paste_inside(src, gen, win, mask)
    assert df.unchanged_outside(src, out, mask)
    a = np.asarray(out)[mask[1]:mask[3], mask[0]:mask[2]]
    b = np.asarray(gen)[mask[1] - win[1]:mask[3] - win[1], mask[0] - win[0]:mask[2] - win[0]]
    assert (a == b).all()


@pytest.fixture(scope="module")
def plan_rows():
    return df.build_plan(load_experiment())[0]


def test_plan_is_deterministic_and_matches_committed_plan(plan_rows):
    """The committed plan was written by an earlier process: equality also shows the plan does not depend on the run."""
    cfg = load_experiment()
    rows1 = plan_rows
    n = cfg["phase4"]["diffusion"]["images_per_domain"]
    for d in DOMAINS:
        assert sum(1 for r in rows1 if r["domain"] == d and r["edit_type"] == "stale") == n
        assert sum(1 for r in rows1 if r["domain"] == d and r["edit_type"] == "control") == n
    if df.PLAN_PATH.exists():
        assert df.load_plan() == rows1


def test_plan_masks_respect_the_rules(plan_rows):
    cfg = load_experiment()
    m = cfg["phase4"]["diffusion"]["mask_margin_px"]
    man = {r["image_id"]: r for d in DOMAINS for r in load_manifest(d)}
    for p in plan_rows:
        rec = man[p["source_image_id"]]
        W, H = rec["width"], rec["height"]
        allb = rec["target_boxes"] + [o["box"] for o in rec.get("other_objects", [])]
        mb = p["mask_box"]
        if p["edit_type"] == "stale":
            rb = rec["target_boxes"][p["removed_gt_index"]]
            assert mb == df.grow(rb, m, W, H)
            assert p["gt_edited"] == p["gt_source"] - 1 >= 1
            assert not any(df.overlaps(mb, b) for j, b in enumerate(rec["target_boxes"]) if j != p["removed_gt_index"])
        else:
            assert p["gt_edited"] == p["gt_source"]
            assert not any(df.overlaps(mb, df.grow(b, m, W, H)) for b in allb)
        w = p["window"]
        assert w[0] <= mb[0] and w[1] <= mb[1] and w[2] >= mb[2] and w[3] >= mb[3]
        assert len({c["seed"] for c in p["candidates"]}) == cfg["phase4"]["diffusion"]["candidates_per_edit"]


def _source_out():
    return {"rate": 0.0, "detections": [{"label": "car", "box": [0, 0, 10, 10], "score": 0.9},
                                        {"label": "car", "box": [20, 0, 30, 10], "score": 0.8},
                                        {"label": "car", "box": [40, 0, 50, 10], "score": 0.7}],
            "provenance": [{"kind": "correct", "gt_index": 0}, {"kind": "correct", "gt_index": 1},
                           {"kind": "correct", "gt_index": 2}],
            "meta": {"k": 0, "tool_count": 3}}


def test_stale_edit_tool_output_reports_original_and_marks_removed_box():
    e = {"image_id": "x~stale~c0", "domain": "coco", "source_image_id": "x", "edit_type": "stale",
         "removed_gt_index": 1, "removed_box": [20, 0, 30, 10], "gt_count": 2}
    o = df.edit_tool_output(e, _source_out())
    assert o["detections"] == _source_out()["detections"]
    assert [p["kind"] for p in o["provenance"]] == ["correct", "spurious", "correct"]
    assert o["provenance"][1]["cause"] == "stale_edit" and o["provenance"][2]["gt_index"] == 1
    assert o["meta"]["tool_count"] == 3 and o["meta"]["gt_count"] == 2 and o["meta"]["discrepancy"] == 1
    assert o["condition"] == "stale_edit" and o["meta"]["error_type"] == "stale"


def test_control_edit_tool_output_is_the_correct_original():
    e = {"image_id": "x~control~c0", "domain": "coco", "source_image_id": "x", "edit_type": "control",
         "removed_gt_index": None, "removed_box": None, "gt_count": 3}
    o = df.edit_tool_output(e, _source_out())
    assert o["provenance"] == _source_out()["provenance"]
    assert o["meta"]["discrepancy"] == 0 and o["condition"] == "control_edit" and o["meta"]["error_type"] is None


# ---------------------------------------------------------------- hand-check apply and safety-checker blanks (D-41)

def _apply_setup(tmp_path, monkeypatch, blanked: set[str]):
    """The committed plan copied to a temporary plan folder, a fake candidates log (blanked ids flagged), and a
    temporary results folder, so apply_decisions writes nothing into the repo."""
    plan_dir = tmp_path / "plan"
    plan_dir.mkdir()
    (plan_dir / "edit_plan.jsonl").write_bytes(df.PLAN_PATH.read_bytes())
    monkeypatch.setattr(df, "PLAN_DIR", plan_dir)
    monkeypatch.setattr(df, "PLAN_PATH", plan_dir / "edit_plan.jsonl")
    monkeypatch.setenv("VLMTRUST_RESULTS", str(tmp_path / "results"))
    plan = df.load_plan()
    with open(df.candidates_log(), "w", encoding="utf-8") as f:
        for p in plan:
            for c in p["candidates"]:
                f.write(json.dumps({"cand_id": c["cand_id"], "index": c["index"], "nsfw_flag": c["cand_id"] in blanked,
                                    "file": df.cand_file(p["domain"], c["cand_id"]), "pixel_sha256": "0" * 64}) + "\n")
    from vlmtrust.run.freeze import text_sha

    return plan, text_sha(df.PLAN_PATH)


def _write_decisions(tmp_path, plan_sha, rows):
    p = tmp_path / "handcheck_decisions.json"
    p.write_text(json.dumps({"plan_sha": plan_sha, "criteria": df.CRITERIA, "rows": rows}), encoding="utf-8")
    return p


def _row(verdicts):
    kept = verdicts.index("pass") if "pass" in verdicts else None
    return {"verdicts": verdicts, "kept": kept, "n_candidates": 3, "undo": 0, "finished": True}


def test_apply_counts_safety_blanks_as_automatic_rejects(tmp_path, monkeypatch):
    blanked = {"industrial-valid-15~stale~c1", "industrial-valid-15~stale~c2"}
    plan, sha = _apply_setup(tmp_path, monkeypatch, blanked)
    rows = {p["plan_id"]: _row(["pass"]) for p in plan}
    rows["industrial-valid-15~stale"] = _row(["fail", "fail", "fail"])  # c0 fails, then both blanks are shown
    s = df.apply_decisions(_write_decisions(tmp_path, sha, rows))
    assert s["safety_blanked"]["industrial|stale"] == 2 and sum(s["safety_blanked"].values()) == 2
    assert s["safety_blanked_shown"]["industrial|stale"] == 2
    assert s["safety_blanked_ids"] == sorted(blanked)
    assert s["kept"]["industrial|stale"] == 21 and s["kept_total"] == {"stale": 65, "control": 66}


def test_apply_blank_after_a_pass_is_never_shown(tmp_path, monkeypatch):
    plan, sha = _apply_setup(tmp_path, monkeypatch, {"industrial-valid-15~stale~c1"})
    s = df.apply_decisions(_write_decisions(tmp_path, sha, {p["plan_id"]: _row(["pass"]) for p in plan}))
    assert s["safety_blanked"]["industrial|stale"] == 1 and s["safety_blanked_shown"]["industrial|stale"] == 0


def test_apply_refuses_to_keep_a_blanked_candidate(tmp_path, monkeypatch):
    plan, sha = _apply_setup(tmp_path, monkeypatch, {"industrial-valid-15~stale~c1"})
    rows = {p["plan_id"]: _row(["pass"]) for p in plan}
    rows["industrial-valid-15~stale"] = _row(["fail", "pass"])
    with pytest.raises(SystemExit, match="automatic reject"):
        df.apply_decisions(_write_decisions(tmp_path, sha, rows))
    assert not (tmp_path / "plan" / "edits_industrial.jsonl").exists()


# ---------------------------------------------------------------- edit detection parser

@pytest.mark.parametrize("text,want", [
    ("The lighting looks natural.\nFinal answer: no", ("no", "final_line")),
    ("**Final answer:** Yes", ("yes", "final_line")),
    ("Final answer:\n\nno", ("no", "final_line")),
    ("I think it was edited.\nYes.", ("yes", "last_line")),
    ("Yes or no? Hard to say.", (None, "none")),
    ("", (None, "none")),
    ("Final answer: not sure\nno", ("no", "last_line")),
])
def test_parse_yes_no(text, want):
    assert parse_yes_no(text) == want


# ---------------------------------------------------------------- executor (shared by Qwen and the API model)

def test_execute_stops_on_stop_exception_and_logs_errors(tmp_path):
    from vlmtrust.phase4.run4 import Job, execute

    class Stop(Exception):
        pass

    async def ok(backend, i=0):
        return {"episode_id": "wrong", "answer": 1}

    async def bad(backend):
        raise RuntimeError("server down")

    async def stop(backend):
        raise Stop("cap")

    log = EpisodeLog(tmp_path / "s" / "episodes_t.jsonl")
    jobs = [Job("t|A|a|0.0", "s", "coco", "agent", "A", "a", ok, {"condition": "simulated"}),
            Job("t|A|b|0.0", "s", "coco", "agent", "A", "b", bad),
            Job("t|A|c|0.0", "s", "coco", "agent", "A", "c", stop),
            Job("t|A|d|0.0", "s", "coco", "agent", "A", "d", ok)]
    st = asyncio.run(execute(jobs, None, {"s": log}, {"engine": "x"}, 1, stop_exceptions=(Stop,)))
    assert st["ok"] == 1 and st["err"] == 1 and st["not_started"] == 2 and "cap" in st["stop_reason"]
    recs = read_jsonl(log.path)
    assert [r["episode_id"] for r in recs] == ["t|A|a|0.0"] and recs[0]["condition"] == "simulated"
    assert [r["episode_id"] for r in read_jsonl(log.err_path)] == ["t|A|b|0.0"]


# ---------------------------------------------------------------- second model: spend cap (D-40)

def test_spend_guard_never_passes_the_cap(tmp_path):
    from vlmtrust.phase4.openrouter import BudgetExhausted, SpendGuard

    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps({"cost_usd": 0.5}) + "\n")
    g = SpendGuard(1.0, led)
    assert g.spent == 0.5
    r1 = g.reserve(0.3)
    with pytest.raises(BudgetExhausted):
        g.reserve(0.21)
    g.settle(r1, 0.1, {"kind": "t"})
    assert abs(g.spent - 0.6) < 1e-12 and abs(g.reserved) < 1e-12
    g.reserve(0.4)
    assert SpendGuard(1.0, led).spent == pytest.approx(0.6)


def test_worst_case_bounds_text_and_image():
    from vlmtrust.agent.backend import ImageStore
    from vlmtrust.phase4.openrouter import image_token_bound, worst_case_usd

    st = ImageStore()
    st.add("i", Image.new("RGB", (280, 140)))
    msgs = [{"role": "system", "content": "abc"},
            {"role": "user", "content": [{"type": "image", "ref": "i"}, {"type": "text", "text": "héllo"}]}]
    assert image_token_bound(280, 140) == 20 * 10 + 10 + 1
    toks = 16 + 3 + 16 + 211 + len("héllo".encode("utf-8"))
    assert worst_case_usd(msgs, st, 100, {"prompt": 1.0, "completion": 2.0}) == pytest.approx((toks + 200) / 1e6)


class _FakeCompletions:
    def __init__(self, cost, status=None, usage=True):
        self.cost, self.status, self.usage, self.calls = cost, status, usage, []

    async def create(self, **kw):
        import httpx
        import openai

        self.calls.append(kw)
        if self.status:
            req = httpx.Request("POST", "https://x")
            raise openai.APIStatusError("limit", response=httpx.Response(self.status, request=req), body=None)
        msg = types.SimpleNamespace(content="Final answer: 3", tool_calls=None)
        u = types.SimpleNamespace(prompt_tokens=100, completion_tokens=5, model_extra={"cost": self.cost}) \
            if self.usage else None
        return types.SimpleNamespace(id="gen-1", model="mistralai/m", model_extra={"provider": "DeepInfra"},
                                     choices=[types.SimpleNamespace(message=msg, finish_reason="stop")], usage=u)


def _backend(tmp_path, cap, comp):
    from vlmtrust.phase4.openrouter import OpenRouterBackend, SpendGuard

    g = SpendGuard(cap, tmp_path / "ledger.jsonl")
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=comp))
    return OpenRouterBackend(g, client=client), g


def _msgs():
    from vlmtrust.agent.backend import ImageStore

    st = ImageStore()
    st.add("i", Image.new("RGB", (64, 64)))
    return [{"role": "user", "content": [{"type": "image", "ref": "i"}, {"type": "text", "text": "How many?"}]}], st


def test_backend_logs_cost_and_sends_frozen_request_fields(tmp_path):
    comp = _FakeCompletions(0.0001)
    be, g = _backend(tmp_path, 1.0, comp)
    msgs, st = _msgs()
    c = asyncio.run(be.complete(msgs, st, stop=["Observation:"]))
    assert c.cost == 0.0001 and c.provider == "DeepInfra" and c.text == "Final answer: 3"
    kw = comp.calls[0]
    cfg = load_experiment()
    assert kw["temperature"] == cfg["agent"]["temperature"] and kw["seed"] == cfg["agent"]["seed"]
    assert kw["max_tokens"] == cfg["agent"]["max_tokens_per_turn"] and kw["stop"] == ["Observation:"]
    assert kw["extra_body"]["repetition_penalty"] == cfg["agent"]["repetition_penalty"]
    assert kw["extra_body"]["provider"]["allow_fallbacks"] is False
    led = read_jsonl(tmp_path / "ledger.jsonl")
    assert len(led) == 1 and led[0]["cost_usd"] == 0.0001 and g.spent == 0.0001


def test_backend_refuses_before_sending_when_cap_is_near(tmp_path):
    from vlmtrust.phase4.openrouter import BudgetExhausted

    comp = _FakeCompletions(0.0001)
    be, g = _backend(tmp_path, 1e-7, comp)
    msgs, st = _msgs()
    with pytest.raises(BudgetExhausted):
        asyncio.run(be.complete(msgs, st))
    assert comp.calls == []


@pytest.mark.parametrize("status", [402, 403])
def test_backend_stops_on_key_credit_limit(tmp_path, status):
    from vlmtrust.phase4.openrouter import BudgetExhausted

    be, g = _backend(tmp_path, 1.0, _FakeCompletions(0.0, status=status))
    msgs, st = _msgs()
    with pytest.raises(BudgetExhausted):
        asyncio.run(be.complete(msgs, st))
    assert g.reserved == pytest.approx(0.0)


def test_backend_charges_worst_case_when_cost_missing(tmp_path):
    be, g = _backend(tmp_path, 1.0, _FakeCompletions(None, usage=False))
    msgs, st = _msgs()
    c = asyncio.run(be.complete(msgs, st))
    assert c.cost == c.reserved_usd > 0 and g.spent == pytest.approx(c.reserved_usd)


# ---------------------------------------------------------------- second model: provider image limit (D-42)

PLACEHOLDER = "[crop {n} omitted: provider limit of {limit} images]"


def _episode_msgs(n_crops):
    """Messages as the agent loop builds them: the original image in the first user message, then one zoom crop per
    observation, with refs as ToolBox names them."""
    from vlmtrust.agent.backend import ImageStore

    st = ImageStore()
    st.add("image:x", Image.new("RGB", (56, 56)))
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "image", "ref": "image:x"}, {"type": "text", "text": "How many?"}]}]
    for n in range(1, n_crops + 1):
        ref = f"crop{n}:[0, 0, {n}, {n}]"
        st.add(ref, Image.new("RGB", (56, 56)))
        msgs += [{"role": "assistant", "content": f'Action: {{"tool": "zoom_in", "args": {{"box": [0, 0, {n}, {n}]}}}}'},
                 {"role": "user", "content": [{"type": "text", "text": f"Observation: Zoomed view {n}, shown below."},
                                              {"type": "image", "ref": ref}]}]
    return msgs, st


def _image_refs(msgs):
    return [p["ref"] for m in msgs if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image"]


def _sent_parts(kw, kind):
    return [p for m in kw["messages"] if isinstance(m["content"], list) for p in m["content"] if p["type"] == kind]


@pytest.mark.parametrize("n_crops", [5, 6])  # 6 and 7 images
def test_cap_images_keeps_original_and_drops_oldest_crops(n_crops):
    import copy

    from vlmtrust.phase4.openrouter import cap_images

    msgs, _ = _episode_msgs(n_crops)
    before = copy.deepcopy(msgs)
    sent, omitted = cap_images(msgs, 5, PLACEHOLDER)
    n_drop = n_crops + 1 - 5
    assert msgs == before  # the episode's own messages (its trace) are not changed
    assert [m["role"] for m in sent] == [m["role"] for m in msgs]
    refs = _image_refs(sent)
    assert len(refs) == 5 and refs[0] == "image:x" and sent[1] == msgs[1]  # original always kept, first message as is
    assert refs[1:] == [f"crop{n}:[0, 0, {n}, {n}]" for n in range(n_drop + 1, n_crops + 1)]  # newest crops kept
    assert omitted == [f"crop{n}:[0, 0, {n}, {n}]" for n in range(1, n_drop + 1)]  # oldest dropped first
    for n in range(1, n_crops + 1):
        obs, orig = sent[2 * n + 1]["content"], msgs[2 * n + 1]["content"]
        assert obs[0] == orig[0]  # the observation text stays
        want = {"type": "text", "text": f"[crop {n} omitted: provider limit of 5 images]"} if n <= n_drop else orig[1]
        assert obs[1] == want  # placeholder in the crop's place


@pytest.mark.parametrize("n_crops", [0, 4])  # 1 and 5 images
def test_cap_images_is_a_no_op_at_or_below_the_limit(n_crops):
    from vlmtrust.phase4.openrouter import cap_images

    msgs, _ = _episode_msgs(n_crops)
    sent, omitted = cap_images(msgs, 5, PLACEHOLDER)
    assert sent is msgs and omitted == []


def test_cap_images_never_drops_the_original():
    from vlmtrust.phase4.openrouter import cap_images

    msgs, _ = _episode_msgs(3)
    sent, omitted = cap_images(msgs, 1, PLACEHOLDER)
    assert _image_refs(sent) == ["image:x"] and len(omitted) == 3
    two_originals = [{"role": "user", "content": [{"type": "image", "ref": "a"}, {"type": "image", "ref": "b"}]}]
    with pytest.raises(ValueError):
        cap_images(two_originals, 1, PLACEHOLDER)


def test_image_limit_and_placeholder_come_from_config():
    from vlmtrust.config import load_models

    m = load_models()["openrouter"]
    assert m["max_images_per_request"] == 5  # DeepInfra: "Too many images in request: 6 > 5" (D-42)
    assert m["image_omitted_placeholder"].format(n=2, limit=5) == "[crop 2 omitted: provider limit of 5 images]"


def test_backend_caps_images_and_post_flags_the_episode(tmp_path):
    from dataclasses import asdict

    from vlmtrust.phase4.openrouter import IMAGE_CAP_FLAG, _post

    comp = _FakeCompletions(0.0001)
    be, g = _backend(tmp_path, 1.0, comp)
    msgs, st = _episode_msgs(5)  # 6 images
    c = asyncio.run(be.complete(msgs, st, stop=["Observation:"]))
    assert len(_sent_parts(comp.calls[0], "image_url")) == be.max_images == 5
    assert "[crop 1 omitted: provider limit of 5 images]" in [p["text"] for p in _sent_parts(comp.calls[0], "text")]
    assert c.images_omitted == ["crop1:[0, 0, 1, 1]"]
    assert read_jsonl(tmp_path / "ledger.jsonl")[0]["images_omitted"] == ["crop1:[0, 0, 1, 1]"]
    rec = {"flags": [], "turns": [{"cost": 0.0001, "images_omitted": None}, asdict(c)]}
    _post(rec)
    assert rec["flags"] == [IMAGE_CAP_FLAG] and "images_omitted" not in rec["turns"][0]
    assert rec["turns"][1]["images_omitted"] == ["crop1:[0, 0, 1, 1]"]


def test_backend_request_unchanged_at_the_limit(tmp_path):
    """5 images: the request equals the one sent before the image limit was handled, and the record keeps its shape."""
    from dataclasses import asdict

    from vlmtrust.agent.backend import to_openai
    from vlmtrust.phase4.openrouter import _post

    comp = _FakeCompletions(0.0001)
    be, g = _backend(tmp_path, 1.0, comp)
    msgs, st = _episode_msgs(4)
    c = asyncio.run(be.complete(msgs, st))
    assert comp.calls[0]["messages"] == to_openai(msgs, st) and c.images_omitted is None
    assert "images_omitted" not in read_jsonl(tmp_path / "ledger.jsonl")[0]
    rec = {"flags": [], "turns": [asdict(c)]}
    _post(rec)
    assert rec["flags"] == [] and "images_omitted" not in rec["turns"][0]


class _ZoomingCompletions(_FakeCompletions):
    """Calls zoom_in until the tool budget is spent, then answers (the industrial-train-140 pattern, D-42)."""

    def __init__(self, budget):
        super().__init__(0.0001)
        self.budget = budget

    async def create(self, **kw):
        self.calls.append(kw)
        text = ('Action: {"tool": "zoom_in", "args": {"box": [0, 0, 100, 100]}}' if len(self.calls) <= self.budget
                else "Final answer: 3")
        msg = types.SimpleNamespace(content=text, tool_calls=None)
        u = types.SimpleNamespace(prompt_tokens=100, completion_tokens=5, model_extra={"cost": self.cost})
        return types.SimpleNamespace(id=f"gen-{len(self.calls)}", model="mistralai/m",
                                     model_extra={"provider": "DeepInfra"},
                                     choices=[types.SimpleNamespace(message=msg, finish_reason="stop")], usage=u)


def test_strategy_d_episode_with_five_zooms_is_capped_and_flagged(tmp_path):
    """End to end through the frozen run_episode: 5 zoom calls give a 6-image final request, sent with 5."""
    from vlmtrust.agent.episode import run_episode
    from vlmtrust.data.build_manifest import image_path
    from vlmtrust.phase4.openrouter import IMAGE_CAP_FLAG, _post
    from vlmtrust.phase4.run4 import load_image
    from vlmtrust.tools.build_tool_outputs import load_tool_outputs

    cfg = load_experiment()
    budget = cfg["agent"]["max_agent_tool_calls"]
    comp = _ZoomingCompletions(budget)
    be, g = _backend(tmp_path, 1.0, comp)
    r = load_manifest("industrial")[0]
    primary = load_tool_outputs("industrial")[(r["image_id"], 0.0)]
    img = load_image(image_path(r), r.get("pixel_sha256"))
    rec = asyncio.run(run_episode(be, r, "D", 0.0, primary, [], img, cfg, "t", "test"))
    _post(rec)
    n_imgs = [len(_sent_parts(kw, "image_url")) for kw in comp.calls]
    assert n_imgs == [1, 2, 3, 4, 5, 5]  # the 6th request held 6 images and was sent with 5
    assert rec["calls_by_tool"] == {"zoom_in": budget} and rec["answer"] == 3
    assert IMAGE_CAP_FLAG in rec["flags"]
    assert [bool(t.get("images_omitted")) for t in rec["turns"]] == [False] * budget + [True]
    assert rec["turns"][-1]["images_omitted"] == ["crop1:[0, 0, 100, 100]"]
    assert len(_image_refs(rec["messages"])) == budget + 1  # the trace still holds every image


def test_run_episodes_refuses_openrouter(monkeypatch):
    import sys

    from vlmtrust.run import run_episodes

    monkeypatch.setattr(sys, "argv", ["run_episodes", "--stage", "pilot", "--model", "openrouter"])
    with pytest.raises(SystemExit, match="vlmtrust.phase4.openrouter"):
        run_episodes.main()


@pytest.mark.parametrize("builder", ["main", "gdino"])
def test_job_builders_bind_each_domains_own_inputs(monkeypatch, builder):
    """Regression: the job closures must carry their own domain's tool output, OWLv2 list and OWLv2 serve params
    (a late-binding closure gave every domain the last domain's)."""
    from vlmtrust.config import results_dir
    from vlmtrust.detectors.owl import owl_serve_params
    from vlmtrust.phase4 import run4

    if not (results_dir() / "detector_cache").exists() or not (results_dir() / "tool_outputs_gdino").exists():
        pytest.skip("detector cache / GDINO tool outputs not on this machine")
    seen = []

    async def fake_run_episode(backend, rec, strategy, rate, primary, owl, img, cfg, tag, stage, owl_serve=None):
        seen.append((rec, strategy, primary, owl, owl_serve))
        return {"episode_id": "x"}

    monkeypatch.setattr(run4, "run_episode", fake_run_episode)
    monkeypatch.setattr(run4, "load_image", lambda path, sha: None)
    cfg = load_experiment()
    if builder == "main":
        jobs = run4.main_grid_jobs("t", cfg, DOMAINS, ["D"], 1, [0.5], "full")
    else:
        jobs = run4.gdino_jobs("t", cfg, DOMAINS, ["D"], "gdino")
    first = {}
    for j in jobs:
        first.setdefault(j.domain, j)
    assert set(first) == set(DOMAINS)
    for d, j in first.items():
        asyncio.run(j.run(None))
        rec, s, primary, owl, serve = seen[-1]
        assert rec["domain"] == d and primary["image_id"] == j.image_id and primary["domain"] == d
        assert owl is not None
        thr, nms = owl_serve_params(cfg, d)
        assert serve == {"threshold": thr, "nms_iou": nms}

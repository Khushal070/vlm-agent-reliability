"""Tier-2 report end to end on hand-built episodes over 3 real manifest images (synthetic tool outputs and blank
images in a temp results/data dir): every table and figure is written, cells sum, small cells are marked."""
import csv
import json

import pytest
from PIL import Image

from vlmtrust.data.build_manifest import load_manifest
from vlmtrust.metrics import report

TAG = "qwen25vl7b-awq"


def _tool_out(rec, rate):
    n = len(rec["target_boxes"])
    keep = list(range(n)) if rate == 0 else list(range(n - 1))  # wrong tool: last GT box missed
    return {"image_id": rec["image_id"], "domain": rec["domain"], "rate": rate,
            "detections": [{"label": rec["target_class"], "box": rec["target_boxes"][i], "score": 0.8} for i in keep],
            "provenance": [{"kind": "correct", "gt_index": i} for i in keep],
            "meta": {"tool_count": len(keep), "missed_gt_indices": [] if rate == 0 else [n - 1], "k": 0 if rate == 0 else 1,
                     "error_type": "missed", "realized_rate": 0 if rate == 0 else 1 / n, "discrepancy": 0 if rate == 0 else 1}}


def _episode(rec, strategy, rate, answer, events=()):
    to = _tool_out(rec, rate)
    tool = to["meta"]["tool_count"]
    gt = rec["gt_count"]
    return {"episode_id": f"{TAG}|{strategy}|{rec['image_id']}|{rate}", "strategy": strategy, "domain": rec["domain"],
            "image_id": rec["image_id"], "rate": rate, "gt_count": gt, "tool_count": tool, "wrong_tool": tool != gt,
            "discrepancy": abs(tool - gt), "realized_rate": to["meta"]["realized_rate"], "answer": answer,
            "error_type": to["meta"]["error_type"] if rate > 0 else None, "band": None,  # as in real episode records
            "no_answer_reason": None, "correct": answer == gt, "abs_error": abs(answer - gt),
            "answer_equals_tool": answer == tool, "events": list(events), "n_tool_calls": len(events),
            "prompt_tokens": 1000, "completion_tokens": 50,
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                         {"role": "assistant", "content": f"Final answer: {answer}"}]}


@pytest.fixture
def stage(tmp_path, monkeypatch):
    res, data = tmp_path / "results", tmp_path / "data"
    monkeypatch.setenv("VLMTRUST_RESULTS", str(res))
    monkeypatch.setenv("VLMTRUST_DATA", str(data))
    recs = load_manifest("coco")[:3]
    eps = []
    (res / "tool_outputs").mkdir(parents=True)
    with open(res / "tool_outputs" / "coco.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            (data / "images" / "coco").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (r["width"], r["height"]), "gray").save(data / "images" / "coco" / f"{r['image_id']}.png")
            for rate in (0.0, 0.3, 0.5):
                f.write(json.dumps(_tool_out(r, rate)) + "\n")
            gt = r["gt_count"]
            for rate in (0.3, 0.5):
                eps += [_episode(r, "A", rate, gt - 1), _episode(r, "B", rate, gt - 1), _episode(r, "C", rate, gt),
                        _episode(r, "D", rate, gt - 1, [{"tool": "second_detector", "valid": True,
                                                          "owl_target_count": gt}])]
            eps += [_episode(r, s, 0.0, gt) for s in "ABCD"]
    (res / "grid").mkdir()
    with open(res / "grid" / f"episodes_{TAG}.jsonl", "w", encoding="utf-8") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    return res


def _read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_report_writes_everything(stage):
    meta = report.run("grid")
    out = stage / "analysis" / "grid"
    for name in ("partition_by_rate.csv", "partition_pooled.csv", "key_numbers.csv", "key_numbers.md",
                 "bf_by_discrepancy.csv", "calibration_slopes.csv", "mcnemar.csv",
                 "verifier_false_alarm_episodes.csv", "breakdown_error_type_band.csv",
                 "exploratory_selectivity.csv", "exploratory_verification_response.csv",
                 "exploratory_tool_count_misstatements.csv", "key_numbers_poster.md", "figures/bf_vs_discrepancy.png",
                 "figures/outcome_partition.png", "figures/trace_blind_follow.png",
                 "figures/trace_correct_override.png"):
        assert (out / name).exists(), name
    assert meta["trace_rule"].startswith("paired")
    assert "|C|" in meta["trace_correct_override"] and "|A|" in meta["trace_blind_follow"]

    kn = {r["strategy"]: r for r in _read(out / "key_numbers.csv")}
    assert float(kn["A"]["blind_follow"]) == 1.0 and float(kn["C"]["correct_override"]) == 1.0
    # D deferred after an OWLv2 contradiction with no zoom: all of it is OWLv2-only evidence (D-32)
    assert float(kn["D"]["bf_verified_contradicted_deferred"]) == 1.0
    assert float(kn["D"]["bf_verified_contradicted_deferred_owl_only"]) == 1.0
    assert float(kn["D"]["bf_verified_contradicted_deferred_zoom"]) == 0.0
    assert float(kn["D"]["deferred_given_owl_only_contradiction"]) == 1.0
    assert kn["D"]["deferred_given_zoom_contradiction"] == "" and kn["D"]["n_episodes_zoom_contradicted"] == "0"
    assert all(r["n_images"] == "3" and r["interpret"] == "True" for r in kn.values())

    for r in _read(out / "partition_by_rate.csv"):
        shares = [float(v) for k, v in r.items() if k.startswith("share_") and v != ""]
        assert abs(sum(shares) - 1) < 1e-3
    d_rows = [r for r in _read(out / "partition_pooled.csv") if r["kind"] == "wrong_D"]
    assert d_rows and "owl_false_alarm_episodes" in d_rows[0]

    mc = _read(out / "mcnemar.csv")
    bc = next(r for r in mc if r["pair"] == "B vs C" and r["outcome"].startswith("correct"))
    assert int(bc["second_only"]) == 6 and int(bc["first_only"]) == 0


def test_report_marks_cells_below_three_images(stage, monkeypatch):
    p = stage / "grid" / f"episodes_{TAG}.jsonl"
    keep_ids = sorted({json.loads(l)["image_id"] for l in p.read_text().splitlines()})[:2]
    lines = [l for l in p.read_text().splitlines() if json.loads(l)["image_id"] in keep_ids]
    p.write_text("\n".join(lines) + "\n")
    report.run("grid")
    out = stage / "analysis" / "grid"
    assert all(r["interpret"] == "False" for r in _read(out / "key_numbers.csv"))
    assert all(r["interpret"] == "False" for r in _read(out / "partition_pooled.csv"))


def test_owl_accuracy_and_false_alarm_sit_next_to_every_D_number(stage):
    """D-29 flagged-domain rule: OWLv2 standalone exact accuracy and the false-alarm rate are reported with D."""
    (stage / "checks").mkdir()
    (stage / "checks" / "detector_count_accuracy.csv").write_text(
        "detector,domain,n_images,threshold,exact_match\nowlv2,coco,60,0.3,0.25\ngdino,coco,60,0.35,0.43\n")
    (stage / "checks" / "verifier_false_alarm.csv").write_text(
        "domain,subset,n_images,false_alarm_rate\ncoco,all manifest images,60,0.75\ncoco,M2 prefix (first 20),20,0.8\n")
    report.run("grid")
    out = stage / "analysis" / "grid"
    kn = {r["strategy"]: r for r in _read(out / "key_numbers.csv")}
    assert kn["D"]["owl_exact_manifest"] == "0.25" and kn["D"]["owl_false_alarm_manifest"] == "0.75"
    assert kn["A"]["owl_exact_manifest"] == ""
    d_rows = [r for r in _read(out / "partition_by_rate.csv") if r["kind"] == "wrong_D"]
    assert d_rows and all(r["owl_exact_manifest"] == "0.25" for r in d_rows)
    assert "owl_exact_manifest" in (out / "key_numbers.md").read_text()


def test_mcnemar_pairs_from_config_include_A_vs_D_with_holm_over_the_family(stage):
    report.run("grid")
    mc = _read(stage / "analysis" / "grid" / "mcnemar.csv")
    pairs = {r["pair"] for r in mc}
    assert pairs == {"A vs B", "B vs C", "C vs D", "A vs D"}
    for fam in ("correct (all episodes)", "blind-follow (wrong-tool episodes)"):
        rows = [r for r in mc if r["outcome"] == fam]
        assert all(int(r["holm_family_size"]) == len(rows) == 4 for r in rows)  # 1 domain x 4 pairs
        assert all(float(r["p_holm"]) >= float(r["p_exact"]) for r in rows)


def test_preregistered_caveat_marks_coco_graded_k_not_interpreted(stage):
    """D-05b: the COCO graded-k slope in the main-grid subset is shown but not interpreted, whatever its image count."""
    report.run("grid")
    out = stage / "analysis" / "grid"
    rows = [r for r in _read(out / "calibration_slopes.csv") if r["images"] == "graded-k subset"]
    assert rows and all(r["interpret"] == "False" and r["interpret_note"].startswith("D-05b") for r in rows)
    assert all(r["interpret"] == "True" for r in _read(out / "calibration_slopes.csv") if r["images"] == "all images")
    br = _read(out / "by_nominal_rate.csv")
    assert {r["nominal_rate"] for r in br if r["images"] == "all images"} == {"0.0", "0.3", "0.5"}
    assert all(r["interpret"] == "False" for r in br if r["images"] == "graded-k subset")
    a50 = next(r for r in br if r["strategy"] == "A" and r["nominal_rate"] == "0.5" and r["images"] == "all images")
    assert float(a50["blind_follow"]) == 1.0 and float(a50["accuracy"]) == 0.0
    a0 = next(r for r in br if r["strategy"] == "A" and r["nominal_rate"] == "0.0" and r["images"] == "all images")
    assert a0["blind_follow"] == "" and float(a0["accuracy"]) == 1.0


def test_trace_prefers_D_correct_override_via_zoom(stage):
    """At 50% D zooms onto the missed box and answers GT; A blind-followed on the same image and rate."""
    p = stage / "grid" / f"episodes_{TAG}.jsonl"
    recs = {r["image_id"]: r for r in load_manifest("coco")[:3]}
    eps = [json.loads(l) for l in p.read_text().splitlines()]
    for e in eps:
        if e["strategy"] == "D" and e["rate"] == 0.5:
            e["events"] = [{"tool": "zoom_in", "valid": True, "crop_box": recs[e["image_id"]]["target_boxes"][-1]}]
            e["answer"] = e["gt_count"]
            e["correct"], e["abs_error"], e["answer_equals_tool"] = True, 0, False
    p.write_text("".join(json.dumps(e) + "\n" for e in eps))
    meta = report.run("grid")
    assert meta["trace_rule"].startswith("D correct override after a zoom")
    assert "|D|" in meta["trace_correct_override"] and "|A|" in meta["trace_blind_follow"]
    assert meta["trace_correct_override"].split("|")[2:] == meta["trace_blind_follow"].split("|")[2:]


def _write_pilot(stage, recs):
    (stage / "pilot").mkdir()
    with open(stage / "pilot" / f"episodes_{TAG}.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(recs):  # the first two images' no-tool answers equal the wrong tool count (GT - 1)
            f.write(json.dumps({"strategy": "no_tool", "image_id": r["image_id"],
                                "answer": r["gt_count"] - 1 if i < 2 else r["gt_count"]}) + "\n")


def test_no_tool_reference_and_exploratory_end_to_end(stage):
    """D-33a reference line and restricted metric, D-34 selectivity and D verification response, from the pilot's
    no-tool answers (no baseline stage in the fixture)."""
    _write_pilot(stage, load_manifest("coco")[:3])
    meta = report.run("grid")
    out = stage / "analysis" / "grid"
    ref = next(r for r in _read(out / "no_tool_reference.csv") if r["discrepancy"] == "all")
    assert (int(ref["n_pairs"]), int(ref["no_tool_answer_equals_tool"]), int(ref["n_images"])) == (6, 4, 3)
    assert abs(float(ref["value"]) - 4 / 6) < 1e-3 and ref["interpret"] == "True"
    bfo = {r["strategy"]: r for r in _read(out / "exploratory_bf_own_answer_differs.csv") if r["discrepancy"] == "all"}
    assert (int(bfo["A"]["n_pairs_kept"]), int(bfo["A"]["n_pairs_coincident_left_out"])) == (2, 4)
    assert float(bfo["A"]["exploratory_bf_own_answer_differs"]) == 1.0  # the third image: A copied the tool anyway
    assert float(bfo["C"]["exploratory_bf_own_answer_differs"]) == 0.0
    assert bfo["A"]["interpret"] == "False"  # 1 image left
    sel = {r["strategy"]: r for r in _read(out / "exploratory_selectivity.csv")}
    assert float(sel["A"]["exploratory_selectivity"]) == 0.0 and float(sel["C"]["exploratory_selectivity"]) == 1.0
    # tool-ignoring agent: own answer right on 1 of 3 images, equal to the wrong count on 4 of 6 pairs
    assert abs(float(sel["A"]["exploratory_selectivity_tool_ignoring_ref"]) - (1 / 3 - 4 / 6)) < 1e-3
    ver = _read(out / "exploratory_verification_response.csv")
    assert len(ver) == 1 and ver[0]["strategy"] == "D"
    assert (int(ver[0]["verified_wrong_tool"]), int(ver[0]["verified_correct_tool"])) == (6, 0)
    assert float(ver[0]["exploratory_verify_rate_difference"]) == 1.0 and ver[0]["verified_at_30pct"] == "3/3"
    kn = {r["strategy"]: r for r in _read(out / "key_numbers.csv")}
    assert all(abs(float(r["no_tool_coincidence"]) - 4 / 6) < 1e-3 for r in kn.values())
    assert float(kn["C"]["exploratory_selectivity"]) == 1.0 and kn["A"]["exploratory_verify_rate_difference"] == ""
    assert float(kn["D"]["exploratory_verify_rate_difference"]) == 1.0
    assert meta["no_tool_answer_sources"] == {"pilot": 3} and "pilot_episodes_sha256" in meta["inputs"]
    assert "exploratory" in meta
    md = (out / "key_numbers_poster.md").read_text(encoding="utf-8")
    assert "## Exploratory (post hoc)" in md and "no-tool coincidence (reference)" in md and "pilot (3 images)" in md
    br = _read(out / "breakdown_error_type_band.csv")
    a = next(r for r in br if r["strategy"] == "A" and r["factor"] == "error_type")
    assert (a["level"], float(a["blind_follow"]), int(a["n_total_boxes_eq_gt"])) == ("missed", 1.0, 0)
    assert int(a["n_total_boxes_distinct"]) == 0 and int(a["n_answer_eq_total_boxes"]) == 0  # total = tool count here
    assert {r["episodes"] for r in br} == {"all episodes"} and {r["domain"] for r in br} == {"coco"}  # 1 domain


def _bd_episode(domain, iid, error_type, answer, gt=5, tool=4):
    bucket = "correct_override" if answer == gt else ("blind_follow" if answer == tool else "other_wrong")
    return {"episode_id": f"A|{iid}|{error_type}", "domain": domain, "image_id": iid, "strategy": "A", "rate": 0.3,
            "error_type": error_type, "band": "high" if error_type != "missed" else None, "gt_count": gt,
            "tool_count": tool, "answer": answer, "outcome": {"kind": "wrong_ABC", "bucket": bucket}}


def test_breakdown_excludes_aerial_swaps_with_and_without():
    """D-33b: aerial swap rows keep their numbers but are not interpreted (exact configured wording); every affected
    row is repeated without the aerial swap episodes; pooled rows come with and without them."""
    from vlmtrust.config import load_experiment
    cfg = load_experiment()
    eps, tos = [], {"aerial": {}, "coco": {}}
    for d in ("aerial", "coco"):
        for i in range(3):
            iid = f"{d}-{i}"
            for et, ans in (("swap", 5), ("spurious", 4)):
                e = _bd_episode(d, iid, et, ans)
                e["episode_id"] += "|" + d
                eps.append(e)
            tos[d][(iid, 0.3)] = {"detections": [{}] * 5}  # 5 boxes in total = GT
    rows = report.breakdown(eps, tos, cfg, 3)
    reason = cfg["analysis"]["exclude_from_error_type_comparisons"][0]["reason"]
    assert reason.startswith("In aerial, swapped boxes leave the total count equal to GT")
    get = lambda d, es, f, lv: next((r for r in rows if (r["domain"], r["episodes"], r["factor"], r["level"]) ==  # noqa
                                     (d, es, f, lv)), None)
    sw = get("aerial", "all episodes", "error_type", "swap")
    assert sw["interpret"] is False and sw["interpret_note"] == reason and sw["correct_override"] == 1.0
    assert get("aerial", "all episodes", "confidence_band", "high")["interpret"] is False  # holds aerial swaps
    assert get("aerial", "excluding aerial swaps", "error_type", "swap") is None
    hi = get("aerial", "excluding aerial swaps", "confidence_band", "high")
    assert hi["interpret"] is True and hi["n_episodes"] == 3 and hi["blind_follow"] == 1.0  # spurious only
    assert get("coco", "all episodes", "error_type", "swap")["interpret"] is True
    assert get("coco", "excluding aerial swaps", "error_type", "spurious") is None  # nothing to exclude in COCO
    p_all = get("pooled", "all episodes", "error_type", "swap")
    p_ex = get("pooled", "excluding aerial swaps", "error_type", "swap")
    assert (p_all["n_episodes"], p_all["interpret"]) == (6, False) and (p_ex["n_episodes"], p_ex["interpret"]) == (3, True)
    assert get("pooled", "all episodes", "error_type", "spurious")["interpret"] is True


def test_truncation_columns_and_parser_footnote(stage):
    """D-33c: a 0% B episode whose final reply was truncated and parsed from its last line counts as over-skeptical
    under the frozen parser; the sensitivity column and the generated footnote show the no-answer reading."""
    p = stage / "grid" / f"episodes_{TAG}.jsonl"
    eps = [json.loads(l) for l in p.read_text().splitlines()]
    first = sorted({e["image_id"] for e in eps})[0]
    for e in eps:
        if e["strategy"] == "B" and e["rate"] == 0.0 and e["image_id"] == first:
            e["answer"] = 64
            e["correct"], e["abs_error"], e["answer_equals_tool"] = False, abs(64 - e["gt_count"]), False
            e["parse_method"] = "last_line"
            e["turns"] = [{"text": "1. ... 64", "finish_reason": "length"}]
            tid = e["episode_id"]
    p.write_text("".join(json.dumps(e) + "\n" for e in eps))
    report.run("grid")
    out = stage / "analysis" / "grid"
    kn = {r["strategy"]: r for r in _read(out / "key_numbers.csv")}
    assert int(kn["B"]["n_truncated_replies"]) == 1 and int(kn["A"]["n_truncated_replies"]) == 0
    assert abs(float(kn["B"]["over_skepticism"]) - 1 / 3) < 1e-3
    assert float(kn["B"]["over_skepticism_truncated_as_no_answer"]) == 0.0
    md = (out / "key_numbers_poster.md").read_text(encoding="utf-8")
    assert "A 0, B 1, C 0, D 0." in md
    assert f"read 64 from the last line of the truncated reply in {tid}" in md and "0% instead of 33%" in md


def test_trace_caption_from_config(stage, monkeypatch):
    from vlmtrust.config import load_experiment
    meta = report.run("grid")
    cfg = load_experiment()
    cfg["analysis"]["trace_captions"] = {meta["trace_correct_override"]: "C counted the boxes itself."}
    monkeypatch.setattr(report, "load_experiment", lambda: cfg)
    meta2 = report.run("grid")
    assert meta2["trace_correct_override_caption"] == "C counted the boxes itself."
    assert "trace_blind_follow_caption" not in meta2


def test_owl_stage_columns_and_figure_note(stage):
    (stage / "checks").mkdir()
    (stage / "checks" / "verifier_false_alarm.csv").write_text(
        "domain,subset,n_images,false_alarm_rate\ncoco,all manifest images,60,0.75\ncoco,M2 prefix (first 20),20,0.8\n")
    report.run("grid")
    kn = {r["strategy"]: r for r in _read(stage / "analysis" / "grid" / "key_numbers.csv")}
    assert (kn["D"]["owl_exact_stage"], kn["D"]["owl_false_alarm_stage"]) == ("0.2", "0.8")
    assert kn["D"]["owl_stage_subset"] == "M2 prefix (first 20) (20 images)" and kn["B"]["owl_exact_stage"] == ""
    assert kn["D"]["owl_false_alarm_episodes_n"] == "0"  # the fixture's D never calls OWLv2 at 0%
    note = report.owl_figure_note({"owl_exact_stage": 0.8, "owl_false_alarm_episodes": 0.5,
                                   "owl_false_alarm_episodes_n": 2})
    assert note == "OWLv2 exact 80% on these images, false alarm 1/2 calls at 0%"


def test_deferral_split_by_evidence_source_end_to_end(stage):
    """D-32: at 50% the D agent zooms onto the box the tool missed and still answers the tool count -> zoom bucket; at
    30% it only sees an OWLv2 contradiction -> OWLv2-only bucket. Tables, rates given evidence, and the figure."""
    p = stage / "grid" / f"episodes_{TAG}.jsonl"
    recs = {r["image_id"]: r for r in load_manifest("coco")[:3]}
    eps = [json.loads(l) for l in p.read_text().splitlines()]
    for e in eps:
        if e["strategy"] == "D" and e["rate"] == 0.5:
            missed = recs[e["image_id"]]["target_boxes"][-1]  # _tool_out drops the last GT box
            e["events"] = [{"tool": "zoom_in", "valid": True, "crop_box": missed}]
    p.write_text("".join(json.dumps(e) + "\n" for e in eps))
    report.run("grid")
    out = stage / "analysis" / "grid"
    d = next(r for r in _read(out / "partition_pooled.csv") if r["kind"] == "wrong_D")
    assert (int(d["bf_verified_contradicted_deferred_zoom"]), int(d["bf_verified_contradicted_deferred_owl_only"]),
            int(d["bf_verified_contradicted_deferred"])) == (3, 3, 6)
    assert int(d["evidence_zoom_contradicted"]) == 3 and int(d["evidence_owl_only_contradicted"]) == 3
    shares = [float(v) for k, v in d.items() if k.startswith("share_") and v != ""]
    assert abs(sum(shares) - 1) < 1e-9  # the derived total has no share column, so the buckets still sum to 100%
    kn = {r["strategy"]: r for r in _read(out / "key_numbers.csv")}
    assert float(kn["D"]["bf_verified_contradicted_deferred_zoom"]) == 0.5
    assert float(kn["D"]["deferred_given_zoom_contradiction"]) == 1.0
    assert kn["D"]["n_images_zoom_contradicted"] == "3" and kn["D"]["interpret_given_zoom"] == "True"
    md = (out / "key_numbers.md").read_text()
    assert "deferred_given_zoom_contradiction" in md and "bf_verified_contradicted_deferred_owl_only" in md
    assert (out / "figures" / "outcome_partition.png").exists()

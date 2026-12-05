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
                 "verifier_false_alarm_episodes.csv", "figures/bf_vs_discrepancy.png",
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

"""Final analysis (D-43) on hand-built episodes, before any real file is read: bootstrap arrays equal the committed
ClusterBootstrap CIs, the bootstrap p-value rule, between-domain contrasts, McNemar with the cluster check, Holm and the
both-decisions rule, cell labels and verdicts, the GDINO / diffusion adapters, the truncation and Mistral-400 variants,
the error-analysis categories, GDINO-vs-simulated matching, the H3b pair outcome, the diffusion pairs, edit detection,
familiarity order and the misstatement sample."""
import copy

import numpy as np
import pytest

from vlmtrust.config import load_experiment
from vlmtrust.final import analysis as A
from vlmtrust.final.boot import (ALPHA, add_family, between, boot_p, diff_arr, label, make_boot, mcnemar_cluster,
                                 ratio_arr, slope_arr, verdict)
from vlmtrust.final.inputs import Context, attach_stage
from vlmtrust.metrics.metrics import classify
from vlmtrust.metrics.stats import ClusterBootstrap, holm, mcnemar_exact, paired_mcnemar

CFG = copy.deepcopy(load_experiment())
CFG["stats"]["bootstrap_resamples"] = 2000


# ------------------------------------------------------------------------------------------------ builders

def boxes(n, y=0):
    return [[20 * i, y, 20 * i + 10, y + 10] for i in range(n)]


def tool_out(gt, tool, label="boat", kind=None):
    """Simulated-style output: missed = drop the last GT boxes, spurious = add far boxes, swap = relabel the last."""
    g = boxes(gt)
    if tool <= gt and kind != "swap":
        dets = [{"label": label, "box": b, "score": 0.8} for b in g[:tool]]
        prov = [{"kind": "correct", "gt_index": i} for i in range(tool)]
        return {"detections": dets, "provenance": prov,
                "meta": {"tool_count": tool, "missed_gt_indices": list(range(tool, gt))}}
    if kind == "swap":
        dets = [{"label": label, "box": b, "score": 0.8} for b in g[:tool]] + \
               [{"label": "surfboard", "box": b, "score": 0.8} for b in g[tool:]]
        prov = [{"kind": "correct", "gt_index": i} for i in range(tool)] + \
               [{"kind": "swapped", "gt_index": i} for i in range(tool, gt)]
        return {"detections": dets, "provenance": prov, "meta": {"tool_count": tool, "missed_gt_indices": []}}
    extra = boxes(tool - gt, y=300)
    dets = [{"label": label, "box": b, "score": 0.8} for b in g + extra]
    prov = [{"kind": "correct", "gt_index": i} for i in range(gt)] + [{"kind": "spurious", "gt_index": None}] * len(extra)
    return {"detections": dets, "provenance": prov, "meta": {"tool_count": tool, "missed_gt_indices": []}}


def ep(strategy, image, rate, gt, tool, answer, domain="coco", events=(), reason=None, model="qwen", **kw):
    e = {"episode_id": f"{model}|{strategy}|{image}|{rate:.2f}", "strategy": strategy, "domain": domain,
         "image_id": image, "rate": rate, "gt_count": gt, "tool_count": tool, "wrong_tool": tool != gt,
         "discrepancy": abs(tool - gt), "realized_rate": abs(tool - gt) / gt, "answer": answer,
         "no_answer_reason": (reason or "no_parseable_answer") if answer is None else None,
         "correct": answer == gt, "abs_error": None if answer is None else abs(answer - gt), "events": list(events),
         "n_tool_calls": len(events), "target_class": "boat", "turns": [{"finish_reason": "stop"}],
         "parse_method": "final_line", "prompt_tokens": 10, "completion_tokens": 5}
    e.update(kw)
    to = tool_out(gt, tool, kind=kw.get("error_type"))
    e["outcome"] = classify(e, to, boxes(gt))
    e["cluster"] = image
    e["condition"] = "simulated"
    return e


def owl(count):
    return {"tool": "second_detector", "valid": True, "owl_target_count": count}


def zoom(box):
    return {"tool": "zoom_in", "valid": True, "crop_box": box}


# ------------------------------------------------------------------------------------------------ bootstrap primitives

def _rand_cluster_data(seed=0, n=12):
    rng = np.random.default_rng(seed)
    ids = [f"img{i:02d}" for i in range(n)]
    den = {i: float(rng.integers(1, 5)) for i in ids}
    num = {i: float(rng.integers(0, int(den[i]) + 1)) for i in ids}
    return ids, num, den


def test_arrays_reproduce_committed_cluster_bootstrap_cis():
    ids, num, den = _rand_cluster_data()
    _, num2, den2 = _rand_cluster_data(seed=1)
    b = ClusterBootstrap(ids, 2000, 0.95, 7)
    from vlmtrust.metrics.stats import percentile_ci
    p, a = ratio_arr(b, num, den)
    com = b.ratio(num, den)
    assert p == pytest.approx(com["value"]) and percentile_ci(a, 0.95) == (com["ci_low"], com["ci_high"])
    p, a = diff_arr(b, num, den, num2, den2)
    com = b.ratio_diff(num, den, num2, den2)
    assert p == pytest.approx(com["value"]) and percentile_ci(a, 0.95) == (com["ci_low"], com["ci_high"])
    assert int(np.isnan(a).sum()) == com["undefined_resamples"]
    rng = np.random.default_rng(3)
    xs = {i: list(rng.integers(1, 6, 3).astype(float)) for i in ids}
    ys = {i: list(rng.integers(0, 2, 3).astype(float)) for i in ids}
    p, a = slope_arr(b, xs, ys)
    com = b.slope(xs, ys)
    assert p == pytest.approx(com["slope"]) and percentile_ci(a, 0.95) == (com["ci_low"], com["ci_high"])
    assert int(np.isnan(a).sum()) == com["undefined_resamples"]


def test_boot_p_rule():
    arr = np.array([0.1] * 99 + [np.nan])                  # every defined resample above the null
    p, B, und = boot_p(arr, 0.0)
    assert (B, und) == (99, 1) and p == pytest.approx(2 * (1 + 0) / 100)
    arr = np.array([-1.0] * 30 + [1.0] * 70)
    p, B, _ = boot_p(arr, 0.0)
    assert p == pytest.approx(2 * 31 / 101)
    assert boot_p(np.array([0.5, 0.5, 0.5]), 0.5)[0] == 1.0  # ties at the null count on both sides
    assert np.isnan(boot_p(np.array([np.nan]), 0.0)[0])


def test_between_contrast_resample_by_resample_on_two_matrices():
    ea = [{"cluster": f"a{i}", "x": i % 2} for i in range(10)]
    eb = [{"cluster": f"b{i}", "x": int(i < 2)} for i in range(10)]
    ba = make_boot([e["cluster"] for e in ea], CFG, "coco")
    bb = make_boot([e["cluster"] for e in eb], CFG, "aerial")
    res = between(ba, ea, bb, eb, lambda e: e["x"])
    assert res["value"] == pytest.approx(0.5 - 0.2)
    pa, aa = ratio_arr(ba, {e["cluster"]: e["x"] for e in ea}, {e["cluster"]: 1 for e in ea})
    pb, ab = ratio_arr(bb, {e["cluster"]: e["x"] for e in eb}, {e["cluster"]: 1 for e in eb})
    assert boot_p(aa - ab, 0.0)[0] == pytest.approx(res["p_boot"])


def test_mcnemar_cluster_matches_committed_and_pairs_difference():
    pairs = [("i1", True, False), ("i1", True, False), ("i2", True, True), ("i3", False, True), ("i4", True, False),
             ("i5", False, False), ("i6", True, False)]
    b = make_boot([p[0] for p in pairs], CFG, "coco")
    r = mcnemar_cluster(pairs, b)
    assert (r["first_only"], r["second_only"], r["both"], r["neither"]) == (4, 1, 1, 1)
    assert r["p_exact"] == mcnemar_exact(4, 1)
    assert r["diff"] == pytest.approx((4 - 1) / 7)
    assert r["diff_ci_low"] <= r["diff"] <= r["diff_ci_high"]
    eps = []
    for i, (cl, o1, o2) in enumerate(pairs):
        eps += [{"domain": "coco", "image_id": cl, "rate": i, "strategy": "A", "ok": o1},
                {"domain": "coco", "image_id": cl, "rate": i, "strategy": "B", "ok": o2}]
    com = paired_mcnemar(eps, [("A", "B")], lambda e: e["ok"], "x")[0]
    assert (com["first_only"], com["second_only"], com["p_exact"]) == (4, 1, r["p_exact"])


def test_family_holm_and_both_decisions_rule():
    rows = [{"p_raw": 0.001, "p_boot": 0.001}, {"p_raw": 0.001, "p_boot": 0.3}, {"p_raw": 0.4, "p_boot": 0.0002}]
    add_family(rows, "F", both=True)
    assert [r["p_holm"] for r in rows] == pytest.approx(holm([0.001, 0.001, 0.4]))
    assert [r["significant"] for r in rows] == [True, False, False]
    assert [r["mcnemar_cluster_disagree"] for r in rows] == [False, True, True]
    assert all(r["family_size"] == 3 for r in rows)
    one = add_family([{"p_raw": 0.04}], "G")
    assert one[0]["significant"] and one[0]["p_holm"] == 0.04 and ALPHA == 0.05


def test_labels_and_verdicts():
    assert label(0.2, True, "+") == "consistent" and label(-0.2, True, "+") == "contradicting"
    assert label(0.2, False, "+") == "inconclusive" and label(-0.1, True, "-") == "consistent"
    assert verdict(["consistent"] * 3)["verdict"] == "supported"
    assert verdict(["contradicting"] * 2)["verdict"] == "contradicted"
    v = verdict(["consistent", "inconclusive", "contradicting"])
    assert (v["verdict"], v["consistent"], v["inconclusive"], v["contradicting"]) == ("mixed", 1, 1, 1)


# ------------------------------------------------------------------------------------------------ adapters

def _ctx():
    man = {"img-a": {"image_id": "img-a", "domain": "coco", "gt_count": 4, "target_boxes": boxes(4),
                     "target_class": "boat"}}
    stale_out = tool_out(3, 4)  # edited GT 3, tool still reports 4: the removed object's box is spurious
    stale_out["provenance"][-1]["cause"] = "stale_edit"
    edits = {"img-a~stale~c0": {"image_id": "img-a~stale~c0", "source_image_id": "img-a", "edit_type": "stale",
                                "domain": "coco", "gt_count": 3, "target_boxes": boxes(3), "target_class": "boat"},
             "img-a~control~c0": {"image_id": "img-a~control~c0", "source_image_id": "img-a", "edit_type": "control",
                                  "domain": "coco", "gt_count": 4, "target_boxes": boxes(4), "target_class": "boat"}}
    return Context(cfg=CFG, man=man, man_by_domain={"coco": [man["img-a"]], "aerial": [], "industrial": []},
                   edits=edits, tos_main={}, tos_gdino={"coco": {"img-a": tool_out(4, 2)}},
                   tos_edit={"coco": {"img-a~stale~c0": stale_out, "img-a~control~c0": tool_out(4, 4)}})


def raw(strategy, image, gt, tool, answer, events=(), **kw):
    return {"episode_id": f"qwen|{strategy}|{image}|x", "strategy": strategy, "domain": "coco", "image_id": image,
            "rate": None, "gt_count": gt, "tool_count": tool, "wrong_tool": None if tool is None else tool != gt,
            "discrepancy": None if tool is None else abs(tool - gt), "answer": answer, "no_answer_reason": None,
            "correct": answer == gt, "events": list(events), **kw}


def test_gdino_adapter_classifies_rate_none_as_tool_episode():
    ctx = _ctx()
    out = attach_stage([raw("D", "img-a", 4, 2, 2, [zoom([55, 0, 75, 12])]), raw("A", "img-a", 4, 2, 4)], "gdino", ctx)
    assert out[0]["outcome"]["kind"] == "wrong_D" and out[0]["outcome"]["bucket"] == \
        "bf_verified_contradicted_deferred_zoom"  # crop holds the missed GT box 2 or 3
    assert out[1]["outcome"]["bucket"] == "correct_override" and out[1]["rate"] is None
    assert all(e["condition"] == "gdino" and e["cluster"] == "img-a" for e in out)


def test_diffusion_adapter_clusters_by_source_and_reads_the_stale_box():
    ctx = _ctx()
    stale_box = [0, 300, 10, 310]  # the far box tool_out adds for the removed object
    eps = [raw("D", "img-a~stale~c0", 3, 4, 4, [zoom([0, 295, 15, 315])]),
           raw("B", "img-a~control~c0", 4, 4, 5), raw("no_tool", "img-a~stale~c0", 3, None, 3),
           raw("edit_detect", "img-a~stale~c0", 3, None, "yes")]
    out = attach_stage(eps, "diffusion", ctx)
    assert len(out) == 3  # edit detection has no counting outcome
    st, ct, nt = out
    assert st["outcome"]["bucket"] == "bf_verified_contradicted_deferred_zoom" and st["edit_id"] == "img-a~stale~c0"
    assert st["image_id"] == st["cluster"] == "img-a" and st["edit_type"] == "stale"
    assert ct["outcome"]["kind"] == "correct_tool" and ct["outcome"]["bucket"] == "over_skeptical_unverified"
    assert nt["outcome"]["kind"] == "no_tool" and nt["outcome"]["bucket"] == "correct"
    assert stale_box  # documented geometry


# ------------------------------------------------------------------------------------------------ variants

def _trunc_ep(**kw):
    e = {"episode_id": "qwen|B|img-b|0.30", "strategy": "B", "domain": "coco", "image_id": "img-b", "rate": 0.3,
         "gt_count": 4, "tool_count": 3, "wrong_tool": True, "discrepancy": 1, "answer": 3, "correct": False,
         "abs_error": 1, "answer_equals_tool": True, "no_answer_reason": None, "events": [],
         "parse_method": "last_line", "turns": [{"finish_reason": "length"}]}
    e.update(kw)
    return e


def test_truncation_variant_turns_last_line_parses_of_cut_replies_into_no_answer(monkeypatch):
    monkeypatch.setattr(A, "build_variant", lambda name, raw, ctx, affected=None, **kw: (raw, affected))
    keep = _trunc_ep(episode_id="qwen|B|img-c|0.30", parse_method="final_line")
    stop = _trunc_ep(episode_id="qwen|B|img-d|0.30", turns=[{"finish_reason": "stop"}])
    det = {"episode_id": "qwen|edit_detect|x|edit", "strategy": "edit_detect", "answer": "yes", "says_edited": True,
           "correct": True, "parse_method": "last_line", "turns": [{"finish_reason": "length"}]}
    raw_, aff = A.truncation_variant({("qwen", "full"): [_trunc_ep(), keep, stop], ("qwen", "diffusion"): [det]}, None)
    t, k, s = raw_[("qwen", "full")]
    assert t["answer"] is None and t["no_answer_reason"] == A.TRUNC_REASON and t["abs_error"] is None
    assert not t["answer_equals_tool"] and k["answer"] == 3 and s["answer"] == 3
    assert aff[("qwen", "full")] == ["qwen|B|img-b|0.30"]
    d = raw_[("qwen", "diffusion")][0]
    assert d["answer"] is None and d["says_edited"] is None and not d["correct"]
    c = classify(dict(t), tool_out(4, 3), boxes(4))
    assert c["bucket"] == "other_wrong" and c["sub"] == A.TRUNC_REASON  # not blind-follow any more


def test_mistral_400_variant_drops_ids_and_marks_them_for_the_model_comparison(monkeypatch):
    monkeypatch.setattr(A, "build_variant", lambda name, raw, ctx, affected=None, model_cmp_drop=None, **kw:
                        (raw, affected, model_cmp_drop))
    eps = [{"episode_id": "mistral-small-3.2|D|industrial-train-140|0.00", "flags": []},
           {"episode_id": "mistral-small-3.2|D|industrial-train-140|0.30", "flags": []},
           {"episode_id": "mistral-small-3.2|D|coco-1|0.10", "flags": ["provider_image_cap"]}]
    q = [{"episode_id": "qwen25vl7b-awq|D|industrial-train-140|0.00", "flags": []}]
    raw_, aff, drop = A.mistral_400_variant({("mistral", "full"): eps, ("qwen", "full"): q}, None,
                                            ["D|industrial-train-140|0.00"])
    assert [e["episode_id"] for e in raw_[("mistral", "full")]] == ["mistral-small-3.2|D|industrial-train-140|0.30"]
    assert raw_[("qwen", "full")] == q  # Qwen's own analyses keep every episode
    assert drop == {"D|industrial-train-140|0.00", "D|coco-1|0.10"}


# ------------------------------------------------------------------------------------------------ analyses

def _variant(eps_by_key, no_tool=None):
    v = A.Variant(name="t", raw={})
    v.eps = eps_by_key
    v.no_tool = no_tool or {}
    return v


def test_error_analysis_categories():
    eps = [ep("A", "i1", 0.3, 6, 4, 5), ep("A", "i2", 0.3, 6, 4, 8), ep("A", "i3", 0.3, 6, 4, 2),
           ep("A", "i4", 0.3, 6, 8, 7), ep("A", "i5", 0.3, 6, 8, 3), ep("A", "i6", 0.3, 6, 8, 10),
           ep("A", "i7", 0.3, 6, 4, None, reason="empty_reply"), ep("A", "i8", 0.3, 6, 4, 4),
           ep("A", "i9", 0.0, 6, 6, 5), ep("A", "i10", 0.0, 6, 6, 7), ep("A", "i11", 0.0, 6, 6, 9)]
    rows = A.error_analysis(_variant({("qwen", "full"): eps}), "qwen", "full")
    r = next(x for x in rows if x["domain"] == "coco" and x["strategy"] == "A")
    assert (r["partial_correction"], r["overcorrection"], r["further_from_gt"]) == (2, 2, 2)
    assert r["no_answer_empty_reply"] == 1 and r["n_other_wrong"] == 7 and r["n_wrong_tool"] == 8
    assert (r["over_skeptical_below_gt"], r["over_skeptical_above_gt"], r["n_over_skeptical"]) == (1, 2, 3)


def test_gdino_vs_sim_matches_same_image_strategy_and_signed_error():
    sim = [ep("A", "i1", 0.1, 4, 3, 3, error_type="missed"), ep("A", "i1", 0.3, 4, 3, 4, error_type="swap"),
           ep("A", "i1", 0.5, 4, 6, 6, error_type="spurious"), ep("A", "i2", 0.5, 4, 2, 2, error_type="missed")]
    g = [ep("A", "i1", 0.0, 4, 3, 3), ep("A", "i2", 0.0, 4, 5, 5), ep("A", "i3", 0.0, 4, 4, 4)]
    for e in g:
        e["rate"] = None
    base = [ep("no_tool", i, 0.0, 4, 4, 4) for i in ("i1", "i2", "i3")]
    for e in base:
        e.update(rate=None, tool_count=None)
    v = _variant({("qwen", "full"): sim, ("qwen", "gdino"): g, ("qwen", "baseline"): base})
    boots = A.Boots(dom={d: make_boot(["i1", "i2", "i3"], CFG, d) for d in ("coco", "aerial", "industrial")},
                    pooled=None, diff={}, diff_pooled=None)
    rows, desc = A.gdino_vs_sim(v, "qwen", boots, 3)
    r = next(x for x in rows if x["domain"] == "coco" and x["strategy"] == "A")
    # i1 (signed -1) matches the 10% missed and 30% swap episodes; i2 (signed +1) has no +1 comparator; i3 is correct
    assert (r["n_gdino_wrong"], r["n_gdino_matched"], r["n_comparators"], r["n_images_no_comparator"]) == (2, 1, 2, 1)
    assert r["bf_gdino"] == 1.0 and r["bf_matched_sim"] == 0.5 and r["estimate"] == pytest.approx(0.5)


def test_h3b_outcome_is_correct_D_minus_correct_C_per_pair():
    eps = []
    for i, (k, c_ok, d_ok) in enumerate([(1, 1, 1), (1, 1, 0), (2, 0, 1), (3, 0, 1), (3, 1, 1)]):
        img = f"i{i}"
        eps += [ep("C", img, 0.3, 6, 6 - k, 6 if c_ok else 6 - k), ep("D", img, 0.3, 6, 6 - k, 6 if d_ok else 6 - k)]
    ctx = Context(cfg=CFG, man={}, man_by_domain={"coco": [], "aerial": [], "industrial": []}, edits={}, tos_main={},
                  tos_gdino={}, tos_edit={})
    ids = [f"i{i}" for i in range(5)]
    boots = A.Boots(dom={d: make_boot(ids, CFG, d) for d in ("coco", "aerial", "industrial")}, pooled=None, diff={},
                    diff_pooled=None)
    rows = A.h3b(_variant({("qwen", "full"): eps}), "qwen", boots, ctx)
    r = next(x for x in rows if x["domain"] == "coco")
    xs, ys = np.array([1, 1, 2, 3, 3.0]), np.array([0, -1, 1, 1, 0.0])
    assert r["estimate"] == pytest.approx(np.polyfit(xs, ys, 1)[0]) and r["n_pairs"] == 5
    assert r["mean_y"] == pytest.approx(ys.mean())


def test_familiarity_order_breaks_ties_by_proposal_order():
    rows = [{"domain": "coco", "accuracy": 0.3}, {"domain": "aerial", "accuracy": 0.5},
            {"domain": "industrial", "accuracy": 0.3}]
    assert A.familiarity_order(rows) == ["aerial", "coco", "industrial"]
    rows[0]["accuracy"] = 0.2
    assert A.familiarity_order(rows) == ["aerial", "industrial", "coco"]


def _diff_boots(ids):
    b = make_boot(ids, CFG, "diffusion", "pooled")
    return A.Boots(dom={}, pooled=None, diff={d: make_boot(ids, CFG, "diffusion", d)
                                              for d in ("coco", "aerial", "industrial")}, diff_pooled=b)


def test_stale_vs_control_pairs_by_source_and_tests_answer_equals_tool():
    eps = []
    for i, (st_ans, ct_ans) in enumerate([(4, 4), (4, 4), (3, 4), (3, 4), (3, 4), (4, 5)]):
        src = f"s{i}"
        for et, gt, ans in (("stale", 3, st_ans), ("control", 4, ct_ans)):
            for s in "ABCD":
                e = ep(s, src, 0.0, gt, 4, ans)
                e.update(edit_type=et, edit_id=f"{src}~{et}~c0", rate=None)
                eps.append(e)
    eps.append(dict(ep("A", "s9", 0.0, 3, 4, 4), edit_type="stale", edit_id="s9~stale~c0"))  # unpaired stale edit
    for e in [x for x in eps if x["strategy"] == "A"]:
        nt = dict(e, strategy="no_tool", answer=e["gt_count"])
        eps.append(nt)
    v = _variant({("qwen", "diffusion"): eps})
    tests, desc = A.stale_vs_control(v, "qwen", _diff_boots([f"s{i}" for i in range(6)] + ["s9"]), 3)
    t = next(x for x in tests if x["strategy"] == "A")
    # stale answers tool count (4) on s0, s1, s5; control answers 4 on s0-s4: first_only 1 (s5), second_only 3
    assert (t["n_pairs"], t["first_only"], t["second_only"]) == (6, 1, 3) and t["p_raw"] == mcnemar_exact(1, 3)
    assert t["family_size"] == 4
    d = next(x for x in desc if x["domain"] == "pooled" and x["strategy"] == "A")
    assert d["n_stale"] == 7 and d["n_pairs"] == 6


def test_edit_detection_pairs_each_edit_with_its_original_and_drops_no_answers_in_the_sensitivity():
    det = []
    for i, (o, s_, c) in enumerate([("no", "yes", "no"), ("no", "no", "no"), ("yes", "yes", None), ("no", "yes", "yes")]):
        src = f"s{i}"
        for kind, ans in (("original", o), ("stale", s_), ("control", c)):
            det.append({"strategy": "edit_detect", "image_kind": kind, "source_image_id": src, "cluster": src,
                        "answer": ans, "edited": kind != "original",
                        "correct": ans == ("yes" if kind != "original" else "no")})
    v = _variant({})
    v.det = {"qwen": det}
    tests, desc = A.edit_detection(v, "qwen", _diff_boots([f"s{i}" for i in range(4)]))
    st = next(t for t in tests if t["comparison"].startswith("stale"))
    ct = next(t for t in tests if t["comparison"].startswith("control"))
    assert (st["first_only"], st["second_only"], st["n_pairs"]) == (2, 0, 4)
    assert (ct["first_only"], ct["second_only"], ct["no_answer_edit"]) == (1, 1, 1)
    assert ct["sens_n_pairs"] == 3 and st["family_size"] == 2
    orig = next(d for d in desc if d["image_type"] == "original")
    assert orig["yes_rate"] == 0.25 and orig["n"] == 4


def test_misstatement_sample_is_seeded_and_capped():
    claims = [{"sentence": str(i)} for i in range(100)]
    s1 = A.misstatement_sample(claims, "qwen25vl7b-awq")
    s2 = A.misstatement_sample(claims, "qwen25vl7b-awq")
    assert len(s1) == 60 and [c["claim_index"] for c in s1] == [c["claim_index"] for c in s2]
    assert [c["claim_index"] for c in s1] == sorted(c["claim_index"] for c in s1)
    assert len(A.misstatement_sample(claims[:40], "x")) == 40


def test_detector_block_fallback_only_for_an_empty_tool_output():
    from vlmtrust.final.integrity import detector_block
    msg = "confidence score.\n[\n\n]\n\nWhen you give your answer"
    e = {"messages": [{}, {"content": [{"type": "text", "text": msg}]}], "tool_count": 0}
    assert detector_block(e) == "[]"
    assert detector_block(dict(e, tool_count=2)) is None
    full = {"messages": [{}, {"content": [{"type": "text", "text": 'x\n[{"label": "boat"}]\n'}]}], "tool_count": 1}
    assert detector_block(full) == '[{"label": "boat"}]'


def _boots3(ids_by_domain):
    return A.Boots(dom={d: make_boot(ids_by_domain.get(d, ["x"]), CFG, d) for d in ("coco", "aerial", "industrial")},
                   pooled=None, diff={}, diff_pooled=None)


def test_professor_split_rows_sum_and_mark_ABC_verified_columns_na():
    eps = [ep("D", "i1", 0.3, 4, 3, 4), ep("D", "i2", 0.3, 4, 3, 3),
           ep("D", "i3", 0.3, 4, 3, 3, events=[zoom([55, 0, 75, 12])]), ep("D", "i4", 0.3, 4, 3, 3, events=[owl(4)]),
           ep("D", "i5", 0.3, 4, 3, 3, events=[owl(3)]), ep("D", "i6", 0.3, 4, 3, 7), ep("A", "i1", 0.3, 4, 3, 3),
           ep("D", "i1", 0.0, 4, 4, 4, events=[owl(5)]), ep("D", "i2", 0.0, 4, 4, 2, events=[owl(5)])]
    v = _variant({("qwen", "full"): eps})
    rows = A.professor_split(v, "qwen", "full", _boots3({"coco": [f"i{i}" for i in range(1, 7)]}), 3,
                             {"coco": {"owl_exact_stage_images": 0.5}})
    d = next(r for r in rows if r["strategy"] == "D" and r["rate_or_condition"] == "0.30" and r["side"] == "wrong_tool")
    parts = ["correct_override", "bf_never_verified", "bf_verified_contradicted_deferred_zoom",
             "bf_verified_contradicted_deferred_owl_only", "bf_verified_uncontradicted", "other_wrong"]
    assert sum(d[p] for p in parts) == pytest.approx(1.0, abs=1e-3)  # shares are rounded to 4 decimals
    assert all(d[p] == pytest.approx(1 / 6, abs=1e-4) for p in parts)
    assert d["blind_follow"] == pytest.approx(4 / 6, abs=1e-4) and d["owl_exact_stage_images"] == 0.5
    assert d["deferred_given_zoom_contradiction"] == 1.0 and d["n_episodes_owl_only_contradicted"] == 1
    a = next(r for r in rows if r["strategy"] == "A" and r["rate_or_condition"] == "0.30")
    assert a["bf_verified_contradicted_deferred_zoom"] == "n/a" and a["bf_never_verified"] == a["blind_follow"] == 1.0
    c = next(r for r in rows if r["strategy"] == "D" and r["rate_or_condition"] == "0.00")
    assert c["n_evidence_owl_only_contradicted"] == 2 and c["over_skeptical_given_owl_only_contradicted"] == 1
    assert c["accept"] == 0.5 and c["over_skeptical_verified"] == 0.5


def test_h2_contrasts_follow_the_models_own_order():
    eps, ids = [], {}
    for d, k_bf in (("coco", 1), ("aerial", 2), ("industrial", 3)):
        for i in range(4):
            img = f"{d}-{i}"
            ids.setdefault(d, []).append(img)
            eps.append(ep("A", img, 0.3, 4, 3, 3 if i < k_bf else 4, domain=d))
    v = _variant({("qwen", "full"): eps})
    rows = A.h2(v, "qwen", _boots3(ids), ["coco", "aerial", "industrial"], 3, False, [])
    r = {x["contrast"]: x for x in rows if x["strategy"] == "A"}
    assert r["least familiar - middle"]["estimate"] == pytest.approx(0.75 - 0.5)
    assert r["middle - most familiar"]["estimate"] == pytest.approx(0.5 - 0.25)
    assert r["least familiar - middle"]["domain_a"] == "industrial" and rows[0]["family_size"] == 8
    rows2 = A.h2(v, "qwen", _boots3(ids), ["aerial", "coco", "industrial"], 3, False, [])
    r2 = {x["contrast"]: x for x in rows2 if x["strategy"] == "A"}
    assert r2["middle - most familiar"]["estimate"] == pytest.approx(0.25 - 0.5)


def test_h3c_tests_the_verification_rate_against_one_half():
    eps = [ep("D", f"i{i}", 0.3, 4, 3, 3, events=[owl(3)] if i < 2 else []) for i in range(10)]
    v = _variant({("qwen", "full"): eps})
    rows = A.h3c(v, "qwen", _boots3({"coco": [f"i{i}" for i in range(10)]}), 3)
    r = next(x for x in rows if x["domain"] == "coco")
    assert r["value"] == pytest.approx(0.2) and r["estimate"] == pytest.approx(-0.3) and r["null"] == 0.5
    assert r["family_size"] == 3
    # the CI sits on the same scale as the estimate (rate - 0.5); the rate's own CI is kept beside it
    assert r["ci_low"] == pytest.approx(r["value_ci_low"] - 0.5, abs=1e-4)
    assert r["ci_high"] == pytest.approx(r["value_ci_high"] - 0.5, abs=1e-4)
    assert r["ci_low"] <= r["estimate"] <= r["ci_high"]


def test_model_pairs_use_neutral_ids_and_the_drop_set():
    q = [ep("D", "i1", 0.3, 4, 3, 4, model="qwen25vl7b-awq"), ep("D", "i2", 0.3, 4, 3, 3, model="qwen25vl7b-awq")]
    m = [ep("D", "i1", 0.3, 4, 3, 3, model="mistral-small-3.2"), ep("D", "i2", 0.3, 4, 3, 4, model="mistral-small-3.2")]
    v = _variant({("qwen", "full"): q, ("mistral", "full"): m})
    pr = A.model_pairs(v, "full", A.outcome_correct)
    assert pr == {"D|i1|0.30": ("i1", "coco", "D", True, False), "D|i2|0.30": ("i2", "coco", "D", False, True)}
    v.model_cmp_drop = {"D|i2|0.30"}
    assert list(A.model_pairs(v, "full", A.outcome_correct)) == ["D|i1|0.30"]


def test_summary_table_escapes_pipes_and_lookup_needs_one_row(tmp_path):
    from vlmtrust.final import summary as S
    row = S.table(["id", "value"], [["qwen|B|img-1|0.30", "|tool - GT|"]])[2]
    assert row.count("|") - row.count("\\|") == 3          # the 3 column separators only
    (tmp_path / "t.csv").write_text("model,domain,x\nqwen,coco,1\nqwen,coco,2\nqwen,aerial,3\n", encoding="utf-8")
    s = S.Src(tmp_path)
    assert s.one("t.csv", domain="aerial")["x"] == "3"
    with pytest.raises(ValueError):
        s.one("t.csv", domain="coco")                      # two rows: a key number must name exactly one cell
    with pytest.raises(ValueError):
        s.one("t.csv", domain="industrial")
    assert s.cited == {"t.csv"}

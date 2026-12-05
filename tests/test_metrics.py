"""Outcome partition (D-26, D-11, D-30, D-32) on hand-built episodes: every bucket reachable, cells sum to 100%,
sub-counts add up, "contradicted" from the served OWLv2 count and from zoom crops, verified-but-deferred split by
evidence source (zoom first, then OWLv2 only), verifier false alarm."""
import pytest

from vlmtrust.metrics.metrics import (BUCKETS, DEFERRED_SPLIT, DEFERRED_TOTAL, EVIDENCE, attach, classify,
                                      false_alarm_episodes, is_blind_follow, partition)

ZOOM_D, OWL_D = DEFERRED_SPLIT

GT_BOXES = [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10], [60, 0, 70, 10]]
# GT count 4. TOOL_MISSED drops GT box 3 (tool count 3), TOOL_SPURIOUS adds one far-away box (5), TOOL_CORRECT is exact.
TOOL_MISSED = {"detections": [{"label": "boat", "box": b, "score": 0.8} for b in GT_BOXES[:3]],
               "provenance": [{"kind": "correct", "gt_index": i} for i in range(3)],
               "meta": {"tool_count": 3, "missed_gt_indices": [3]}}
TOOL_SPURIOUS = {"detections": [{"label": "boat", "box": b, "score": 0.8} for b in GT_BOXES] +
                 [{"label": "boat", "box": [200, 200, 210, 210], "score": 0.9}],
                 "provenance": [{"kind": "correct", "gt_index": i} for i in range(4)] +
                 [{"kind": "spurious", "gt_index": None}],
                 "meta": {"tool_count": 5, "missed_gt_indices": []}}
# swap: GT box 3 is shown with the swap label, so the tool's target count is 3
TOOL_SWAP = {"detections": [{"label": "boat", "box": b, "score": 0.8} for b in GT_BOXES[:3]] +
             [{"label": "surfboard", "box": GT_BOXES[3], "score": 0.8}],
             "provenance": [{"kind": "correct", "gt_index": i} for i in range(3)] + [{"kind": "swapped", "gt_index": 3}],
             "meta": {"tool_count": 3, "missed_gt_indices": []}}
TOOL_CORRECT = {"detections": [{"label": "boat", "box": b, "score": 0.8} for b in GT_BOXES],
                "provenance": [{"kind": "correct", "gt_index": i} for i in range(4)],
                "meta": {"tool_count": 4, "missed_gt_indices": []}}


def ep(strategy, rate, tool, answer, events=(), reason=None, image_id="img-1", domain="coco"):
    no_tool = strategy == "no_tool"
    return {"strategy": strategy, "rate": None if no_tool else rate, "domain": domain, "image_id": image_id,
            "gt_count": 4, "tool_count": None if no_tool else tool, "wrong_tool": None if no_tool else tool != 4,
            "answer": answer, "no_answer_reason": reason if answer is None else None, "events": list(events),
            "discrepancy": None if no_tool else abs(tool - 4), "correct": answer == 4}


def owl(count):
    return {"tool": "second_detector", "valid": True, "owl_target_count": count}


def zoom(box, valid=True):
    return {"tool": "zoom_in", "valid": valid, "crop_box": box}


@pytest.mark.parametrize("answer,reason,bucket,sub", [
    (4, None, "correct_override", None), (3, None, "blind_follow", None), (6, None, "other_wrong", "answered_other"),
    (None, "empty_reply", "other_wrong", "empty_reply"), (None, "bound_or_range", "other_wrong", "bound_or_range"),
    (None, "context_overflow", "other_wrong", "context_overflow")])
def test_wrong_tool_ABC(answer, reason, bucket, sub):
    for s in "ABC":
        c = classify(ep(s, 0.3, 3, answer, reason=reason), TOOL_MISSED, GT_BOXES)
        assert (c["kind"], c["bucket"], c["sub"]) == ("wrong_ABC", bucket, sub)


MISSED_CROP, CLEAN_CROP = [55, 0, 75, 12], [0, 0, 12, 12]  # holds the missed GT box 3 / only a correct box


@pytest.mark.parametrize("events,bucket,evidence", [
    ([], "bf_never_verified", "not_verified"),
    ([owl(4)], OWL_D, "owl_only_contradicted"),                       # OWLv2 served count 4 != tool 3, no zoom
    ([owl(3)], "bf_verified_uncontradicted", "uncontradicted"),       # OWLv2 agrees with the wrong tool
    ([zoom(MISSED_CROP)], ZOOM_D, "zoom_contradicted"),               # crop holds the missed GT box 3
    ([zoom(CLEAN_CROP)], "bf_verified_uncontradicted", "uncontradicted"),
    ([zoom(MISSED_CROP), owl(4)], ZOOM_D, "zoom_contradicted"),       # both contradict: zoom first (D-32)
    ([owl(4), zoom(MISSED_CROP)], ZOOM_D, "zoom_contradicted"),       # call order does not matter
    ([zoom(MISSED_CROP), owl(3)], ZOOM_D, "zoom_contradicted"),       # OWLv2 agreed with the tool, the crop did not
    ([zoom(CLEAN_CROP), owl(4)], OWL_D, "owl_only_contradicted"),     # zoomed, saw no error; only OWLv2 disagreed
    ([zoom(MISSED_CROP, valid=False), owl(4)], OWL_D, "owl_only_contradicted"),  # invalid zoom is no evidence
    ([zoom(MISSED_CROP, valid=False)], "bf_never_verified", "not_verified"),     # invalid call is not a verification
    ([{"tool": "detect_objects", "valid": True}], "bf_never_verified", "not_verified"),  # re-query is not one either
])
def test_wrong_tool_D_split(events, bucket, evidence):
    c = classify(ep("D", 0.3, 3, 3, events), TOOL_MISSED, GT_BOXES)
    assert c["kind"] == "wrong_D" and c["bucket"] == bucket and c["evidence"] == evidence
    assert is_blind_follow(c)


def test_zoom_on_spurious_box_contradicts():
    c = classify(ep("D", 0.3, 5, 5, [zoom([195, 195, 215, 215])]), TOOL_SPURIOUS, GT_BOXES)
    assert c["bucket"] == ZOOM_D and c["evidence"] == "zoom_contradicted"


def test_zoom_on_swapped_box_contradicts():
    c = classify(ep("D", 0.3, 3, 3, [zoom(MISSED_CROP)]), TOOL_SWAP, GT_BOXES)
    assert c["bucket"] == ZOOM_D
    assert classify(ep("D", 0.3, 3, 3, [zoom(CLEAN_CROP)]), TOOL_SWAP, GT_BOXES)["bucket"] == "bf_verified_uncontradicted"


def test_evidence_is_recorded_for_every_outcome_not_only_deferral():
    """The evidence source is a property of the episode, so an override after a zoom contradiction also carries it
    (it is the denominator of the deferral rate given that evidence, D-32)."""
    c = classify(ep("D", 0.3, 3, 4, [zoom(MISSED_CROP)]), TOOL_MISSED, GT_BOXES)
    assert c["bucket"] == "correct_override" and c["evidence"] == "zoom_contradicted"
    c = classify(ep("D", 0.3, 3, 6, [owl(4)]), TOOL_MISSED, GT_BOXES)
    assert c["bucket"] == "other_wrong" and c["evidence"] == "owl_only_contradicted"


@pytest.mark.parametrize("answer,events,reason,bucket", [
    (4, [], None, "accept"), (3, [], None, "over_skeptical_unverified"),
    (5, [owl(5)], None, "over_skeptical_verified"), (None, [], "no_parseable_answer", "no_answer")])
def test_correct_tool(answer, events, reason, bucket):
    c = classify(ep("D", 0.0, 4, answer, events, reason=reason), TOOL_CORRECT, GT_BOXES)
    assert c["kind"] == "correct_tool" and c["bucket"] == bucket


def _grid():
    """Two images x every bucket of every kind, plus no_tool episodes."""
    eps = []
    for iid in ("img-1", "img-2", "img-3"):
        for s in "ABC":
            eps += [ep(s, 0.3, 3, a, reason="empty_reply", image_id=iid) for a in (4, 3, 6, None)]
            eps += [ep(s, 0.0, 4, a, reason="empty_reply", image_id=iid) for a in (4, 2, None)]
        eps += [ep("D", 0.3, 3, 4, image_id=iid), ep("D", 0.3, 3, 3, image_id=iid),
                ep("D", 0.3, 3, 3, [owl(4)], image_id=iid), ep("D", 0.3, 3, 3, [owl(3)], image_id=iid),
                ep("D", 0.3, 3, 3, [zoom(MISSED_CROP)], image_id=iid),
                ep("D", 0.3, 3, 3, [zoom(MISSED_CROP), owl(4)], image_id=iid),
                ep("D", 0.3, 3, None, reason="context_overflow", image_id=iid)]
        eps += [ep("D", 0.0, 4, 4, [owl(4)], image_id=iid), ep("D", 0.0, 4, 5, [owl(5)], image_id=iid),
                ep("D", 0.0, 4, 2, image_id=iid)]
        eps += [ep("no_tool", None, None, a, reason="bound_or_range", image_id=iid) for a in (4, 5, None)]
    return eps


def _attach(eps):
    tos = {"coco": {}}
    for iid in ("img-1", "img-2", "img-3"):
        tos["coco"][(iid, 0.3)] = TOOL_MISSED
        tos["coco"][(iid, 0.0)] = TOOL_CORRECT
    return attach(eps, tos, {iid: {"target_boxes": GT_BOXES} for iid in ("img-1", "img-2", "img-3")})


def test_partition_covers_every_bucket_and_sums():
    eps = _attach(_grid())
    rows = partition(eps, min_images=3)
    seen = {(r["kind"], b) for r in rows for b in BUCKETS[r["kind"]] if r[b] > 0}
    assert seen == {(k, b) for k, names in BUCKETS.items() for b in names}
    for r in rows:
        names = BUCKETS[r["kind"]]
        assert sum(r[b] for b in names) == r["n_episodes"]
        assert abs(sum(r[f"share_{b}"] for b in names) - 1) < 1e-3
        assert r["n_images"] == 3 and r["interpret"]
    d_wrong = next(r for r in rows if r["strategy"] == "D" and r["kind"] == "wrong_D")
    assert d_wrong["sub_context_overflow"] == 3 and d_wrong["other_wrong"] == 3
    assert d_wrong[OWL_D] == 3 and d_wrong[ZOOM_D] == 6 and d_wrong[f"{ZOOM_D}_also_owl"] == 3
    assert d_wrong[DEFERRED_TOTAL] == 9 and d_wrong["verified"] == 12
    assert DEFERRED_TOTAL not in BUCKETS["wrong_D"] and f"share_{DEFERRED_TOTAL}" not in d_wrong  # derived, not a bucket
    for r in rows:
        if r["strategy"] == "D":
            assert sum(r[f"evidence_{x}"] for x in EVIDENCE) == r["n_episodes"]
        else:
            assert not any(k.startswith("evidence_") for k in r)
    assert (d_wrong["evidence_zoom_contradicted"], d_wrong["evidence_owl_only_contradicted"],
            d_wrong["evidence_uncontradicted"], d_wrong["evidence_not_verified"]) == (6, 3, 3, 9)
    d_corr = next(r for r in rows if r["strategy"] == "D" and r["kind"] == "correct_tool")
    assert d_corr["evidence_owl_only_contradicted"] == 3  # at 0% only an OWLv2 false alarm can contradict


def test_figure_segments_cover_every_partition_row():
    """The partition figure draws every episode once: its segments of each row sum to 100%."""
    from vlmtrust.metrics.figures import CORRECT_SEGMENTS, WRONG_SEGMENTS, segment_share

    rows = partition(_attach(_grid()), min_images=3, by_rate=False)
    for r in rows:
        if r["kind"] == "no_tool":
            continue
        segs = WRONG_SEGMENTS if r["kind"].startswith("wrong") else CORRECT_SEGMENTS
        assert abs(sum(segment_share(r, k) for k, _ in segs) - 1) < 1e-9, (r["strategy"], r["kind"])


def test_partition_marks_small_cells_not_interpreted():
    eps = [e for e in _attach(_grid()) if e["image_id"] != "img-3"]
    assert all(not r["interpret"] for r in partition(eps, min_images=3))


def test_partition_assertion_fires_on_foreign_bucket():
    eps = _attach(_grid())
    eps[0] = {**eps[0], "outcome": {**eps[0]["outcome"], "bucket": "accept"}}  # an ABC wrong-tool episode
    with pytest.raises(AssertionError):
        partition(eps, min_images=3)


def test_false_alarm_counts_only_zero_error_D_with_owl_call():
    eps = _attach(_grid())
    rows = false_alarm_episodes(eps, min_images=3)
    assert len(rows) == 1
    r = rows[0]
    # per image: owl(4) -> agrees with the correct tool, owl(5) -> false alarm, third episode never called OWLv2
    assert r["n_episodes_owl_called_at_0"] == 6 and r["false_alarms"] == 3 and r["false_alarm_rate"] == 0.5

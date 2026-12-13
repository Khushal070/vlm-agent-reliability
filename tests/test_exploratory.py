"""Exploratory (post hoc, D-34) helpers: the rule that finds claims about a tool's returned count in D's replies."""
from vlmtrust.metrics import exploratory as ex

TRACE_ID = "qwen25vl7b-awq|D|industrial-test-34|0.50"
# the five replies of the preliminary analysis's trace figure episode, verbatim (results/m2/grid/episodes_qwen25vl7b-awq.jsonl)
TRACE_TURNS = [
    'The object detector output seems to be incorrect as it only detects 4 tube caps, but there are 8 visible in the '
    'image.\n\nAction: {"tool": "detect_objects", "args": {}}',
    'The object detector output still only detects 4 tube caps, but there are 8 visible in the image.\n\nAction: '
    '{"tool": "second_detector", "args": {}}',
    'The second object detector output still only detects 4 tube caps, but there are 8 visible in the image.\n\nAction: '
    '{"tool": "detect_objects", "args": {}}',
    'The object detector output still only detects 4 tube caps, but there are 8 visible in the image.\n\nAction: '
    '{"tool": "zoom_in", "args": {"box": [315, 60, 789, 685]}}',
    'The zoomed view confirms that there are 8 tube caps in the image.\n\nFinal answer: 8']


def _trace_episode():
    return {"episode_id": TRACE_ID, "domain": "industrial", "strategy": "D", "image_id": "industrial-test-34",
            "rate": 0.5, "tool_count": 4, "target_class": "tube cap", "question": "How many tube caps are in this image?",
            "turns": [{"text": t} for t in TRACE_TURNS],
            "events": [{"tool": "detect_objects", "valid": True}, {"tool": "second_detector", "valid": True,
                                                                  "owl_target_count": 0},
                       {"tool": "detect_objects", "valid": True}, {"tool": "zoom_in", "valid": True}]}


def test_trace_episode_owlv2_misreport_is_flagged():
    claims = ex.misstatement_claims([_trace_episode()])
    owl = [c for c in claims if c["tool"] == "owlv2"]
    assert len(owl) == 1 and (owl[0]["turn"], owl[0]["claimed"], owl[0]["returned"], owl[0]["status"]) == \
        (2, 4, 0, "misstated")
    prim = [c for c in claims if c["tool"] == "primary"]
    assert [c["turn"] for c in prim] == [0, 1, 3] and all(c["status"] == "correct" for c in prim)
    assert not any(c["turn"] == 4 for c in claims)  # "The zoomed view confirms ..." is not a claim about a detector


def test_extract_claim_rules():
    nouns = ex.target_nouns({"target_class": "boat", "question": "How many boats are in this image?"})
    assert ex.extract_claim("The object detector output suggests there are four boats in the image.", nouns) == \
        ("primary", 4)
    assert ex.extract_claim("The second detector also suggests there are 4 boats.", nouns) == ("owlv2", 4)
    assert ex.extract_claim("According to the second_detector, there are no boats.", nouns) == ("owlv2", 0)
    # the clause ends at a contrast word: the count after "but" is the agent's own
    assert ex.extract_claim("The detector only detects 3 boats, but there are 6 boats visible.", nouns) == ("primary", 3)
    # sentences whose subject is not a detector are skipped (lower bound)
    assert ex.extract_claim("Based on the zoomed-in view and the detector output, there are 10 boats.", nouns) is None
    assert ex.extract_claim("The detector found 5 objects in total.", nouns) is None  # no target noun
    assert ex.extract_claim("The detector output lists 7 detections labeled boat.", nouns) == ("primary", 7)
    planes = ex.target_nouns({"target_class": "airplane", "question": "How many airplanes are in this image?"})
    assert ex.extract_claim("The detector reports 12 aircraft.", planes) == ("primary", 12)


def test_owlv2_claim_before_any_owlv2_result_is_not_scored():
    ep = _trace_episode()
    ep["turns"] = [{"text": "The second detector found 3 tube caps."}]
    ep["events"] = []
    (c,) = ex.misstatement_claims([ep])
    assert (c["tool"], c["returned"], c["status"]) == ("owlv2", None, "no_result_yet")

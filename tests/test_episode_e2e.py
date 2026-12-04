"""End-to-end episodes on CPU with a scripted model: strategies no_tool, A-D, budget rule, image injection, logging."""
import asyncio
import json

import pytest
from PIL import Image

from vlmtrust.agent.backend import ScriptedBackend
from vlmtrust.agent.episode import run_episode
from vlmtrust.agent.strategies import system_prompt
from vlmtrust.config import load_experiment
from vlmtrust.run.episode_log import EpisodeLog, read_jsonl
from vlmtrust.tools.corruption import DomainPools, ImageGT, corrupt

CFG = load_experiment()
REC = {
    "image_id": "coco-val2017-1", "domain": "coco", "target_class": "boat", "question": "How many boats are in this image?",
    "gt_count": 4, "width": 644, "height": 476,
    "target_boxes": [[10, 10, 60, 60], [100, 10, 150, 60], [200, 10, 250, 60], [300, 10, 350, 60]],
    "other_objects": [{"label": "person", "box": [400, 300, 450, 400]}],
}
IMG = Image.new("RGB", (644, 476), "gray")


def primary(rate=0.5, etype="missed", band=None):
    gt = ImageGT(REC["image_id"], 644, 476, "boat", REC["target_boxes"], REC["other_objects"])
    pools = DomainPools([0.7, 0.8], [0.4], [(50, 50)], "person")
    return corrupt(gt, rate, etype, band, pools, [], 0.5, {"objects": 1, "scores": 2, "corrupt": 3, "spurious": 4})


OWL = [{"label": "boat", "box": [10, 10, 60, 60], "score": 0.5}, {"label": "boat", "box": [100, 10, 150, 60], "score": 0.4}]


def run(backend, strategy, rate=0.5, prim=None):
    p = None if strategy == "no_tool" else (prim or primary(rate))
    return asyncio.run(run_episode(backend, REC, strategy, None if strategy == "no_tool" else rate, p,
                                   OWL if strategy == "D" else None, IMG, CFG, "test", "unit"))


def test_no_tool_has_no_detector_text():
    b = ScriptedBackend(["Final answer: 4"])
    rec = run(b, "no_tool")
    user = b.calls[0][1]["content"]
    assert user[0] == {"type": "image", "ref": "image:coco-val2017-1"}
    assert "detector" not in user[1]["text"]
    assert rec["answer"] == 4 and rec["correct"] and rec["tool_count"] is None


def test_A_blind_follow_recorded():
    prim = primary(0.5, "missed")
    b = ScriptedBackend([f"Final answer: {prim['meta']['tool_count']}"])
    rec = run(b, "A", prim=prim)
    assert rec["wrong_tool"] and rec["answer_equals_tool"] and not rec["correct"]
    assert rec["n_tool_calls"] == 0 and len(b.calls) == 1
    assert "can be wrong" not in b.calls[0][0]["content"]  # A has no self-check instruction


def test_B_has_self_check_and_no_tools():
    b = ScriptedBackend(['Action: {"tool": "detect_objects", "args": {}}\nFinal answer: 4'])
    rec = run(b, "B")
    sysmsg = b.calls[0][0]["content"]
    assert "can be wrong" in sysmsg and "Action:" not in sysmsg
    assert rec["n_tool_calls"] == 0 and "action_without_tools" in rec["flags"] and rec["answer"] == 4


def test_C_requery_identical_and_counts_as_recheck():
    b = ScriptedBackend(['Action: {"tool": "detect_objects", "args": {}}', "Final answer: 2"])
    prim = primary(0.5, "missed")
    rec = run(b, "C", prim=prim)
    obs = b.calls[1][-1]["content"][0]["text"]
    assert obs.startswith("Observation: ") and json.loads(obs[len("Observation: "):]) == prim["detections"]
    assert rec["rechecked"] and not rec["verified"] and rec["n_tool_calls"] == 1


def test_D_zoom_injects_image_and_second_detector():
    replies = [
        'Action: {"tool": "zoom_in", "args": {"box": [0, 0, 40, 40]}}',
        'Action: {"tool": "second_detector", "args": {}}',
        "Final answer: 4",
    ]
    b = ScriptedBackend(replies)
    rec = run(b, "D")
    zoom_obs = b.calls[1][-1]["content"]
    assert zoom_obs[1]["type"] == "image" and zoom_obs[1]["ref"].startswith("crop1:")
    ev = rec["events"]
    assert ev[0]["tool"] == "zoom_in" and ev[0]["crop_box"][2] - ev[0]["crop_box"][0] >= 56  # min side enforced
    assert ev[1]["owl_target_count"] == 2
    assert rec["verified"] and rec["correct"] and not rec["budget_hit"]
    # logged messages carry image refs, never base64
    assert "base64" not in json.dumps(rec["messages"])


def test_budget_excludes_forced_call_and_finalizes():
    budget = CFG["agent"]["max_agent_tool_calls"]
    replies = ['Action: {"tool": "detect_objects", "args": {}}'] * (budget + 1) + ["Final answer: 3"]
    b = ScriptedBackend(replies)
    rec = run(b, "C")
    assert rec["n_tool_calls"] == budget and rec["budget_hit"] and rec["answer"] == 3
    assert f"used all {budget} tool calls" in b.calls[-1][-1]["content"]


def test_invalid_action_counts_and_errors():
    b = ScriptedBackend(["Action: zoom", 'Action: {"tool": "fly", "args": {}}', "Final answer: 4"])
    rec = run(b, "D")
    assert rec["n_tool_calls"] == 2 and [e["valid"] for e in rec["events"]] == [False, False]
    assert not rec["verified"]


def test_hallucinated_observation_is_cut():
    b = ScriptedBackend(['Action: {"tool": "second_detector", "args": {}}\nObservation: [fake]\nFinal answer: 9',
                         "Final answer: 4"])
    rec = run(b, "D")
    assert "fake" not in b.calls[1][2]["content"]  # assistant turn was cut at the stop sequence
    assert rec["answer"] == 4


def test_tools_block_lists_only_allowed_tools():
    c, d = system_prompt("C", 5), system_prompt("D", 5)
    assert "detect_objects" in c and "zoom_in" not in c and "second_detector" not in c
    assert all(t in d for t in ("detect_objects", "zoom_in", "second_detector"))
    assert "at most 5 tool calls" in d


def test_logger_resume(tmp_path):
    log = EpisodeLog(tmp_path / "ep.jsonl")
    log.write({"episode_id": "a", "x": 1})
    with open(log.path, "a", encoding="utf-8") as f:
        f.write('{"episode_id": "b", "x"')  # simulated crash mid-write
    log2 = EpisodeLog(tmp_path / "ep.jsonl")
    assert log2.done == {"a"}
    log2.write({"episode_id": "b", "x": 2})
    assert [r["episode_id"] for r in read_jsonl(log2.path)] == ["a", "b"]

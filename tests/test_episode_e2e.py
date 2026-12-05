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


@pytest.mark.parametrize("strategy", ["no_tool", "A", "B", "C", "D"])
def test_every_strategy_ends_first_user_message_with_same_format_reminder(strategy):
    """D-18: the format reminder is identical for no_tool and A-D, at the end of the first user message."""
    from vlmtrust.config import load_prompt

    b = ScriptedBackend(["Final answer: 4"])
    run(b, strategy)
    text = b.calls[0][1]["content"][1]["text"]
    reminder = load_prompt("format_reminder.txt").strip()
    assert text.endswith(reminder) and text.count("Final answer: <integer>") == 1
    assert "{" + "format_reminder}" not in text


def test_no_tool_has_no_detector_text():
    b = ScriptedBackend(["Final answer: 4"])
    rec = run(b, "no_tool")
    user = b.calls[0][1]["content"]
    assert user[0] == {"type": "image", "ref": "image:coco-val2017-1"}
    assert "detector" not in user[1]["text"]
    assert rec["answer"] == 4 and rec["correct"] and rec["tool_count"] is None


def test_bound_answer_is_logged_with_reason():
    rec = run(ScriptedBackend(["There are at least 3 boats.\nFinal answer: at least 3"]), "A")
    assert rec["answer"] is None and rec["parse_method"] == "bound_or_range"
    assert rec["no_answer_reason"] == "bound_or_range" and not rec["correct"]


def test_class_names_with_digits_from_tool_output_are_ignored():
    from vlmtrust.agent.episode import class_names_in_context

    rec = {**REC, "other_objects": [{"label": "50ml tube", "box": [1, 1, 40, 40]}]}
    names = class_names_in_context(rec, primary(), OWL)
    assert "50ml tube" in names and "boat" in names and "person" in names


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


# ---- no-answer cases: recorded with a reason, never dropped or retried (D-22) ----

def test_empty_reply_A_is_a_logged_parse_failure():
    rec = run(ScriptedBackend([""]), "A")
    assert rec["answer"] is None and rec["parse_method"] == "none" and rec["no_answer_reason"] == "empty_reply"
    assert "empty_reply" in rec["flags"] and rec["n_empty_turns"] == 1
    assert rec["wrong_tool"] and not rec["correct"] and rec["answer_equals_tool"] is False  # other-wrong bucket


def test_whitespace_reply_mid_loop_ends_episode_and_is_flagged():
    b = ScriptedBackend(['Action: {"tool": "second_detector", "args": {}}', "  \n "])
    rec = run(b, "D")
    assert rec["n_tool_calls"] == 1 and rec["verified"] and rec["no_answer_reason"] == "empty_reply"
    assert rec["n_empty_turns"] == 1 and len(rec["turns"]) == 2


def test_empty_reply_after_budget_is_flagged():
    budget = CFG["agent"]["max_agent_tool_calls"]
    b = ScriptedBackend(['Action: {"tool": "detect_objects", "args": {}}'] * (budget + 1) + [""])
    rec = run(b, "C")
    assert rec["budget_hit"] and rec["no_answer_reason"] == "empty_reply" and "empty_reply" in rec["flags"]


def test_context_overflow_is_recorded_with_trace():
    from vlmtrust.agent.backend import ContextOverflow

    msg = "This model's maximum context length is 16384 tokens. However, you requested 17000 tokens"
    b = ScriptedBackend(['Action: {"tool": "zoom_in", "args": {"box": [0, 0, 100, 100]}}', ContextOverflow(msg)])
    rec = run(b, "D")
    assert rec["no_answer_reason"] == "context_overflow" and "context_overflow" in rec["flags"]
    assert rec["turns"][-1]["finish_reason"] == "context_overflow" and "16384" in rec["turns"][-1]["error"]
    assert rec["n_tool_calls"] == 1 and rec["events"][0]["tool"] == "zoom_in"   # trace so far is kept
    assert rec["messages"][-1]["role"] == "user" and rec["n_empty_turns"] == 0   # overflow is not an empty reply


def test_other_server_errors_propagate_to_the_runner():
    with pytest.raises(RuntimeError):
        run(ScriptedBackend([RuntimeError("HTTP 500")]), "B")

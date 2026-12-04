import pytest

from vlmtrust.agent.answer import parse_answer
from vlmtrust.agent.json_action import parse_action


@pytest.mark.parametrize("text,val,method", [
    ("I count 5 boats.\nFinal answer: 5", 5, "final_line"),
    ("Final answer: **7**", 7, "final_line"),
    ("final answer: seven", 7, "final_line"),
    ("FINAL ANSWER: 12.", 12, "final_line"),
    ("Final answer: There are 9 caps", 9, "final_line"),
    ("Final answer: 3\n...Final answer: 4", 4, "final_line"),        # last occurrence wins
    ("Detector says 6 but I see 4.\nFinal answer: 4", 4, "final_line"),
    ("8", 8, "bare"),
    ("**eight**", 8, "bare"),
    ("There are 6 boats in the image.", None, "none"),              # no final line, not bare -> failure
    ("", None, "none"),
    (None, None, "none"),
    ("Final answer:", None, "none"),
    ("Final answer: twenty-one", 21, "final_line"),
])
def test_parse_answer(text, val, method):
    assert parse_answer(text) == (val, method)


def test_parse_action_ok():
    a = parse_action('Let me zoom.\nAction: {"tool": "zoom_in", "args": {"box": [1, 2, 30, 40]}}')
    assert a.present and a.tool == "zoom_in" and a.args == {"box": [1, 2, 30, 40]} and a.error is None


def test_parse_action_no_args_and_trailing_text():
    a = parse_action('Action: {"tool": "detect_objects"} trailing')
    assert a.tool == "detect_objects" and a.args == {}


@pytest.mark.parametrize("text,err", [
    ("Action: zoom please", "no_json"),
    ('Action: {"tool": "zoom_in", "args": [1,2]}', "args_not_object"),
    ('Action: {"name": "zoom_in"}', "no_tool_field"),
    ('Action: {"tool": "zoom_in", "args": {', "bad_json"),
])
def test_parse_action_errors(text, err):
    a = parse_action(text)
    assert a.present and a.error == err


def test_no_action():
    assert not parse_action("Final answer: 3").present

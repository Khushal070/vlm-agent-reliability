import pytest

from vlmtrust.agent.answer import parse_answer
from vlmtrust.agent.json_action import parse_action


@pytest.mark.parametrize("text,val,method", [
    ("I count 5 boats.\nFinal answer: 5", 5, "final_line"),
    ("Final answer: **7**", 7, "final_line"),
    ("**Final answer:** 7", 7, "final_line"),
    ("### Final Answer\n\n**7**", 7, "final_line"),          # empty marker line -> next non-empty line
    ("The final answer is 12.", 12, "final_line"),
    ("final answer: seven", 7, "final_line"),
    ("FINAL ANSWER: 12.", 12, "final_line"),
    ("Final answer: There are 9 caps", 9, "final_line"),
    ("Final answer: 3\n...Final answer: 4", 4, "final_line"),        # last occurrence wins
    ("Detector says 6 but I see 4.\nFinal answer: 4", 4, "final_line"),
    ("Final answer: twenty-one", 21, "final_line"),
    ("Final answer: twenty one", 21, "final_line"),
    ("Final answer: approximately 10", 10, "final_line"),            # point estimate is kept
    ("Final answer: 4 (at least 4 visible)", 4, "final_line"),       # first number decides
    ("Final answer: 0", 0, "final_line"),
    # no Final-answer line: the last line, if all its numbers agree (number words only here)
    ("8", 8, "last_line"),
    ("**eight**", 8, "last_line"),
    ("There are three boats in the image.", 3, "last_line"),
    ("There are 6 boats in the image.", 6, "last_line"),
    ("One boat is red.\nThere are 2 boats.", 2, "last_line"),       # number words on earlier lines are never read
    ("I see 3 on the left and 2 on the right.", None, "none"),       # disagreeing numbers
    ("There is no one in the image.", None, "none"),                # "no one" is not 1
    ("There are no cars in the image.", None, "none"),              # "no" is not read as 0 (D-22)
    # bounds and ranges are not counts
    ("Final answer: at least 10", None, "bound_or_range"),
    ("Final answer: over 9", None, "bound_or_range"),
    ("Final answer: 10+", None, "bound_or_range"),
    ("Final answer: 3-4", None, "bound_or_range"),
    ("Final answer: 3 to 4", None, "bound_or_range"),
    ("Final answer: between 3 and 5", None, "bound_or_range"),
    ("Final answer: two or three", None, "bound_or_range"),
    ("There are at least 10 boats visible in the image.", None, "bound_or_range"),
    ("There are 10 or more boats.", None, "bound_or_range"),
    # not integers
    ("Final answer: 2.5", None, "none"),
    ("Final answer: <integer>", None, "none"),
    ("", None, "none"),
    (None, None, "none"),
    ("Final answer:", None, "none"),
])
def test_parse_answer(text, val, method):
    assert parse_answer(text) == (val, method)


@pytest.mark.parametrize("text,val,method", [
    ("There are 15ml caps in the image.", None, "none"),             # Phase-1 pilot replies
    ("There are 6 15ml caps in the image.", 6, "last_line"),
    ("There are 10 orange caps in the image, which are typically used for 15ml test tubes.", 10, "last_line"),
    ("Final answer: 6 15ml caps", 6, "final_line"),
    ("Final answer: 15ml caps", None, "none"),
    ("Final answer: 15 ml caps", None, "none"),                       # class name with a space is blanked too
    ("Final answer: 4 50ml tubes and 2 caps", 4, "final_line"),
])
def test_digits_in_class_names_never_count(text, val, method):
    assert parse_answer(text, ["15ml cap", "15 ml cap", "50ml tube"]) == (val, method)


def test_glued_digits_are_not_numbers_even_without_class_list():
    assert parse_answer("There are 15ml caps.") == (None, "none")
    assert parse_answer("Final answer: 3x") == (None, "none")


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

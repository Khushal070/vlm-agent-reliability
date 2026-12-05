"""Strategy definitions (D-12). Cumulative design; the primary detector output is always in the first user message
for A-D (the forced first call), so every strategy sees the same corrupted output for an (image, rate).

no_tool : image + question                                   (familiarity pilot / VLM-alone baseline)
A       : fixed pipeline, one call, plain answer prompt
B       : agent prompt with self-check instruction, no callable tools
C       : B + may re-call detect_objects (identical output)
D       : C + zoom_in + second_detector (OWLv2)
"""
from __future__ import annotations

import yaml

from vlmtrust.config import PROMPT_DIR, load_prompt
from vlmtrust.tools.toolbox import format_detections

STRATEGIES: dict[str, dict] = {
    "no_tool": {"system": "system_answer.txt", "detector": False, "tools": []},
    "A": {"system": "system_answer.txt", "detector": True, "tools": []},
    "B": {"system": "system_agent.txt", "detector": True, "tools": []},
    "C": {"system": "system_agent.txt", "detector": True, "tools": ["detect_objects"]},
    "D": {"system": "system_agent.txt", "detector": True, "tools": ["detect_objects", "zoom_in", "second_detector"]},
}


def tool_descriptions() -> dict[str, str]:
    with open(PROMPT_DIR / "tool_descriptions.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def system_prompt(strategy: str, budget: int) -> str:
    s = STRATEGIES[strategy]
    text = load_prompt(s["system"])
    if "{tools_block}" in text:
        if s["tools"]:
            desc = tool_descriptions()
            block = load_prompt("tools_block.txt").replace("{budget}", str(budget)).replace(
                "{tool_list}", "\n".join(desc[t] for t in s["tools"]))
            if not block.endswith("\n"):
                block += "\n"
        else:
            block = ""
        text = text.replace("{tools_block}\n", block)
    return text.strip()


def first_user_text(strategy: str, rec: dict, primary: dict | None) -> str:
    """First user message. Every strategy (no_tool and A-D) ends it with the same format reminder (D-18)."""
    reminder = load_prompt("format_reminder.txt").strip()
    if not STRATEGIES[strategy]["detector"]:
        text = load_prompt("user_no_tool.txt").replace("{question}", rec["question"])
    else:
        assert primary is not None
        text = (
            load_prompt("user_with_detector.txt")
            .replace("{question}", rec["question"])
            .replace("{width}", str(rec["width"]))
            .replace("{height}", str(rec["height"]))
            .replace("{detections}", format_detections(primary["detections"]))
        )
    return text.replace("{format_reminder}", reminder).strip()


def budget_message(budget: int) -> str:
    return load_prompt("budget_exhausted.txt").replace("{budget}", str(budget)).strip()

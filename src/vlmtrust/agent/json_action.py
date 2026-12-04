"""Strict JSON action format (D-13): a reply calls a tool by ending with
    Action: {"tool": "<name>", "args": {...}}
Used because the official Qwen2.5-VL-7B-Instruct chat template has no tool-calling support.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

_ACTION = re.compile(r"Action\s*:", re.I)


@dataclass
class ParsedAction:
    present: bool               # an "Action:" marker was found
    tool: Optional[str] = None
    args: Optional[dict] = None
    error: Optional[str] = None  # set when present but malformed


def parse_action(text: str) -> ParsedAction:
    hits = list(_ACTION.finditer(text or ""))
    if not hits:
        return ParsedAction(present=False)
    rest = text[hits[-1].end():]
    start = rest.find("{")
    if start < 0:
        return ParsedAction(present=True, error="no_json")
    try:
        obj, _ = json.JSONDecoder().raw_decode(rest[start:])
    except json.JSONDecodeError:
        return ParsedAction(present=True, error="bad_json")
    if not isinstance(obj, dict) or not isinstance(obj.get("tool"), str):
        return ParsedAction(present=True, error="no_tool_field")
    args = obj.get("args", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return ParsedAction(present=True, error="args_not_object")
    return ParsedAction(present=True, tool=obj["tool"].strip(), args=args)

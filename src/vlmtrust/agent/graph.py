"""LangGraph ReAct-style episode graph with a tool-call budget (D-12, D-13).

START -> agent --(Action, calls < budget)--> tools -> agent ...
              --(Action, calls == budget)--> finalize -> END   (one no-tools turn, budget_hit = True)
              --(no Action)--------------> END
The forced first detector call is not part of this loop: its output is in the first user message, and it does not
count toward the budget. Malformed actions count as calls (prevents loops) and return an error Observation.
"""
from __future__ import annotations

import operator
from dataclasses import asdict
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from vlmtrust.agent.backend import ImageStore
from vlmtrust.agent.json_action import parse_action
from vlmtrust.tools.toolbox import Observation, ToolBox

STOP = ["Observation:"]  # stop hallucinated observations after an Action line


class EpState(TypedDict):
    messages: Annotated[list, operator.add]
    turns: Annotated[list, operator.add]
    events: Annotated[list, operator.add]
    flags: Annotated[list, operator.add]
    n_tool_calls: int
    budget_hit: bool
    pending: Optional[dict]
    final_text: Optional[str]


def build_graph(backend: Any, toolbox: Optional[ToolBox], store: ImageStore, budget: int, budget_msg: str):
    has_tools = bool(toolbox and toolbox.allowed)

    async def agent(state: EpState) -> dict:
        comp = await backend.complete(state["messages"], store, stop=STOP if has_tools else None)
        upd: dict = {"messages": [{"role": "assistant", "content": comp.text}], "turns": [asdict(comp)]}
        pa = parse_action(comp.text)
        if has_tools and pa.present:
            if state["n_tool_calls"] >= budget:
                upd["pending"] = {"route": "finalize"}
            else:
                upd["pending"] = {"route": "tools", "tool": pa.tool, "args": pa.args, "error": pa.error}
            if "final answer" in comp.text.lower():
                upd["flags"] = ["action_and_final_answer"]
        else:
            if pa.present:
                upd["flags"] = ["action_without_tools"]
            upd["pending"] = None
            upd["final_text"] = comp.text
        return upd

    def route(state: EpState) -> str:
        p = state["pending"]
        return END if p is None else p["route"]

    async def tools(state: EpState) -> dict:
        p = state["pending"]
        if p.get("error"):
            obs = Observation(
                f'Error: could not read the Action ({p["error"]}). Use exactly: Action: {{"tool": "<tool name>", "args": {{...}}}}',
                event={"tool": None, "args": None, "valid": False, "error": p["error"]},
            )
        else:
            obs = toolbox.execute(p["tool"], p["args"] or {})  # type: ignore[union-attr]
        parts: list[dict] = [{"type": "text", "text": "Observation: " + obs.text}]
        for ref, img in obs.images:
            store.add(ref, img)
            parts.append({"type": "image", "ref": ref})
        ev = dict(obs.event)
        ev["call_index"] = state["n_tool_calls"] + 1
        return {"messages": [{"role": "user", "content": parts}], "events": [ev],
                "n_tool_calls": state["n_tool_calls"] + 1, "pending": None}

    async def finalize(state: EpState) -> dict:
        ask = {"role": "user", "content": budget_msg}
        comp = await backend.complete(state["messages"] + [ask], store)
        return {"messages": [ask, {"role": "assistant", "content": comp.text}], "turns": [asdict(comp)],
                "budget_hit": True, "final_text": comp.text, "pending": None}

    g = StateGraph(EpState)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("finalize", finalize)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "finalize": "finalize", END: END})
    g.add_edge("tools", "agent")
    g.add_edge("finalize", END)
    return g.compile()

"""Serving layer without a GPU: HF fallback server's OpenAI contract (fake engine over real HTTP, real OpenAI client),
message conversion, stop/finish rules, serving lock, session projection."""
import asyncio
import base64
import io
import socket
import threading

import pytest
from PIL import Image

from vlmtrust.agent.backend import ImageStore, OpenAIBackend
from vlmtrust.config import load_experiment
from vlmtrust.metrics.summaries import project
from vlmtrust.run.run_episodes import planned_episodes
from vlmtrust.serve.common import ServingMismatch, check_lock, lock_path, probe_model, serving_info
from vlmtrust.serve.hf_server import cut_at_stop, finish_reason, make_server, normalize_stop, to_qwen_messages
from vlmtrust.serve.start import looks_degenerate, vllm_cmd

CFG = load_experiment()


def _png_url(color="red", size=(28, 28)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class FakeEngine:
    """Stands in for HFEngine: echoes what it was asked and applies the same stop/finish rules."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat(self, messages, max_tokens, stop, repetition_penalty, seed, temperature):
        if temperature not in (None, 0, 0.0):
            raise ValueError("greedy only")
        msgs, images = to_qwen_messages(messages)
        self.calls.append({"msgs": msgs, "images": images, "max_tokens": max_tokens, "stop": stop,
                           "repetition_penalty": repetition_penalty, "seed": seed})
        gen = list(range(len(self.reply.split())))
        text, fr = finish_reason(self.reply, gen, stop, eos_ids=set(), max_tokens=max_tokens)
        return {"text": text, "finish_reason": fr, "prompt_tokens": 50, "completion_tokens": len(gen)}


@pytest.fixture
def server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    eng = FakeEngine("I count the boats.\nAction: {\"tool\": \"zoom_in\"}\nObservation: fake\nFinal answer: 9")
    srv = make_server(eng, "Qwen/Qwen2.5-VL-7B-Instruct-AWQ", {"engine": "transformers", "version": "5.23.0"},
                      host="127.0.0.1", port=port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield eng, f"http://127.0.0.1:{port}/v1"
    srv.shutdown()
    srv.server_close()


def test_openai_client_round_trip(server):
    eng, base = server
    store = ImageStore()
    store.add("image:x", Image.new("RGB", (56, 56), "blue"))
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "image", "ref": "image:x"}, {"type": "text", "text": "How many?"}]}]
    be = OpenAIBackend(base, "Qwen/Qwen2.5-VL-7B-Instruct-AWQ", "EMPTY", 0.0, 0, 1024, timeout=30,
                       extra_body={"repetition_penalty": 1.0})
    c = asyncio.run(be.complete(msgs, store, stop=["Observation:"]))
    assert c.text.endswith('Action: {"tool": "zoom_in"}\n') and "fake" not in c.text
    assert c.finish_reason == "stop" and c.prompt_tokens == 50 and c.model == "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
    call = eng.calls[-1]
    assert call["repetition_penalty"] == 1.0 and call["seed"] == 0 and call["stop"] == ["Observation:"]
    assert call["msgs"][0] == {"role": "system", "content": "sys"}
    assert call["msgs"][1]["content"] == [{"type": "image"}, {"type": "text", "text": "How many?"}]
    assert call["images"][0].size == (56, 56)


def test_probe_and_version(server):
    _, base = server
    assert probe_model(base) == "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
    info = serving_info(base)
    assert info["engine"] == "transformers" and info["engine_version"] == "5.23.0"


def test_nonzero_temperature_rejected(server):
    import openai

    _, base = server
    be = OpenAIBackend(base, "m", "EMPTY", 0.7, 0, 16, timeout=30)
    be.client = be.client.with_options(max_retries=0)
    with pytest.raises(openai.BadRequestError):
        asyncio.run(be.complete([{"role": "user", "content": "hi"}], ImageStore()))


def test_message_conversion_keeps_image_order():
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _png_url("red")}},
                                         {"type": "text", "text": "a"}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "text", "text": "Observation: crop"},
                                         {"type": "image_url", "image_url": {"url": _png_url("blue", (56, 28))}}]}]
    out, imgs = to_qwen_messages(msgs)
    assert [i.size for i in imgs] == [(28, 28), (56, 28)]
    assert out[1] == {"role": "assistant", "content": "ok"}
    assert out[2]["content"][1] == {"type": "image"}


def test_stop_and_finish_rules():
    assert normalize_stop("Observation:") == ["Observation:"] and normalize_stop(None) == []
    assert cut_at_stop("a Observation: b", ["Observation:"]) == ("a ", True)
    assert finish_reason("x", [1, 2], [], eos_ids={2}, max_tokens=5) == ("x", "stop")      # ended on EOS
    assert finish_reason("x", [1, 1, 1], [], eos_ids={2}, max_tokens=3) == ("x", "length")  # hit the cap
    assert finish_reason("x Observation: y", [1, 1, 1], ["Observation:"], set(), 3) == ("x ", "stop")


def test_serving_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("VLMTRUST_RESULTS", str(tmp_path))
    a = {"model_id": "M", "engine": "vllm", "engine_version": "0.34.0", "gpu": "Tesla T4, 15360 MiB"}
    check_lock("t", a)                                     # first run writes the lock
    assert lock_path("t").exists()
    check_lock("t", {**a, "gpu": "NVIDIA L4, 23034 MiB"})  # another GPU is allowed (logged per episode)
    with pytest.raises(ServingMismatch):
        check_lock("t", {**a, "engine": "transformers", "engine_version": "5.23.0"})
    with pytest.raises(ServingMismatch):
        check_lock("t", {**a, "model_id": "Qwen/Qwen2.5-VL-7B-Instruct"})
    check_lock("t", {**a, "engine_version": "0.35.0"}, allow_change=True)
    import json

    assert len(json.loads(lock_path("t").read_text())["overrides"]) == 1


def test_planned_episode_counts():
    p = planned_episodes(CFG, {"a": 60, "b": 60, "c": 60})
    assert p == {"m2_grid": 720, "full_grid": 2880, "full_grid_if_m2_episodes_reused": 2160,
                 "full_grid_40_images": 1920, "no_tool_baseline_60": 180}
    # a domain with fewer images than planned (aerial: 46, D-05b) only contributes what it has
    q = planned_episodes(CFG, {"coco": 60, "aerial": 46, "industrial": 60})
    assert q["full_grid"] == 166 * 4 * 4 and q["m2_grid"] == 720 and q["full_grid_40_images"] == 1920
    assert q["no_tool_baseline_60"] == 166


def test_server_launch_is_detached_from_the_notebook_terminal(tmp_path, monkeypatch):
    """Regression: the server inherited the cell's stdin (a pty), so the Colab cell never returned (D-27)."""
    import subprocess

    from vlmtrust.serve import start

    seen = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            seen.update(kw, cmd=cmd)

    monkeypatch.setattr(start.subprocess, "Popen", FakePopen)
    start.launch(["vllm", "serve", "m"], tmp_path / "server.log")
    assert seen["stdin"] is subprocess.DEVNULL and seen["stderr"] is subprocess.STDOUT
    assert seen["start_new_session"] is True and seen["close_fds"] is True
    assert seen["stdout"].name == str(tmp_path / "server.log")


def test_resume_guard_refuses_mixed_inputs():
    from vlmtrust.run.run_episodes import check_resume

    fp = {"prompts_sha": "a", "manifests_sha": "b"}
    check_resume({}, fp, 0, "pilot")                                  # nothing logged yet: fine
    check_resume({"inputs": dict(fp)}, fp, 10, "pilot")              # same inputs: resume
    with pytest.raises(SystemExit, match="prompts_sha"):
        check_resume({"inputs": {**fp, "prompts_sha": "old"}}, fp, 10, "pilot")
    with pytest.raises(SystemExit, match="no fingerprint stored"):
        check_resume({}, fp, 90, "pilot")                             # episodes logged before the input fingerprint existed


def test_archive_stale_resumes_matching_and_archives_changed(tmp_path, monkeypatch):
    """Re-running a notebook cell after a disconnect must resume the new stage, never archive it."""
    import sys

    from vlmtrust.run import run_episodes as rr

    monkeypatch.setenv("VLMTRUST_RESULTS", str(tmp_path))
    argv = ["run", "--stage", "pilot", "--dry-run", "--archive-stale", "--domains", "coco", "--n-images", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    rr.main()
    first = (tmp_path / "pilot_dryrun" / "episodes_dryrun.jsonl").read_text()
    rr.main()                                                          # same inputs: resumes, nothing archived
    assert not list(tmp_path.glob("pilot_dryrun_superseded_*"))
    assert (tmp_path / "pilot_dryrun" / "episodes_dryrun.jsonl").read_text() == first
    assert not (tmp_path / "pilot").exists()                           # dry runs never write the real stage folder
    meta = tmp_path / "pilot_dryrun" / "run_meta_dryrun.json"
    import json

    m = json.loads(meta.read_text())
    m["inputs"]["prompts_sha"] = "phase1"
    meta.write_text(json.dumps(m))
    rr.main()                                                          # changed inputs: archived, run again
    assert len(list(tmp_path.glob("pilot_dryrun_superseded_*"))) == 1


def test_fresh_moves_old_stage_aside(tmp_path):
    from vlmtrust.run.run_episodes import archive_stage

    d = tmp_path / "pilot"
    d.mkdir()
    (d / "episodes_x.jsonl").write_text("{}\n")
    moved = archive_stage(d)
    assert not d.exists() and moved.name.startswith("pilot_superseded_") and (moved / "episodes_x.jsonl").exists()
    assert archive_stage(tmp_path / "missing") is None


def test_session_projection():
    rows = {r["plan"]: r for r in project({"a": 720, "b": 2880}, 18.0, setup_s=1800, session_hours=4.0)}
    assert rows["a"]["projected_gpu_hours"] == 3.6 and rows["a"]["usable_hours_per_session"] == 3.5
    assert rows["a"]["sessions_needed"] == 2 and rows["b"]["sessions_needed"] == 5   # 14.4 h / 3.5 h
    assert project({"a": 10}, 1.0)[0]["sessions_needed"] is None                     # no setup measured yet


def test_vllm_command_matches_config():
    from vlmtrust.config import load_models

    m = load_models()["qwen"]
    cmd = vllm_cmd(m, ["--enforce-eager"])
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"]
    s = " ".join(cmd)
    assert "--dtype float16" in s and '{"image": 6}' in s and '"max_pixels": 1003520' in s
    assert "--max-num-seqs 8" in s and cmd[-1] == "--enforce-eager"
    assert f"--revision {m['revision']} --tokenizer-revision {m['revision']}" in s   # pinned Hub commit (D-31)
    assert "--mm-processor-kwargs" not in vllm_cmd(m, [], mm_kwargs=False)
    assert m["vllm"]["max_num_seqs"] == CFG["agent"]["concurrency"]
    assert m["vllm"]["mm_processor_kwargs"]["max_pixels"] == CFG["image"]["max_pixels"]


def test_degenerate_reply_check():
    assert looks_degenerate("") and looks_degenerate("!!!!!!!!!!") and looks_degenerate("aaaa")
    assert not looks_degenerate("A man rides a horse on a beach.")


def test_start_script_reuses_running_server_and_logs_session(server, tmp_path, monkeypatch):
    """Re-running notebook cell 6 with a server already up: no new process, self-test runs, session is logged."""
    import json
    import sys

    from vlmtrust.serve import start

    _, base = server
    monkeypatch.setenv("VLMTRUST_RESULTS", str(tmp_path))
    m = {"tag": "t", "model_id": "Qwen/Qwen2.5-VL-7B-Instruct-AWQ", "base_url": base, "startup_timeout_s": 5}
    monkeypatch.setattr(start, "load_models", lambda: {"qwen": m})
    monkeypatch.setattr(sys, "argv", ["start", "--engine", "vllm"])
    start.main()
    rec = json.loads((tmp_path / "sessions.jsonl").read_text().splitlines()[-1])
    assert rec["reused_running_server"] and rec["self_test"]["ok"] and rec["engine"] == "transformers"


def test_start_script_refuses_engine_other_than_lock(tmp_path, monkeypatch):
    import sys

    from vlmtrust.serve import start

    monkeypatch.setenv("VLMTRUST_RESULTS", str(tmp_path))
    check_lock("t", {"model_id": "M", "engine": "vllm", "engine_version": "0.34.0"})
    m = {"tag": "t", "model_id": "M", "base_url": "http://127.0.0.1:9/v1", "startup_timeout_s": 5}
    monkeypatch.setattr(start, "load_models", lambda: {"qwen": m})
    monkeypatch.setattr(sys, "argv", ["start", "--engine", "hf"])
    with pytest.raises(SystemExit, match="locked to engine 'vllm'"):
        start.main()


def test_context_length_400_becomes_context_overflow(server):
    """A 400 whose message is about context length is an episode outcome; any other 400 stays an error."""
    import openai

    from vlmtrust.agent.backend import ContextOverflow
    from vlmtrust.serve.hf_server import check_context

    eng, base = server

    def too_long(*a, **k):
        check_context(16000, 1024, 16384)

    eng.chat = too_long
    be = OpenAIBackend(base, "m", "EMPTY", 0.0, 0, 1024, timeout=30)
    be.client = be.client.with_options(max_retries=0)
    with pytest.raises(ContextOverflow, match="maximum context length is 16384"):
        asyncio.run(be.complete([{"role": "user", "content": "hi"}], ImageStore()))
    eng.chat = lambda *a, **k: (_ for _ in ()).throw(ValueError("unknown parameter foo"))
    be2 = OpenAIBackend(base, "m", "EMPTY", 0.0, 0, 1024, timeout=30)  # fresh client: one per event loop
    be2.client = be2.client.with_options(max_retries=0)
    with pytest.raises(openai.BadRequestError):
        asyncio.run(be2.complete([{"role": "user", "content": "hi"}], ImageStore()))


def test_check_context_matches_bound():
    from vlmtrust.serve.hf_server import check_context

    check_context(15360, 1024, 16384)  # exactly fits
    with pytest.raises(ValueError):
        check_context(15361, 1024, 16384)


def test_stage_accounting_lists_missing_with_last_error():
    from vlmtrust.run.run_episodes import account

    eps = [{"episode_id": "a", "no_answer_reason": None, "n_empty_turns": 0},
           {"episode_id": "b", "no_answer_reason": "empty_reply", "n_empty_turns": 1},
           {"episode_id": "other-stage", "no_answer_reason": "empty_reply"}]
    errs = [{"episode_id": "c", "error": "APITimeoutError: first"}, {"episode_id": "c", "error": "APIConnectionError: last"}]
    acct = account(["a", "b", "c"], eps, errs)
    assert acct["planned"] == 3 and acct["logged"] == 2
    assert acct["missing"] == [{"episode_id": "c", "last_error": "APIConnectionError: last"}]
    assert acct["no_answer"] == {"empty_reply": 1} and acct["empty_turns"] == 1

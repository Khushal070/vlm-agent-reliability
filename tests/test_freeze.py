"""Main config freeze (D-31): fingerprint is order- and line-ending-insensitive, a change is named, the gate refuses."""
import json

import pytest

from vlmtrust.run import freeze

SETTINGS = {"model": {"model_id": "m", "revision": "abc", "engine": "vllm", "engine_version": "0.34.0"},
            "serving": {"max_model_len": 32768}, "owlv2": {"domains": {"coco": {"threshold": 0.2}}}}


def test_text_sha_ignores_crlf(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_bytes(b"line1\nline2\n")
    b.write_bytes(b"line1\r\nline2\r\n")
    assert freeze.text_sha(a) == freeze.text_sha(b)
    b.write_bytes(b"line1\r\nline2 \r\n")
    assert freeze.text_sha(a) != freeze.text_sha(b)


def test_fingerprint_ignores_key_order():
    reordered = json.loads(json.dumps(SETTINGS, sort_keys=True))
    reordered = dict(reversed(list(reordered.items())))
    assert freeze.fingerprint(reordered) == freeze.fingerprint(SETTINGS)
    assert len(freeze.fingerprint(SETTINGS)) == 16


def test_diff_names_nested_changes():
    new = json.loads(json.dumps(SETTINGS))
    new["owlv2"]["domains"]["coco"]["threshold"] = 0.25
    new["serving"]["max_model_len"] = 16384
    assert freeze.diff(SETTINGS, new) == ["owlv2.domains.coco.threshold", "serving.max_model_len"]


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, "FREEZE_PATH", tmp_path / "frozen_m2.json")
    current = {"s": json.loads(json.dumps(SETTINGS))}
    monkeypatch.setattr(freeze, "episode_settings", lambda: current["s"])
    return current


def test_check_refuses_without_freeze(frozen):
    with pytest.raises(SystemExit, match="not frozen"):
        freeze.check_freeze()


def test_check_passes_then_refuses_on_change(frozen):
    rec = freeze.write_freeze()
    assert freeze.check_freeze("vllm", "0.34.0") == rec["fingerprint"]
    frozen["s"]["owlv2"]["domains"]["coco"]["threshold"] = 0.3
    with pytest.raises(SystemExit, match="owlv2.domains.coco.threshold"):
        freeze.check_freeze()


def test_check_refuses_other_engine(frozen):
    freeze.write_freeze()
    with pytest.raises(SystemExit, match="engine"):
        freeze.check_freeze("transformers", "4.57.0")
    with pytest.raises(SystemExit, match="engine_version"):
        freeze.check_freeze("vllm", "0.35.0")


def test_grid_stage_is_frozen():
    assert {"grid", "full", "baseline"} <= set(freeze.FROZEN_STAGES)
    assert "pilot" not in freeze.FROZEN_STAGES and "smoke" not in freeze.FROZEN_STAGES

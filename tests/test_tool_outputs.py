"""Swap-label support rule (D-09b) and detector-cache validity (D-23)."""
import json

import pytest

from vlmtrust.config import load_experiment
from vlmtrust.tools.build_tool_outputs import choose_swap_label

CFG = load_experiment()


def test_supported_confusion_is_used():
    conf = {"tube": {"images": 15, "instances": 27}, "refrigerator": {"images": 3, "instances": 3}}
    out = choose_swap_label(conf, 5, "fallback", "tube cap")
    assert out["label"] == "tube" and out["method"] == "owlv2_confusion" and out["support_images"] == 15


def test_unsupported_confusion_uses_documented_fallback():
    """COCO person: refrigerator confused in 3 images only, below the support rule -> documented fallback (D-09b)."""
    conf = {"refrigerator": {"images": 3, "instances": 3}, "bench": {"images": 2, "instances": 2}}
    out = choose_swap_label(conf, 5, "mannequin", "person")
    assert out["label"] == "mannequin" and out["method"] == "documented_fallback" and out["support_images"] == 3
    assert out["top_images_instances"][0] == ["refrigerator", 3, 3]


def test_support_counts_images_not_instances():
    conf = {"a": {"images": 2, "instances": 40}, "b": {"images": 6, "instances": 6}}
    assert choose_swap_label(conf, 5, None, "t")["label"] == "b"


def test_no_support_and_no_fallback_stops():
    with pytest.raises(SystemExit, match="no fallback"):
        choose_swap_label({}, 5, None, "person")


def test_config_fallbacks_cover_every_coco_class_and_industrial():
    fb = CFG["swap_label"]["fallback"]
    assert set(fb["coco"]) == set(CFG["domains"]["coco"]["classes"])
    assert fb["industrial"] == {"tube cap": "tube"}
    assert CFG["domains"]["aerial"]["swap_label_override"] == "helicopter"


def test_owlv2_vocabulary_includes_fallback_labels():
    from vlmtrust.detectors.run_cache import domain_vocabulary

    assert "mannequin" in domain_vocabulary("coco", CFG) and "truck" in domain_vocabulary("coco", CFG)
    assert domain_vocabulary("industrial", CFG) == ["tube", "tube cap"]
    assert "helicopter" in domain_vocabulary("aerial", CFG)


def test_cache_entries_with_old_prompt_or_vocab_are_redone(tmp_path):
    from vlmtrust.detectors.run_cache import _done_ids

    p = tmp_path / "c.jsonl"
    lines = [{"image_id": "a", "prompt": "15ml cap."}, {"image_id": "b", "prompt": "tube cap."},
             {"image_id": "c", "prompt": "15ml cap."}, {"image_id": "c", "prompt": "tube cap."}]
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n{trunc")
    cur = {k: "tube cap." for k in "abcd"}
    assert _done_ids(p, cur, "prompt") == {"b", "c"}   # a: stale prompt; c: last entry is current; d: never run


def test_stale_cache_stops_tool_output_build(tmp_path, monkeypatch):
    from vlmtrust.detectors import run_cache

    monkeypatch.setenv("VLMTRUST_RESULTS", str(tmp_path))
    rec = {"image_id": "industrial-test-1", "target_class": "tube cap"}
    vocab = run_cache.domain_vocabulary("industrial", CFG)
    run_cache.cache_path("gdino", "industrial").write_text(json.dumps({"image_id": rec["image_id"], "prompt": "15ml cap."}) + "\n")
    run_cache.cache_path("owlv2", "industrial").write_text(json.dumps({"image_id": rec["image_id"], "vocab": vocab}) + "\n")
    with pytest.raises(SystemExit, match="Re-run notebook cell 4"):
        run_cache.check_cache_current("industrial", [rec], CFG)
    run_cache.cache_path("gdino", "industrial").write_text(json.dumps({"image_id": rec["image_id"], "prompt": "tube cap."}) + "\n")
    run_cache.check_cache_current("industrial", [rec], CFG)

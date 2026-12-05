"""Context-length bound (D-21). Exact counting needs the pinned tokenizer + chat template from the local HF cache; those
tests skip if it is missing. The exact-match validation against logged prompt_tokens runs on the Colab logs
(python -m vlmtrust.run.context_budget --validate ...: smoke 68/68, pilot 90/90 turns, Dec 5)."""
import pytest

from vlmtrust.config import load_experiment, load_models
from vlmtrust.run import context_budget as cb

CFG, MCFG = load_experiment(), load_models()["qwen"]


def _have_tokenizer():
    try:
        from huggingface_hub import try_to_load_from_cache

        return all(isinstance(try_to_load_from_cache(MCFG["model_id"], f, revision=MCFG["revision"]), str)
                   for f in ("tokenizer.json", "chat_template.json"))
    except Exception:
        return False


needs_tok = pytest.mark.skipif(not _have_tokenizer(), reason="pinned Qwen tokenizer not in the local HF cache")


def test_image_tokens():
    assert cb.image_tokens(644, 476, 28) == 23 * 17
    with pytest.raises(AssertionError):
        cb.image_tokens(645, 476, 28)


@needs_tok
def test_count_prompt_adds_image_pad_tokens():
    msgs = [{"role": "user", "content": [{"type": "image", "ref": "a"}, {"type": "text", "text": "How many?"}]}]
    small = cb.count_prompt(msgs, {"a": (56, 56)}, CFG, MCFG)
    big = cb.count_prompt(msgs, {"a": (112, 56)}, CFG, MCFG)
    assert big - small == (4 * 2) - (2 * 2)  # (w/28)*(h/28) pads per image


@needs_tok
def test_episode_bound_counts_every_reply_and_the_final_max_tokens():
    from vlmtrust.data.build_manifest import load_manifest

    r = load_manifest("coco")[0]
    to = {"detections": [{"label": r["target_class"], "box": b, "score": 0.9} for b in r["target_boxes"]],
          "meta": {"tool_count": r["gt_count"]}}
    budget, mt = CFG["agent"]["max_agent_tool_calls"], CFG["agent"]["max_tokens_per_turn"]
    b0 = cb.episode_bound(r, to, None, "C", 0, CFG, MCFG)
    b1 = cb.episode_bound(r, to, None, "C", 10, CFG, MCFG)
    assert b1["total"] - b0["total"] == 10 * (budget + 1)  # 6 assistant replies before the final turn
    assert b0["largest_tool"] == "detect_objects"
    a = cb.episode_bound(r, to, None, "A", 0, CFG, MCFG)
    assert a["largest_tool"] is None and a["total"] == a["first_prompt"] + mt
    d = cb.episode_bound(r, to, [], "D", 0, CFG, MCFG)
    assert d["largest_tool"] == "zoom_in"  # an empty OWLv2 list: the full-size crop is the largest observation

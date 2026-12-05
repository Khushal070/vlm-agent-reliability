"""Minimal OpenAI-compatible chat server around HF transformers. Fallback for when vLLM cannot run on the GPU (D-20).

    python -m vlmtrust.serve.hf_server --model Qwen/Qwen2.5-VL-7B-Instruct-AWQ --port 8000

Serves the same checkpoint with the same chat template, so the runner, prompts and logs do not change.
Implements only what the runner uses:
    GET  /v1/models, /version, /health
    POST /v1/chat/completions   text + base64 image_url parts; greedy only (temperature 0);
                                max_tokens, stop, seed, repetition_penalty
Requests run one at a time (no batching); the runner uses concurrency 1 against this server (D-16).
Transformers 5 loads AWQ checkpoints through gptqmodel (requirements-hf.txt).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from PIL import Image


def decode_image(url: str) -> Image.Image:
    if not url.startswith("data:"):
        raise ValueError("only base64 data: image URLs are supported")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def to_qwen_messages(messages: list[dict]) -> tuple[list[dict], list[Image.Image]]:
    """OpenAI chat messages -> chat-template messages + the images in order of appearance.
    String content stays a string (Qwen's template renders it the same as one text part)."""
    out, images = [], []
    for m in messages:
        c = m.get("content")
        if c is None or isinstance(c, str):
            out.append({"role": m["role"], "content": c or ""})
            continue
        parts = []
        for p in c:
            if p["type"] == "text":
                parts.append({"type": "text", "text": p["text"]})
            elif p["type"] == "image_url":
                images.append(decode_image(p["image_url"]["url"]))
                parts.append({"type": "image"})
            else:
                raise ValueError(f"unsupported content part type {p['type']!r}")
        out.append({"role": m["role"], "content": parts})
    return out, images


def normalize_stop(stop) -> list[str]:
    if not stop:
        return []
    return [stop] if isinstance(stop, str) else [s for s in stop if s]


def cut_at_stop(text: str, stop: list[str]) -> tuple[str, bool]:
    """Text before the earliest stop string (stop string excluded, as vLLM does by default)."""
    hits = [text.index(s) for s in stop if s in text]
    if hits:
        return text[: min(hits)], True
    return text, False


def check_context(n_prompt: int, max_tokens: int, max_model_len: int) -> None:
    """Reject a request whose prompt + completion budget exceeds the context, with vLLM's wording, so both engines
    end such an episode the same way (recorded as context_overflow, D-22)."""
    if n_prompt + max_tokens > max_model_len:
        raise ValueError(f"This model's maximum context length is {max_model_len} tokens. However, you requested "
                         f"{n_prompt + max_tokens} tokens ({n_prompt} in the messages, {max_tokens} in the completion).")


def finish_reason(text: str, gen_ids: list[int], stop: list[str], eos_ids: set[int], max_tokens: int) -> tuple[str, str]:
    text, hit = cut_at_stop(text, stop)
    if hit or (gen_ids and gen_ids[-1] in eos_ids):
        return text, "stop"
    if len(gen_ids) >= max_tokens:
        return text, "length"
    return text, "stop"


class HFEngine:
    def __init__(self, model_id: str, dtype: str = "float16", attn: str = "sdpa", max_model_len: int = 16384,
                 revision: str | None = None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.model_id = model_id
        self.max_model_len = max_model_len
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype), device_map=device,
            attn_implementation=attn).eval()
        gc = self.model.generation_config
        eos = gc.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        # same rule as vLLM's --generation-config auto: a request that omits the penalty gets the model's default
        self.default_repetition_penalty = getattr(gc, "repetition_penalty", None) or 1.0
        self.lock = threading.Lock()

    def version_info(self) -> dict:
        import importlib.metadata as md

        info = {"engine": "transformers"}
        for p in ("transformers", "torch", "gptqmodel", "accelerate"):
            try:
                info[p] = md.version(p)
            except Exception:
                info[p] = None
        info["version"] = info["transformers"]
        return info

    def chat(self, messages: list[dict], max_tokens: int, stop: list[str], repetition_penalty: Optional[float],
             seed: Optional[int], temperature: Optional[float]) -> dict:
        if temperature not in (None, 0, 0.0):
            raise ValueError("this server only does greedy decoding (temperature 0)")
        torch = self.torch
        msgs, images = to_qwen_messages(messages)
        prompt = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=images or None, return_tensors="pt").to(self.model.device)
        kw = dict(max_new_tokens=max_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                  repetition_penalty=self.default_repetition_penalty if repetition_penalty is None else repetition_penalty)
        if stop:
            kw.update(stop_strings=stop, tokenizer=self.processor.tokenizer)
        n_prompt = int(inputs["input_ids"].shape[1])
        check_context(n_prompt, max_tokens, self.max_model_len)
        with self.lock, torch.inference_mode():
            if seed is not None:
                torch.manual_seed(seed)
            out = self.model.generate(**inputs, **kw)
        gen = out[0, n_prompt:].tolist()
        text = self.processor.tokenizer.decode(gen, skip_special_tokens=True)
        text, fr = finish_reason(text, gen, stop, self.eos_ids, max_tokens)
        return {"text": text, "finish_reason": fr, "prompt_tokens": n_prompt, "completion_tokens": len(gen)}


def make_handler(engine, model_id: str, version_info: dict):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):  # one short line per request on stderr (goes to the server log)
            sys.stderr.write(f"{time.strftime('%H:%M:%S')} {self.command} {self.path} {args[1] if len(args) > 1 else ''}\n")

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "vlmtrust-hf"}]})
            elif path == "/version":
                self._send(200, version_info)
            elif path in ("/health", ""):
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": {"message": f"no route {path}"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path != "/v1/chat/completions":
                self._send(404, {"error": {"message": f"no route {path}"}})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                r = engine.chat(req["messages"], int(req.get("max_tokens") or 1024), normalize_stop(req.get("stop")),
                                req.get("repetition_penalty"), req.get("seed"), req.get("temperature"))
            except (ValueError, KeyError) as e:
                self._send(400, {"error": {"message": f"{type(e).__name__}: {e}", "type": "invalid_request_error"}})
                return
            except Exception as e:
                traceback.print_exc()
                self._send(500, {"error": {"message": f"{type(e).__name__}: {e}", "type": "server_error"}})
                return
            self._send(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}", "object": "chat.completion", "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": r["text"]},
                             "finish_reason": r["finish_reason"]}],
                "usage": {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                          "total_tokens": r["prompt_tokens"] + r["completion_tokens"]},
            })

    return Handler


def make_server(engine, model_id: str, version_info: dict, host: str = "0.0.0.0", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(engine, model_id, version_info))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max-model-len", type=int, required=True)
    ap.add_argument("--revision", default=None, help="pinned Hub commit (configs/models.yaml, D-31)")
    a = ap.parse_args()
    t0 = time.time()
    engine = HFEngine(a.model, a.dtype, a.attn, a.max_model_len, a.revision)
    info = engine.version_info()
    print(f"loaded {a.model} in {time.time() - t0:.0f}s; {info}", flush=True)
    srv = make_server(engine, a.model, info, port=a.port)
    print(f"serving on :{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Minimal FastAPI OpenAI-compatible SSE mock server for local no-GPU testing."""
import argparse, asyncio, json, time
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import uvicorn

app = FastAPI()
CFG = {"ttft_ms": 50.0, "tpot_ms": 5.0}


async def sleep_ms(ms: float):
    # High-res time.sleep in thread: Windows asyncio.sleep skips delays <15.6ms.
    if ms > 0:
        await asyncio.to_thread(time.sleep, ms / 1000.0)

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/v1/chat/completions")
async def chat_completions(req: Request):
    body = await req.json()
    model = body.get("model", "mock-model")
    max_tokens = int(body.get("max_tokens", 64))
    prompt_words = sum(len(m.get("content", "").split()) for m in body.get("messages", []))

    async def gen():
        cid = f"chatcmpl-{int(time.time() * 1000)}"
        # Intentionally emit an empty role-only chunk BEFORE TTFT sleep to verify client filtering.
        head = {"id": cid, "object": "chat.completion.chunk", "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
        yield f"data: {json.dumps(head)}\n\n"
        await sleep_ms(CFG["ttft_ms"])
        for i in range(max_tokens):
            if i > 0:
                await sleep_ms(CFG["tpot_ms"])
            tok = {"id": cid, "object": "chat.completion.chunk", "model": model,
                   "choices": [{"index": 0, "delta": {"content": f"w{i} "}, "finish_reason": None}]}
            yield f"data: {json.dumps(tok)}\n\n"
        end = {"id": cid, "object": "chat.completion.chunk", "model": model,
               "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
               "usage": {"prompt_tokens": prompt_words, "completion_tokens": max_tokens,
                         "total_tokens": prompt_words + max_tokens}}
        yield f"data: {json.dumps(end)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--ttft-ms", type=float, default=50.0)
    p.add_argument("--tpot-ms", type=float, default=5.0)
    a = p.parse_args()
    CFG.update(ttft_ms=a.ttft_ms, tpot_ms=a.tpot_ms)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")

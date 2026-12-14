#!/usr/bin/env python3
"""Unified async SSE benchmarker (httpx + asyncio) for Mock, vLLM, and OpenAI-compatible servers.

Input length approximation note (no local tokenizer):
  Prompts are synthesized from common single-token English words with a fixed random seed
  (~1 word ≈ 1.0-1.15 BPE tokens on Qwen/GPT tokenizers). Exact token counts always defer to
  server-returned `usage.prompt_tokens` and `usage.completion_tokens`.
"""
import argparse, asyncio, datetime, json, math, pathlib, random, time
import httpx

WORDS = (
    "system model token cache batch layer memory speed graph matrix vector weight scale "
    "block queue latency query answer context prefix chunk stream server client bench "
    "decode prefill compute kernel tensor device metric throughput window sample seed"
).split()

# (approx_shared_prefix_words, approx_unique_input_words, target_output_tokens)
WORKLOADS = {
    "W1_chat_short": (0, 256, 256),
    "W2_rag_long": (0, 4096, 256),
    "W3_shared_prefix": (2048, 256, 256),
}


def make_messages(workload: str, req_idx: int, seed: int, conc: int = 0, warmup: bool = False) -> list[dict]:
    shared_n, uniq_n, _ = WORKLOADS[workload]
    msgs = []
    if shared_n > 0:
        r_shared = random.Random(seed)
        prefix = " ".join(r_shared.choices(WORDS, k=shared_n))
        msgs.append({"role": "system", "content": f"Reference context:\n{prefix}"})
    # Mix conc + warmup flag into unique query seed to prevent cross-concurrency prefix-cache leakage
    uniq_seed = seed * 1_000_003 + conc * 10_007 + (500_000 if warmup else 0) + req_idx
    r_uniq = random.Random(uniq_seed)
    query = " ".join(r_uniq.choices(WORDS, k=uniq_n))
    tag = f"w{conc}-{req_idx}" if warmup else f"c{conc}-{req_idx}"
    msgs.append({"role": "user", "content": f"Request #{tag}. Summarize key points:\n{query}"})
    return msgs


def pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return round(s[idx], 2)


async def send_one(client: httpx.AsyncClient, url: str, model: str, messages: list[dict],
                   max_tokens: int, ignore_eos: bool, timeout: float) -> dict:
    payload = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    t_send = time.perf_counter()
    t_first = t_last = None
    chunks = 0
    usage = {}
    try:
        async with client.stream("POST", url, json=payload, timeout=timeout) as resp:
            if resp.status_code != 200:
                return {"ok": False, "err": f"http_{resp.status_code}"}
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                # Filter out empty role-only chunks before recording TTFT
                text = delta.get("content") or delta.get("reasoning_content") or ""
                if text:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
        if t_first is None:
            return {"ok": False, "err": "empty_stream"}
        out_toks = int(usage.get("completion_tokens") or chunks)
        ttft = (t_first - t_send) * 1000.0
        e2e = (t_last - t_send) * 1000.0
        tpot = ((t_last - t_first) * 1000.0 / (out_toks - 1)) if out_toks > 1 else None
        return {"ok": True, "ttft_ms": ttft, "tpot_ms": tpot, "e2e_ms": e2e,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": out_toks}
    except Exception as e:
        return {"ok": False, "err": type(e).__name__}


async def run_level(client: httpx.AsyncClient, url: str, args, workload: str, conc: int) -> dict:
    _, _, default_out = WORKLOADS[workload]
    max_toks = args.max_tokens or default_out
    # 1. Warmup (excluded from metrics; isolated seed)
    for i in range(args.warmup):
        await send_one(client, url, args.model, make_messages(workload, i, args.seed, conc=conc, warmup=True),
                       min(32, max_toks), args.ignore_eos, args.timeout)
    # 2. Measured concurrency level
    sem = asyncio.Semaphore(conc)
    async def worker(idx: int):
        async with sem:
            return await send_one(client, url, args.model, make_messages(workload, idx, args.seed, conc=conc),
                                  max_toks, args.ignore_eos, args.timeout)
    t0 = time.perf_counter()
    res = await asyncio.gather(*(worker(i) for i in range(args.requests)))
    wall = time.perf_counter() - t0

    ok = [r for r in res if r["ok"]]
    errs = [r["err"] for r in res if not r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if r["tpot_ms"] is not None]
    e2es = [r["e2e_ms"] for r in ok]
    total_out = sum(r["completion_tokens"] for r in ok)
    return {
        "workload": workload, "concurrency": conc, "requests": args.requests, "warmup": args.warmup,
        "succeeded": len(ok), "fail_rate": round(len(errs) / max(len(res), 1), 4),
        "errors": errs[:10], "wall_time_sec": round(wall, 3),
        "output_throughput_tps": round(total_out / wall, 2) if wall > 0 else 0.0,
        "ttft_ms": {"p50": pct(ttfts, 0.50), "p95": pct(ttfts, 0.95), "p99": pct(ttfts, 0.99)},
        "tpot_ms": {"p50": pct(tpots, 0.50), "p95": pct(tpots, 0.95), "p99": pct(tpots, 0.99)},
        "e2e_ms":  {"p50": pct(e2es, 0.50),  "p95": pct(e2es, 0.95),  "p99": pct(e2es, 0.99)},
    }


async def main_async(args):
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    concs = [int(c) for c in args.concurrency.split(",") if c.strip()]
    limits = httpx.Limits(max_connections=max(concs) * 2, max_keepalive_connections=max(concs))
    rows = []
    async with httpx.AsyncClient(limits=limits, trust_env=False) as client:
        for w in workloads:
            for c in concs:
                rows.append(await run_level(client, url, args, w, c))

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = pathlib.Path(args.output or f"results/{ts}_{args.exp_id}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "exp_id": args.exp_id, "timestamp_utc": ts, "model": args.model, "base_url": args.base_url,
        "length_note": "No local tokenizer: prompts use fixed-seed English words (~1 word ≈ 1.0-1.15 BPE tokens); token counts defer to server usage.completion_tokens.",
        "results": rows,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"# Saved: {out_path} ({report['length_note']})")
    print("| exp_id | workload | conc | throughput(tok/s) | TTFT P50/P95/P99 (ms) | TPOT P50/P95/P99 (ms) | E2E P50/P95 (ms) | fail_rate |")
    print("| --- | --- | ---: | ---: | --- | --- | --- | ---: |")
    for r in rows:
        t, p, e = r["ttft_ms"], r["tpot_ms"], r["e2e_ms"]
        print(f"| {args.exp_id} | {r['workload']} | {r['concurrency']} | {r['output_throughput_tps']} "
              f"| {t['p50']}/{t['p95']}/{t['p99']} | {p['p50']}/{p['p95']}/{p['p99']} "
              f"| {e['p50']}/{e['p95']} | {r['fail_rate']:.1%} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Unified async SSE LLM benchmarker")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="mock-model")
    ap.add_argument("--exp-id", default="m0_mock_smoke")
    ap.add_argument("--workloads", default="W1_chat_short,W3_shared_prefix")
    ap.add_argument("--concurrency", default="1,4")
    ap.add_argument("--requests", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=0, help="Override output tokens (0=workload default)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--output", default=None)
    asyncio.run(main_async(ap.parse_args()))

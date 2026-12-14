#!/usr/bin/env python3
"""Lightweight analytical VRAM estimator (GQA, non-quantized layers, FP8 KV, CUDA Graph)."""
import argparse, json, math, sys

# (layers, h_kv, head_dim, hidden, ffn, vocab, tied_emb, total_params_B)
MODELS = {
    "qwen2.5-7b":  (28, 4, 128, 3584, 18944, 152064, False, 7.62),
    "qwen2.5-14b": (48, 8, 128, 5120, 13824, 152064, False, 14.77),
    "qwen2.5-32b": (64, 8, 128, 5120, 27648, 152064, False, 32.76),
    "qwen2.5-72b": (80, 8, 128, 8192, 29568, 152064, False, 72.71),
}
WEIGHT_BPP = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.02, "awq": 0.52, "gptq": 0.52}
GIB = 1024 ** 3


def load_arch(name: str, config_json: str | None) -> tuple:
    if config_json:
        c = json.load(open(config_json, encoding="utf-8"))
        L, h_q = c["num_hidden_layers"], c["num_attention_heads"]
        h_kv = c.get("num_key_value_heads", h_q)
        d = c["hidden_size"]
        dh = c.get("head_dim", d // h_q)
        ffn, vocab = c["intermediate_size"], c["vocab_size"]
        tied = c.get("tie_word_embeddings", False)
        n_b = (vocab * d * (1 if tied else 2) + L * (2 * d * d + 2 * d * h_kv * dh + 3 * d * ffn)) / 1e9
        return (L, h_kv, dh, d, ffn, vocab, tied, n_b)
    if name not in MODELS:
        sys.exit(f"Unknown model '{name}'. Choose from: {', '.join(MODELS)} or pass --config-json")
    return MODELS[name]


def estimate(args) -> dict:
    L, h_kv, dh, d, ffn, vocab, tied, n_b = load_arch(args.model, args.config_json)
    tp = args.tp
    budget = args.vram * args.util

    # 1. Weights: keep embed_tokens, lm_head, and RMSNorm in BF16; quantize linear layers
    n_total = n_b * 1e9
    n_unquant = vocab * d * (1 if tied else 2) + 2 * L * d
    n_quant = max(0.0, n_total - n_unquant)
    bpp = WEIGHT_BPP[args.dtype]
    w_gib = (n_unquant * 2.0 + n_quant * bpp) / (tp * GIB)

    # 2. Activations + CUDA Graph + vLLM V1 runtime (calibrated against 48GB 4090 D + vLLM 0.20.0 logs)
    batched = min(args.max_batched_tokens, args.seq_len)
    act_gib = max(0.55, (batched * (4 * d + 2 * ffn / tp) * 2.0 + args.concurrency * vocab * 4.0) / GIB)
    kv_g = 0.20 if args.kv_dtype == "fp8" else 0.0
    graph_gib = 0.0 if args.enforce_eager else min(1.8, 0.15 + 0.014 * L + kv_g)
    runtime_gib = 1.45 + (0.45 if tp > 1 else 0.0)

    # 3. GQA KV Cache with PagedAttention 16-token block rounding
    kv_b = 1.0 if args.kv_dtype == "fp8" else 2.0
    h_kv_local = max(1, math.ceil(h_kv / tp))
    kv_per_tok = 2 * L * h_kv_local * dh * kv_b
    aligned_seq = math.ceil(args.seq_len / 16) * 16
    kv_per_seq_gib = (aligned_seq * kv_per_tok) / GIB
    kv_need_gib = args.concurrency * kv_per_seq_gib

    kv_pool_gib = budget - (w_gib + act_gib + graph_gib + runtime_gib)
    max_conc = int(kv_pool_gib // kv_per_seq_gib) if kv_pool_gib > 0 else 0
    headroom = kv_pool_gib - kv_need_gib

    status = "OOM_RISK" if (kv_pool_gib <= 0 or headroom < 0) else ("WARN" if headroom < 1.0 else "PASS")

    return dict(
        model=args.model, dtype=args.dtype, kv_dtype=args.kv_dtype, tp=tp,
        vram_gib=args.vram, budget_gib=round(budget, 2), weights_gib=round(w_gib, 2),
        act_gib=round(act_gib, 2), graph_gib=round(graph_gib, 2), runtime_gib=round(runtime_gib, 2),
        kv_pool_gib=round(kv_pool_gib, 2), kv_need_gib=round(kv_need_gib, 2),
        headroom_gib=round(headroom, 2), max_concurrency=max_conc, status=status,
    )


def main():
    p = argparse.ArgumentParser(description="Analytical LLM VRAM estimator")
    p.add_argument("--model", default="qwen2.5-7b", help="Model key (e.g. qwen2.5-7b/14b/32b/72b)")
    p.add_argument("--config-json", default=None, help="Optional local HF config.json path")
    p.add_argument("--dtype", default="bf16", choices=WEIGHT_BPP.keys())
    p.add_argument("--kv-dtype", default="auto", choices=["auto", "bf16", "fp8"])
    p.add_argument("--vram", type=float, default=24.0, help="VRAM per GPU in GiB")
    p.add_argument("--util", type=float, default=0.90, help="gpu-memory-utilization")
    p.add_argument("--seq-len", type=int, default=4352, help="Peak input+output tokens per seq")
    p.add_argument("--concurrency", type=int, default=16, help="Target concurrent sequences")
    p.add_argument("--max-batched-tokens", type=int, default=2048)
    p.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--json", action="store_true", help="Print JSON output")
    args = p.parse_args()
    r = estimate(args)
    if args.json:
        print(json.dumps(r, indent=2))
    else:
        print(f"[{r['status']}] {r['model']} ({r['dtype']}, kv={r['kv_dtype']}, tp={r['tp']}) on {r['vram_gib']}GiB (budget={r['budget_gib']}GiB)")
        print(f"  Weights={r['weights_gib']}G | Act={r['act_gib']}G | Graph={r['graph_gib']}G | Runtime={r['runtime_gib']}G")
        print(f"  KV Pool={r['kv_pool_gib']}G | KV Need={r['kv_need_gib']}G | Headroom={r['headroom_gib']}G | MaxConc={r['max_concurrency']}")
    sys.exit(2 if r["status"] == "OOM_RISK" else 0)


if __name__ == "__main__":
    main()

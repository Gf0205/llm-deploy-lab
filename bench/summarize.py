#!/usr/bin/env python3
"""Summarize results/*.json into Markdown tables and zero-dependency SVG charts."""
import glob, json, math, pathlib

WEIGHT_GIB = {
    "l4_7b_bf16_base": 14.25, "l4_7b_bf16_prefix": 14.25, "l4_7b_bf16_chunked": 14.25,
    "l4_14b_awq": 9.38, "l4_14b_awq_marlin": 9.38, "l4_14b_fp8": 15.39,
    "l4_32b_awq_marlin_kv_auto": 18.14, "l4_32b_awq_marlin_kv_fp8": 18.14,
}
GPU_BW_GBS = 1008.0  # NVIDIA RTX 4090 D theoretical GDDR6X bandwidth
ORDER = list(WEIGHT_GIB.keys())


def load_all() -> dict[str, dict]:
    data = {}
    for p in sorted(glob.glob("results/*.json")):
        d = json.load(open(p, encoding="utf-8"))
        data[d["exp_id"]] = d
    return data


def get_row(exp: dict, workload: str, conc: int) -> dict:
    for r in exp["results"]:
        if r["workload"] == workload and r["concurrency"] == conc:
            return r
    raise KeyError(f"{exp['exp_id']} missing {workload} c={conc}")


def write_summary_md(data: dict[str, dict], out: pathlib.Path):
    lines = [
        "# 48GB RTX 4090 D (vLLM 0.20.0 V1) Full Benchmark Summary",
        "",
        "| exp_id | workload | conc | throughput (tok/s) | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | E2E P50 (ms) | Peak VRAM (MiB) | c=1 BW Util |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for eid in [k for k in ORDER if k in data] + [k for k in data if k not in ORDER]:
        exp = data[eid]
        vram = exp.get("peak_vram_mib", "-")
        w_gb = WEIGHT_GIB.get(eid, 0.0) * 1.07374
        for r in exp["results"]:
            t, p, e = r["ttft_ms"], r["tpot_ms"], r["e2e_ms"]
            bw = f"{(w_gb * (1000.0 / p['p50']) / GPU_BW_GBS * 100):.1f}%" if (r["concurrency"] == 1 and w_gb and p["p50"]) else "-"
            lines.append(
                f"| `{eid}` | `{r['workload']}` | {r['concurrency']} | **{r['output_throughput_tps']:.2f}** "
                f"| {t['p50']:.1f} / {t['p95']:.1f} | {p['p50']:.2f} / {p['p95']:.2f} "
                f"| {e['p50']:.1f} | {vram} | {bw} |"
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


def render_bar_panel(ox: int, title: str, groups: list[str], series: list[tuple[str, str, list[float]]],
                     log_scale: bool = False, fmt: str = "{:.0f}") -> str:
    w, h, pad_l, pad_t, plot_w, plot_h = 420, 300, 52, 50, 345, 185
    all_v = [v for _, _, vals in series for v in vals if v > 0]
    vmax = max(all_v) * 1.18 if all_v else 1.0
    vmin = min(all_v) * 0.5 if (log_scale and all_v) else 0.0
    parts = [f'<g transform="translate({ox},0)">',
             f'<text x="{w/2}" y="24" text-anchor="middle" font-size="13" font-weight="bold" fill="#0f172a">{title}</text>']
    # Legend
    lx = pad_l
    for name, col, _ in series:
        parts.append(f'<rect x="{lx}" y="32" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+14}" y="41" font-size="10" fill="#334155">{name}</text>')
        lx += max(95, len(name) * 6 + 22)
    # Axes + horizontal grid
    parts.append(f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#94a3b8"/>')
    for i in range(5):
        frac = i / 4.0
        y = pad_t + plot_h * (1 - frac)
        val = (vmin * (vmax / vmin) ** frac) if log_scale else (vmax * frac)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+plot_w}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{pad_l-6}" y="{y+3:.1f}" text-anchor="end" font-size="9" fill="#64748b">{val:.0f}</text>')
    # Grouped bars
    ng, ns = len(groups), len(series)
    gw = plot_w / max(ng, 1)
    bw = min(38.0, (gw * 0.72) / max(ns, 1))
    for gi, g in enumerate(groups):
        gx = pad_l + gi * gw + gw / 2
        parts.append(f'<text x="{gx:.1f}" y="{pad_t+plot_h+16}" text-anchor="middle" font-size="10.5" fill="#1e293b">{g}</text>')
        for si, (_, col, vals) in enumerate(series):
            v = vals[gi]
            frac = ((math.log10(max(v, vmin)) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin))) if log_scale else (v / vmax)
            bh = max(2.0, plot_h * max(0.0, min(1.0, frac)))
            bx = gx - (ns * bw) / 2 + si * bw
            by = pad_t + plot_h - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw-2:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'<text x="{bx+bw/2-1:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="9" fill="#0f172a">{fmt.format(v)}</text>')
    parts.append("</g>")
    return "\n".join(parts)


def save_svg(path: pathlib.Path, panels: list[str]):
    w = 430 * len(panels)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="290" '
           f'style="background:#ffffff;font-family:system-ui,-apple-system,sans-serif">\n'
           + "\n".join(panels) + "\n</svg>\n")
    path.write_text(svg, encoding="utf-8")


def make_charts(data: dict[str, dict], chart_dir: pathlib.Path):
    chart_dir.mkdir(parents=True, exist_ok=True)
    # 1. 7B Prefix Caching & Chunked Prefill
    if all(k in data for k in ("l4_7b_bf16_base", "l4_7b_bf16_prefix", "l4_7b_bf16_chunked")):
        cs = [1, 4, 16]
        s_tps = [(lbl, col, [get_row(data[k], "W3_shared_prefix", c)["output_throughput_tps"] for c in cs])
                 for k, lbl, col in [("l4_7b_bf16_base", "Base", "#64748b"), ("l4_7b_bf16_prefix", "Prefix ON", "#2563eb"), ("l4_7b_bf16_chunked", "Chunked ON", "#f59e0b")]]
        s_ttft = [(lbl, col, [get_row(data[k], "W3_shared_prefix", c)["ttft_ms"]["p95"] for c in cs])
                  for k, lbl, col in [("l4_7b_bf16_base", "Base", "#64748b"), ("l4_7b_bf16_prefix", "Prefix ON", "#2563eb"), ("l4_7b_bf16_chunked", "Chunked ON", "#f59e0b")]]
        save_svg(chart_dir / "01_7b_prefix_caching.svg", [
            render_bar_panel(0, "7B W3_shared_prefix: Throughput (tok/s)", ["c=1", "c=4", "c=16"], s_tps),
            render_bar_panel(430, "7B W3_shared_prefix: TTFT P95 (ms, lower better)", ["c=1", "c=4", "c=16"], s_ttft),
        ])

    # 2. 14B Roofline (awq slow fallback vs awq_marlin vs fp8)
    if all(k in data for k in ("l4_14b_awq", "l4_14b_awq_marlin", "l4_14b_fp8")):
        ks = ["l4_14b_awq", "l4_14b_awq_marlin", "l4_14b_fp8"]
        gs = ["AWQ (slow)", "AWQ-Marlin", "FP8-dyn"]
        save_svg(chart_dir / "02_14b_roofline_awq_vs_fp8.svg", [
            render_bar_panel(0, "14B Decode Throughput: W1 c=16 (tok/s)", gs,
                             [("W1 c=16", "#10b981", [get_row(data[k], "W1_chat_short", 16)["output_throughput_tps"] for k in ks])]),
            render_bar_panel(430, "14B Cold Prefill TTFT P50: W2 c=1 (ms)", gs,
                             [("W2 c=1 TTFT", "#3b82f6", [get_row(data[k], "W2_rag_long", 1)["ttft_ms"]["p50"] for k in ks])]),
        ])

    # 3. 32B kv_auto vs kv_fp8
    if all(k in data for k in ("l4_32b_awq_marlin_kv_auto", "l4_32b_awq_marlin_kv_fp8")):
        cs = [1, 4, 16]
        s_tps = [(lbl, col, [get_row(data[k], "W2_rag_long", c)["output_throughput_tps"] for c in cs])
                 for k, lbl, col in [("l4_32b_awq_marlin_kv_auto", "KV=BF16 (89.6k)", "#f97316"), ("l4_32b_awq_marlin_kv_fp8", "KV=FP8 (177.2k)", "#0ea5e9")]]
        s_ttft = [(lbl, col, [get_row(data[k], "W2_rag_long", c)["ttft_ms"]["p95"] for c in cs])
                  for k, lbl, col in [("l4_32b_awq_marlin_kv_auto", "KV=BF16 (89.6k)", "#f97316"), ("l4_32b_awq_marlin_kv_fp8", "KV=FP8 (177.2k)", "#0ea5e9")]]
        save_svg(chart_dir / "03_32b_kv_auto_vs_fp8.svg", [
            render_bar_panel(0, "32B W2_rag_long: Throughput (tok/s)", ["c=1", "c=4", "c=16"], s_tps),
            render_bar_panel(430, "32B W2_rag_long: TTFT P95 (ms, log scale)", ["c=1", "c=4", "c=16"], s_ttft, log_scale=True),
        ])

    # 4. VRAM Estimator Calibration
    save_svg(chart_dir / "04_vram_calibration.svg", [
        render_bar_panel(0, "VRAM Estimator Calibration: KV Pool (GiB, err <= 0.30G)",
                         ["7B BF16", "14B FP8", "14B AWQ", "32B auto", "32B fp8"],
                         [("vram_calc.py", "#6366f1", [26.46, 24.93, 31.08, 22.14, 21.94]),
                          ("vLLM 0.20.0", "#14b8a6", [26.69, 24.64, 30.86, 21.88, 21.64])], fmt="{:.1f}")
    ])
    print(f"Saved 4 SVG charts to {chart_dir}")


if __name__ == "__main__":
    all_data = load_all()
    write_summary_md(all_data, pathlib.Path("reports/summary_4090d.md"))
    make_charts(all_data, pathlib.Path("reports/charts"))

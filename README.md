# llm-deploy-lab

Config-driven, reproducible LLM deployment & benchmarking toolkit (vLLM / Mock).

## Cloud GPU Sandbox Quickstart (4 Commands)

```bash
# 1. Clone repo & configure cache/mirror
git clone <YOUR_REPO_URL> llm-deploy-lab && cd llm-deploy-lab
cp .env.example .env  # edit MODEL_CACHE_DIR if persistent volume exists

# 2. Probe GPU, CUDA/vLLM versions, disk persistence, and mirror bandwidth (<2 min)
bash scripts/00_env_probe.sh

# 3. Download weights (checks free disk space first; skips if already cached)
bash scripts/01_download.sh Qwen/Qwen2.5-7B-Instruct 20 hf
# Examples: RedHatAI/Qwen2.5-14B-Instruct-FP8-dynamic (25G), Qwen/Qwen2.5-14B-Instruct-AWQ (15G), Qwen/Qwen2.5-32B-Instruct-AWQ (25G)

# 4. Run experiment (VRAM OOM gate -> serve -> /health poll -> bench -> peak VRAM -> cleanup)
bash scripts/02_run_exp.sh configs/l4_7b_bf16_base.yaml
```

## Push Results Back (JSON only; logs & weights are gitignored)

```bash
git add results/*.json && git commit -m "bench: l4 7b base" && git push
```

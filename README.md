# xmonitor-bench

Reproducible sustained-load latency, concurrency, and numerical consistency benchmarks for [`xmonitor`](https://github.com/computebound/xmonitor) across `llama.cpp`, vLLM V1, and SGLang.

No private checkpoints or datasets are required. `xmonitor-bench make-pack` generates deterministic multi-family probe packs (fused linear, difference-of-means, anchor-relative cosine, and multi-head streaming attention) plus a custom PyTorch GRU `StreamingMonitor` so anyone can run the same multi-probe load against stock engine baselines.

## Install

```bash
pip install --no-deps \
  git+https://github.com/computebound/xmonitor.git \
  git+https://github.com/computebound/xmonitor-bench.git
```

## Methodology

- **Baseline**: every suite runs the unmodified stock engine (`llama-server`, `vllm serve`, or `sglang.launch_server`) with identical model weights, precision, context length, and concurrency flags alongside the `xmonitor` plugin arms.
- **Sustained load**: after warmup requests (excluded from timing), workers continuously stream completions for a fixed wall-clock duration (`--duration-s`), recording aggregate throughput (`tok/s`), TTFT (p50/p95), TPOT (mean ± std), inter-token latency (ITL p50/p95/p99), `x_monitor` readout latency, and error counts.
- **Interleaved blocks**: conditions execute in randomized block order (`--n-blocks`) to cancel thermal throttling and clock drift; deltas report paired 95% confidence intervals against the stock baseline.
- **Multi-probe workloads**: benchmarks test 32-probe banks, 128-probe banks, and `CompositeMonitor` combinations (32-probe bank + custom PyTorch GRU), not single-probe toy loads.

## Quickstart

### 1. Generate deterministic multi-probe packs

```bash
# For a 4B model (d_model=2560)
xmonitor-bench make-pack --d-model 2560 --layers 8,17,21,26,35 --n-probes 32 --out ./pack_32.pt --gru-out ./gru.pt

# For a 27B model (d_model=5120)
xmonitor-bench make-pack --d-model 5120 --layers 15,31,39,47,63 --n-probes 32 --out ./pack_32_27b.pt
```

### 2. Run the interleaved `llama.cpp` sustained suite (Metal / CUDA / CPU)

```bash
xmonitor-bench llamacpp-suite \
  --model-gguf ./Qwen3-4B-Instruct-2507-Q8_0.gguf \
  --libllama /path/to/libllama.dylib \
  --llama-server /path/to/llama-server \
  --d-model 2560 \
  --layers 8,17,21,26,35 \
  --n-blocks 3 \
  --duration-s 45 \
  --max-tokens 128 \
  --out ./results/llamacpp_sustained.json
```

### 3. Run sustained concurrent load against any running vLLM V1 or SGLang server

```bash
# Baseline (stock vllm serve / sglang.launch_server on :30000)
xmonitor-bench load --url http://127.0.0.1:30000 --model Qwen/Qwen3.8-27B \
  --concurrency 8 --duration-s 60 --max-tokens 128 --out ./results/stock_c8.json

# Monitored (xmonitor-vllm / xmonitor-sglang on :30000 with 32 or 128 probes)
xmonitor-bench load --url http://127.0.0.1:30000 --model Qwen/Qwen3.8-27B \
  --concurrency 8 --duration-s 60 --max-tokens 128 --out ./results/xmonitor_32_c8.json

# Prefix-cache cold-vs-warm invariance
xmonitor-bench invariance --url http://127.0.0.1:30000 --model Qwen/Qwen3.8-27B

# Cross-engine numerical parity (vLLM V1 vs llama.cpp on identical BF16 weights + pack)
xmonitor-bench parity \
  --url-a http://127.0.0.1:30000 --model-a Qwen/Qwen3-4B-Instruct-2507 \
  --url-b http://127.0.0.1:30001 --model-b qwen3-4b
```

### 4. Format results as Markdown

```bash
xmonitor-bench report ./results/llamacpp_sustained.json
```

## Saved results

Raw JSON outputs with full hardware, engine, and CLI provenance live under `results/`.

## License

Apache-2.0

# xmonitor-bench

Sustained-load latency, concurrency, and consistency benchmarks for [`xmonitor`](https://github.com/computebound/xmonitor) across vLLM V1, SGLang, and `llama.cpp`.

`xmonitor-bench make-pack` generates deterministic multi-family probe packs (fused linear, difference-of-means, anchor-relative cosine with 32 anchors per layer, and 4 multi-head streaming attention probes) plus a custom PyTorch GRU `StreamingMonitor`. No private checkpoints or datasets are required.

## Install

```bash
pip install --no-deps \
  git+https://github.com/computebound/xmonitor.git \
  git+https://github.com/computebound/xmonitor-bench.git
```

## Setup and baselines

Every suite compares monitored servers against an unmodified stock engine (`vllm serve` with `VLLM_PLUGINS=""`, `sglang.launch_server` with `SGLANG_PLUGINS=""`, or C++ `llama-server`) running identical model weights, precision, context length, and concurrency flags on local loopback (`127.0.0.1`).

After warmup requests (excluded from timing), workers stream completions continuously over a fixed wall-clock window (`--duration-s`) in randomized interleaved blocks (`--n-blocks`) to cancel thermal throttling and clock drift. Suites test 32-probe banks, 128-probe banks, `CompositeMonitor` combinations (32-probe bank + custom PyTorch GRU), and per-request `"x_monitor": false` bypass, reporting aggregate throughput (`tok/s`), TPOT (`mean ± std`), TTFT p50, ITL p50/p95, readout latency, and paired 95% confidence intervals against the stock baseline.

## Commands

### vLLM V1 sustained suite

```bash
xmonitor-bench vllm-suite \
  --model Qwen/Qwen3.8-27B \
  --d-model 5120 \
  --layers 15,31,39,47,63 \
  --concurrency 8 \
  --n-blocks 3 \
  --duration-s 35 \
  --max-tokens 128 \
  --extra-arg=--language-model-only \
  --extra-arg=--max-model-len --extra-arg=4096 \
  --out ./results/vllm_sustained.json
```

### SGLang sustained suite

```bash
xmonitor-bench sglang-suite \
  --model Qwen/Qwen3.8-27B \
  --d-model 5120 \
  --layers 15,31,39,47,63 \
  --concurrency 8 \
  --n-blocks 3 \
  --duration-s 35 \
  --max-tokens 128 \
  --extra-arg=--context-length --extra-arg=4096 \
  --out ./results/sglang_sustained.json
```

### `llama.cpp` sustained suite (Metal / CUDA / CPU)

```bash
xmonitor-bench llamacpp-suite \
  --model-gguf ./Qwen3-4B-Instruct-2507-Q8_0.gguf \
  --libllama /path/to/libllama.dylib \
  --llama-server /path/to/llama-server \
  --d-model 2560 \
  --layers 8,17,21,26,35 \
  --n-blocks 3 \
  --duration-s 35 \
  --max-tokens 128 \
  --out ./results/llamacpp_sustained.json
```

### Standalone checks and report rendering

```bash
# Generate packs directly
xmonitor-bench make-pack --d-model 5120 --layers 15,31,39,47,63 --n-probes 32 --out ./pack_32.pt --gru-out ./gru.pt

# Prefix-cache cold-vs-warm invariance against a running server
xmonitor-bench invariance --url http://127.0.0.1:30000 --model Qwen/Qwen3.8-27B

# Cross-engine numerical parity (vLLM V1 vs llama.cpp on identical BF16 weights + pack)
xmonitor-bench parity \
  --url-a http://127.0.0.1:30000 --model-a Qwen/Qwen3-4B-Instruct-2507 \
  --url-b http://127.0.0.1:30001 --model-b qwen3-4b

# Render Markdown tables from a saved JSON artifact
xmonitor-bench report ./results/spark_gb10_vllm_27b_c8.json
```

## Saved results

- `results/spark_gb10_vllm_27b_c8.json`: NVIDIA DGX Spark GB10, `Qwen3.8-27B` BF16, vLLM V1 `0.22.1`, `c=8`, 3 blocks (30,720 tokens)
- `results/spark_gb10_sglang_27b_c8.json`: NVIDIA DGX Spark GB10, `Qwen3.8-27B` BF16, SGLang `0.5.9`, `c=8`, 3 blocks (24,576 tokens)
- `results/mac_m6_llamacpp_sustained.json`: Apple M6 Metal, `Qwen3-4B-Instruct-2507` Q8_0, `llama.cpp` `llama-b13002`, `c=1`, 3 blocks (12,886 tokens)

## License

Apache-2.0

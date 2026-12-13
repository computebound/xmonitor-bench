"""CLI for xmonitor-bench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .consistency import run_cross_engine_parity, run_prefix_cache_invariance
from .load_runner import run_sustained_load
from .make_pack import build_synthetic_gru_monitor, build_synthetic_probe_pack
from .report import load_and_format
from .runner_llamacpp import run_llamacpp_suite
from .runner_sglang import run_sglang_suite
from .runner_vllm import run_vllm_suite


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="xmonitor-bench", description="Reproducible benchmarks for xmonitor.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("make-pack", help="Generate deterministic multi-family probe pack (.pt)")
    p_pack.add_argument("--out", required=True)
    p_pack.add_argument("--d-model", type=int, required=True)
    p_pack.add_argument("--layers", required=True, help="Comma-separated layer indices, e.g. 15,31,39,47,63")
    p_pack.add_argument("--n-probes", type=int, default=32)
    p_pack.add_argument("--n-anchors", type=int, default=32)
    p_pack.add_argument("--n-attn", type=int, default=4)
    p_pack.add_argument("--seed", type=int, default=2026)
    p_pack.add_argument("--gru-out", default=None, help="Optional path to also write a custom GRU StreamingMonitor")

    p_load = sub.add_parser("load", help="Run sustained concurrent SSE load against a running server")
    p_load.add_argument("--url", required=True)
    p_load.add_argument("--model", required=True)
    p_load.add_argument("--concurrency", type=int, default=8)
    p_load.add_argument("--duration-s", type=float, default=60.0)
    p_load.add_argument("--max-tokens", type=int, default=128)
    p_load.add_argument("--warmup", type=int, default=2)
    p_load.add_argument("--xmonitor-off", action="store_true")
    p_load.add_argument("--out", default=None)

    p_inv = sub.add_parser("invariance", help="Run cold-vs-warm prefix-cache invariance check")
    p_inv.add_argument("--url", required=True)
    p_inv.add_argument("--model", required=True)
    p_inv.add_argument("--reset-endpoint", default="/reset_prefix_cache")

    p_par = sub.add_parser("parity", help="Compare raw probe scores across two engines")
    p_par.add_argument("--url-a", required=True)
    p_par.add_argument("--model-a", required=True)
    p_par.add_argument("--url-b", required=True)
    p_par.add_argument("--model-b", required=True)

    p_lc = sub.add_parser("llamacpp-suite", help="Run randomized interleaved llama.cpp sustained suite")
    p_lc.add_argument("--model-gguf", required=True)
    p_lc.add_argument("--libllama", required=True)
    p_lc.add_argument("--llama-server", default=None)
    p_lc.add_argument("--d-model", type=int, default=2560)
    p_lc.add_argument("--layers", default="8,17,21,26,35")
    p_lc.add_argument("--port", type=int, default=18412)
    p_lc.add_argument("--n-ctx", type=int, default=4096)
    p_lc.add_argument("--n-blocks", type=int, default=3)
    p_lc.add_argument("--duration-s", type=float, default=45.0)
    p_lc.add_argument("--concurrency", type=int, default=1)
    p_lc.add_argument("--max-tokens", type=int, default=128)
    p_lc.add_argument("--stream-interval", type=int, default=16)
    p_lc.add_argument("--hardware", default="Apple Silicon Metal")
    p_lc.add_argument("--model-label", default="Qwen3-4B-Instruct-2507 (Q8_0)")
    p_lc.add_argument("--out", default="results/llamacpp_sustained.json")

    p_rep = sub.add_parser("report", help="Render Markdown tables from a saved result JSON")
    p_rep.add_argument("result_json")

    p_vl = sub.add_parser("vllm-suite", help="Run randomized interleaved vLLM V1 sustained suite")
    p_vl.add_argument("--model", required=True)
    p_vl.add_argument("--d-model", type=int, default=5120)
    p_vl.add_argument("--layers", default="15,31,39,47,63")
    p_vl.add_argument("--port", type=int, default=18401)
    p_vl.add_argument("--n-blocks", type=int, default=3)
    p_vl.add_argument("--duration-s", type=float, default=60.0)
    p_vl.add_argument("--concurrency", type=int, default=8)
    p_vl.add_argument("--max-tokens", type=int, default=128)
    p_vl.add_argument("--stream-interval", type=int, default=16)
    p_vl.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed to vllm serve (repeatable)")
    p_vl.add_argument("--hardware", default="NVIDIA GB10")
    p_vl.add_argument("--model-label", default=None)
    p_vl.add_argument("--out", default="results/vllm_sustained.json")

    p_sg = sub.add_parser("sglang-suite", help="Run randomized interleaved SGLang sustained suite")
    p_sg.add_argument("--model", required=True)
    p_sg.add_argument("--d-model", type=int, default=5120)
    p_sg.add_argument("--layers", default="15,31,39,47,63")
    p_sg.add_argument("--port", type=int, default=18402)
    p_sg.add_argument("--n-blocks", type=int, default=3)
    p_sg.add_argument("--duration-s", type=float, default=60.0)
    p_sg.add_argument("--concurrency", type=int, default=8)
    p_sg.add_argument("--max-tokens", type=int, default=128)
    p_sg.add_argument("--stream-interval", type=int, default=16)
    p_sg.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed to sglang (repeatable)")
    p_sg.add_argument("--hardware", default="NVIDIA GB10")
    p_sg.add_argument("--model-label", default=None)
    p_sg.add_argument("--out", default="results/sglang_sustained.json")

    args = p.parse_args(argv)

    if args.cmd == "make-pack":
        layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        out = build_synthetic_probe_pack(
            args.out,
            d_model=args.d_model,
            layers=layers,
            n_probes=args.n_probes,
            n_anchors=args.n_anchors,
            n_attn=args.n_attn,
            seed=args.seed,
        )
        print(f"Wrote {args.n_probes}-probe pack to {out}")
        if args.gru_out:
            gout = build_synthetic_gru_monitor(args.gru_out, d_model=args.d_model, layers=layers[:3], seed=args.seed + 1)
            print(f"Wrote custom GRU StreamingMonitor to {gout}")
    elif args.cmd == "load":
        extra = {"x_monitor": False} if args.xmonitor_off else None
        res = run_sustained_load(
            args.url,
            model=args.model,
            concurrency=args.concurrency,
            duration_s=args.duration_s,
            warmup_requests=args.warmup,
            max_tokens=args.max_tokens,
            extra_body=extra,
        )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        summary = {k: v for k, v in res.items() if k != "samples"}
        print(json.dumps(summary, indent=2))
    elif args.cmd == "invariance":
        res = run_prefix_cache_invariance(args.url, model=args.model, reset_endpoint=args.reset_endpoint)
        print(json.dumps(res, indent=2))
    elif args.cmd == "parity":
        res = run_cross_engine_parity(args.url_a, args.model_a, args.url_b, args.model_b)
        print(json.dumps(res, indent=2))
    elif args.cmd == "llamacpp-suite":
        layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        res = run_llamacpp_suite(
            model_gguf=args.model_gguf,
            libllama=args.libllama,
            llama_server_bin=args.llama_server,
            d_model=args.d_model,
            layers=layers,
            port=args.port,
            n_ctx=args.n_ctx,
            n_blocks=args.n_blocks,
            duration_s=args.duration_s,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            stream_interval=args.stream_interval,
            hardware_label=args.hardware,
            model_label=args.model_label,
            out_path=args.out,
        )
        print(load_and_format(args.out))
    elif args.cmd == "vllm-suite":
        layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        run_vllm_suite(
            model=args.model,
            d_model=args.d_model,
            layers=layers,
            port=args.port,
            n_blocks=args.n_blocks,
            duration_s=args.duration_s,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            stream_interval=args.stream_interval,
            extra_vllm_args=args.extra_arg,
            hardware_label=args.hardware,
            model_label=args.model_label,
            out_path=args.out,
        )
        print(load_and_format(args.out))
    elif args.cmd == "sglang-suite":
        layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        run_sglang_suite(
            model=args.model,
            d_model=args.d_model,
            layers=layers,
            port=args.port,
            n_blocks=args.n_blocks,
            duration_s=args.duration_s,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            stream_interval=args.stream_interval,
            extra_sglang_args=args.extra_arg,
            hardware_label=args.hardware,
            model_label=args.model_label,
            out_path=args.out,
        )
        print(load_and_format(args.out))
    elif args.cmd == "report":
        print(load_and_format(args.result_json))


if __name__ == "__main__":
    main()

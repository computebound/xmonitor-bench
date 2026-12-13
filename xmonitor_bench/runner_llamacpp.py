"""Sustained multi-probe benchmark suite for llama.cpp (Metal / CUDA / CPU).

Compares:
  1. stock_llama_server: unmodified C++ `llama-server` binary (same build, GGUF, n_ctx, ngl)
  2. xmonitor_bypass_off: `xmonitor-llamacpp` with 32-probe pack loaded, `"x_monitor": false`
  3. xmonitor_32probes: `xmonitor-llamacpp` with 32 multi-family probes (linear, DoM, anchor-rel, 4 stream_attn)
  4. xmonitor_128probes: `xmonitor-llamacpp` with 128 multi-family probes
  5. xmonitor_composite_32_gru: `CompositeMonitor` running 32-probe bank + custom PyTorch GRU simultaneously
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

from .make_pack import build_synthetic_gru_monitor, build_synthetic_probe_pack
from .runner_server import ServerArm, run_interleaved_suite


def run_llamacpp_suite(
    *,
    model_gguf: str,
    libllama: str,
    llama_server_bin: str | None = None,
    d_model: int = 2560,
    layers: list[int] | None = None,
    port: int = 18412,
    n_ctx: int = 4096,
    n_gpu_layers: int = 999,
    n_blocks: int = 3,
    duration_s: float = 45.0,
    concurrency: int = 1,
    max_tokens: int = 128,
    stream_interval: int = 16,
    pack_dir: str | Path = "/tmp/xmonitor_bench_packs",
    out_path: str | Path = "results/llamacpp_sustained.json",
    hardware_label: str = "Apple Silicon Metal",
    model_label: str = "Qwen3-4B-Instruct-2507 (Q8_0)",
) -> dict[str, Any]:
    tapped = layers or [8, 17, 21, 26, 35]
    pdir = Path(pack_dir)
    pdir.mkdir(parents=True, exist_ok=True)

    pack_32 = build_synthetic_probe_pack(
        pdir / f"pack_32_d{d_model}.pt",
        d_model=d_model,
        layers=tapped,
        n_probes=32,
        n_anchors=32,
        n_attn=4,
        n_anchor_probes=4,
    )
    pack_128 = build_synthetic_probe_pack(
        pdir / f"pack_128_d{d_model}.pt",
        d_model=d_model,
        layers=tapped,
        n_probes=128,
        n_anchors=32,
        n_attn=4,
        n_anchor_probes=8,
    )
    gru_path = build_synthetic_gru_monitor(
        pdir / f"custom_gru_d{d_model}.pt",
        d_model=d_model,
        layers=tapped[:3],
        hidden_dim=128,
    )

    xm_cli = shutil.which("xmonitor-llamacpp")
    xm_base = [xm_cli] if xm_cli else [sys.executable, "-m", "xmonitor_llamacpp.cli"]

    def _xm_cmd(extra_monitor_args: list[str]) -> list[str]:
        return [
            *xm_base,
            "serve",
            "--model",
            str(model_gguf),
            "--served-model-name",
            "xmonitor",
            "--libllama",
            str(libllama),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(n_ctx),
            "--n-gpu-layers",
            str(n_gpu_layers),
            "--xmonitor-stream-interval",
            str(stream_interval),
            *extra_monitor_args,
        ]

    arms: list[ServerArm] = []

    if llama_server_bin and Path(llama_server_bin).exists():
        arms.append(
            ServerArm(
                name="stock_llama_server",
                cmd=[
                    str(llama_server_bin),
                    "-m",
                    str(model_gguf),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "-c",
                    str(n_ctx),
                    "-ngl",
                    str(n_gpu_layers),
                    "-np",
                    str(max(1, concurrency)),
                ],
                model="stock",
            )
        )
        baseline_name = "stock_llama_server"
    else:
        baseline_name = "xmonitor_bypass_off"

    arms.extend(
        [
            ServerArm(
                name="xmonitor_bypass_off",
                cmd=_xm_cmd(["--xmonitor", f"bank32={pack_32}"]),
                model="xmonitor",
                extra_body={"x_monitor": False},
            ),
            ServerArm(
                name="xmonitor_32probes",
                cmd=_xm_cmd(["--xmonitor", f"bank32={pack_32}"]),
                model="xmonitor",
                run_prefix_invariance=True,
            ),
            ServerArm(
                name="xmonitor_128probes",
                cmd=_xm_cmd(["--xmonitor", f"bank128={pack_128}"]),
                model="xmonitor",
            ),
            ServerArm(
                name="xmonitor_composite_32_gru",
                cmd=_xm_cmd(
                    [
                        "--xmonitor",
                        f"bank32={pack_32}",
                        "--xmonitor",
                        f"gru={gru_path}",
                    ]
                ),
                model="xmonitor",
            ),
        ]
    )

    return run_interleaved_suite(
        arms,
        base_url=f"http://127.0.0.1:{port}",
        baseline_name=baseline_name,
        n_blocks=n_blocks,
        duration_s=duration_s,
        concurrency=concurrency,
        max_tokens=max_tokens,
        meta={
            "title": f"llama.cpp Sustained Multi-Probe Benchmark ({model_label})",
            "hardware": hardware_label,
            "engine": f"llama.cpp ({Path(libllama).parent.name})",
            "model": model_label,
            "tapped_layers": tapped,
            "d_model": d_model,
            "n_ctx": n_ctx,
            "stream_interval": stream_interval,
        },
        out_path=out_path,
    )

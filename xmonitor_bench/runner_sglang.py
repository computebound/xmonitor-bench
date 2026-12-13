"""Sustained concurrent multi-probe benchmark suite for SGLang.

Compares unmodified stock `sglang.launch_server` against `xmonitor-sglang serve`
across 32 probes, 128 probes, and `CompositeMonitor` (32 probes + custom GRU)
under sustained concurrent load with CUDA Graphs and RadixCache enabled.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

from .make_pack import build_synthetic_gru_monitor, build_synthetic_probe_pack
from .runner_server import ServerArm, run_interleaved_suite


def run_sglang_suite(
    *,
    model: str,
    d_model: int = 5120,
    layers: list[int] | None = None,
    port: int = 18402,
    n_blocks: int = 3,
    duration_s: float = 60.0,
    concurrency: int = 8,
    max_tokens: int = 128,
    stream_interval: int = 16,
    extra_sglang_args: list[str] | None = None,
    pack_dir: str | Path = "/tmp/xmonitor_bench_packs",
    out_path: str | Path = "results/sglang_sustained.json",
    hardware_label: str = "NVIDIA GB10",
    model_label: str | None = None,
) -> dict[str, Any]:
    tapped = layers or [15, 31, 39, 47, 63]
    pdir = Path(pack_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    extra = list(extra_sglang_args or [])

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

    xm_cli = shutil.which("xmonitor-sglang")
    xm_base = [xm_cli, "serve"] if xm_cli else [sys.executable, "-m", "xmonitor_sglang.cli", "serve"]

    common = [
        "--model-path",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        model,
        *extra,
    ]

    stock_cmd = [sys.executable, "-m", "sglang.launch_server", *common]

    def _xm_cmd(mon_args: list[str], interval: int) -> list[str]:
        return [
            *xm_base,
            *common,
            "--xmonitor-stream-interval",
            str(interval),
            *mon_args,
        ]

    arms = [
        ServerArm(
            name="stock_sglang",
            cmd=stock_cmd,
            model=model,
            env_overrides={
                "SGLANG_PLUGINS": "",
                "XMONITOR_ENABLE": "0",
                "XMONITOR_SGLANG_AUTOLOAD": "0",
            },
        ),
        ServerArm(
            name=f"xmonitor_32probes_s{stream_interval}",
            cmd=_xm_cmd(["--xmonitor", f"bank32={pack_32}"], stream_interval),
            model=model,
            run_prefix_invariance=True,
            reset_endpoint="/flush_cache",
        ),
        ServerArm(
            name=f"xmonitor_128probes_s{stream_interval}",
            cmd=_xm_cmd(["--xmonitor", f"bank128={pack_128}"], stream_interval),
            model=model,
        ),
        ServerArm(
            name=f"xmonitor_composite_32_gru_s{stream_interval}",
            cmd=_xm_cmd(
                ["--xmonitor", f"bank32={pack_32}", "--xmonitor", f"gru={gru_path}"],
                stream_interval,
            ),
            model=model,
        ),
    ]

    return run_interleaved_suite(
        arms,
        base_url=f"http://127.0.0.1:{port}",
        baseline_name="stock_sglang",
        n_blocks=n_blocks,
        duration_s=duration_s,
        concurrency=concurrency,
        max_tokens=max_tokens,
        meta={
            "title": f"SGLang Sustained Multi-Probe Benchmark ({model_label or model}, c={concurrency})",
            "hardware": hardware_label,
            "engine": "SGLang",
            "model": model_label or model,
            "tapped_layers": tapped,
            "d_model": d_model,
            "stream_interval": stream_interval,
            "extra_sglang_args": extra,
        },
        out_path=out_path,
        ready_timeout_s=600.0,
    )

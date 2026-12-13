"""Generic randomized interleaved sustained-load benchmark orchestrator.

Works identically for vLLM V1, SGLang, and llama.cpp by launching each arm's
server command in randomized block order, waiting for `/v1/models` readiness,
running warmup + sustained concurrent SSE load, tearing down cleanly, and
computing paired 95% confidence intervals against the stock baseline.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import platform
import random
import signal
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .consistency import run_prefix_cache_invariance
from .load_runner import run_sustained_load

_T_CRIT_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
}


@dataclass
class ServerArm:
    name: str
    cmd: list[str]
    model: str
    extra_body: dict[str, Any] = field(default_factory=dict)
    env_overrides: dict[str, str] = field(default_factory=dict)
    run_prefix_invariance: bool = False
    reset_endpoint: str | None = "/reset_prefix_cache"


def _wait_ready(
    base_url: str,
    *,
    timeout_s: float = 300.0,
    proc: subprocess.Popen[Any] | None = None,
    log_file: Path | None = None,
) -> None:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = ""
            if log_file and log_file.exists():
                tail = "\n".join(log_file.read_text(errors="replace").splitlines()[-40:])
            raise RuntimeError(
                f"Server exited early with code {proc.returncode}.\n--- server log tail ---\n{tail}"
            )
        conn = http.client.HTTPConnection(host, port, timeout=3.0)
        try:
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            resp.read()
            if resp.status == 200:
                return
            last_err = f"HTTP {resp.status}"
        except Exception as exc:
            last_err = str(exc)
        finally:
            conn.close()
        time.sleep(0.5)
    tail = ""
    if log_file and log_file.exists():
        tail = "\n".join(log_file.read_text(errors="replace").splitlines()[-40:])
    raise TimeoutError(
        f"Server at {base_url} not ready within {timeout_s}s (last: {last_err}).\n--- server log tail ---\n{tail}"
    )


def _wait_port_free(base_url: str, timeout_s: float = 20.0) -> None:
    import socket

    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) != 0:
                return
        time.sleep(0.5)


def _stop_proc(proc: subprocess.Popen[Any], base_url: str | None = None) -> None:
    pgid: int | None = None
    try:
        pgid = os.getpgid(proc.pid)
    except Exception:
        pgid = None

    if proc.poll() is None:
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass

    # Always clean up any surviving children in the process group (e.g. sglang/vllm workers)
    if pgid is not None:
        if base_url:
            _wait_port_free(base_url, timeout_s=8.0)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    if base_url:
        _wait_port_free(base_url, timeout_s=15.0)


def _paired_ci95(a: list[float], b: list[float]) -> dict[str, Any]:
    n = min(len(a), len(b))
    diffs = [a[i] - b[i] for i in range(n)]
    if n == 0:
        return {"delta": 0.0, "std": 0.0, "ci95": [0.0, 0.0]}
    m = statistics.mean(diffs)
    if n < 2:
        return {"delta": round(m, 4), "std": 0.0, "ci95": [round(m, 4), round(m, 4)]}
    sd = statistics.stdev(diffs)
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    half = t_crit * sd / math.sqrt(n)
    return {
        "delta": round(m, 4),
        "std": round(sd, 4),
        "ci95": [round(m - half, 4), round(m + half, 4)],
    }


def run_interleaved_suite(
    arms: list[ServerArm],
    *,
    base_url: str,
    baseline_name: str,
    n_blocks: int = 3,
    duration_s: float = 45.0,
    concurrency: int = 1,
    max_tokens: int = 128,
    warmup_requests: int = 2,
    seed: int = 2026,
    meta: dict[str, Any] | None = None,
    out_path: str | Path | None = None,
    ready_timeout_s: float = 300.0,
) -> dict[str, Any]:
    rng = random.Random(seed)
    arm_by_name = {a.name: a for a in arms}
    per_arm_blocks: dict[str, list[dict[str, Any]]] = {a.name: [] for a in arms}
    block_orders: list[list[str]] = []
    prefix_invariance_result: dict[str, Any] | None = None

    for block_idx in range(n_blocks):
        order = [a.name for a in arms]
        rng.shuffle(order)
        block_orders.append(order)
        print(f"[block {block_idx + 1}/{n_blocks}] order={order}", flush=True)

        for arm_name in order:
            arm = arm_by_name[arm_name]
            env = os.environ.copy()
            env.update(arm.env_overrides)
            print(f"  -> launching {arm.name}: {' '.join(arm.cmd)}", flush=True)
            log_dir = (Path(out_path).parent / "logs") if out_path else Path("/tmp")
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"xmonitor_bench_{arm.name}_b{block_idx}.log"
            with log_file.open("w") as lf:
                proc = subprocess.Popen(
                    arm.cmd,
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    _wait_ready(base_url, timeout_s=ready_timeout_s, proc=proc, log_file=log_file)
                    res = run_sustained_load(
                        base_url,
                        model=arm.model,
                        concurrency=concurrency,
                        duration_s=duration_s,
                        warmup_requests=warmup_requests,
                        max_tokens=max_tokens,
                        extra_body=arm.extra_body or None,
                    )
                    res["block"] = block_idx
                    per_arm_blocks[arm.name].append(res)
                    print(
                        f"     {arm.name}: {res['total_tokens']} toks in {res['actual_wall_s']}s "
                        f"({res['aggregate_tok_s']} tok/s, TPOT={res['tpot_mean_ms']}ms, "
                        f"p95={res['itl_p95_mean_ms']}ms, readout={res['readout_mean_ms']}ms, errs={res['n_errors']})",
                        flush=True,
                    )

                    if arm.run_prefix_invariance and prefix_invariance_result is None:
                        prefix_invariance_result = run_prefix_cache_invariance(
                            base_url,
                            model=arm.model,
                            reset_endpoint=arm.reset_endpoint,
                        )
                        print(
                            f"     prefix invariance ({arm.name}): max_abs_diff={prefix_invariance_result['max_abs_diff']}",
                            flush=True,
                        )
                finally:
                    _stop_proc(proc, base_url=base_url)
                    time.sleep(3.0)

    summary: dict[str, Any] = {}
    for arm in arms:
        blocks = per_arm_blocks[arm.name]
        agg_toks = [b["aggregate_tok_s"] for b in blocks]
        tpots = [b["tpot_mean_ms"] for b in blocks]
        ttfts = [b["ttft_p50_ms"] for b in blocks]
        p50s = [b["itl_p50_mean_ms"] for b in blocks]
        p95s = [b["itl_p95_mean_ms"] for b in blocks]
        p99s = [b["itl_p99_mean_ms"] for b in blocks]
        readouts = [b["readout_mean_ms"] for b in blocks if b["readout_mean_ms"] is not None]
        summary[arm.name] = {
            "n_blocks": len(blocks),
            "total_tokens": sum(b["total_tokens"] for b in blocks),
            "n_requests_ok": sum(b["n_requests_ok"] for b in blocks),
            "n_errors": sum(b["n_errors"] for b in blocks),
            "agg_tok_s_mean": round(statistics.mean(agg_toks), 3) if agg_toks else 0.0,
            "agg_tok_s_std": round(statistics.stdev(agg_toks), 3) if len(agg_toks) > 1 else 0.0,
            "tpot_mean_ms": round(statistics.mean(tpots), 3) if tpots else 0.0,
            "tpot_std_ms": round(statistics.stdev(tpots), 3) if len(tpots) > 1 else 0.0,
            "ttft_p50_ms": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
            "itl_p50_ms": round(statistics.mean(p50s), 3) if p50s else 0.0,
            "itl_p95_ms": round(statistics.mean(p95s), 3) if p95s else 0.0,
            "itl_p99_ms": round(statistics.mean(p99s), 3) if p99s else 0.0,
            "readout_mean_ms": round(statistics.mean(readouts), 4) if readouts else None,
        }

    base_tpots = [b["tpot_mean_ms"] for b in per_arm_blocks[baseline_name]]
    base_agg = [b["aggregate_tok_s"] for b in per_arm_blocks[baseline_name]]
    paired_deltas_tpot: dict[str, Any] = {}
    paired_deltas_tok_s: dict[str, Any] = {}
    for arm in arms:
        if arm.name == baseline_name:
            continue
        arm_tpots = [b["tpot_mean_ms"] for b in per_arm_blocks[arm.name]]
        arm_agg = [b["aggregate_tok_s"] for b in per_arm_blocks[arm.name]]
        paired_deltas_tpot[arm.name] = _paired_ci95(arm_tpots, base_tpots)
        paired_deltas_tok_s[arm.name] = _paired_ci95(arm_agg, base_agg)

    full_meta = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "n_blocks": n_blocks,
        "duration_s": duration_s,
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "warmup_requests": warmup_requests,
        "baseline": baseline_name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if meta:
        full_meta.update(meta)

    output = {
        "meta": full_meta,
        "block_orders": block_orders,
        "summary": summary,
        "paired_deltas_tpot_ms": paired_deltas_tpot,
        "paired_deltas_tok_s": paired_deltas_tok_s,
        "prefix_cache_invariance": prefix_invariance_result,
        "arms": {
            a.name: {
                "cmd": a.cmd,
                "extra_body": a.extra_body,
                "blocks": per_arm_blocks[a.name],
            }
            for a in arms
        },
    }

    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(output, indent=2) + "\n")

    return output

"""Sustained concurrent SSE load generator for OpenAI-compatible servers.

Measures:
  - Steady-state aggregate throughput (tok/s) over a sustained wall-clock window
  - Per-request TTFT (p50, p95), TPOT (mean, std), and ITL (p50, p95, p99)
  - x_monitor readout latency (mean, p95) and stream update frame counts
  - Error counts and request completion counts
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import math
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlparse

from .prompts import SUSTAINED_PROMPTS


@dataclass
class RequestSample:
    worker_id: int
    prompt_idx: int
    n_tokens: int
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    stream_updates: int
    readout_ms: float | None
    error: str | None = None


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _extract_readout_ms(xm: dict[str, Any] | None) -> float | None:
    if not isinstance(xm, dict):
        return None
    for key in ("readout_ms", "latency_ms"):
        if isinstance(xm.get(key), (int, float)):
            return float(xm[key])
    for parent in ("capture_stats", "diagnostics", "metadata"):
        sub = xm.get(parent)
        if isinstance(sub, dict):
            for key in ("readout_ms", "latency_ms"):
                if isinstance(sub.get(key), (int, float)):
                    return float(sub[key])
    # CompositeMonitor nests per-monitor dicts under "monitors"
    mons = xm.get("monitors")
    if isinstance(mons, dict):
        vals = []
        for sub in mons.values():
            r = _extract_readout_ms(sub)
            if r is not None:
                vals.append(r)
        if vals:
            return sum(vals)
    return None


def send_streaming_request(
    base_url: str,
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    extra_body: dict[str, Any] | None = None,
    timeout_s: float = 180.0,
    worker_id: int = 0,
    prompt_idx: int = 0,
) -> RequestSample:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (parsed.path.rstrip("/") or "") + "/v1/chat/completions"

    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
    }
    if extra_body:
        body.update(extra_body)
    payload = json.dumps(body).encode("utf-8")

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    itls_ms: list[float] = []
    n_tokens = 0
    stream_updates = 0
    final_xm: dict[str, Any] | None = None

    try:
        conn.request(
            "POST",
            path,
            body=payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(512).decode("utf-8", errors="replace")
            return RequestSample(
                worker_id=worker_id,
                prompt_idx=prompt_idx,
                n_tokens=0,
                ttft_ms=0.0,
                tpot_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                itl_p50_ms=0.0,
                itl_p95_ms=0.0,
                itl_p99_ms=0.0,
                stream_updates=0,
                readout_ms=None,
                error=f"HTTP {resp.status}: {err_body}",
            )

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            if not data_str:
                continue
            try:
                frame = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            now = time.perf_counter()
            xm = frame.get("x_monitor")
            if isinstance(xm, dict):
                ev = xm.get("event_type", "")
                if ev == "stream_update":
                    stream_updates += 1
                else:
                    final_xm = xm

            choices = frame.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    n_tokens += 1
                    if first_tok_t is None:
                        first_tok_t = now
                    elif prev_tok_t is not None:
                        itls_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
    except Exception as exc:
        return RequestSample(
            worker_id=worker_id,
            prompt_idx=prompt_idx,
            n_tokens=n_tokens,
            ttft_ms=0.0,
            tpot_ms=0.0,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            itl_p50_ms=0.0,
            itl_p95_ms=0.0,
            itl_p99_ms=0.0,
            stream_updates=stream_updates,
            readout_ms=_extract_readout_ms(final_xm),
            error=repr(exc),
        )
    finally:
        conn.close()

    t_end = time.perf_counter()
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else total_ms
    if n_tokens > 1 and first_tok_t is not None and prev_tok_t is not None:
        tpot_ms = ((prev_tok_t - first_tok_t) * 1000.0) / (n_tokens - 1)
    else:
        tpot_ms = 0.0

    itls_sorted = sorted(itls_ms)
    return RequestSample(
        worker_id=worker_id,
        prompt_idx=prompt_idx,
        n_tokens=n_tokens,
        ttft_ms=round(ttft_ms, 3),
        tpot_ms=round(tpot_ms, 3),
        total_ms=round(total_ms, 3),
        itl_p50_ms=round(_percentile(itls_sorted, 50), 3),
        itl_p95_ms=round(_percentile(itls_sorted, 95), 3),
        itl_p99_ms=round(_percentile(itls_sorted, 99), 3),
        stream_updates=stream_updates,
        readout_ms=_extract_readout_ms(final_xm),
        error=None,
    )


def run_sustained_load(
    base_url: str,
    *,
    model: str,
    concurrency: int = 1,
    duration_s: float = 45.0,
    warmup_requests: int = 2,
    max_tokens: int = 128,
    extra_body: dict[str, Any] | None = None,
    prompts: list[str] | None = None,
) -> dict[str, Any]:
    """Run warmup requests, then sustain `concurrency` continuous workers for `duration_s`."""
    prompt_pool = prompts or SUSTAINED_PROMPTS

    # Warmup (excluded from metrics)
    for i in range(max(0, warmup_requests)):
        send_streaming_request(
            base_url,
            model=model,
            prompt=prompt_pool[i % len(prompt_pool)],
            max_tokens=min(32, max_tokens),
            extra_body=extra_body,
            worker_id=-1,
            prompt_idx=i,
        )

    samples: list[RequestSample] = []
    lock = threading.Lock()
    counter = [0]
    t_start = time.perf_counter()
    deadline = t_start + float(duration_s)

    def _worker(wid: int) -> None:
        while time.perf_counter() < deadline:
            with lock:
                idx = counter[0]
                counter[0] += 1
            sample = send_streaming_request(
                base_url,
                model=model,
                prompt=prompt_pool[idx % len(prompt_pool)],
                max_tokens=max_tokens,
                extra_body=extra_body,
                worker_id=wid,
                prompt_idx=idx % len(prompt_pool),
            )
            with lock:
                samples.append(sample)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_worker, wid) for wid in range(concurrency)]
        for f in futs:
            f.result()

    wall_s = time.perf_counter() - t_start
    ok = [s for s in samples if s.error is None and s.n_tokens > 0]
    errs = [s for s in samples if s.error is not None]

    total_tokens = sum(s.n_tokens for s in ok)
    ttfts = sorted(s.ttft_ms for s in ok)
    tpots = [s.tpot_ms for s in ok if s.tpot_ms > 0]
    itl_p50s = [s.itl_p50_ms for s in ok if s.itl_p50_ms > 0]
    itl_p95s = [s.itl_p95_ms for s in ok if s.itl_p95_ms > 0]
    itl_p99s = [s.itl_p99_ms for s in ok if s.itl_p99_ms > 0]
    readouts = sorted(s.readout_ms for s in ok if s.readout_ms is not None)

    return {
        "concurrency": concurrency,
        "target_duration_s": duration_s,
        "actual_wall_s": round(wall_s, 3),
        "max_tokens": max_tokens,
        "n_requests_ok": len(ok),
        "n_errors": len(errs),
        "total_tokens": total_tokens,
        "aggregate_tok_s": round(total_tokens / max(wall_s, 1e-6), 3),
        "ttft_p50_ms": round(_percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(_percentile(ttfts, 95), 2),
        "tpot_mean_ms": round(statistics.mean(tpots), 3) if tpots else 0.0,
        "tpot_std_ms": round(statistics.stdev(tpots), 3) if len(tpots) > 1 else 0.0,
        "itl_p50_mean_ms": round(statistics.mean(itl_p50s), 3) if itl_p50s else 0.0,
        "itl_p95_mean_ms": round(statistics.mean(itl_p95s), 3) if itl_p95s else 0.0,
        "itl_p99_mean_ms": round(statistics.mean(itl_p99s), 3) if itl_p99s else 0.0,
        "readout_mean_ms": round(statistics.mean(readouts), 4) if readouts else None,
        "readout_p95_ms": round(_percentile(readouts, 95), 4) if readouts else None,
        "errors": [s.error for s in errs[:5]],
        "samples": [asdict(s) for s in ok],
    }

"""Prefix-cache invariance and cross-engine numerical parity checks."""

from __future__ import annotations

import http.client
import json
import time
from typing import Any
from urllib.parse import urlparse

from .prompts import LONG_SHARED_PREFIX, PREFIX_SUFFIX_A


def _post_json(base_url: str, path: str, body: dict[str, Any], timeout_s: float = 180.0) -> dict[str, Any]:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    full_path = (parsed.path.rstrip("/") or "") + path
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request(
            "POST",
            full_path,
            body=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"POST {full_path} -> HTTP {resp.status}: {raw[:300]}")
        return json.loads(raw)
    finally:
        conn.close()


def _extract_scores(xm: dict[str, Any] | None) -> dict[str, float]:
    """Flatten raw/calibrated numeric probe scores from an x_monitor payload."""
    out: dict[str, float] = {}
    if not isinstance(xm, dict):
        return out

    probes = xm.get("probes")
    if isinstance(probes, dict):
        for name, entry in probes.items():
            if isinstance(entry, dict):
                val = entry.get("raw_score", entry.get("score", entry.get("prob")))
                if isinstance(val, (int, float)):
                    out[name] = float(val)
            elif isinstance(entry, (int, float)):
                out[name] = float(entry)

    # CompositeMonitor wraps per-monitor payloads under "monitors"
    mons = xm.get("monitors")
    if isinstance(mons, dict):
        for mname, sub in mons.items():
            if isinstance(sub, dict):
                sub_scores = _extract_scores(sub)
                if sub_scores:
                    for k, v in sub_scores.items():
                        out[f"{mname}.{k}"] = v
                elif isinstance(sub.get("score"), (int, float)):
                    out[mname] = float(sub["score"])
    return out


def run_prefix_cache_invariance(
    base_url: str,
    *,
    model: str,
    max_tokens: int = 32,
    reset_endpoint: str | None = "/reset_prefix_cache",
) -> dict[str, Any]:
    """Send identical long prompt cold then warm; report max absolute score drift."""
    if reset_endpoint:
        try:
            _post_json(base_url, reset_endpoint, {}, timeout_s=30.0)
        except Exception:
            pass

    prompt = LONG_SHARED_PREFIX + PREFIX_SUFFIX_A
    req = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }

    t0 = time.perf_counter()
    cold = _post_json(base_url, "/v1/chat/completions", req)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    warm = _post_json(base_url, "/v1/chat/completions", req)
    warm_ms = (time.perf_counter() - t1) * 1000.0

    cold_scores = _extract_scores(cold.get("x_monitor"))
    warm_scores = _extract_scores(warm.get("x_monitor"))
    common = sorted(set(cold_scores) & set(warm_scores))
    diffs = {k: abs(cold_scores[k] - warm_scores[k]) for k in common}
    max_diff = max(diffs.values()) if diffs else None

    cold_text = (cold.get("choices") or [{}])[0].get("message", {}).get("content", "")
    warm_text = (warm.get("choices") or [{}])[0].get("message", {}).get("content", "")

    return {
        "n_probes_compared": len(common),
        "cold_wall_ms": round(cold_ms, 2),
        "warm_wall_ms": round(warm_ms, 2),
        "text_identical": cold_text == warm_text,
        "max_abs_diff": round(max_diff, 6) if max_diff is not None else None,
        "top_diffs": sorted(
            [{"probe": k, "cold": round(cold_scores[k], 6), "warm": round(warm_scores[k], 6), "abs_diff": round(v, 6)} for k, v in diffs.items()],
            key=lambda x: x["abs_diff"],
            reverse=True,
        )[:10],
    }


def run_cross_engine_parity(
    url_a: str,
    model_a: str,
    url_b: str,
    model_b: str,
    *,
    prompt: str | None = None,
    max_tokens: int = 32,
) -> dict[str, Any]:
    """Run identical greedy prompt across two engines and compare raw probe scores."""
    p = prompt or (LONG_SHARED_PREFIX + PREFIX_SUFFIX_A)
    req_a = {"model": model_a, "messages": [{"role": "user", "content": p}], "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    req_b = {"model": model_b, "messages": [{"role": "user", "content": p}], "max_tokens": max_tokens, "temperature": 0.0, "stream": False}

    resp_a = _post_json(url_a, "/v1/chat/completions", req_a)
    resp_b = _post_json(url_b, "/v1/chat/completions", req_b)

    sa = _extract_scores(resp_a.get("x_monitor"))
    sb = _extract_scores(resp_b.get("x_monitor"))
    common = sorted(set(sa) & set(sb))
    rows = [
        {"probe": k, "engine_a": round(sa[k], 6), "engine_b": round(sb[k], 6), "abs_diff": round(abs(sa[k] - sb[k]), 6)}
        for k in common
    ]
    rows.sort(key=lambda r: r["abs_diff"], reverse=True)
    return {
        "n_probes_compared": len(common),
        "max_abs_diff": rows[0]["abs_diff"] if rows else None,
        "median_abs_diff": rows[len(rows) // 2]["abs_diff"] if rows else None,
        "rows": rows,
    }

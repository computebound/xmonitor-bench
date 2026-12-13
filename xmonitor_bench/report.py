"""Render clean Markdown summary tables from saved benchmark JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def format_suite_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = data.get("meta", {})
    lines.append(f"### {meta.get('title', 'xmonitor Benchmark')}")
    lines.append("")
    if meta:
        lines.append(
            f"- Hardware: `{meta.get('hardware', 'unknown')}` | Engine: `{meta.get('engine', 'unknown')}` | Model: `{meta.get('model', 'unknown')}`"
        )
        lines.append(
            f"- Schedule: `{meta.get('n_blocks', '?')}` randomized interleaved blocks, `{meta.get('duration_s', '?')}s` sustained load per condition per block, `max_tokens={meta.get('max_tokens', '?')}`, `concurrency={meta.get('concurrency', '?')}`"
        )
        lines.append("")

    summary = data.get("summary", {})
    if summary:
        lines.append("| Condition | Blocks | Total toks | Aggregate tok/s | TPOT (ms) | TTFT p50 (ms) | ITL p50 (ms) | ITL p95 (ms) | Readout (ms) | Paired TPOT delta vs stock (95% CI) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        deltas = data.get("paired_deltas_tpot_ms", {})
        for cname, s in summary.items():
            d = deltas.get(cname)
            if d:
                delta_str = f"`{d['delta']:+.2f} ms [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]`"
            else:
                delta_str = "baseline"
            readout = f"`{s['readout_mean_ms']:.2f}`" if s.get("readout_mean_ms") is not None else "—"
            lines.append(
                f"| `{cname}` | {s['n_blocks']} | {s['total_tokens']} | "
                f"`{s['agg_tok_s_mean']:.2f} ± {s['agg_tok_s_std']:.2f}` | "
                f"`{s['tpot_mean_ms']:.2f} ± {s['tpot_std_ms']:.2f}` | "
                f"`{s['ttft_p50_ms']:.1f}` | `{s['itl_p50_ms']:.2f}` | `{s['itl_p95_ms']:.2f}` | "
                f"{readout} | {delta_str} |"
            )
        lines.append("")

    inv = data.get("prefix_cache_invariance")
    if inv:
        lines.append(
            f"- Prefix-cache cold-vs-warm invariance (`{inv.get('n_probes_compared', 0)}` probes): "
            f"cold `{inv.get('cold_wall_ms')} ms` -> warm `{inv.get('warm_wall_ms')} ms`, "
            f"max abs diff `{inv.get('max_abs_diff')}`, text identical `{inv.get('text_identical')}`."
        )
    return "\n".join(lines)


def load_and_format(path: str | Path) -> str:
    data = json.loads(Path(path).read_text())
    return format_suite_markdown(data)

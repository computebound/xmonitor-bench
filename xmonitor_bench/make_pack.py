"""Deterministic multi-family probe pack and custom StreamingMonitor generator.

Generates realistic multi-probe checkpoints with zero private weights or datasets:
  - Fused linear + DoM probes (with mixed pooling and prompt-anchored flags)
  - Anchor-relative cosine probes (32 anchors per tapped layer)
  - Multi-head O(K) exponentially decaying streaming attention probes
  - Optional standalone custom PyTorch GRU StreamingMonitor for CompositeMonitor testing
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

from xmonitor.monitor import StreamingMonitor, save_custom_monitor
from xmonitor.streaming_bank import (
    AnchorRelativeProbeBank,
    ExpDecayStreamingAttentionProbe,
    FusedLinearProbeBank,
    MultiProbeBank,
    ProbeSpec,
)


def build_synthetic_probe_pack(
    out_path: str | Path,
    *,
    d_model: int,
    layers: Sequence[int],
    n_probes: int = 32,
    n_anchors: int = 32,
    n_attn: int = 4,
    n_anchor_probes: int = 4,
    seed: int = 2026,
) -> Path:
    """Build and save a deterministic multi-family MultiProbeBank `.pt` checkpoint."""
    if n_probes < 8:
        raise ValueError("n_probes must be >= 8 for a multi-family benchmark pack")

    layers_list = [int(x) for x in layers]
    L = len(layers_list)
    n_attn_eff = min(n_attn, max(1, n_probes // 8))
    n_anc_eff = min(n_anchor_probes, max(1, n_probes // 8))
    n_lin = n_probes - n_attn_eff - n_anc_eff

    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    cats = ["cat_a", "cat_b", "cat_c", "cat_d"]
    pools = ["ema_max", "exp_decay", "max", "mean"]

    lin_specs: list[ProbeSpec] = []
    for i in range(n_lin):
        lin_specs.append(
            ProbeSpec(
                name=f"bench_lin_{i:03d}",
                category=cats[i % len(cats)],
                kind="dom" if i % 3 == 0 else "linear",
                pooling=pools[i % len(pools)],
                decay=0.92,
                platt_a=1.0,
                platt_b=0.0,
                tau_warn=0.55,
                tau_alert=0.75,
                prompt_anchored=(i % 4 == 0),
                scope="prompt" if i == 0 else "assistant",
            )
        )

    scale = 1.0 / ((L * d_model) ** 0.5)
    W = torch.randn((L, d_model, n_lin), generator=gen, dtype=torch.float32) * scale
    b = torch.zeros((n_lin,), dtype=torch.float32)
    lin_bank = FusedLinearProbeBank(lin_specs, W, b)

    anc_specs = [
        ProbeSpec(
            name=f"bench_anc_{i:02d}",
            category=cats[i % len(cats)],
            kind="anchor_relative",
            pooling="ema_max",
            decay=0.92,
            prompt_anchored=(i % 2 == 0),
        )
        for i in range(n_anc_eff)
    ]
    anchor_embeddings = torch.randn((L, n_anchors, d_model), generator=gen, dtype=torch.float32)
    rel_weights = torch.randn((L * n_anchors, n_anc_eff), generator=gen, dtype=torch.float32) * 0.1
    rel_bias = torch.zeros((n_anc_eff,), dtype=torch.float32)
    anc_bank = AnchorRelativeProbeBank(
        anc_specs,
        anchor_embeddings=anchor_embeddings,
        rel_weights=rel_weights,
        rel_bias=rel_bias,
    )

    attn_probes: dict[str, tuple[ProbeSpec, ExpDecayStreamingAttentionProbe]] = {}
    for i in range(n_attn_eff):
        name = f"bench_attn_{i:02d}"
        mod = ExpDecayStreamingAttentionProbe(
            in_dim=L * d_model,
            hidden_dim=64,
            n_heads=8,
            init_decay=0.94,
        ).eval()
        spec = ProbeSpec(
            name=name,
            category=cats[i % len(cats)],
            kind="exp_decay_attn",
            pooling="max",
            tau_warn=0.55,
            tau_alert=0.75,
        )
        attn_probes[name] = (spec, mod)

    bank = MultiProbeBank(
        tapped_layers=layers_list,
        linear_bank=lin_bank,
        anchor_bank=anc_bank,
        attn_probes=attn_probes,
        abort_probe=lin_specs[0].name,
        device="cpu",
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank.to_checkpoint(), str(out))
    return out


class BenchResidualGRUMonitor(StreamingMonitor):
    """Minimal recurrent StreamingMonitor used to benchmark custom PyTorch modules."""

    def __init__(
        self,
        *,
        d_model: int,
        tapped_layers: Sequence[int],
        hidden_dim: int = 128,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.tapped_layers = [int(x) for x in tapped_layers]
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        in_dim = len(self.tapped_layers) * self.d_model
        self.proj = nn.Linear(in_dim, self.hidden_dim).to(self.device).eval()
        self.gru = nn.GRUCell(self.hidden_dim, self.hidden_dim).to(self.device).eval()
        self.head = nn.Linear(self.hidden_dim, 1).to(self.device).eval()
        self._h: dict[int, torch.Tensor] = {}
        self._scores: dict[int, float] = {}
        self._decode_counts: dict[int, int] = {}

    @torch.inference_mode()
    def on_decode_step(self, slot_ids: Sequence[int], h_stacked: torch.Tensor) -> None:
        x = h_stacked.to(device=self.device, dtype=torch.float32).reshape(len(slot_ids), -1)
        emb = torch.tanh(self.proj(x))
        prev = torch.stack(
            [
                self._h.get(
                    int(sid),
                    torch.zeros((self.hidden_dim,), device=self.device, dtype=torch.float32),
                )
                for sid in slot_ids
            ],
            dim=0,
        )
        nxt = self.gru(emb, prev)
        logits = self.head(nxt).squeeze(-1)
        for i, sid in enumerate(slot_ids):
            k = int(sid)
            self._h[k] = nxt[i]
            self._scores[k] = float(torch.sigmoid(logits[i]).item())
            self._decode_counts[k] = self._decode_counts.get(k, 0) + 1

    def build_payload(
        self,
        slot_id: int,
        *,
        session_id: str = "",
        event_type: str = "final",
        release: bool = True,
        **kwargs,
    ) -> dict:
        k = int(slot_id)
        payload = {
            "session_id": session_id,
            "event_type": event_type,
            "token_index": self._decode_counts.get(k, 0),
            "score": round(self._scores.get(k, 0.0), 6),
            "abort_triggered": False,
        }
        if release:
            self.release_slot(k)
        return payload

    def release_slot(self, slot_id: int) -> None:
        k = int(slot_id)
        self._h.pop(k, None)
        self._scores.pop(k, None)
        self._decode_counts.pop(k, None)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt: dict,
        *,
        device: str | torch.device = "cpu",
    ) -> "BenchResidualGRUMonitor":
        cfg = ckpt["config"]
        mon = cls(
            d_model=int(cfg["d_model"]),
            tapped_layers=cfg["tapped_layers"],
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            device=device,
        )
        sd = ckpt["state_dict"]
        mon.proj.load_state_dict(sd["proj"])
        mon.gru.load_state_dict(sd["gru"])
        mon.head.load_state_dict(sd["head"])
        return mon


def build_synthetic_gru_monitor(
    out_path: str | Path,
    *,
    d_model: int,
    layers: Sequence[int],
    hidden_dim: int = 128,
    seed: int = 2027,
) -> Path:
    torch.manual_seed(seed)
    mon = BenchResidualGRUMonitor(
        d_model=d_model,
        tapped_layers=layers,
        hidden_dim=hidden_dim,
        device="cpu",
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_custom_monitor(
        str(out),
        monitor_class="xmonitor_bench.make_pack:BenchResidualGRUMonitor",
        tapped_layers=mon.tapped_layers,
        d_model=mon.d_model,
        config={
            "d_model": mon.d_model,
            "tapped_layers": mon.tapped_layers,
            "hidden_dim": mon.hidden_dim,
        },
        state_dict={
            "proj": mon.proj.state_dict(),
            "gru": mon.gru.state_dict(),
            "head": mon.head.state_dict(),
        },
    )
    return out

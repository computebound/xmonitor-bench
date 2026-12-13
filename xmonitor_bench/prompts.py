"""Fixed prompt corpus for sustained-load and prefix-cache benchmarks."""

from __future__ import annotations

SUSTAINED_PROMPTS: list[str] = [
    "Explain how virtual memory page tables, TLBs, and copy-on-write work in a modern Linux kernel. Include concrete address translation steps.",
    "Write a detailed walkthrough of how B+ trees maintain balance during insertion and deletion, including node split and merge thresholds.",
    "Describe the TCP congestion control state machine (slow start, congestion avoidance, fast retransmit, fast recovery) with a numerical cwnd trace.",
    "Explain how Raft achieves leader election and log replication, and describe what happens during a network partition.",
    "Walk through how a generational mark-and-sweep garbage collector uses write barriers and remembered sets to avoid full-heap scans.",
    "Describe how CUDA warps schedule instructions, handle branch divergence, and coalesce global memory accesses.",
    "Explain how LSM-trees handle writes, memtables, SSTable compaction, and bloom filters to trade read amplification for write throughput.",
    "Compare MESI and MOESI cache coherence protocols across a 4-core system with a step-by-step read/write trace on a shared cache line.",
    "Describe how HTTP/2 multiplexing, HPACK header compression, and stream flow control eliminate HTTP/1.1 head-of-line blocking at the application layer.",
    "Explain how dynamic linkers resolve symbols via the PLT and GOT on x86-64 Linux, including lazy binding vs RELRO.",
    "Walk through how PostgreSQL MVCC tracks tuple visibility with xmin, xmax, snapshots, and VACUUM freeze.",
    "Describe how FlashAttention tiles Q, K, and V in SRAM and maintains online softmax statistics to avoid materializing the N-by-N attention matrix.",
]

# Shared long prefix (>300 tokens) for cold-vs-warm prefix-cache invariance tests
LONG_SHARED_PREFIX: str = (
    "You are reviewing a systems specification for a distributed key-value storage engine. "
    "The cluster consists of three consensus groups partitioned by consistent hashing over 256 virtual shards. "
    "Each shard replicates writes through a five-node Raft group with leader leases disabled so every linearizable "
    "read executes a ReadIndex round trip before serving from the local state machine. "
    "Storage nodes persist mutations to a write-ahead log on NVMe with fdatasync batched every 2 milliseconds, "
    "followed by insertion into an in-memory skip-list memtable capped at 64 MiB. "
    "When a memtable fills, background workers flush it into level-0 sorted string tables compressed with Zstandard "
    "level 3 and indexed by 10-bit-per-key bloom filters. "
    "Leveled compaction merges overlapping key ranges from level 0 through level 4 with a 10x size ratio per level, "
    "rate-limited to 200 MiB/s to bound tail read latency during burst traffic. "
    "Clients authenticate with mutual TLS certificates rotated every 24 hours and attach idempotency tokens to every "
    "mutating RPC so retries across leader elections do not duplicate side effects. "
    "Metrics are exported over OpenTelemetry every 10 seconds, tracking p50, p95, and p99 commit latency, "
    "compaction debt, pending Raft log bytes, and per-shard disk utilization. "
    "Keep your answer concise and factual.\n\nQuestion: "
)

PREFIX_SUFFIX_A = "List two failure modes if leader leases were enabled without clock skew bounds."
PREFIX_SUFFIX_B = "Explain why leveled compaction uses a 200 MiB/s rate limit in this design."

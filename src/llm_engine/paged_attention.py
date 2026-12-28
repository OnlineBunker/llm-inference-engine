"""Phase 3 scaffold: PagedAttention & continuous (iteration-level) batching.

Why does this module exist?
---------------------------
Phase 2 makes *one* user fast. Serving *many* concurrent users with naive
contiguous KV buffers runs into two severe bottlenecks:

1. **Internal & external fragmentation:** Because output length is unknown in
   advance, pre-allocating ``max_seq_len`` contiguous slots per request wastes
   60%–80% of KV memory on unused padding.
2. **Static batching bubbles:** When a short request finishes in 15 tokens inside
   a batch containing a 200-token request, its slot sits idle for 185 steps.

Borrowing directly from operating-system **virtual memory paging**,
PagedAttention slices the global KV pool into fixed **16-token physical blocks**.
Each request owns a lightweight ``BlockTable`` mapping logical block indices to
scattered physical blocks allocated on demand. A **ContinuousBatchingScheduler**
evicts finished requests and admits waiting ones on *every single iteration*.

Gate (Phase 3):
    Concurrent variable-length outputs match single-request execution, near-zero
    KV memory waste (< 16 wasted tokens per active request), and higher
    ``req/sec`` throughput than static batching logged in ``BENCHMARKS.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from llm_engine.config import ModelConfig

DEFAULT_BLOCK_SIZE = 16
_GATE_MSG = "Phase 3 — gated behind Milestone 2 verification."


@dataclass
class BlockTable:
    """Logical-to-physical mapping of fixed-size KV blocks for one request."""

    request_id: int
    block_indices: list[int] = field(default_factory=list)
    num_tokens: int = 0


class KVBlockPool:
    """Global free-list allocator managing fixed-size physical KV blocks."""

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int = DEFAULT_BLOCK_SIZE,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cpu",
    ) -> None:
        self.config = config
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.dtype = dtype
        self.device = torch.device(device)
        raise NotImplementedError(_GATE_MSG)

    def allocate(self, count: int) -> list[int]:
        """Pop ``count`` free physical block IDs from the allocator pool."""
        raise NotImplementedError(_GATE_MSG)

    def free(self, block_indices: list[int]) -> None:
        """Immediately return finished request blocks to the free list."""
        raise NotImplementedError(_GATE_MSG)


class ContinuousBatchingScheduler:
    """Iteration-level scheduler admitting new requests and evicting done ones."""

    def __init__(self, max_batch_size: int, block_pool: KVBlockPool) -> None:
        self.max_batch_size = max_batch_size
        self.block_pool = block_pool
        raise NotImplementedError(_GATE_MSG)

    def enqueue(self, prompt_ids: list[int], max_new_tokens: int) -> int:
        """Register a new request in the waiting queue and return its ID."""
        raise NotImplementedError(_GATE_MSG)

    def step(self) -> list[tuple[int, int]]:
        """Advance active requests by one decode step, returning ``(req_id, tok_id)``."""
        raise NotImplementedError(_GATE_MSG)

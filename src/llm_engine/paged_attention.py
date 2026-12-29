"""Phase 3: PagedAttention block pool & continuous (iteration-level) batching.

Why does this module exist?
---------------------------
Phase 2 makes *one* user fast. Serving *many* concurrent users with naive
contiguous KV buffers hits two severe bottlenecks:

1. **Memory fragmentation:** Because output length is unknown in advance,
   reserving a contiguous ``max_seq_len`` buffer per request wastes 60%–80% of
   KV memory on unused padding slots.
2. **Static batching bubbles:** When a short request finishes in 5 tokens inside
   a batch containing a 32-token request, its slot sits occupied for 27 wasted
   decode iterations while waiting requests sit idle in the queue.

Borrowing directly from operating-system **virtual memory paging**, this module
slices the global KV cache into fixed **16-token physical blocks**. Each request
owns a lightweight ``BlockTable`` mapping logical positions to scattered physical
blocks allocated strictly on demand. ``ContinuousBatchingScheduler`` evicts
finished requests, immediately frees their blocks, and admits waiting requests
on *every single iteration*.

Gate (Phase 3):
    Concurrent variable-length outputs match single-request execution token for
    token, near-zero KV memory waste (< 16 wasted tokens per active request,
    0 leaked blocks), and measured ``req/sec`` throughput gain over static
    batching logged in ``BENCHMARKS.md``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import TYPE_CHECKING

import torch

from llm_engine.config import ModelConfig
from llm_engine.kv_cache import sample_next_token

if TYPE_CHECKING:
    from llm_engine.model import Qwen2Model

DEFAULT_BLOCK_SIZE = 16


@dataclass
class BlockTable:
    """Logical-to-physical mapping of fixed-size KV blocks for one request."""

    request_id: int
    block_indices: list[int] = field(default_factory=list)
    num_tokens: int = 0

    @property
    def num_blocks(self) -> int:
        return len(self.block_indices)

    def wasted_slots(self, block_size: int = DEFAULT_BLOCK_SIZE) -> int:
        """Return unused token slots inside this request's final partial block."""
        return len(self.block_indices) * block_size - self.num_tokens


@dataclass(frozen=True)
class PagedRequestSlice:
    """Metadata describing one request's packed slice inside ``forward_paged``."""

    request_id: int
    block_table: BlockTable
    token_offset: int
    query_len: int
    start_pos: int


@dataclass(frozen=True)
class PagedAttentionContext:
    """Batch context passed through ``DecoderLayer.forward_paged``."""

    block_pool: "KVBlockPool"
    requests: tuple[PagedRequestSlice, ...]


@dataclass
class RequestState:
    """Lifecycle state for a single inference request managed by the scheduler."""

    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    eos_token_id: int | None = None
    generated_ids: list[int] = field(default_factory=list)
    block_table: BlockTable | None = None
    prefilled: bool = False
    finished: bool = False

    @property
    def output_ids(self) -> list[int]:
        return self.prompt_ids + self.generated_ids


@dataclass(frozen=True)
class ServingStats:
    """Measured serving latency, throughput, and KV-cache waste metrics."""

    mode: str
    num_requests: int
    total_iterations: int
    total_generated_tokens: int
    wall_time_s: float
    requests_per_sec: float
    tokens_per_sec: float
    peak_used_blocks: int
    peak_kv_bytes: int
    max_wasted_slots_per_req: int
    avg_waste_pct: float
    avg_active_batch_size: float


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b if a > 0 else 0


class KVBlockPool:
    """Global O(1) free-list allocator managing fixed-size physical KV blocks.

    Physical layout per layer::

        [num_blocks, num_key_value_heads, block_size, head_dim]
    """

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int = DEFAULT_BLOCK_SIZE,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}.")

        self.config = config
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        pool_shape = (num_blocks, self.num_kv_heads, block_size, self.head_dim)
        self.k_pool: list[torch.Tensor] = [
            torch.empty(pool_shape, dtype=dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_pool: list[torch.Tensor] = [
            torch.empty(pool_shape, dtype=dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self._free_blocks: deque[int] = deque(range(num_blocks))
        self._allocated: set[int] = set()
        self.peak_used_blocks: int = 0
        self._element_size: int = self.k_pool[0].element_size()

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_used_blocks(self) -> int:
        return len(self._allocated)

    @property
    def bytes_per_block(self) -> int:
        """Total K+V bytes across all layers for a single physical block."""
        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.block_size
            * self.head_dim
            * self._element_size
        )

    @property
    def total_memory_bytes(self) -> int:
        return self.num_blocks * self.bytes_per_block

    @property
    def used_memory_bytes(self) -> int:
        return self.num_used_blocks * self.bytes_per_block

    @property
    def peak_memory_bytes(self) -> int:
        return self.peak_used_blocks * self.bytes_per_block

    def allocate(self, count: int) -> list[int]:
        """Pop ``count`` free physical block IDs from the allocator pool."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}.")
        if count > len(self._free_blocks):
            raise MemoryError(
                f"KVBlockPool OOM: requested {count} blocks, "
                f"only {len(self._free_blocks)} free out of {self.num_blocks}."
            )
        allocated = [self._free_blocks.popleft() for _ in range(count)]
        self._allocated.update(allocated)
        if len(self._allocated) > self.peak_used_blocks:
            self.peak_used_blocks = len(self._allocated)
        return allocated

    def free(self, block_indices: list[int]) -> None:
        """Immediately return physical block IDs to the free list with leak checks."""
        for idx in block_indices:
            if not (0 <= idx < self.num_blocks):
                raise ValueError(f"Invalid block index {idx} (valid: 0..{self.num_blocks - 1}).")
            if idx not in self._allocated:
                raise ValueError(f"Double-free or unallocated block index: {idx}.")
        for idx in block_indices:
            self._allocated.remove(idx)
            self._free_blocks.append(idx)

    def ensure_capacity(self, block_table: BlockTable, target_num_tokens: int) -> list[int]:
        """Allocate just enough new physical blocks to hold ``target_num_tokens``."""
        if target_num_tokens < 0:
            raise ValueError(f"target_num_tokens must be non-negative, got {target_num_tokens}.")
        needed_blocks = _ceil_div(target_num_tokens, self.block_size)
        deficit = needed_blocks - len(block_table.block_indices)
        if deficit <= 0:
            return []
        new_blocks = self.allocate(deficit)
        block_table.block_indices.extend(new_blocks)
        return new_blocks

    def write_tokens(
        self,
        layer_idx: int,
        block_table: BlockTable,
        start_pos: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> None:
        """Scatter ``[H_kv, S, D]`` K/V tokens into non-contiguous physical blocks."""
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(
                f"layer_idx out of range: expected [0, {self.num_layers - 1}], got {layer_idx}."
            )
        if k_new.shape != v_new.shape or k_new.ndim != 3:
            raise ValueError(
                f"Expected matching 3D [H_kv, S, D] tensors, got {tuple(k_new.shape)} and {tuple(v_new.shape)}."
            )
        seq_len = k_new.shape[1]
        if start_pos < 0:
            raise ValueError(f"start_pos must be non-negative, got {start_pos}.")
        capacity = len(block_table.block_indices) * self.block_size
        if start_pos + seq_len > capacity:
            raise ValueError(
                f"BlockTable overflow for req {block_table.request_id}: "
                f"start_pos={start_pos} + seq_len={seq_len} > capacity={capacity}."
            )

        layer_k = self.k_pool[layer_idx]
        layer_v = self.v_pool[layer_idx]

        # Fast path for single-token decode steps (the common hot loop).
        if seq_len == 1:
            phys_block = block_table.block_indices[start_pos // self.block_size]
            slot = start_pos % self.block_size
            layer_k[phys_block, :, slot, :] = k_new[:, 0, :]
            layer_v[phys_block, :, slot, :] = v_new[:, 0, :]
            return

        written = 0
        while written < seq_len:
            pos = start_pos + written
            logical_block = pos // self.block_size
            slot = pos % self.block_size
            chunk = min(self.block_size - slot, seq_len - written)
            phys_block = block_table.block_indices[logical_block]
            layer_k[phys_block, :, slot : slot + chunk, :] = k_new[:, written : written + chunk, :]
            layer_v[phys_block, :, slot : slot + chunk, :] = v_new[:, written : written + chunk, :]
            written += chunk

    def read_prefix(
        self,
        layer_idx: int,
        block_table: BlockTable,
        total_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather scattered physical KV blocks into ``[1, H_kv, total_tokens, D]``."""
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(
                f"layer_idx out of range: expected [0, {self.num_layers - 1}], got {layer_idx}."
            )
        if total_tokens <= 0:
            raise ValueError(f"total_tokens must be positive, got {total_tokens}.")
        num_needed = _ceil_div(total_tokens, self.block_size)
        if num_needed > len(block_table.block_indices):
            raise ValueError(
                f"BlockTable underflow for req {block_table.request_id}: "
                f"need {num_needed} blocks, have {len(block_table.block_indices)}."
            )

        phys_ids = block_table.block_indices[:num_needed]
        # Gather -> [num_needed, H_kv, block_size, D] -> [1, H_kv, num_needed * block_size, D]
        k_gathered = (
            self.k_pool[layer_idx][phys_ids]
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, num_needed * self.block_size, self.head_dim)
        )
        v_gathered = (
            self.v_pool[layer_idx][phys_ids]
            .permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, num_needed * self.block_size, self.head_dim)
        )
        return k_gathered[:, :, :total_tokens, :], v_gathered[:, :, :total_tokens, :]


class ContinuousBatchingScheduler:
    """Iteration-level scheduler admitting waiting requests and evicting finished ones."""

    def __init__(
        self,
        model: Qwen2Model,
        block_pool: KVBlockPool,
        max_batch_size: int,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}.")
        self.model = model
        self.block_pool = block_pool
        self.max_batch_size = max_batch_size
        self.device = block_pool.device

        self.waiting_queue: deque[RequestState] = deque()
        self.active_requests: list[RequestState] = []
        self.completed_requests: dict[int, RequestState] = {}
        self._next_req_id: int = 0

        self.total_iterations: int = 0
        self.total_generated_tokens: int = 0
        self.max_wasted_slots_per_req: int = 0
        self._sum_waste_pct: float = 0.0
        self._sum_active_batch: int = 0

    def enqueue(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
    ) -> int:
        """Register a new request in the waiting queue and return its ID."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty.")
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}.")
        req_id = self._next_req_id
        self._next_req_id += 1
        self.waiting_queue.append(
            RequestState(
                request_id=req_id,
                prompt_ids=list(prompt_ids),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_token_id,
            )
        )
        return req_id

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting_queue or self.active_requests)

    def _admit_waiting(self) -> None:
        block_size = self.block_pool.block_size
        while len(self.active_requests) < self.max_batch_size and self.waiting_queue:
            req = self.waiting_queue[0]
            needed_blocks = _ceil_div(len(req.prompt_ids), block_size)
            if self.block_pool.num_free_blocks < needed_blocks:
                break
            self.waiting_queue.popleft()
            req.block_table = BlockTable(request_id=req.request_id)
            self.block_pool.ensure_capacity(req.block_table, len(req.prompt_ids))
            self.active_requests.append(req)

    def _preempt_last_active(self) -> None:
        """Reclaim blocks from the newest active request and requeue it for recompute."""
        victim = self.active_requests.pop()
        if victim.block_table is not None:
            if victim.block_table.block_indices:
                self.block_pool.free(victim.block_table.block_indices)
            victim.block_table = None
        if victim.generated_ids:
            victim.prompt_ids = victim.prompt_ids + victim.generated_ids
            victim.max_new_tokens -= len(victim.generated_ids)
            victim.generated_ids = []
        victim.prefilled = False
        self.waiting_queue.appendleft(victim)

    @torch.inference_mode()
    def step(self) -> list[tuple[int, int]]:
        """Advance all active requests by one iteration, returning ``(req_id, tok_id)``."""
        self._admit_waiting()
        if not self.active_requests:
            return []

        block_size = self.block_pool.block_size
        i = 0
        while i < len(self.active_requests):
            req = self.active_requests[i]
            assert req.block_table is not None
            if req.prefilled:
                needed_total = req.block_table.num_tokens + 1
                if needed_total > req.block_table.num_blocks * block_size:
                    while self.block_pool.num_free_blocks == 0:
                        if len(self.active_requests) <= 1:
                            raise MemoryError(
                                f"Single request {req.request_id} exceeded KVBlockPool capacity "
                                f"({self.block_pool.num_blocks} blocks)."
                            )
                        self._preempt_last_active()
                        if i >= len(self.active_requests):
                            break
                    if i >= len(self.active_requests):
                        break
                    req = self.active_requests[i]
                    assert req.block_table is not None
                    self.block_pool.ensure_capacity(req.block_table, req.block_table.num_tokens + 1)
            i += 1

        if not self.active_requests:
            return []

        flat_tokens: list[int] = []
        flat_positions: list[int] = []
        slices: list[PagedRequestSlice] = []

        for req in self.active_requests:
            assert req.block_table is not None
            offset = len(flat_tokens)
            if not req.prefilled:
                q_tokens = req.prompt_ids
                start_pos = 0
            else:
                q_tokens = [req.generated_ids[-1]]
                start_pos = req.block_table.num_tokens
            flat_tokens.extend(q_tokens)
            flat_positions.extend(range(start_pos, start_pos + len(q_tokens)))
            slices.append(
                PagedRequestSlice(
                    request_id=req.request_id,
                    block_table=req.block_table,
                    token_offset=offset,
                    query_len=len(q_tokens),
                    start_pos=start_pos,
                )
            )

        input_ids = torch.tensor([flat_tokens], dtype=torch.long, device=self.device)
        position_ids = torch.tensor([flat_positions], dtype=torch.long, device=self.device)
        paged_ctx = PagedAttentionContext(block_pool=self.block_pool, requests=tuple(slices))

        logits = self.model.forward_paged(input_ids, position_ids, paged_ctx)

        self.total_iterations += 1
        self._sum_active_batch += len(self.active_requests)

        emitted: list[tuple[int, int]] = []
        active_tokens_sum = 0
        allocated_slots_sum = 0
        still_active: list[RequestState] = []

        for idx, (req, sl) in enumerate(zip(self.active_requests, slices)):
            assert req.block_table is not None
            req.block_table.num_tokens += sl.query_len
            req.prefilled = True

            next_tok_tensor = sample_next_token(
                logits[idx : idx + 1],
                temperature=req.temperature,
                top_p=req.top_p,
            )
            tok_id = int(next_tok_tensor.item())
            req.generated_ids.append(tok_id)
            self.total_generated_tokens += 1
            emitted.append((req.request_id, tok_id))

            wasted = req.block_table.wasted_slots(block_size)
            if wasted > self.max_wasted_slots_per_req:
                self.max_wasted_slots_per_req = wasted
            active_tokens_sum += req.block_table.num_tokens
            allocated_slots_sum += req.block_table.num_blocks * block_size

            hit_eos = req.eos_token_id is not None and tok_id == req.eos_token_id
            if len(req.generated_ids) >= req.max_new_tokens or hit_eos:
                req.finished = True
                self.block_pool.free(req.block_table.block_indices)
                req.block_table.block_indices = []
                self.completed_requests[req.request_id] = req
            else:
                still_active.append(req)

        if allocated_slots_sum > 0:
            self._sum_waste_pct += (
                (allocated_slots_sum - active_tokens_sum) / allocated_slots_sum
            ) * 100.0

        self.active_requests = still_active
        return emitted

    def run_all(self) -> tuple[dict[int, list[int]], ServingStats]:
        """Drain all queued and active requests and return outputs + serving metrics."""
        t0 = time.perf_counter()
        while self.has_unfinished_requests():
            self.step()
        wall_time_s = time.perf_counter() - t0

        outputs = {
            rid: req.output_ids for rid, req in sorted(self.completed_requests.items())
        }
        num_reqs = len(outputs)
        avg_waste = (
            self._sum_waste_pct / self.total_iterations if self.total_iterations > 0 else 0.0
        )
        avg_batch = (
            self._sum_active_batch / self.total_iterations if self.total_iterations > 0 else 0.0
        )
        stats = ServingStats(
            mode="continuous_paged",
            num_requests=num_reqs,
            total_iterations=self.total_iterations,
            total_generated_tokens=self.total_generated_tokens,
            wall_time_s=wall_time_s,
            requests_per_sec=num_reqs / wall_time_s if wall_time_s > 0 else 0.0,
            tokens_per_sec=self.total_generated_tokens / wall_time_s if wall_time_s > 0 else 0.0,
            peak_used_blocks=self.block_pool.peak_used_blocks,
            peak_kv_bytes=self.block_pool.peak_memory_bytes,
            max_wasted_slots_per_req=self.max_wasted_slots_per_req,
            avg_waste_pct=avg_waste,
            avg_active_batch_size=avg_batch,
        )
        return outputs, stats


@torch.inference_mode()
def run_static_batching(
    model: Qwen2Model,
    requests: list[tuple[list[int], int]],
    max_batch_size: int,
    max_seq_len_reservation: int,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> tuple[dict[int, list[int]], ServingStats]:
    """Fair lockstep static-batching baseline for throughput & KV-waste comparison.

    Static batching groups requests into fixed chunks of ``max_batch_size`` and
    keeps every slot reserved until the *longest* request in the chunk finishes
    (no mid-batch eviction or admission). Memory accounting reflects contiguous
    ``max_seq_len_reservation`` pre-allocation per slot.
    """
    if max_batch_size <= 0:
        raise ValueError(f"max_batch_size must be positive, got {max_batch_size}.")
    if not requests:
        raise ValueError("requests must be non-empty.")

    for req_id, (prompt_ids, max_new) in enumerate(requests):
        if len(prompt_ids) + max_new > max_seq_len_reservation:
            raise ValueError(
                f"Request {req_id} length {len(prompt_ids) + max_new} exceeds "
                f"max_seq_len_reservation={max_seq_len_reservation}."
            )

    cfg = model.config
    dev = torch.device(device)
    elem_size = torch.empty((), dtype=dtype).element_size()
    bytes_per_slot = (
        max_seq_len_reservation
        * 2
        * cfg.num_hidden_layers
        * cfg.num_key_value_heads
        * cfg.head_dim
        * elem_size
    )

    outputs: dict[int, list[int]] = {}
    total_iterations = 0
    total_real_tokens = 0
    peak_static_bytes = 0
    max_wasted_slots = 0
    sum_waste_pct = 0.0
    sum_batch_size = 0

    t0 = time.perf_counter()
    for chunk_start in range(0, len(requests), max_batch_size):
        chunk = requests[chunk_start : chunk_start + max_batch_size]
        chunk_size = len(chunk)
        chunk_max_gen = max(max_new for _, max_new in chunk)
        chunk_reserved_bytes = chunk_size * bytes_per_slot
        peak_static_bytes = max(peak_static_bytes, chunk_reserved_bytes)

        blocks_needed = sum(
            _ceil_div(len(prompt_ids) + chunk_max_gen, DEFAULT_BLOCK_SIZE)
            for prompt_ids, _ in chunk
        )
        scratch_pool = KVBlockPool(
            cfg,
            num_blocks=blocks_needed,
            block_size=DEFAULT_BLOCK_SIZE,
            dtype=dtype,
            device=dev,
        )

        states: list[RequestState] = []
        for local_idx, (prompt_ids, max_new) in enumerate(chunk):
            req_id = chunk_start + local_idx
            table = BlockTable(request_id=req_id)
            scratch_pool.ensure_capacity(table, len(prompt_ids) + chunk_max_gen)
            states.append(
                RequestState(
                    request_id=req_id,
                    prompt_ids=list(prompt_ids),
                    max_new_tokens=max_new,
                    block_table=table,
                )
            )

        # Lockstep execution: all requests stay in the batch until chunk_max_gen completes.
        for step_idx in range(chunk_max_gen):
            flat_tokens: list[int] = []
            flat_positions: list[int] = []
            slices: list[PagedRequestSlice] = []
            for st in states:
                assert st.block_table is not None
                offset = len(flat_tokens)
                if not st.prefilled:
                    q_tokens = st.prompt_ids
                    start_pos = 0
                else:
                    q_tokens = [st.generated_ids[-1]]
                    start_pos = st.block_table.num_tokens
                flat_tokens.extend(q_tokens)
                flat_positions.extend(range(start_pos, start_pos + len(q_tokens)))
                slices.append(
                    PagedRequestSlice(
                        request_id=st.request_id,
                        block_table=st.block_table,
                        token_offset=offset,
                        query_len=len(q_tokens),
                        start_pos=start_pos,
                    )
                )

            input_ids = torch.tensor([flat_tokens], dtype=torch.long, device=dev)
            position_ids = torch.tensor([flat_positions], dtype=torch.long, device=dev)
            ctx = PagedAttentionContext(block_pool=scratch_pool, requests=tuple(slices))
            logits = model.forward_paged(input_ids, position_ids, ctx)

            total_iterations += 1
            sum_batch_size += chunk_size
            useful_tokens = 0

            for idx, (st, sl) in enumerate(zip(states, slices)):
                assert st.block_table is not None
                st.block_table.num_tokens += sl.query_len
                st.prefilled = True
                next_tok = int(sample_next_token(logits[idx : idx + 1], temperature=0.0).item())
                st.generated_ids.append(next_tok)

                effective_tokens = len(st.prompt_ids) + min(step_idx + 1, st.max_new_tokens)
                useful_tokens += effective_tokens
                wasted_here = max_seq_len_reservation - effective_tokens
                if wasted_here > max_wasted_slots:
                    max_wasted_slots = wasted_here

            reserved_slots = chunk_size * max_seq_len_reservation
            sum_waste_pct += ((reserved_slots - useful_tokens) / reserved_slots) * 100.0

        for st in states:
            trimmed_gen = st.generated_ids[: st.max_new_tokens]
            total_real_tokens += len(trimmed_gen)
            outputs[st.request_id] = st.prompt_ids + trimmed_gen
            assert st.block_table is not None
            scratch_pool.free(st.block_table.block_indices)

    wall_time_s = time.perf_counter() - t0
    num_reqs = len(requests)
    stats = ServingStats(
        mode="static_contiguous",
        num_requests=num_reqs,
        total_iterations=total_iterations,
        total_generated_tokens=total_real_tokens,
        wall_time_s=wall_time_s,
        requests_per_sec=num_reqs / wall_time_s if wall_time_s > 0 else 0.0,
        tokens_per_sec=total_real_tokens / wall_time_s if wall_time_s > 0 else 0.0,
        peak_used_blocks=_ceil_div(peak_static_bytes, (
            2
            * cfg.num_hidden_layers
            * cfg.num_key_value_heads
            * DEFAULT_BLOCK_SIZE
            * cfg.head_dim
            * elem_size
        )),
        peak_kv_bytes=peak_static_bytes,
        max_wasted_slots_per_req=max_wasted_slots,
        avg_waste_pct=sum_waste_pct / total_iterations if total_iterations > 0 else 0.0,
        avg_active_batch_size=sum_batch_size / total_iterations if total_iterations > 0 else 0.0,
    )
    return outputs, stats

"""This file contains the mLSTM cell implementation for inference.

It is designed to deal with variable-length sequences and also supports state caching for efficient autoregressive decoding.
"""

from dataclasses import dataclass, field

import torch
from torch import nn

from nanovllm.layers.activation import SoftCap
from nanovllm.layers.interface import Cache, CacheState
from nanovllm.layers.linear import divide
from nanovllm.layers.normalization import MultiHeadLayerNorm
from nanovllm.layers.utils import batch_to_seqs, seqs_to_batch

try:
    from mlstm_kernels.torch.backend_module import (
        mLSTMBackend,
        mLSTMBackendConfig,
    )
except ImportError:
    raise ImportError("Please install mlstm_kernels package to use mLSTM block.")


@dataclass
class mLSTMCellConfig:
    hidden_size: int
    """Embedding dimension of the model."""
    num_heads: int
    """Number of heads."""
    use_post_mlstm_mh_norm: bool = True
    """Whether to use multi-head layer normalization after the mLSTM cell."""
    use_bias: bool = False
    """Whether to use bias in linear layers."""
    norm_eps: float = 1e-6
    """Epsilon value for numerical stability in the normalization layers."""

    head_size_v: int = 256
    """Head dimension size of the value tensor."""
    head_size_qk: int | None = None
    """Head dimension size of the query and key tensors."""

    gate_soft_cap: float = 15.0
    """Soft cap value for the gates."""

    mlstm_backend: mLSTMBackendConfig = field(default_factory=mLSTMBackendConfig)
    """Configuration of the mLSTM backend."""


@dataclass
class mLSTMCacheState(CacheState):
    # cache_len will track the total number of tokens (or the sequence length) processed so far,
    # which is needed to determine the correct positions for new key and value tensors in the cache.
    cache_len: torch.Tensor = field(
        default_factory=lambda: torch.tensor([], dtype=torch.int64)
    )  # shape: (num_cache_blocks,)

    def initialize(self, num_cache_blocks: int) -> None:
        self.cache_len = torch.zeros(
            (num_cache_blocks,), dtype=torch.int64, device="cpu"
        )

    def reset(self, cache_block_idx: int | None = None) -> None:
        if cache_block_idx is not None:
            self.cache_len[cache_block_idx] = 0
        else:
            self.cache_len.zero_()


def update_mlstm_cache_state(
    state: mLSTMCacheState,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    cache_block_table: torch.Tensor,
) -> mLSTMCacheState:
    cache_len_new = (
        state.cache_len[cache_block_table]
        + (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).cpu()
    )  # Update cache lengths
    return mLSTMCacheState(cache_len=cache_len_new)


class mLSTMCache(Cache[mLSTMCacheState]):
    def __init__(
        self,
        num_heads: int,
        head_size_qk: int,
        head_size_v: int,
        state_dtype: torch.dtype | None = torch.float32,
        c_cache: torch.Tensor
        | None = None,  # shape: (num_memory_state_slots, num_heads, head_size_qk, head_size_v)
        n_cache: torch.Tensor
        | None = None,  # shape: (num_memory_state_slots, num_heads, head_size_qk)
        m_cache: torch.Tensor
        | None = None,  # shape: (num_memory_state_slots, num_heads, 1)
        num_cache_blocks: int | None = None,
    ) -> None:

        self.state_dtype = state_dtype
        self.num_heads = num_heads
        self.head_size_qk = head_size_qk
        self.head_size_v = head_size_v

        self.num_cache_blocks = num_cache_blocks

        self._cache_state = mLSTMCacheState()

        if c_cache is not None and n_cache is not None and m_cache is not None:
            assert c_cache.shape[1:] == (num_heads, head_size_qk, head_size_v)
            assert n_cache.shape[1:] == (num_heads, head_size_qk)
            assert m_cache.shape[1:] == (num_heads, 1)

            self.c_cache = c_cache
            self.n_cache = n_cache
            self.m_cache = m_cache

            self.num_cache_blocks = c_cache.shape[0]
            assert n_cache.shape[0] == self.num_cache_blocks
            assert m_cache.shape[0] == self.num_cache_blocks

            self._cache_state.initialize(num_cache_blocks=self.num_cache_blocks)

    @classmethod
    def tensor_names(cls) -> list[str]:
        return ["c_cache", "n_cache", "m_cache"]

    def tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "c_cache": (self.num_heads, self.head_size_qk, self.head_size_v),
            "n_cache": (self.num_heads, self.head_size_qk),
            "m_cache": (self.num_heads, 1),
        }

    def reset(self, cache_block_idx: int | None = None) -> None:
        """Reset the cache. If cache_block_idx is provided, only reset the specified cache block index."""
        if cache_block_idx is not None:
            self.c_cache[cache_block_idx].zero_()
            self.n_cache[cache_block_idx].zero_()
            self.m_cache[cache_block_idx].zero_()
        else:
            self.c_cache.zero_()
            self.n_cache.zero_()
            self.m_cache.zero_()
        self._cache_state.reset(cache_block_idx)

    # def initialize_cache(
    #     self, c_cache: torch.Tensor, n_cache: torch.Tensor, m_cache: torch.Tensor
    # ) -> None:
    #     self.c_cache = c_cache
    #     self.n_cache = n_cache
    #     self.m_cache = m_cache
    #     self._cache_state.initialize(num_cache_blocks=c_cache.shape[0])
    #     self.num_cache_blocks = c_cache.shape[0]

    def allocate_cache(
        self,
        num_cache_blocks: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        # The configured inference state dtype takes precedence over the provided dtype,
        # because the mLSTM kernels require a specific dtype for the states to work correctly.
        if self.state_dtype is not None:
            dtype = self.state_dtype
        # We need to fill the cache with zeros when allocating, because the mLSTM kernels will read from the cache before writing to it,
        # and we want to make sure the initial states are zeros.
        self.c_cache = torch.zeros(
            (num_cache_blocks, self.num_heads, self.head_size_qk, self.head_size_v),
            dtype=dtype,
            device=device,
        )
        self.n_cache = torch.zeros(
            (num_cache_blocks, self.num_heads, self.head_size_qk),
            dtype=dtype,
            device=device,
        )
        self.m_cache = torch.zeros(
            (num_cache_blocks, self.num_heads, 1),
            dtype=dtype,
            device=device,
        )
        self._cache_state.initialize(num_cache_blocks=num_cache_blocks)
        self.num_cache_blocks = num_cache_blocks

        return {
            cache_tensor_name: getattr(self, cache_tensor_name)
            for cache_tensor_name in self.tensor_names()
        }

    def load_cache_(
        self,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        cache_block_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load the relevant cache blocks for the current batch of sequences based on the cumulative sequence lengths and the cache block table.
        Args:
            cu_seqlens_q: cumulative sequence lengths for the queries (ndim=1), len = batch_size + 1 (first element is 0).
            cu_seqlens_k: cumulative sequence lengths for the keys/values (ndim=1), len = batch_size + 1 (first element is 0).
            cache_block_table: table of cache blocks for each sequence in the batch. If None, we assume direct mapping from sequence index to cache block index.

        Returns:
            c_state: (num_seqs, num_heads, head_size_qk, head_size_v)
            n_state: (num_seqs, num_heads, head_size_qk)
            m_state: (num_seqs, num_heads, 1)
        """

        if not self.is_cache_allocated_or_initialized:
            raise ValueError("Cache is not allocated.")

        if cache_block_table is None:
            # If no cache block table is provided, we assume direct mapping from sequence index to cache block index.
            cache_block_table = torch.arange(
                cu_seqlens_q.shape[0] - 1, device=cu_seqlens_q.device
            )  # shape: (num_seqs,)

        # (num_seqs, num_heads, head_size_qk, head_size_v)
        c_state = self.c_cache[cache_block_table]
        # (num_seqs, num_heads, head_size_qk)
        n_state = self.n_cache[cache_block_table]
        m_state = self.m_cache[cache_block_table]  # (num_seqs, num_heads, 1)
        return c_state, n_state, m_state

    def update_cache(
        self,
        c_state: torch.Tensor,
        n_state: torch.Tensor,
        m_state: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        cache_block_table: torch.Tensor | None = None,
    ) -> None:
        """Update the cache with the new states for the current batch of sequences based on the cumulative sequence lengths and the cache block table.
        Args:
            c_state: (num_seqs, num_heads, head_size_qk, head_size_v)
            n_state: (num_seqs, num_heads, head_size_qk)
            m_state: (num_seqs, num_heads, 1)
            cu_seqlens_q: cumulative sequence lengths for the queries (ndim=1), len = batch_size + 1 (first element is 0).
            cu_seqlens_k: cumulative sequence lengths for the keys/values (ndim=1), len = batch_size + 1 (first element is 0).
            cache_block_table: table of cache blocks for each sequence in the batch. If None, we assume direct mapping from sequence index to cache block index.
            cache_state_new: new cache state to be set after updating the cache.
        """
        if not self.is_cache_allocated_or_initialized:
            raise ValueError("Cache is not allocated.")

        if cache_block_table is None:
            # If no cache block table is provided, we assume direct mapping from sequence index to cache block index.
            cache_block_table = torch.arange(
                cu_seqlens_q.shape[0] - 1, device="cpu"
            )  # shape: (num_seqs,)
            # If no cache_block_table is provided, we are in testing mode: We update the state in the forward pass.
            self._cache_state = update_mlstm_cache_state(
                self._cache_state,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                cache_block_table=cache_block_table,
            )

        self.c_cache[cache_block_table] = c_state
        self.n_cache[cache_block_table] = n_state
        self.m_cache[cache_block_table] = m_state


class mLSTMCell(nn.Module):
    """
    mLSTM cell implementation for inference.

    Handles variable-length sequences and state loading/saving for autoregressive decoding.
    """

    def __init__(
        self,
        config: mLSTMCellConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()
        self.num_heads_total = config.num_heads
        self.num_heads = (
            divide(self.num_heads_total, tp_size)
            if tp_size is not None
            else self.num_heads_total
        )
        self.config = config
        self.ifgate_soft_cap = SoftCap(config.gate_soft_cap)
        self.mlstm_backend = mLSTMBackend(config.mlstm_backend)
        self.norm_multihead: MultiHeadLayerNorm | None = None
        if config.use_post_mlstm_mh_norm:
            self.norm_multihead = MultiHeadLayerNorm(
                num_heads=self.num_heads_total,
                head_size=config.head_size_v,
                eps=config.norm_eps,
                tp_rank=tp_rank,
                tp_size=tp_size,
            )

        self.cache = mLSTMCache(
            num_heads=self.num_heads,
            head_size_v=config.head_size_v,
            head_size_qk=config.head_size_qk or config.head_size_v,
            state_dtype=getattr(torch, config.mlstm_backend.inference_state_dtype),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        i: torch.Tensor,
        f: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cache_block_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor]:
        """Forward pass of the mLSTM cell.

        cache_block_table (num_seqs,) is a mapping, that maps each sequence in the batch to a slot in the mLSTM state cache.
        Assumes that the states are organized in the cache as (num_memory_state_slots, **memory_state_shape).

        total_toks is the total number of tokens is the batch, i.e. total_toks = sum of sequence lengths in the batch.
        num_seqs is the number of sequences in the batch.

        Args:
            q: (total_toks, num_heads, head_size_qk)
            k: (total_toks, num_heads, head_size_qk)
            v: (total_toks, num_heads, head_size_v)
            i: (total_toks, num_heads) input gate pre-activation
            f: (total_toks, num_heads) forget gate pre-activation
            positions: (total_toks,) position indices of the input tokens.
            cu_seqlens: (num_seqs + 1,) cumulative sequence lengths for the batch.
            max_seqlen: int, maximum sequence length in the batch.
            cache_block_table: (num_seqs,) mapping from sequence index to cache slot index for the mLSTM state. If None, we start with empty initial states and do not update the cache.
        """
        N, num_heads, head_size_qk = q.shape
        head_size_v = v.shape[-1]
        assert k.shape == (N, num_heads, head_size_qk)
        assert num_heads == self.num_heads

        # Apply soft cap to the gate pre-activations
        i = self.ifgate_soft_cap(i)
        f = self.ifgate_soft_cap(f)

        # Organize N into (num_seqs, max_seqlen) using cu_seqlens: (N, num_heads, head_size) -> (num_seqs, max_seqlen, num_heads, head_size)
        # .transpose(1,2): (num_seqs, max_seqlen, num_heads, head_size) -> (num_seqs, num_heads, max_seqlen, head_size)
        q_backend = seqs_to_batch(q, cu_seqlens, max_seqlen, pad_value=0.0).transpose(
            1, 2
        )
        k_backend = seqs_to_batch(k, cu_seqlens, max_seqlen, pad_value=0.0).transpose(
            1, 2
        )
        v_backend = seqs_to_batch(v, cu_seqlens, max_seqlen, pad_value=0.0).transpose(
            1, 2
        )
        # Set input gate to 0 and forget gate to one
        i_backend = seqs_to_batch(i, cu_seqlens, max_seqlen, pad_value=-25.0).transpose(
            1, 2
        )
        f_backend = seqs_to_batch(f, cu_seqlens, max_seqlen, pad_value=25.0).transpose(
            1, 2
        )

        c_initial, n_initial, m_initial = self.cache.load_cache_(
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            cache_block_table=cache_block_table,
        )

        h, (c_last, n_last, m_last) = self.mlstm_backend(
            q_backend,
            k_backend,
            v_backend,
            i_backend,
            f_backend,
            c_initial=c_initial,
            n_initial=n_initial,
            m_initial=m_initial,
            mode="inference",
        )  # h: (bsz, num_heads, max_seqlen, head_size_v)

        self.cache.update_cache(
            c_state=c_last,
            n_state=n_last,
            m_state=m_last,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            cache_block_table=cache_block_table,
        )

        h = h.transpose(1, 2)  # (bsz, max_seqlen, num_heads, head_size_v)
        if self.norm_multihead is not None:
            h = self.norm_multihead(h)  # (bsz, max_seqlen, num_heads * head_size_v)
            h = h.reshape(
                h.shape[0], h.shape[1], self.num_heads, head_size_v
            )  # (bsz, max_seqlen, num_heads, head_size_v)

        # Reorganize to (total_toks, num_heads, head_size_v)
        out = batch_to_seqs(h, cu_seqlens)  # (total_toks, num_heads, head_size_v)
        assert out.shape == (N, num_heads, head_size_v)

        return out

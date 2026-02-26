from dataclasses import dataclass

import torch
from torch import nn

from nanovllm.layers.rotary_embedding import RotaryEmbeddingConfig


@dataclass
class SWAConfig:
    hidden_size: int
    """Embedding dimension of the model."""
    num_heads_q: int
    """Number of query heads."""
    num_heads_kv: int
    """Number of key/value heads."""
    head_size: int
    """Head dimension size."""

    window_size: int
    """Attention window size for the sliding window attention mechanism."""
    num_sink_tokens: int
    """Number of sink tokens used in the attention mechanism."""

    rope_params: RotaryEmbeddingConfig
    """Configuration for the rotary positional embedding."""

    attn_scaling: float | None = None
    """Scaling factor for the attention scores."""

    def __post_init__(self):
        assert self.hidden_size == self.num_heads_q * self.head_size, (
            "hidden_size must be equal to num_heads_q * head_size"
        )
        assert self.head_size == self.rope_params.head_size, (
            "head_size in SWAConfig must be equal to head_size in rope_params"
        )


def _calculate_next_cache_index(
    cache_idx: int, num_new_toks: int, total_cache_size: int, num_sink_tokens: int
) -> int:
    # Calculate the next cache index using a circular buffer approach
    next_cache_idx = cache_idx + num_new_toks
    if next_cache_idx >= total_cache_size:
        next_cache_idx = (next_cache_idx % total_cache_size) + num_sink_tokens
    return next_cache_idx


def _get_cache_indices(
    cache_idx: int, num_new_toks: int, total_cache_size: int, num_sink_tokens: int
) -> torch.Tensor:
    # Get the cache indices for the new tokens being added to the cache
    indices = torch.arange(cache_idx, cache_idx + num_new_toks)
    indices = torch.where(
        indices >= total_cache_size,
        (indices % total_cache_size) + num_sink_tokens,
        indices,
    )
    return indices


class SWACache:
    def __init__(
        self,
        num_heads_kv: int,
        head_size: int,
        window_size: int,
        num_sink_tokens: int,
        k_cache: torch.Tensor
        | None = None,  # shape: (num_cache_slots, total_cache_size, num_heads_kv, head_size)
        v_cache: torch.Tensor
        | None = None,  # shape: (num_cache_slots, total_cache_size, num_heads_kv, head_size)
        cache_positions: torch.Tensor
        | None = None,  # shape: (num_cache_slots, total_cache_size)
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        num_cache_blocks: int | None = None,
    ) -> None:
        self.cache: torch.Tensor | None = None
        self.dtype = dtype
        self.device = device

        self.num_heads_kv = num_heads_kv
        self.head_size = head_size
        self.window_size = window_size
        self.num_sink_tokens = num_sink_tokens
        # The total number of SWA cache slots is the number of fixed memory slots allocated for the sliding window mechanism,
        # which determines how many requests can be served concurrently.
        self.num_cache_blocks = num_cache_blocks

        self._k_cache = torch.tensor([])
        self._v_cache = torch.tensor([])
        # Cache positions will store the original sequence positions of the cached key and value tensors.
        # This is necessary to correctly apply the sliding window mechanism during causal attention computation.
        self._cache_positions = torch.tensor([])

        if k_cache is not None and v_cache is not None and cache_positions is not None:
            assert k_cache.shape[1:] == (
                window_size + num_sink_tokens,
                num_heads_kv,
                head_size,
            ), (
                f"K cache shape must be {(window_size + num_sink_tokens, num_heads_kv, head_size)}, but got {k_cache.shape}"
            )
            assert v_cache.shape[1:] == (
                window_size + num_sink_tokens,
                num_heads_kv,
                head_size,
            ), (
                f"V cache shape must be {(window_size + num_sink_tokens, num_heads_kv, head_size)}, but got {v_cache.shape}"
            )
            self.dtype = k_cache.dtype
            self.device = k_cache.device
            self._k_cache = k_cache
            self._v_cache = v_cache
            # We keep the cache positions on CPU since they are just indices and don't require GPU acceleration.
            self._cache_positions = cache_positions.cpu()
            self.num_cache_slots = k_cache.shape[0]

        # seq_len will track the total sequence length processed so far,
        # which is needed to determine the correct positions for new key and value tensors in the cache.
        self.seq_len = 0
        # cache_idx will point to the next position in the cache where new key and value tensors should be written.
        self.cache_idx = 0
        # The total cache size
        self.total_cache_size = window_size + num_sink_tokens

    @property
    def is_cache_allocated(self) -> bool:
        return self._k_cache.numel() > 0 and self._v_cache.numel() > 0

    def reset(self) -> None:
        self.seq_len = 0
        self.cache_idx = 0

    def allocate_cache(self) -> None:
        k_cache = torch.empty(
            (
                self.num_sink_tokens + self.window_size,
                self.num_heads_kv,
                self.head_size,
            ),
            dtype=self.dtype,
            device=self.device,
        )
        v_cache = torch.empty(
            (
                self.num_sink_tokens + self.window_size,
                self.num_heads_kv,
                self.head_size,
            ),
            dtype=self.dtype,
            device=self.device,
        )
        cache_positions = torch.empty(
            (self.num_sink_tokens + self.window_size,),
            dtype=torch.int64,
            device="cpu",
        )
        self._k_cache = k_cache
        self._v_cache = v_cache
        self._cache_positions = cache_positions
        self.reset()

    @property
    def k_cache(self) -> torch.Tensor:
        if not self.is_cache_allocated:
            raise ValueError(
                "Cache is not allocated yet. Please call allocate_cache() before querying the cache."
            )
        return self._k_cache[: self.seq_len]

    @property
    def v_cache(self) -> torch.Tensor:
        if not self.is_cache_allocated:
            raise ValueError(
                "Cache is not allocated yet. Please call allocate_cache() before querying the cache."
            )
        return self._v_cache[: self.seq_len]

    @property
    def cache_positions(self) -> torch.Tensor:
        if not self.is_cache_allocated:
            raise ValueError(
                "Cache is not allocated yet. Please call allocate_cache() before querying the cache."
            )
        return self._cache_positions[: self.seq_len]

    def _calculate_next_cache_index(self, num_new_toks: int) -> int:
        assert num_new_toks <= self.window_size, (
            f"Number of new tokens ({num_new_toks}) cannot exceed the window size ({self.window_size})."
        )
        return _calculate_next_cache_index(
            cache_idx=self.cache_idx,
            num_new_toks=num_new_toks,
            total_cache_size=self.total_cache_size,
            num_sink_tokens=self.num_sink_tokens,
        )

    def _get_cache_indices(self, num_new_toks: int) -> torch.Tensor:
        assert num_new_toks <= self.window_size, (
            f"Number of new tokens ({num_new_toks}) cannot exceed the window size ({self.window_size})."
        )
        return _get_cache_indices(
            cache_idx=self.cache_idx,
            num_new_toks=num_new_toks,
            total_cache_size=self.total_cache_size,
            num_sink_tokens=self.num_sink_tokens,
        )

    def update_cache(
        self, keys: torch.Tensor, values: torch.Tensor, positions: torch.Tensor
    ) -> None:
        if not self.is_cache_allocated:
            raise ValueError(
                "Cache is not allocated yet. Please call allocate_cache() before updating the cache."
            )

        assert keys.shape == values.shape, (
            f"Keys and values must have the same shape, but got {keys.shape} and {values.shape}"
        )
        assert keys.shape[1:] == (self.num_heads_kv, self.head_size), (
            f"Keys and values must have shape (num_new_toks, num_heads_kv, head_size), but got {keys.shape}"
        )
        # TODO from here iterate over the batched keys and values and perform the update individually
        num_new_toks = keys.shape[0]
        cache_indices = self._get_cache_indices(min(num_new_toks, self.window_size))
        self.k_cache[cache_indices] = keys[-self.window_size :]
        self.v_cache[cache_indices] = values[-self.window_size :]
        self.cache_positions[cache_indices] = positions[-self.window_size :].cpu()
        self.cache_idx = self._calculate_next_cache_index(num_new_toks)
        self.seq_len += num_new_toks


class SWA(nn.Module):
    config_class = SWAConfig

    def __init__(
        self,
        config: SWAConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        # local heads
        self.scaling = (
            config.attn_scaling
            if config.attn_scaling is not None
            else config.head_size**-0.5
        )
        # TODO check if the apply rope is identical to the one in the huggingface implementation.

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        is_prefill: bool,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        sliding_window_block_table: torch.Tensor,
    ) -> torch.Tensor:
        """
        In the following batch_size denotes the number of sequences (of arbitrary length) in the
        current forward pass, and N denotes the total number of tokens across all sequences in the batch (i.e. N = sum of sequence lengths in the batch).

        Args:
            query: (N, num_heads_q, head_size)
            key: (N, num_heads_kv, head_size)
            value: (N, num_heads_kv, head_size)
            is_prefill: whether the current forward pass is for prefill or decode.
            cu_seqlens_q: cumulative sequence lengths for the queries (ndim=1), len = batch_size + 1 (first element is 0). Used for prefill and decode with prefix cache.
            cu_seqlens_k: cumulative sequence lengths for the keys/values (ndim=1), len = batch_size + 1 (first element is 0). Used for prefill and decode with prefix cache.
            max_seqlen_q: maximum sequence length for the queries in the batch. Used for prefill and decode with prefix cache.
            max_seqlen_k: maximum sequence length for the keys/values in the batch. Used for prefill and decode with prefix cache.
            sliding_window_block_table: table of sliding window blocks for each sequence in the batch.
        """
        # TODO from here seq_to_batch for the cache update and the following flex_attention kernel
        # TODO compute the forward pass:
        # 1) store and update swa kv cache
        # TODO update the cache
        # 2) use kv cache to compute the attention output
        if is_prefill:
            pass
        else:  # decode
            # The query should have only seqlen = 1
            pass

        return query

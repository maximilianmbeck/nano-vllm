from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn.attention.flex_attention import (
    create_block_mask,
    flex_attention,
)

from nanovllm.layers.interface import Cache, CacheState
from nanovllm.layers.linear import divide
from nanovllm.layers.utils import batch_to_seqs, seqs_to_batch


@dataclass
class SWAConfig:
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

    attn_scaling: float | None = None
    """Scaling factor for the attention scores."""

    compile_flex_attn: bool = True
    """Whether to compile the flex attention function using torch.compile."""

    @property
    def total_cache_size(self) -> int:
        """Total cache size for the SWA mechanism, which is the sum of the window size and the number of sink tokens."""
        return self.window_size + self.num_sink_tokens

    @property
    def hidden_size(self) -> int:
        """Hidden size of the model, which is determined by the number of query heads and the head size."""
        return self.num_heads_q * self.head_size


def _calculate_next_cache_index(
    cache_idx: int, num_new_toks: int, window_size: int, num_sink_tokens: int
) -> int:
    # Calculate the next cache index using a circular buffer approach
    total_cache_size = window_size + num_sink_tokens
    next_cache_idx = cache_idx + num_new_toks
    if next_cache_idx >= total_cache_size:
        next_cache_idx = (next_cache_idx % total_cache_size) + num_sink_tokens
    return next_cache_idx


# TODO: add lru cache maybe
def _get_cache_indices(
    cache_idx: int, num_new_toks: int, window_size: int, num_sink_tokens: int
) -> torch.Tensor:
    # Get the cache indices for the new tokens being added to the cache
    total_cache_size = window_size + num_sink_tokens
    indices = torch.arange(cache_idx, cache_idx + num_new_toks)
    indices = torch.where(
        indices >= total_cache_size,
        (indices % total_cache_size) + num_sink_tokens,
        indices,
    )
    return indices


@dataclass
class SWACacheState(CacheState):
    num_sink_tokens: int
    window_size: int
    # cache_len will track the total number of tokens (or the sequence length) processed so far,
    # which is needed to determine the correct positions for new key and value tensors in the cache.
    cache_len: torch.Tensor = field(
        default_factory=lambda: torch.tensor([], dtype=torch.int64, device="cpu")
    )  # shape: (num_cache_blocks,)
    # cache_idx will point to the next position in the cache where new key and value tensors should be written.
    cache_idx: torch.Tensor = field(
        default_factory=lambda: torch.tensor([], dtype=torch.int64, device="cpu")
    )  # shape: (num_cache_blocks,)

    def initialize(self, num_cache_blocks: int) -> None:
        self.cache_len = torch.zeros(
            (num_cache_blocks,), dtype=torch.int64, device="cpu"
        )
        self.cache_idx = torch.zeros(
            (num_cache_blocks,), dtype=torch.int64, device="cpu"
        )

    def reset(self, cache_block_idx: int | None = None) -> None:
        if cache_block_idx is not None:
            self.cache_len[cache_block_idx] = 0
            self.cache_idx[cache_block_idx] = 0
        else:
            self.cache_len.zero_()
            self.cache_idx.zero_()


def update_swa_cache_state(
    state: SWACacheState,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    cache_block_table: torch.Tensor,
) -> tuple[SWACacheState, tuple[list[torch.Tensor], list[torch.Tensor]]]:

    bsz = cu_seqlens_q.shape[0] - 1

    cache_len_new = state.cache_len.clone()
    cache_idx_new = state.cache_idx.clone()

    cache_indices_list = []
    seq_indices_list = []

    for seq_idx in range(bsz):
        seq_start_q = cu_seqlens_q[seq_idx].item()
        seq_end_q = cu_seqlens_q[seq_idx + 1].item()
        seqlen_q = seq_end_q - seq_start_q
        assert seqlen_q > 0, (
            f"Sequence length for sequence index {seq_idx} is zero. Please check the cu_seqlens_q tensor."
        )

        cache_block_idx = cache_block_table[seq_idx].item()

        cache_sink_indices = torch.tensor([], dtype=torch.int64)
        cache_window_indices = torch.tensor([], dtype=torch.int64)
        seq_sink_indices = torch.tensor([], dtype=torch.int64)
        seq_window_indices = torch.tensor([], dtype=torch.int64)

        # 1) Index calculation for cache update
        # Fill sinks first if there are any unfilled sink tokens in the cache for the current cache block slot
        num_sinks_unfilled = max(
            0,
            state.num_sink_tokens - state.cache_len[cache_block_idx].item(),
        )
        if num_sinks_unfilled > 0:
            num_new_sinks = min(num_sinks_unfilled, seqlen_q)
            cache_sink_indices = torch.arange(
                state.num_sink_tokens - num_sinks_unfilled,
                state.num_sink_tokens - num_sinks_unfilled + num_new_sinks,
            )
            seq_sink_indices = torch.arange(seq_start_q, seq_start_q + num_new_sinks)

            cache_len_new[cache_block_idx] += num_new_sinks
            seq_start_q += num_new_sinks
            seqlen_q -= num_new_sinks
            cache_idx_new[cache_block_idx] = _calculate_next_cache_index(
                cache_idx=cache_idx_new[cache_block_idx],
                num_new_toks=num_new_sinks,
                window_size=state.window_size,
                num_sink_tokens=state.num_sink_tokens,
            )

        # If there are still new tokens to be cached after filling the sinks, we fill the sliding window part of the cache.
        if seqlen_q > 0:
            num_new_toks = min(seqlen_q, state.window_size)

            # Get the key value indices for the cache update
            seq_start_q_sel = max(seq_end_q - state.window_size, seq_start_q)

            cache_window_indices = _get_cache_indices(
                cache_idx=cache_idx_new[cache_block_idx],
                num_new_toks=num_new_toks,
                window_size=state.window_size,
                num_sink_tokens=state.num_sink_tokens,
            )
            seq_window_indices = torch.arange(seq_start_q_sel, seq_end_q)

            cache_idx_new[cache_block_idx] = _calculate_next_cache_index(
                cache_idx=cache_idx_new[cache_block_idx],
                num_new_toks=num_new_toks,
                window_size=state.window_size,
                num_sink_tokens=state.num_sink_tokens,
            )
            # Note: cache_len denotes the "virtual" cache length that we have filled so far.
            # For the sliding window part of the cache, we can have "virtual" cache length that exceeds the physical cache size (i.e. total_cache_size), since we will overwrite the same cache slots in a circular manner. The important thing is that we keep track of how many tokens we have cached in total (including those that have been overwritten), so that we know the correct positions for the new key and value tensors in the cache.
            cache_len_new[cache_block_idx] += seqlen_q

        # 2) Cache update / copy indices
        cache_indices = torch.cat([cache_sink_indices, cache_window_indices])
        seq_indices = torch.cat([seq_sink_indices, seq_window_indices])
        cache_indices_list.append(cache_indices)
        seq_indices_list.append(seq_indices)

    return SWACacheState(
        num_sink_tokens=state.num_sink_tokens,
        window_size=state.window_size,
        cache_len=cache_len_new,
        cache_idx=cache_idx_new,
    ), (cache_indices_list, seq_indices_list)


class SWACache(Cache[SWACacheState]):
    def __init__(
        self,
        num_heads_kv: int,
        head_size: int,
        window_size: int,
        num_sink_tokens: int,
        num_cache_blocks: int | None = None,
    ) -> None:

        self.num_heads_kv = num_heads_kv
        self.head_size = head_size
        self.window_size = window_size
        self.num_sink_tokens = num_sink_tokens
        # The total number of SWA cache slots is the number of fixed memory slots allocated for the sliding window mechanism,
        # which determines how many requests can be served concurrently.
        self.num_cache_blocks = num_cache_blocks
        # The total cache size
        self.total_cache_size = window_size + num_sink_tokens

        self._cache_state = SWACacheState(
            num_sink_tokens=num_sink_tokens, window_size=window_size
        )

        # shape: (num_cache_blocks, total_cache_size, num_heads_kv, head_size)
        self.k_cache = torch.tensor([])
        # shape: (num_cache_blocks, total_cache_size, num_heads_kv, head_size)
        self.v_cache = torch.tensor([])
        # Cache positions will store the original sequence positions of the cached key and value tensors.
        # This is necessary to correctly apply the sliding window mechanism during causal attention computation.
        # shape: (num_cache_blocks, total_cache_size)
        self.cache_positions = torch.tensor([])

    @classmethod
    def tensor_names(cls) -> list[str]:
        return ["k_cache", "v_cache", "cache_positions"]

    def tensor_shapes(self):
        return {
            "k_cache": (self.total_cache_size, self.num_heads_kv, self.head_size),
            "v_cache": (self.total_cache_size, self.num_heads_kv, self.head_size),
            "cache_positions": (self.total_cache_size,),
        }

    def reset(self, cache_block_idx: int | None = None) -> None:
        """Reset the cache. If cache_block_idx is provided, only reset the specified cache block index."""
        self._cache_state.reset(cache_block_idx)

    def allocate_cache(
        self,
        num_cache_blocks: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        if dtype is None:
            dtype = self.dtype if self.dtype is not None else torch.bfloat16

        self.num_cache_blocks = num_cache_blocks

        self.k_cache = torch.empty(
            (
                self.num_cache_blocks,
                self.total_cache_size,
                self.num_heads_kv,
                self.head_size,
            ),
            dtype=dtype,
            device=device,
        )
        self.v_cache = torch.empty(
            (
                self.num_cache_blocks,
                self.total_cache_size,
                self.num_heads_kv,
                self.head_size,
            ),
            dtype=dtype,
            device=device,
        )
        self.cache_positions = torch.full(
            (
                self.num_cache_blocks,
                self.total_cache_size,
            ),
            fill_value=-1,
            dtype=torch.int64,
            device=device,
        )
        self._cache_state.initialize(num_cache_blocks=self.num_cache_blocks)

        return {
            cache_tensor_name: getattr(self, cache_tensor_name)
            for cache_tensor_name in self.tensor_names()
        }

    def load_cache_(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        cache_block_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            key: (num_seqs, max_seqlen+total_cache_size, num_heads_kv, head_size) tensor of key vectors for each sequence in the batch.
            value: (num_seqs, max_seqlen+total_cache_size, num_heads_kv, head_size) tensor of value vectors for each sequence in the batch.
            positions: (num_seqs, max_seqlen+total_cache_size) tensor of position indices for each token in each sequence in the batch.
            cu_seqlens_q: (num_seqs + 1,) tensor of cumulative sequence lengths for the queries in the batch, used to organize the keys and values into sequences.
            cu_seqlens_k: (num_seqs + 1,) tensor of cumulative sequence lengths for the keys in the batch, used to determine the physical cache size.
            cache_block_table: (num_seqs,) tensor of cache block indices for each sequence in the batch.

        Returns:
            The *inplace* updateded key, value and position tensors.
            k_flex: (num_seqs, max_seqlen+total_cache_size, num_heads_kv, head_size) tensor of key vectors organized into sequences for use in the attention computation.
            v_flex: (num_seqs, max_seqlen+total_cache_size, num_heads_kv, head_size) tensor of value vectors organized into sequences for use in the attention computation.
            positions_flex: (num_seqs, max_seqlen+total_cache_size) tensor of position indices organized into sequences for use in the attention computation.
        """

        if not self.is_cache_allocated:
            raise ValueError(
                "Cache is not allocated yet. Please call allocate_cache() before loading the cache."
            )

        if cache_block_table is None:
            # If no cache block table is provided, we assume a direct mapping between sequence indices and cache blocks.
            # In this case, the i-th sequence in the batch corresponds to the i-th cache block in the SWA cache.
            cache_block_table = torch.arange(len(cu_seqlens_q) - 1, device=key.device)

        # TODO@max write a triton kernel for this
        for seq_idx in range(len(cu_seqlens_q) - 1):
            seq_start_q = cu_seqlens_q[seq_idx].item()
            seq_end_q = cu_seqlens_q[seq_idx + 1].item()
            seqlen_q = seq_end_q - seq_start_q
            assert seqlen_q > 0, (
                f"Sequence length for sequence index {seq_idx} is zero. Please check the cu_seqlens_q tensor."
            )
            seq_start_k = cu_seqlens_k[seq_idx].item()
            seq_end_k = cu_seqlens_k[seq_idx + 1].item()
            seqlen_k = seq_end_k - seq_start_k
            assert seqlen_k > 0, (
                f"Sequence length for sequence index {seq_idx} is zero. Please check the cu_seqlens_k tensor."
            )
            # The physical cache size is determined by the total cache size of the SWA mechanism
            cache_block_idx = cache_block_table[seq_idx].item()
            num_cached_tokens = min(seqlen_k - seqlen_q, self.total_cache_size)
            if num_cached_tokens > 0:
                key[seq_idx, seqlen_q : seqlen_q + num_cached_tokens, :, :] = (
                    self.k_cache[cache_block_idx, :num_cached_tokens]
                )
                value[seq_idx, seqlen_q : seqlen_q + num_cached_tokens, :, :] = (
                    self.v_cache[cache_block_idx, :num_cached_tokens]
                )
                positions[seq_idx, seqlen_q : seqlen_q + num_cached_tokens] = (
                    self.cache_positions[cache_block_idx, :num_cached_tokens]
                )

        return key, value, positions

    def update_cache(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        cache_block_table: torch.Tensor | None = None,
        cache_idx_mapping: list[torch.Tensor] | None = None,
        seq_idx_mapping: list[torch.Tensor] | None = None,
    ) -> None:
        """
        We update the cache with the "flattened" keys and values, which are of shape (N, num_heads_kv, head_size),
        where N is the total number of tokens across all sequences in the batch.

        Args:
            key: (N, num_heads_kv, head_size) tensor of key vectors for
            value: (N, num_heads_kv, head_size) tensor of value vectors for
            positions: (N,) tensor of position indices for each token in each sequence
            cu_seqlens_q: (num_seqs + 1,) tensor of cumulative sequence lengths for the queries in the batch, used to organize the keys and values into sequences.
            cu_seqlens_k: (num_seqs + 1,) tensor of cumulative sequence lengths for the keys in the batch, used to organize the keys and values into sequences.
            cache_block_table: (num_seqs,) tensor of cache block indices for each sequence in the batch.
            cache_idx_mapping: list of length num_seqs, where each element is a 1D tensor of target cache indices in the SWA cache for the cache update.
            seq_idx_mapping: list of length num_seqs, where each element is a 1D tensor of source sequence indices in the input key and value tensors for the cache update.
        """

        if not self.is_cache_allocated:
            raise ValueError(
                "Cache is not allocated yet. Please call allocate_cache() before updating the cache."
            )
        assert key.shape == value.shape, (
            f"Keys and values must have the same shape, but got {key.shape} and {value.shape}"
        )
        assert key.shape[1:] == (
            self.num_heads_kv,
            self.head_size,
        ), (
            f"Keys and values must have shape (N, num_heads_kv, head_size), but got {key.shape}"
        )

        bsz = len(cu_seqlens_q) - 1
        assert bsz > 0, (
            "Batch size must be greater than zero. Please check the cu_seqlens_q tensor."
        )

        if cache_block_table is None:
            # If no cache block table is provided, we assume a direct mapping between sequence indices and cache blocks.
            cache_block_table = torch.arange(bsz, device=key.device)
            # We are in testing mode, do state update in forward pass:
            self._cache_state, (cache_idx_mapping, seq_idx_mapping) = (
                update_swa_cache_state(
                    state=self._cache_state,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    cache_block_table=cache_block_table,
                )
            )
        else:
            assert len(cache_block_table) == bsz, (
                f"Length of cache_block_table must be equal to batch size ({bsz}), but got {len(cache_block_table)}"
            )
            assert cache_idx_mapping is not None and seq_idx_mapping is not None, (
                "cache_idx_mapping and seq_idx_mapping must be provided when cache_block_table is provided."
            )
            assert len(cache_idx_mapping) == bsz and len(seq_idx_mapping) == bsz, (
                f"Length of cache_idx_mapping and seq_idx_mapping must be equal to batch size ({bsz}), but got {len(cache_idx_mapping)} and {len(seq_idx_mapping)}"
            )

        # TODO@max write a triton kernel for this
        for seq_idx in range(bsz):
            cache_block_idx = cache_block_table[seq_idx]

            # Cache update
            cache_indices = cache_idx_mapping[seq_idx]
            seq_indices = seq_idx_mapping[seq_idx]
            self.k_cache[cache_block_idx, cache_indices] = key[seq_indices]
            self.v_cache[cache_block_idx, cache_indices] = value[seq_indices]
            self.cache_positions[cache_block_idx, cache_indices] = positions[
                seq_indices
            ]


def get_sliding_window_with_sink_and_padding_causal_mask(
    positions: torch.Tensor, window_size: int, num_sink_tokens: int
):
    def mask_mod(b_idx, h_idx, q_idx, k_idx):
        q_pos = positions[b_idx, q_idx]
        kv_pos = positions[b_idx, k_idx]

        in_sink = kv_pos < num_sink_tokens
        in_local_window = kv_pos >= q_pos - window_size + 1
        no_padding = (kv_pos >= 0) & (q_pos >= 0)
        causal = kv_pos <= q_pos
        return causal & no_padding & (in_sink | in_local_window)

    return mask_mod


def print_dense_mask(dense_mask: torch.Tensor, batch_size: int) -> None:
    print("dense_mask shape:", dense_mask.shape)
    true_count = dense_mask.sum().item()
    total = dense_mask.numel()
    print(
        f"true={true_count}, total={total}, density={true_count / total:.4f}, sparsity={1 - true_count / total:.4f}"
    )

    # inspect each batch
    for b in range(batch_size):
        print(f"\nBatch {b} mask (1=True, 0=False):")
        print(dense_mask[b, 0].to(torch.int32))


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
        self.tp_rank = tp_rank if tp_rank is not None else 0
        self.tp_size = tp_size if tp_size is not None else 1
        # local heads
        self.num_heads_q_local = divide(config.num_heads_q, self.tp_size)
        self.num_heads_kv_local = divide(config.num_heads_kv, self.tp_size)
        self.scaling = (
            config.attn_scaling
            if config.attn_scaling is not None
            else config.head_size**-0.5
        )
        self.cache = SWACache(
            num_heads_kv=config.num_heads_kv,
            head_size=config.head_size,
            window_size=config.window_size,
            num_sink_tokens=config.num_sink_tokens,
        )
        self.flex_attn = (
            torch.compile(flex_attention)
            if config.compile_flex_attn
            else flex_attention
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int | None = None,
        cache_block_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        In the following batch_size denotes the number of sequences (of arbitrary length) in the
        current forward pass, and N denotes the total number of tokens across all sequences in the batch (i.e. N = sum of sequence lengths in the batch).

        Note on cu_seqlens_k:
        These seqlens include the whole prefix. For SWA the "physical seqlens" (in terms of memory footprint)
        is truncated to total_cache_size.
        We use it to determine the theoretical num_cached_tokens = seqlen_k - seqlen_q

        Args:
            query: (N, num_heads_q, head_size)
            key: (N, num_heads_kv, head_size)
            value: (N, num_heads_kv, head_size)
            positions: (N,) position indices of the input tokens.
            is_prefill: whether the current forward pass is for prefill or decode.
            cu_seqlens_q: cumulative sequence lengths for the queries (ndim=1), len = batch_size + 1 (first element is 0). Used for prefill and decode with prefix cache.
            cu_seqlens_k: cumulative sequence lengths for the keys/values (ndim=1), len = batch_size + 1 (first element is 0). Used for prefill and decode with prefix cache.
            max_seqlen_q: maximum sequence length for the queries in the batch. Used for prefill and decode with prefix cache.
            max_seqlen_k: maximum sequence length for the keys/values in the batch. Used for prefill and decode with prefix cache.
            cache_block_table: table of cache blocks for each sequence in the batch.
                    If None, we assume the sequence_idx (in the batch dimension) is the mapping to cache block idx.
                    In other words for every sequence in the batch, we have a corresponding cache block in the SWA cache where its keys and values are stored.
                    Used for testing.
        Returns:
            output: (N, num_heads_q, head_size) tensor of attention output vectors for
        """
        N, _, _ = query.shape
        assert query.shape[1:] == (
            self.num_heads_q_local,
            self.config.head_size,
        ), (
            f"Query shape must be (N, num_heads_q_local, head_size), but got {query.shape}"
        )
        assert key.shape[1:] == (
            self.num_heads_kv_local,
            self.config.head_size,
        ), f"Key shape must be (N, num_heads_kv_local, head_size), but got {key.shape}"
        assert value.shape[1:] == (
            self.num_heads_kv_local,
            self.config.head_size,
        ), (
            f"Value shape must be (N, num_heads_kv_local, head_size), but got {value.shape}"
        )

        # TODO: lots of dynamic shapes here, need to check if this is still efficient and doesn't cause unnecessary overhead.
        max_seqlen_k_plus_window = max_seqlen_q + self.config.total_cache_size

        # Organize N into (num_seqs, max_seqlen) using cu_seqlens:
        # (N, num_heads, head_size) -> (num_seqs, max_seqlen, num_heads, head_size)
        # Note: We use the cu_seqlens_q for both queries and keys/values, since in the case of SWA with prefix cache, the keys and values correspond to the same input tokens as the queries, just truncated to total_cache_size.
        q_flex = seqs_to_batch(query, cu_seqlens_q, max_seqlen_q, pad_value=0.0)
        k_flex = seqs_to_batch(
            key, cu_seqlens_q, max_seqlen_k_plus_window, pad_value=0.0
        )
        v_flex = seqs_to_batch(
            value, cu_seqlens_q, max_seqlen_k_plus_window, pad_value=0.0
        )
        # (num_seqs, max_seqlen_k_plus_window) position indices, used for computing the attention bias and applying the sliding window mechanism.
        positions_flex = seqs_to_batch(
            positions, cu_seqlens_q, max_seqlen_k_plus_window, pad_value=-1
        )

        # 1) Load keys and values from the SWA KV cache and store them in the the kv_flex tensors
        k_flex, v_flex, positions_flex = self.cache.load_cache_(
            key=k_flex,
            value=v_flex,
            positions=positions_flex,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            cache_block_table=cache_block_table,
        )

        num_seqs, seqlen_q, _, _ = q_flex.shape
        seqlen_kv = k_flex.shape[1]
        # .transpose(1,2): (num_seqs, max_seqlen, num_heads_kv, head_size) -> (num_seqs, num_heads_kv, max_seqlen, head_size)
        q_flex = q_flex.transpose(1, 2)
        k_flex = k_flex.transpose(1, 2)
        v_flex = v_flex.transpose(1, 2)

        # 2) Use kv cache to compute the attention output
        if not is_prefill:
            # During decoding the query should have only seqlen = 1
            assert q_flex.shape[2] == 1, (
                f"During decoding, the query sequence length should be 1, but got {q_flex.shape[1]}"
            )

        # Compute the attention mask
        # TODO later do this outside of the SWA module, to avoid recomputation in every layer.
        swa_sink_mask = create_block_mask(
            mask_mod=get_sliding_window_with_sink_and_padding_causal_mask(
                positions=positions_flex,
                window_size=self.config.window_size,
                num_sink_tokens=self.config.num_sink_tokens,
            ),
            B=num_seqs,
            H=self.num_heads_q_local,
            Q_LEN=seqlen_q,
            KV_LEN=seqlen_kv,
            device=query.device,
        )  # bool [num_seqs, num_heads_q_local, seqlen_q, seqlen_kv]

        # TODO check if there are recompiles or if the sequence lengths change on the fly
        # Compute sliding window attention with sinks
        # We use the same flex_attention function for both prefill and decode,
        # since the attention mask will take care of masking out the irrelevant tokens in each case.
        attn_output = self.flex_attn(
            query=q_flex,
            key=k_flex,
            value=v_flex,
            block_mask=swa_sink_mask,
            scale=self.scaling,
            enable_gqa=True,
        )  # (num_seqs, num_heads_q_local, seqlen_q, head_size)

        # 3) Update the SWA KV cache with the new keys and values
        self.cache.update_cache(
            key=key,
            value=value,
            positions=positions,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            cache_block_table=cache_block_table,
        )
        # (num_seqs, seqlen_q, num_heads_q_local, head_size) -> (num_seqs, num_heads_q_local, seqlen_q, head_size)
        attn_output = attn_output.transpose(1, 2)
        # Re-organize the output from (num_seqs, num_heads_q_local, seqlen_q, head_size) back to (N, num_heads_q_local, head_size)
        out = batch_to_seqs(attn_output, cu_seqlens=cu_seqlens_q)
        assert out.shape == query.shape, (
            f"Output shape must be the same as query shape {(N, self.num_heads_q_local, self.config.head_size)}, but got {out.shape}"
        )

        return out

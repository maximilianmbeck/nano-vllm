from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.attention.flex_attention import (
    create_block_mask,
    create_mask,
    flex_attention,
)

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
    cache_idx: int, num_new_toks: int, total_cache_size: int, num_sink_tokens: int
) -> int:
    # Calculate the next cache index using a circular buffer approach
    next_cache_idx = cache_idx + num_new_toks
    if next_cache_idx >= total_cache_size:
        next_cache_idx = (next_cache_idx % total_cache_size) + num_sink_tokens
    return next_cache_idx


# TODO: add lru cache maybe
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
        k_cache: (
            torch.Tensor | None
        ) = None,  # shape: (num_cache_blocks, total_cache_size, num_heads_kv, head_size)
        v_cache: (
            torch.Tensor | None
        ) = None,  # shape: (num_cache_blocks, total_cache_size, num_heads_kv, head_size)
        cache_positions: (
            torch.Tensor | None
        ) = None,  # shape: (num_cache_blocks, total_cache_size)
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
        # The total cache size
        self.total_cache_size = window_size + num_sink_tokens

        # shape: (num_cache_blocks, total_cache_size, num_heads_kv, head_size)
        self._k_cache = torch.tensor([])
        # shape: (num_cache_blocks, total_cache_size, num_heads_kv, head_size)
        self._v_cache = torch.tensor([])
        # Cache positions will store the original sequence positions of the cached key and value tensors.
        # This is necessary to correctly apply the sliding window mechanism during causal attention computation.
        self._cache_positions = torch.tensor(
            []
        )  # shape: (num_cache_blocks, total_cache_size)

        # cache_len will track the total number of tokens (or the sequence length) processed so far,
        # which is needed to determine the correct positions for new key and value tensors in the cache.
        self.cache_len = torch.tensor([])  # shape: (num_cache_blocks,)

        # cache_idx will point to the next position in the cache where new key and value tensors should be written.
        self.cache_idx = torch.tensor([])  # shape: (num_cache_blocks,)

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
            # TODO check what can be left on cpu and what needs to be on gpu
            self._cache_positions = cache_positions
            self.num_cache_blocks = k_cache.shape[0]
            self.cache_len = torch.zeros(
                (self.num_cache_blocks,), dtype=torch.int64, device="cpu"
            )
            self.cache_idx = torch.zeros(
                (self.num_cache_blocks,), dtype=torch.int64, device="cpu"
            )

    @property
    def is_cache_allocated(self) -> bool:
        return (
            self._k_cache.numel() > 0
            and self._v_cache.numel() > 0
            and self._cache_positions.numel() > 0
        )

    def reset(self) -> None:
        self.cache_len.zero_()
        self.cache_idx.zero_()

    def allocate_cache(
        self, num_cache_blocks: int, dtype: torch.dtype, device: torch.device
    ) -> None:
        self.num_cache_blocks = num_cache_blocks
        self.dtype = dtype
        self.device = device
        k_cache = torch.full(
            (
                self.num_cache_blocks,
                self.total_cache_size,
                self.num_heads_kv,
                self.head_size,
            ),
            fill_value=float("nan"),
            dtype=self.dtype,
            device=self.device,
        )
        v_cache = torch.full(
            (
                self.num_cache_blocks,
                self.total_cache_size,
                self.num_heads_kv,
                self.head_size,
            ),
            fill_value=float("nan"),
            dtype=self.dtype,
            device=self.device,
        )
        cache_positions = torch.full(
            (
                self.num_cache_blocks,
                self.total_cache_size,
            ),
            fill_value=-1,
            dtype=torch.int64,
            device=self.device,
        )
        self.cache_len = torch.zeros(
            (self.num_cache_blocks,), dtype=torch.int64, device="cpu"
        )
        self.cache_idx = torch.zeros(
            (self.num_cache_blocks,), dtype=torch.int64, device="cpu"
        )
        self._k_cache = k_cache
        self._v_cache = v_cache
        self._cache_positions = cache_positions
        self.reset()

    def get_num_sinks_unfilled(self, cache_block_slot: int) -> int:
        """Get the number of sink tokens that are currently filled in the cache for a given cache block slot."""
        return max(0, self.num_sink_tokens - self.cache_len[cache_block_slot].item())

    def _calculate_next_cache_index(
        self, cache_block_slot: int, num_new_toks: int
    ) -> int:
        next_cache_idx = _calculate_next_cache_index(
            cache_idx=self.cache_idx[cache_block_slot].item(),
            num_new_toks=num_new_toks,
            total_cache_size=self.total_cache_size,
            num_sink_tokens=self.num_sink_tokens,
        )
        return next_cache_idx

    def _get_cache_window_indices(
        self, cache_block_slot: int, num_new_toks: int
    ) -> torch.Tensor:
        # TODO: We can optimize this by precomputing the cache indices for each possible number of new tokens (up to window_size)
        # and just indexing into that precomputed tensor, instead of computing the cache indices on the fly every time.
        assert num_new_toks <= (self.window_size), (
            f"Number of new tokens ({num_new_toks}) cannot exceed the window size ({self.window_size})."
        )
        return _get_cache_indices(
            cache_idx=self.cache_idx[cache_block_slot].item(),
            num_new_toks=num_new_toks,
            total_cache_size=self.total_cache_size,
            num_sink_tokens=self.num_sink_tokens,
        )

    def load_cache_(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        sliding_window_block_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            key: (num_seqs, max_seqlen+total_cache_size, num_heads_kv, head_size) tensor of key vectors for each sequence in the batch.
            value: (num_seqs, max_seqlen+total_cache_size, num_heads_kv, head_size) tensor of value vectors for each sequence in the batch.
            positions: (num_seqs, max_seqlen+total_cache_size) tensor of position indices for each token in each sequence in the batch.
            cu_seqlens_q: (num_seqs + 1,) tensor of cumulative sequence lengths for the queries in the batch, used to organize the keys and values into sequences.
            cu_seqlens_k: (num_seqs + 1,) tensor of cumulative sequence lengths for the keys in the batch, used to determine the physical cache size.
            sliding_window_block_table: (num_seqs,) tensor of sliding window block indices for each sequence in the batch.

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

        if sliding_window_block_table is None:
            # If no sliding window block table is provided, we assume a direct mapping between sequence indices and cache blocks.
            # In this case, the i-th sequence in the batch corresponds to the i-th cache block in the SWA cache.
            sliding_window_block_table = torch.arange(
                len(cu_seqlens_q) - 1, device=key.device
            )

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
            cache_block_idx = sliding_window_block_table[seq_idx].item()
            num_cached_tokens = min(seqlen_k - seqlen_q, self.total_cache_size)
            if num_cached_tokens > 0:
                key[seq_idx, seqlen_q : seqlen_q + num_cached_tokens, :, :] = (
                    self._k_cache[cache_block_idx, :num_cached_tokens]
                )
                value[seq_idx, seqlen_q : seqlen_q + num_cached_tokens, :, :] = (
                    self._v_cache[cache_block_idx, :num_cached_tokens]
                )
                positions[seq_idx, seqlen_q : seqlen_q + num_cached_tokens] = (
                    self._cache_positions[cache_block_idx, :num_cached_tokens]
                )

        return key, value, positions

    def update_cache(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        sliding_window_block_table: torch.Tensor | None = None,
    ) -> None:
        """
        We update the cache with the "flattened" keys and values, which are of shape (N, num_heads_kv, head_size),
        where N is the total number of tokens across all sequences in the batch.

        Args:
            key: (N, num_heads_kv, head_size) tensor of key vectors for
            value: (N, num_heads_kv, head_size) tensor of value vectors for
            positions: (N,) tensor of position indices for each token in each sequence
            cu_seqlens_q: (num_seqs + 1,) tensor of cumulative sequence lengths for the queries in the batch, used to organize the keys and values into sequences.
            sliding_window_block_table: (num_seqs,) tensor of sliding window block indices for each sequence in the batch.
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

        if sliding_window_block_table is None:
            sliding_window_block_table = torch.arange(
                len(cu_seqlens_q) - 1, device=key.device
            )
        else:
            assert len(sliding_window_block_table) == bsz, (
                f"Length of sliding_window_block_table must be equal to batch size ({bsz}), but got {len(sliding_window_block_table)}"
            )

        for seq_idx in range(bsz):
            seq_start_q = cu_seqlens_q[seq_idx].item()
            seq_end_q = cu_seqlens_q[seq_idx + 1].item()
            seqlen_q = seq_end_q - seq_start_q
            assert seqlen_q > 0, (
                f"Sequence length for sequence index {seq_idx} is zero. Please check the cu_seqlens_q tensor."
            )

            cache_block_idx = sliding_window_block_table[seq_idx].item()

            cache_sink_indices = torch.tensor([], dtype=torch.int64)
            cache_window_indices = torch.tensor([], dtype=torch.int64)
            seq_sink_indices = torch.tensor([], dtype=torch.int64)
            seq_window_indices = torch.tensor([], dtype=torch.int64)

            # 1) Index calculation for cache update
            # TODO: Later we move index calculation out of the forward pass
            # Fill sinks first if there are any unfilled sink tokens in the cache for the current cache block slot
            num_sinks_unfilled = self.get_num_sinks_unfilled(cache_block_idx)
            if num_sinks_unfilled > 0:
                num_new_sinks = min(num_sinks_unfilled, seqlen_q)
                cache_sink_indices = torch.arange(
                    self.num_sink_tokens - num_sinks_unfilled,
                    self.num_sink_tokens - num_sinks_unfilled + num_new_sinks,
                )
                seq_sink_indices = torch.arange(
                    seq_start_q, seq_start_q + num_new_sinks
                )

                self.cache_len[cache_block_idx] += num_new_sinks
                seq_start_q += num_new_sinks
                seqlen_q -= num_new_sinks
                self.cache_idx[cache_block_idx] = self._calculate_next_cache_index(
                    cache_block_slot=cache_block_idx, num_new_toks=num_new_sinks
                )

            # If there are still new tokens to be cached after filling the sinks, we fill the sliding window part of the cache.
            if seqlen_q > 0:
                num_new_toks = min(seqlen_q, self.window_size)

                # Get the key value indices for the cache update
                seq_start_q_sel = max(seq_end_q - self.window_size, seq_start_q)

                cache_window_indices = self._get_cache_window_indices(
                    cache_block_slot=cache_block_idx, num_new_toks=num_new_toks
                )
                seq_window_indices = torch.arange(seq_start_q_sel, seq_end_q)

                self.cache_idx[cache_block_idx] = self._calculate_next_cache_index(
                    cache_block_slot=cache_block_idx, num_new_toks=num_new_toks
                )
                # Note: cache_len denotes the "virtual" cache length that we have filled so far.
                # For the sliding window part of the cache, we can have "virtual" cache length that exceeds the physical cache size (i.e. total_cache_size), since we will overwrite the same cache slots in a circular manner. The important thing is that we keep track of how many tokens we have cached in total (including those that have been overwritten), so that we know the correct positions for the new key and value tensors in the cache.
                self.cache_len[cache_block_idx] += seqlen_q

            # 2) Cache update
            cache_indices = torch.cat([cache_sink_indices, cache_window_indices])
            seq_indices = torch.cat([seq_sink_indices, seq_window_indices])
            self._k_cache[cache_block_idx, cache_indices] = key[seq_indices]
            self._v_cache[cache_block_idx, cache_indices] = value[seq_indices]
            self._cache_positions[cache_block_idx, cache_indices] = positions[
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
        sliding_window_block_table: torch.Tensor | None = None,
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
            sliding_window_block_table: table of sliding window blocks for each sequence in the batch.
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
            sliding_window_block_table=sliding_window_block_table,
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
        dense_mask = create_mask(
            get_sliding_window_with_sink_and_padding_causal_mask(
                positions=positions_flex,
                window_size=self.config.window_size,
                num_sink_tokens=self.config.num_sink_tokens,
            ),
            B=num_seqs,
            H=self.num_heads_q_local,
            Q_LEN=seqlen_q,
            KV_LEN=seqlen_kv,
            device=query.device,
        )
        print_dense_mask(dense_mask, num_seqs)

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
            sliding_window_block_table=sliding_window_block_table,
        )
        # (num_seqs, seqlen_q, num_heads_q_local, head_size) -> (num_seqs, num_heads_q_local, seqlen_q, head_size)
        attn_output = attn_output.transpose(1, 2)
        # Re-organize the output from (num_seqs, num_heads_q_local, seqlen_q, head_size) back to (N, num_heads_q_local, head_size)
        out = batch_to_seqs(attn_output, cu_seqlens=cu_seqlens_q)
        assert out.shape == query.shape, (
            f"Output shape must be the same as query shape {(N, self.num_heads_q_local, self.config.head_size)}, but got {out.shape}"
        )

        return out

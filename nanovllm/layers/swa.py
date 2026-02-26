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
        # TODO check if the apply rope is identical to the one in the hugginface implementation.
        # TODO from here add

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

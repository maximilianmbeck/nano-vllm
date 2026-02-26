"""This file contains the mLSTM cell implementation for inference.

It is designed to deal with variable-length sequences and also supports state caching for efficient autoregressive decoding.

@max: We move this into separate module in order to prepare moving most of this functionality to mLSTMBackend, similar to FlashAttention
"""

from dataclasses import dataclass, field

import torch
from torch import nn

from nanovllm.layers.activation import SoftCap
from nanovllm.layers.linear import divide
from nanovllm.layers.normalization import MultiHeadLayerNorm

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


def seqs_to_batch(
    seqs: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int, pad_value: float
) -> torch.Tensor:
    """Convert concatenated sequences into a padded batch."""
    bsz = len(cu_seqlens) - 1
    batch = torch.full(
        (bsz, max_seqlen, *seqs.shape[1:]),
        pad_value,
        dtype=seqs.dtype,
        device=seqs.device,
    )
    for i in range(bsz):
        start, end = cu_seqlens[i], cu_seqlens[i + 1]
        length = end - start
        batch[i, :length] = seqs[start:end]
    return batch


def batch_to_seqs(batch: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Convert a padded batch back into concatenated sequences."""
    seqs = []
    for i in range(len(cu_seqlens) - 1):
        start, end = cu_seqlens[i], cu_seqlens[i + 1]
        length = end - start
        seqs.append(batch[i, :length])
    return torch.cat(seqs)


class mLSTMCell(nn.Module):
    """mLSTM cell implementation for inference.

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
        memory_state_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor]:
        """Forward pass of the mLSTM cell.

        memory_state_table (num_seqs,) is a mapping, that maps each sequence in the batch to a slot in the mLSTM state cache.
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
            memory_state_table: (num_seqs,) mapping from sequence index to cache slot index for the mLSTM state. If None, we start with empty initial states and do not update the cache.
        """
        N, num_heads, head_size_qk = q.shape
        head_size_v = v.shape[-1]
        assert k.shape == (N, num_heads, head_size_qk)
        assert num_heads == self.num_heads

        # TODO load from memory_state_cache using memory_state_table
        c_initial, n_initial, m_initial = None, None, None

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
        h = h.transpose(1, 2)  # (bsz, max_seqlen, num_heads, head_size_v)
        if self.norm_multihead is not None:
            h = self.norm_multihead(h)  # (bsz, max_seqlen, num_heads * head_size_v)
        else:
            h = h.reshape(
                h.shape[0], h.shape[1], self.config.hidden_size
            )  # (bsz, max_seqlen, num_heads * head_size_v)

        # Reorganize to (total_toks, num_heads * head_size_v)
        out = batch_to_seqs(h, cu_seqlens)  # (total_toks, num_heads * head_size_v)
        assert out.shape == (N, num_heads * head_size_v)
        # TODO store c_last, n_last, m_last to memory_state_cache using memory_state_table

        return out

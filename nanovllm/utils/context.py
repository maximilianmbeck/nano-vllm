"""Global context for the model forward pass computation.

Contains metadata about the sequences in the current batch.
"""

from dataclasses import dataclass

import torch


@dataclass
class Context:
    # Whether the current forward pass is for prefill or decode.
    is_prefill: bool = False

    # Cumulative sequence lengths for the queries (ndim=1), len = batch_size + 1 (first element is 0). Used for prefill and decode with prefix cache.
    cu_seqlens_q: torch.Tensor | None = None
    # Cumulative sequence lengths for the keys/values (ndim=1), len = batch_size + 1 (first element is 0). Used for prefill and decode with prefix cache.
    cu_seqlens_k: torch.Tensor | None = None

    max_seqlen_q: int = 0
    max_seqlen_k: int = 0

    # Mapping between the actual cache slot indices in the allocated kv cache and the tokens in the input sequence.
    # Each element in the slot_mapping tensor corresponds to a token in the input sequence.
    # The element value in the slot mapping tensor is the index of the cache slot in the kv cache where the key/value for that token is stored.
    # Important: The slot mapping is a per-token mapping, which means that for a sequence of tokens, we have a corresponding sequence of cache slot indices
    # indicating where the key/value for each token is stored in the kv cache.
    # The indices go beyond a single block.
    # Example for two sequences:
    # slot_mapping = [  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10, 256, 257, 258,
    #                 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272],
    slot_mapping: torch.Tensor | None = None  # (N_tokens,)
    # The actual sequence lengths for each sequence in the batch. Used for decode (with a single query) with prefix cache.
    context_lens: torch.Tensor | None = None  # (N_seqs,)

    # The block ids / idxes for per sequence. -1 is padding. Used for prefill and decode with prefix cache.
    # Assumes a kv_cache of shape (N_kv_cache_slots, block_size, num_kv_heads, head_dim),
    # the block_ids index into the N_kv_cache_slots dimension of the kv cache.
    block_tables: torch.Tensor | None = None  # (N_seqs, max_num_blocks_per_seq)

    # Mapping from sequence index to cache slot index for fixed size memory state layers.
    # Used for e.g. for mLSTM or SWA.
    cache_block_table: torch.Tensor | None = None  # (N_seqs,)

    # Whether to return all logits for all tokens in the input sequence, or only the last token.
    # Used for correctness testing.
    return_all_logits: bool = False


_CONTEXT = Context()


def get_context():
    return _CONTEXT


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    cache_block_table=None,
    return_all_logits=False,
):
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill=is_prefill,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
        cache_block_table=cache_block_table,
        return_all_logits=return_all_logits,
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()

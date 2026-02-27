import itertools

import pytest
import torch

from nanovllm.layers.swa import (
    SWA,
    SWAConfig,
    get_sliding_window_with_sink_and_padding_causal_mask,
)

# TODO: write a request mock to test the cache update logic.


def test_swa_cache_update():
    torch.manual_seed(0)

    # Test the SWA module with sink tokens in the attention window.
    config = SWAConfig(
        num_heads_q=4,
        num_heads_kv=2,
        head_size=16,
        window_size=8,
        num_sink_tokens=2,
    )
    swa = SWA(config)

    num_kv_cache_block_slots = 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16

    # Allocate the cache for the SWA mechanism. The cache shape is (total_cache_size, num_kv_heads, head_size), where total_cache_size = window_size + num_sink_tokens.
    swa.cache.allocate_cache(
        num_cache_blocks=num_kv_cache_block_slots,
        dtype=dtype,
        device=device,
    )
    print(
        "Cache allocated with shape:",
        swa.cache._k_cache.shape,
        swa.cache._v_cache.shape,
    )

    q_shape = (config.num_heads_q, config.head_size)
    kv_shape = (config.num_heads_kv, config.head_size)

    # 1st forward pass: prefill with 3 sequences of lengths 5, 12, and 1 respectively. Total tokens = 18.
    seqlens = torch.tensor([5, 12, 1])  # sequence lengths for a batch of 2 sequences
    cu_seqlens_q = torch.cat([torch.tensor([0]), seqlens.cumsum(dim=0)])
    max_seqlen_q = seqlens.max().item()
    sequence_positions = []
    for slen in seqlens:
        sequence_positions.append(list(range(slen)))

    positions = torch.tensor(
        list(itertools.chain(*sequence_positions)),
        dtype=torch.int64,
    )

    total_toks = seqlens.sum().item()

    # Run the SWA forward pass in prefill mode
    def to_device_dtype(x):
        return x.to(device, dtype)

    q = torch.randn((total_toks, *q_shape))
    k = torch.randn((total_toks, *kv_shape))
    v = torch.randn((total_toks, *kv_shape))
    q, k, v = map(to_device_dtype, [q, k, v])
    positions = positions.to(device)
    cu_seqlens_q = cu_seqlens_q.to(device)
    print(f"seqlens for forward pass (1): {seqlens}")
    print(f"Positions for forward pass (1): {positions}")
    print(
        "Input shapes for forward pass (1) - q:", q.shape, "k:", k.shape, "v:", v.shape
    )
    print("------ Starting forward pass (1) -----")
    output = swa(
        query=q,
        key=k,
        value=v,
        positions=positions,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_q,  # Same since it is the initial prefill
        is_prefill=True,
        max_seqlen_q=max_seqlen_q,
    )
    print("------ Forward pass (1) completed ------")
    print("SWA output shape:", output.shape)
    # print("Cache keys after forward pass:", swa.cache._k_cache)
    # print("Cache values after forward pass:", swa.cache._v_cache)
    print("Cache positions after forward pass:", swa.cache._cache_positions)
    print("Cache indices after forward pass:", swa.cache.cache_idx)
    print("Cache len after forward pass:", swa.cache.cache_len)

    assert output.shape == (total_toks, config.num_heads_q, config.head_size)
    assert (
        swa.cache._cache_positions
        == torch.tensor(
            [
                [0, 1, 2, 3, 4, 0, 0, 0, 0, 0],
                [0, 1, 4, 5, 6, 7, 8, 9, 10, 11],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
            device=device,
        )
    ).all()
    assert (swa.cache.cache_idx == torch.tensor([5, 2, 1, 0])).all()
    assert (swa.cache.cache_len == torch.tensor([5, 12, 1, 0])).all()

    # 2nd forward pass: prefill with prefix
    seqlens_2 = torch.tensor(
        [3, 4, 1]
    )  # sequence lengths for the next batch of 3 sequences
    positions_2 = []
    cu_seqlens_q_2 = [0]
    cu_seqlens_k_2 = [0]
    for slen, seq in zip(seqlens_2, sequence_positions):
        num_chached_tokens = len(seq)
        positions_2.append(list(range(num_chached_tokens, num_chached_tokens + slen)))
        cu_seqlens_q_2.append(cu_seqlens_q_2[-1] + slen)
        cu_seqlens_k_2.append(cu_seqlens_k_2[-1] + num_chached_tokens + slen)

    positions_2 = torch.tensor(
        list(itertools.chain(*positions_2)), dtype=torch.int64, device=device
    )
    cu_seqlens_q_2 = torch.tensor(cu_seqlens_q_2, dtype=torch.int64, device=device)
    cu_seqlens_k_2 = torch.tensor(cu_seqlens_k_2, dtype=torch.int64, device=device)

    total_toks_2 = seqlens_2.sum().item()

    q_2 = torch.randn((total_toks_2, *q_shape), device=device, dtype=dtype)
    k_2 = torch.randn((total_toks_2, *kv_shape), device=device, dtype=dtype)
    v_2 = torch.randn((total_toks_2, *kv_shape), device=device, dtype=dtype)

    print(f"seqlens for forward pass (2): {seqlens_2}")
    print(f"Positions for forward pass (2): {positions_2}")
    print(
        "Input shapes for forward pass (2) - q:",
        q_2.shape,
        "k:",
        k_2.shape,
        "v:",
        v_2.shape,
    )
    print("------ Starting forward pass (2) -----")
    output_2 = swa(
        query=q_2,
        key=k_2,
        value=v_2,
        positions=positions_2,
        cu_seqlens_q=cu_seqlens_q_2,
        cu_seqlens_k=cu_seqlens_k_2,
        is_prefill=True,
        max_seqlen_q=seqlens_2.max().item(),
    )
    print("------ Forward pass (2) completed ------")
    print("SWA output shape (2):", output_2.shape)
    # print("Cache keys after forward pass (2):", swa.cache._k_cache)
    # print("Cache values after forward pass (2):", swa.cache._v_cache)
    print("Cache positions after forward pass (2):", swa.cache._cache_positions)
    print("Cache indices after forward pass (2):", swa.cache.cache_idx)
    print("Cache len after forward pass (2):", swa.cache.cache_len)

    assert output_2.shape == (total_toks_2, config.num_heads_q, config.head_size)
    assert (
        swa.cache._cache_positions
        == torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 6, 7, 0, 0],
                [0, 1, 12, 13, 14, 15, 8, 9, 10, 11],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
            device=device,
        )
    ).all()
    assert (swa.cache.cache_idx == torch.tensor([8, 6, 2, 0])).all()
    assert (swa.cache.cache_len == torch.tensor([8, 16, 2, 0])).all()


def test_swa_sink_flex_attn():
    from torch.nn.attention.flex_attention import (
        create_block_mask,
        create_mask,
        flex_attention,
    )

    window_size = 4
    n_sink_tokens = 2

    dtype = torch.float16
    device = torch.device("cuda")
    positions = torch.tensor(
        [
            [5, 6, 7, 0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1],
            [12, 13, 14, 15, 0, 1, 4, 5, 6, 7, 8, 9, 10, 11],
            [1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -1, -1],
        ],
        dtype=torch.int64,
        device=device,
    )
    print("Positions:", positions)
    batch_size, seq_len = positions.shape
    seq_len_q = seq_len
    seq_len_kv = seq_len
    block_mask = create_block_mask(
        mask_mod=get_sliding_window_with_sink_and_padding_causal_mask(
            positions, window_size, n_sink_tokens
        ),
        B=batch_size,
        H=1,
        Q_LEN=seq_len_q,
        KV_LEN=seq_len_kv,
        device=device,
    )

    print("Block mask shape:", block_mask.shape)
    print("Block mask:", block_mask)

    dense_mask = create_mask(
        get_sliding_window_with_sink_and_padding_causal_mask(
            positions, window_size, n_sink_tokens
        ),
        B=batch_size,
        H=1,
        Q_LEN=seq_len_q,
        KV_LEN=seq_len_kv,
        device=device,
    )  # bool [B, H, Q, K]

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

    head_size = 16
    q = torch.randn((batch_size, 1, seq_len_q, head_size), device=device, dtype=dtype)
    k = torch.randn((batch_size, 1, seq_len_kv, head_size), device=device, dtype=dtype)
    v = torch.randn((batch_size, 1, seq_len_kv, head_size), device=device, dtype=dtype)

    flex_attention = torch.compile(flex_attention)
    output = flex_attention(q, k, v, block_mask=block_mask)
    print("Output shape:", output.shape)
    assert output.shape == (batch_size, 1, seq_len_q, head_size)

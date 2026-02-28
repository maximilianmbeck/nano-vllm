import torch

from nanovllm.layers.swa import (
    SWA,
    SWAConfig,
    get_sliding_window_with_sink_and_padding_causal_mask,
)
from nanovllm.layers.utils import seqs_to_batch
from tests.utils.sequence_mock import SequenceMock

# TODO: write a request mock to test the cache update logic.
torch.set_printoptions(linewidth=300, threshold=10000000)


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

    sequence_mock = SequenceMock([8, 16, 2], device=device)
    # 1st forward pass: prefill with 3 sequences of lengths 5, 12, and 1 respectively. Total tokens = 18.
    batch_1 = sequence_mock.next_chunk([5, 12, 1])
    seqlens = torch.tensor(batch_1.seqlens_q)
    cu_seqlens_q = batch_1.cu_seqlens_q
    positions = batch_1.positions
    total_toks = int(cu_seqlens_q[-1].item())

    # Run the SWA forward pass in prefill mode
    def to_device_dtype(x):
        return x.to(device, dtype)

    q = torch.randn((total_toks, *q_shape))
    k = torch.randn((total_toks, *kv_shape))
    v = torch.randn((total_toks, *kv_shape))
    q, k, v = map(to_device_dtype, [q, k, v])
    print(f"seqlens for forward pass (1): {seqlens}")
    print(f"Positions for forward pass (1): {positions}")
    print(
        "Input shapes for forward pass (1) - q:", q.shape, "k:", k.shape, "v:", v.shape
    )
    print("------ Starting forward pass (1) -----")
    swa_inputs_1 = batch_1.as_swa_inputs()
    swa_inputs_1.pop("max_seqlen_k")
    output = swa(
        query=q,
        key=k,
        value=v,
        is_prefill=True,
        **swa_inputs_1,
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
    seqlens_2 = [3, 4, 1]  # new sequence lengths for the next batch of 3 sequences
    batch_2 = sequence_mock.next_chunk(seqlens_2)
    positions_2 = batch_2.positions
    cu_seqlens_q_2 = batch_2.cu_seqlens_q
    total_toks_2 = int(cu_seqlens_q_2[-1].item())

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
    swa_inputs_2 = batch_2.as_swa_inputs()
    swa_inputs_2.pop("max_seqlen_k")
    output_2 = swa(
        query=q_2,
        key=k_2,
        value=v_2,
        is_prefill=True,
        **swa_inputs_2,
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


def test_swa_sink_mask_flex_attn():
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


def test_swa_sink_single_prefill_match_to_prefill_with_prefix(
    num_heads_q=4,
    num_heads_kv=2,
    head_size=16,
    window_size=8,
    num_sink_tokens=2,
    device="cuda",
):
    torch.manual_seed(0)

    device = torch.device(device)
    dtype = torch.float16

    # Create the SWA module and allocate cache
    config = SWAConfig(
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_size=head_size,
        window_size=window_size,
        num_sink_tokens=num_sink_tokens,
    )

    # Create the sequence mock
    seq_mock = SequenceMock([8, 16, 2], device=device)

    # Baseline prefill with no prefix
    batch_baseline = seq_mock.full_batch()
    q, k, v = batch_baseline.create_qkv_inputs(
        q_shape=(num_heads_q, head_size),
        kv_shape=(num_heads_kv, head_size),
        device=device,
        dtype=dtype,
    )

    swa_baseline = SWA(config)
    swa_baseline.cache.allocate_cache(
        num_cache_blocks=seq_mock.num_sequences,
        dtype=dtype,
        device=device,
    )

    output_baseline = swa_baseline(
        query=q,
        key=k,
        value=v,
        is_prefill=True,
        **batch_baseline.as_swa_inputs(),
    )

    # Prefill with prefix
    # Do two chunked forwards and compare the outputs to the baseline
    swa_chunked = SWA(config)
    swa_chunked.cache.allocate_cache(
        num_cache_blocks=seq_mock.num_sequences,
        dtype=dtype,
        device=device,
    )

    # 1) First chunk with prefix
    batch_chunk_1 = seq_mock.next_chunk([3, 4, 1])
    q_chunk_1, k_chunk_1, v_chunk_1 = batch_chunk_1.select_qkv_inputs(q, k, v)

    output_chunk_1 = swa_chunked(
        query=q_chunk_1,
        key=k_chunk_1,
        value=v_chunk_1,
        is_prefill=True,
        **batch_chunk_1.as_swa_inputs(),
    )
    print("Output chunk 1 shape:", output_chunk_1.shape)
    # 2) Second chunk with the rest of the tokens
    batch_chunk_2 = seq_mock.next_chunk([5, 12, 1])
    q_chunk_2, k_chunk_2, v_chunk_2 = batch_chunk_2.select_qkv_inputs(q, k, v)

    output_chunk_2 = swa_chunked(
        query=q_chunk_2,
        key=k_chunk_2,
        value=v_chunk_2,
        is_prefill=True,
        **batch_chunk_2.as_swa_inputs(),
    )
    print("Output chunk 2 shape:", output_chunk_2.shape)

    print(
        f"Cache positions after full batch forward: {swa_baseline.cache._cache_positions}"
    )
    print(
        f"Cache positions after chunked forward: {swa_chunked.cache._cache_positions}"
    )

    # Compare the outputs
    output_chunked = torch.cat([output_chunk_1, output_chunk_2], dim=0)
    output_chunked_positions = torch.cat(
        [batch_chunk_1.positions, batch_chunk_2.positions], dim=0
    )
    # Note: The outputs won't have the same positions as full batch
    print(f"Baseline positions: {batch_baseline.positions}")
    print(f"Output chunked positions: {output_chunked_positions}")

    print("Output baseline shape:", output_baseline.shape)
    print("Output chunked shape:", output_chunked.shape)
    assert output_baseline.shape == output_chunked.shape

    # We organize both outputs into a (num_seqs, max_seq_len, num_heads_q, head_size) format for comparison.
    output_baseline_reshaped = seqs_to_batch(
        output_baseline,
        cu_seqlens=batch_baseline.cu_seqlens_q,
        max_seqlen=batch_baseline.max_seqlen_q,
        pad_value=0.0,
    )
    output_positions_baseline_reshaped = seqs_to_batch(
        batch_baseline.positions,
        cu_seqlens=batch_baseline.cu_seqlens_q,
        max_seqlen=batch_baseline.max_seqlen_q,
        pad_value=-1,
    )
    output_chunked_reshaped = torch.zeros_like(output_baseline_reshaped)
    output_positions_chunked_reshaped = torch.full_like(
        output_positions_baseline_reshaped, fill_value=-1
    )
    for batch, out in zip(
        [batch_chunk_1, batch_chunk_2], [output_chunk_1, output_chunk_2]
    ):
        for i in range(len(batch.seqlens_q)):
            out_seq_start_idx = batch.cu_seqlens_q[i].item()
            out_seq_end_idx = batch.cu_seqlens_q[i + 1].item()

            output_chunked_reshaped[
                i, batch.positions[out_seq_start_idx:out_seq_end_idx]
            ] = out[out_seq_start_idx:out_seq_end_idx]
            output_positions_chunked_reshaped[
                i, batch.positions[out_seq_start_idx:out_seq_end_idx]
            ] = batch.positions[out_seq_start_idx:out_seq_end_idx]

    torch.set_printoptions(linewidth=300, threshold=10000000)
    print("Output baseline reshaped:", output_baseline_reshaped[1, :8])
    print("Output chunked reshaped:", output_chunked_reshaped[1, :8])
    print("Output positions baseline reshaped:", output_positions_baseline_reshaped)
    print("Output positions chunked reshaped:", output_positions_chunked_reshaped)

    torch.testing.assert_close(
        output_baseline_reshaped[0], output_chunked_reshaped[0], atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        output_baseline_reshaped[1], output_chunked_reshaped[1], atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        output_baseline_reshaped[2], output_chunked_reshaped[2], atol=1e-3, rtol=1e-3
    )


def test_swa_sink_single_prefill_match_to_prefill_with_prefix_debug(
    num_heads_q=4,
    num_heads_kv=2,
    head_size=16,
    window_size=8,
    num_sink_tokens=2,
    device="cuda",
):
    torch.manual_seed(0)

    device = torch.device(device)
    dtype = torch.float16

    # Create the SWA module and allocate cache
    config = SWAConfig(
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_size=head_size,
        window_size=window_size,
        num_sink_tokens=num_sink_tokens,
    )

    # Create the sequence mock
    # [8, 16, 2]
    seq_mock = SequenceMock([16], device=device)

    # Baseline prefill with no prefix
    batch_baseline = seq_mock.full_batch()
    q, k, v = batch_baseline.create_qkv_inputs(
        q_shape=(num_heads_q, head_size),
        kv_shape=(num_heads_kv, head_size),
        device=device,
        dtype=dtype,
    )

    swa_baseline = SWA(config)
    swa_baseline.cache.allocate_cache(
        num_cache_blocks=seq_mock.num_sequences,
        dtype=dtype,
        device=device,
    )

    output_baseline = swa_baseline(
        query=q,
        key=k,
        value=v,
        is_prefill=True,
        **batch_baseline.as_swa_inputs(),
    )

    # Prefill with prefix
    # Do two chunked forwards and compare the outputs to the baseline
    swa_chunked = SWA(config)
    swa_chunked.cache.allocate_cache(
        num_cache_blocks=seq_mock.num_sequences,
        dtype=dtype,
        device=device,
    )

    # 1) First chunk with prefix
    # [3, 4, 1]
    batch_chunk_1 = seq_mock.next_chunk([4])
    q_chunk_1, k_chunk_1, v_chunk_1 = batch_chunk_1.select_qkv_inputs(q, k, v)

    output_chunk_1 = swa_chunked(
        query=q_chunk_1,
        key=k_chunk_1,
        value=v_chunk_1,
        is_prefill=True,
        **batch_chunk_1.as_swa_inputs(),
    )
    print("Output chunk 1 shape:", output_chunk_1.shape)
    # 2) Second chunk with the rest of the tokens
    # [5, 12, 1]
    batch_chunk_2 = seq_mock.next_chunk([12])
    q_chunk_2, k_chunk_2, v_chunk_2 = batch_chunk_2.select_qkv_inputs(q, k, v)

    output_chunk_2 = swa_chunked(
        query=q_chunk_2,
        key=k_chunk_2,
        value=v_chunk_2,
        is_prefill=True,
        **batch_chunk_2.as_swa_inputs(),
    )
    print("Output chunk 2 shape:", output_chunk_2.shape)

    # Compare the outputs
    output_chunked = torch.cat([output_chunk_1, output_chunk_2], dim=0)
    output_chunked_positions = torch.cat(
        [batch_chunk_1.positions, batch_chunk_2.positions], dim=0
    )
    # Note: The outputs won't have the same positions as full batch
    print(f"Baseline positions: {batch_baseline.positions}")
    print(f"Output chunked positions: {output_chunked_positions}")

    print("Output baseline shape:", output_baseline.shape)
    print("Output chunked shape:", output_chunked.shape)
    assert output_baseline.shape == output_chunked.shape

    # We organize both outputs into a (num_seqs, max_seq_len, num_heads_q, head_size) format for comparison.
    output_baseline_reshaped = seqs_to_batch(
        output_baseline,
        cu_seqlens=batch_baseline.cu_seqlens_q,
        max_seqlen=batch_baseline.max_seqlen_q,
        pad_value=0.0,
    )
    output_positions_baseline_reshaped = seqs_to_batch(
        batch_baseline.positions,
        cu_seqlens=batch_baseline.cu_seqlens_q,
        max_seqlen=batch_baseline.max_seqlen_q,
        pad_value=-1,
    )
    output_chunked_reshaped = torch.zeros_like(output_baseline_reshaped)
    output_positions_chunked_reshaped = torch.full_like(
        output_positions_baseline_reshaped, fill_value=-1
    )
    for batch, out in zip(
        [batch_chunk_1, batch_chunk_2], [output_chunk_1, output_chunk_2]
    ):
        for i in range(len(batch.seqlens_q)):
            out_seq_start_idx = batch.cu_seqlens_q[i].item()
            out_seq_end_idx = batch.cu_seqlens_q[i + 1].item()

            output_chunked_reshaped[
                i, batch.positions[out_seq_start_idx:out_seq_end_idx]
            ] = out[out_seq_start_idx:out_seq_end_idx]
            output_positions_chunked_reshaped[
                i, batch.positions[out_seq_start_idx:out_seq_end_idx]
            ] = batch.positions[out_seq_start_idx:out_seq_end_idx]

    print("Output baseline reshaped:", output_baseline_reshaped[:, :2])
    print("Output chunked reshaped:", output_chunked_reshaped[:, :2])
    print("Output positions baseline reshaped:", output_positions_baseline_reshaped)
    print("Output positions chunked reshaped:", output_positions_chunked_reshaped)
    print(
        f"Cache positions after full batch forward: {swa_baseline.cache._cache_positions}"
    )
    print(
        f"Cache positions after chunked forward: {swa_chunked.cache._cache_positions}"
    )

    # torch.testing.assert_close(
    #     output_baseline_reshaped[0], output_chunked_reshaped[0], atol=1e-3, rtol=1e-3
    # )
    # torch.testing.assert_close(
    #     output_baseline_reshaped[1], output_chunked_reshaped[1], atol=1e-3, rtol=1e-3
    # )
    # torch.testing.assert_close(
    #     output_baseline_reshaped[2], output_chunked_reshaped[2], atol=1e-3, rtol=1e-3
    # )
    torch.testing.assert_close(
        output_baseline_reshaped, output_chunked_reshaped, atol=1e-3, rtol=1e-3
    )

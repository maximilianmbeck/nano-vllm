import logging

import torch

from nanovllm.layers.swa import (
    SWA,
    SWAConfig,
    get_sliding_window_with_sink_and_padding_causal_mask,
)
from tests.utils.sequence_mock import SequenceMock, reshape_attn_outputs_seqs

LOGGER = logging.getLogger(__name__)
torch.set_printoptions(linewidth=300, threshold=10000000, sci_mode=False)


def test_swa_cache_update(
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
):
    """This test verifies that the SWA cache is correctly updated
    during prefill with sink tokens in the attention window.
    Tests only for correct position indices without checking the actual attention outputs, which are tested in other tests.
    """
    LOGGER.info("Testing SWA cache update with sink tokens in attention window.")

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
    LOGGER.info(
        f"Cache allocated with shape: k_cache: {swa.cache.k_cache.shape}, v_cache: {swa.cache.v_cache.shape}"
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
    LOGGER.info(f"seqlens for forward pass (1): {seqlens}")
    LOGGER.info(f"Positions for forward pass (1): {positions}")
    LOGGER.info(
        f"Input shapes for forward pass (1) - q: {q.shape}, k: {k.shape}, v: {v.shape}"
    )
    LOGGER.info("------ Starting forward pass (1) -----")
    swa_inputs_1 = batch_1.as_swa_inputs()
    swa_inputs_1.pop("max_seqlen_k")
    output = swa(
        query=q,
        key=k,
        value=v,
        is_prefill=True,
        **swa_inputs_1,
    )
    LOGGER.info("------ Forward pass (1) completed ------")
    LOGGER.info(f"SWA output shape: {output.shape}")
    # LOGGER.info("Cache keys after forward pass:", swa.cache._k_cache)
    # LOGGER.info("Cache values after forward pass:", swa.cache._v_cache)
    LOGGER.info(f"Cache positions after forward pass: {swa.cache.cache_positions}")
    LOGGER.info(f"Cache indices after forward pass: {swa.cache.cache_state.cache_idx}")
    LOGGER.info(f"Cache len after forward pass: {swa.cache.cache_state.cache_len}")

    assert output.shape == (total_toks, config.num_heads_q, config.head_size)
    assert (
        swa.cache.cache_positions
        == torch.tensor(
            [
                [0, 1, 2, 3, 4, -1, -1, -1, -1, -1],
                [0, 1, 4, 5, 6, 7, 8, 9, 10, 11],
                [0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            ],
            device=device,
        )
    ).all()
    assert (swa.cache.cache_state.cache_idx == torch.tensor([5, 2, 1, 0])).all()
    assert (swa.cache.cache_state.cache_len == torch.tensor([5, 12, 1, 0])).all()

    # 2nd forward pass: prefill with prefix
    seqlens_2 = [3, 4, 1]  # new sequence lengths for the next batch of 3 sequences
    batch_2 = sequence_mock.next_chunk(seqlens_2)
    positions_2 = batch_2.positions
    cu_seqlens_q_2 = batch_2.cu_seqlens_q
    total_toks_2 = int(cu_seqlens_q_2[-1].item())

    q_2 = torch.randn((total_toks_2, *q_shape), device=device, dtype=dtype)
    k_2 = torch.randn((total_toks_2, *kv_shape), device=device, dtype=dtype)
    v_2 = torch.randn((total_toks_2, *kv_shape), device=device, dtype=dtype)

    LOGGER.info(f"seqlens for forward pass (2): {seqlens_2}")
    LOGGER.info(f"Positions for forward pass (2): {positions_2}")
    LOGGER.info(
        f"Input shapes for forward pass (2) - q: {q_2.shape}, k: {k_2.shape}, v: {v_2.shape}"
    )
    LOGGER.info("------ Starting forward pass (2) -----")
    swa_inputs_2 = batch_2.as_swa_inputs()
    swa_inputs_2.pop("max_seqlen_k")
    output_2 = swa(
        query=q_2,
        key=k_2,
        value=v_2,
        is_prefill=True,
        **swa_inputs_2,
    )
    LOGGER.info("------ Forward pass (2) completed ------")
    LOGGER.info(f"SWA output shape (2): {output_2.shape}")
    LOGGER.info(f"Cache positions after forward pass (2): {swa.cache.cache_positions}")
    LOGGER.info(
        f"Cache indices after forward pass (2): {swa.cache.cache_state.cache_idx}"
    )
    LOGGER.info(f"Cache len after forward pass (2): {swa.cache.cache_state.cache_len}")

    assert output_2.shape == (total_toks_2, config.num_heads_q, config.head_size)
    assert (
        swa.cache.cache_positions
        == torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 6, 7, -1, -1],
                [0, 1, 12, 13, 14, 15, 8, 9, 10, 11],
                [0, 1, -1, -1, -1, -1, -1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            ],
            device=device,
        )
    ).all()
    assert (swa.cache.cache_state.cache_idx == torch.tensor([8, 6, 2, 0])).all()
    assert (swa.cache.cache_state.cache_len == torch.tensor([8, 16, 2, 0])).all()


def test_swa_sink_mask_flex_attn(test_session_folder):
    """This test verifies that the sliding window with sink and padding causal mask is correctly created
    and applied in the flex attention implementation.

    Use for visual inspection of the generated attention masks.
    """
    LOGGER.info("Testing SWA sink mask with flex attention.")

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
    LOGGER.info(f"Positions: {positions}")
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

    LOGGER.info(f"Block mask shape: {block_mask.shape}")
    LOGGER.info(f"Block mask: {block_mask}")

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

    LOGGER.info(f"dense_mask shape: {dense_mask.shape}")
    true_count = dense_mask.sum().item()
    total = dense_mask.numel()
    LOGGER.info(
        f"true={true_count}, total={total}, density={true_count / total:.4f}, sparsity={1 - true_count / total:.4f}"
    )

    # inspect each batch
    for b in range(batch_size):
        LOGGER.info(f"\nBatch {b} mask (1=True, 0=False):")
        LOGGER.info(dense_mask[b, 0].to(torch.int32))

    head_size = 16
    q = torch.randn((batch_size, 1, seq_len_q, head_size), device=device, dtype=dtype)
    k = torch.randn((batch_size, 1, seq_len_kv, head_size), device=device, dtype=dtype)
    v = torch.randn((batch_size, 1, seq_len_kv, head_size), device=device, dtype=dtype)

    flex_attention = torch.compile(flex_attention)
    output = flex_attention(q, k, v, block_mask=block_mask)
    LOGGER.info(f"Output shape: {output.shape}")
    assert output.shape == (batch_size, 1, seq_len_q, head_size)


def test_swa_sink_single_prefill_match_to_multi_prefill_with_prefix(
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    num_heads_q=4,
    num_heads_kv=2,
    head_size=16,
    window_size=8,
    num_sink_tokens=2,
    device="cuda",
):
    """This test verifies that doing a single prefill forward pass with the entire sequence matches the output of doing two chunked prefill
    forward passes with a prefix, when the cache is properly updated and used.
    The test checks that the outputs from both methods are close to each other, confirming that the SWA mechanism correctly
    handles cache updates and attention masking with sink tokens.
    """
    torch.manual_seed(0)
    LOGGER.info(
        f"Testing SWA single prefill vs multi prefill with prefix. Device: {device}, num_heads_q: {num_heads_q}, "
        f"num_heads_kv: {num_heads_kv}, head_size: {head_size}, window_size: {window_size}, num_sink_tokens: {num_sink_tokens}"
    )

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
    seqlens = [8, 16, 2]
    seq_mock = SequenceMock(seqlens, device=device)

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

    # 1) First chunk without prefix
    batch_chunk_1 = seq_mock.next_chunk([3, 4, 1])
    q_chunk_1, k_chunk_1, v_chunk_1 = batch_chunk_1.select_qkv_inputs(q, k, v)

    output_chunk_1 = swa_chunked(
        query=q_chunk_1,
        key=k_chunk_1,
        value=v_chunk_1,
        is_prefill=True,
        **batch_chunk_1.as_swa_inputs(),
    )
    LOGGER.info(f"Output chunk 1 shape: {output_chunk_1.shape}")
    # 2) Second chunk prefilling the rest of the sequence with the prefix from the first chunk
    batch_chunk_2 = seq_mock.next_chunk([5, 12, 1])
    q_chunk_2, k_chunk_2, v_chunk_2 = batch_chunk_2.select_qkv_inputs(q, k, v)

    output_chunk_2 = swa_chunked(
        query=q_chunk_2,
        key=k_chunk_2,
        value=v_chunk_2,
        is_prefill=True,
        **batch_chunk_2.as_swa_inputs(),
    )
    LOGGER.info(f"Output chunk 2 shape: {output_chunk_2.shape}")

    LOGGER.info(
        f"Cache positions after full batch forward: {swa_baseline.cache.cache_positions}"
    )
    LOGGER.info(
        f"Cache positions after chunked forward: {swa_chunked.cache.cache_positions}"
    )

    # Compare the outputs
    output_chunked = torch.cat([output_chunk_1, output_chunk_2], dim=0)
    output_chunked_positions = torch.cat(
        [batch_chunk_1.positions, batch_chunk_2.positions], dim=0
    )
    # Note: The outputs won't have the same positions as full batch
    LOGGER.info(f"Baseline positions: {batch_baseline.positions}")
    LOGGER.info(f"Output chunked positions: {output_chunked_positions}")

    LOGGER.info(f"Output baseline shape: {output_baseline.shape}")
    LOGGER.info(f"Output chunked shape: {output_chunked.shape}")
    assert output_baseline.shape == output_chunked.shape

    reshaped_outputs_positions = reshape_attn_outputs_seqs(
        reference_batch=batch_baseline,
        reference_outputs=output_baseline,
        target_batch_chunks=[batch_chunk_1, batch_chunk_2],
        target_batch_outputs=[output_chunk_1, output_chunk_2],
    )
    output_baseline_reshaped = reshaped_outputs_positions["reference_outputs"]
    output_chunked_reshaped = reshaped_outputs_positions["target_outputs"]
    output_positions_baseline_reshaped = reshaped_outputs_positions[
        "reference_positions"
    ]
    output_positions_chunked_reshaped = reshaped_outputs_positions["target_positions"]

    LOGGER.info(f"Output baseline reshaped: {output_baseline_reshaped[1, :8]}")
    LOGGER.info(f"Output chunked reshaped: {output_chunked_reshaped[1, :8]}")
    LOGGER.info(
        f"Output positions baseline reshaped: {output_positions_baseline_reshaped}"
    )
    LOGGER.info(
        f"Output positions chunked reshaped: {output_positions_chunked_reshaped}"
    )

    LOGGER.info(
        f"chunk1 cu: {batch_chunk_1.cu_seqlens_q.tolist()}, pos: {batch_chunk_1.positions.tolist()}, global pos: {batch_chunk_1.global_positions.tolist()}",
    )
    LOGGER.info(
        f"chunk2 cu: {batch_chunk_2.cu_seqlens_q.tolist()}, pos: {batch_chunk_2.positions.tolist()}, global pos: {batch_chunk_2.global_positions.tolist()}",
    )

    LOGGER.info(
        f"q_chunk_1 last token == q[{24}] ? (Expected: True) Actual: {torch.allclose(q_chunk_1[-1], q[24])}",
    )

    torch.testing.assert_close(
        output_baseline_reshaped[0], output_chunked_reshaped[0], atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        output_baseline_reshaped[1], output_chunked_reshaped[1], atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        output_baseline_reshaped[2], output_chunked_reshaped[2], atol=1e-3, rtol=1e-3
    )


def test_swa_sink_single_prefill_match_to_prefill_and_decode(
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    num_heads_q=4,
    num_heads_kv=2,
    head_size=16,
    window_size=8,
    num_sink_tokens=2,
    device="cuda",
):
    """
    This test verifies that doing a single prefill forward pass with the entire sequence
    matches the output of doing a prefill forward pass followed by several decode steps.
    """
    torch.manual_seed(0)

    LOGGER.info(
        f"Testing SWA single prefill vs prefill + decode. Device: {device}, num_heads_q: {num_heads_q}, "
        f"num_heads_kv: {num_heads_kv}, head_size: {head_size}, window_size: {window_size}, num_sink_tokens: {num_sink_tokens}"
    )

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
    seqlens = [8, 16, 6]
    num_decoding_steps = 5
    assert min(seqlens) > num_decoding_steps, (
        "Each sequence must have more tokens than the number of decoding steps for this test."
    )

    seq_mock = SequenceMock(seqlens, device=device)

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
    LOGGER.info(
        f"Running baseline prefill with full sequences. seqlens: {seqlens}, positions: {batch_baseline.positions}"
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

    # 1) First prefill
    pref_seqlens = [sl - num_decoding_steps for sl in seqlens]
    LOGGER.info(f"Prefill sequence lengths for chunk 1: {pref_seqlens}")
    batch_chunk_1 = seq_mock.next_chunk(pref_seqlens)
    q_chunk_1, k_chunk_1, v_chunk_1 = batch_chunk_1.select_qkv_inputs(q, k, v)

    output_chunk_1 = swa_chunked(
        query=q_chunk_1,
        key=k_chunk_1,
        value=v_chunk_1,
        is_prefill=True,
        **batch_chunk_1.as_swa_inputs(),
    )
    LOGGER.info(f"Output chunk 1 shape: {output_chunk_1.shape}")

    # 2) Then decode step by step for the remaining tokens
    outputs_decode = []
    batches_decode = []
    for step in range(num_decoding_steps):
        batch_decode = seq_mock.next_chunk([1, 1, 1])
        LOGGER.info(
            f"Decode step {step + 1}, batch positions: {batch_decode.positions}, global positions: {batch_decode.global_positions}"
        )
        q_decode, k_decode, v_decode = batch_decode.select_qkv_inputs(q, k, v)

        output_decode = swa_chunked(
            query=q_decode,
            key=k_decode,
            value=v_decode,
            is_prefill=False,
            **batch_decode.as_swa_inputs(),
        )
        outputs_decode.append(output_decode)
        batches_decode.append(batch_decode)
        LOGGER.info(f"Output decode step {step + 1} shape: {output_decode.shape}")

    # Concatenate the outputs from the prefill and decode steps
    reshaped_outputs_positions = reshape_attn_outputs_seqs(
        reference_batch=batch_baseline,
        reference_outputs=output_baseline,
        target_batch_chunks=[batch_chunk_1] + batches_decode,
        target_batch_outputs=[output_chunk_1] + outputs_decode,
    )

    LOGGER.info(
        f"Positions baseline reshaped: {reshaped_outputs_positions['reference_positions']}"
    )
    LOGGER.info(
        f"Positions chunked reshaped: {reshaped_outputs_positions['target_positions']}"
    )

    torch.testing.assert_close(
        reshaped_outputs_positions["reference_outputs"],
        reshaped_outputs_positions["target_outputs"],
        atol=1e-3,
        rtol=1e-3,
    )

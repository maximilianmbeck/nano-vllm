import logging

import pytest
import torch

from nanovllm.layers.mlstm_cell import mLSTMBackendConfig, mLSTMCell, mLSTMCellConfig
from tests.utils.sequence_mock import SequenceMock, reshape_attn_outputs_seqs

LOGGER = logging.getLogger(__name__)
torch.set_printoptions(linewidth=300, threshold=10000000, sci_mode=False)


def test_mlstm_single_prefill_match_to_multi_prefill_with_prefix(
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    num_heads=4,
    head_size_qk=16,
    head_size_v=16,
    device="cuda",
):
    """This test verifies that doing a single prefill forward pass with the entire sequence
    matches the output of doing two chunked prefill forward passes with a prefix.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for mLSTM kernel tests")

    torch.manual_seed(0)
    LOGGER.info(
        f"Testing mLSTM single prefill vs multi prefill with prefix. Device: {device}, "
        f"num_heads: {num_heads}, head_size_qk: {head_size_qk}, head_size_v: {head_size_v}"
    )

    device = torch.device(device)
    dtype = torch.float32

    config = mLSTMCellConfig(
        hidden_size=num_heads * head_size_v,
        num_heads=num_heads,
        head_size_qk=head_size_qk,
        head_size_v=head_size_v,
        mlstm_backend=mLSTMBackendConfig(
            chunkwise_kernel="chunkwise--triton_limit_chunk",
            sequence_kernel="native_sequence__triton",
            step_kernel="triton",
            inference_state_dtype="float32",
            mode="inference",
        ),
    )

    seqlens = [8, 16, 2]
    seq_mock = SequenceMock(seqlens, device=device)

    batch_baseline = seq_mock.full_batch()
    total_toks = int(batch_baseline.cu_seqlens_q[-1].item())
    q = torch.randn((total_toks, num_heads, head_size_qk), device=device, dtype=dtype)
    k = torch.randn((total_toks, num_heads, head_size_qk), device=device, dtype=dtype)
    v = torch.randn((total_toks, num_heads, head_size_v), device=device, dtype=dtype)
    i = torch.randn((total_toks, num_heads), device=device, dtype=dtype)
    f = torch.randn((total_toks, num_heads), device=device, dtype=dtype)

    mlstm_baseline = mLSTMCell(config, tp_rank=0, tp_size=1).to(device)
    mlstm_baseline.cache.allocate_cache(
        num_cache_blocks=seq_mock.num_sequences,
        dtype=torch.float32,
        device=device,
    )

    output_baseline = mlstm_baseline(
        q=q,
        k=k,
        v=v,
        i=i,
        f=f,
        positions=batch_baseline.positions,
        cu_seqlens=batch_baseline.cu_seqlens_q,
        max_seqlen=batch_baseline.max_seqlen_q,
    )

    LOGGER.info(
        f"Cache state after baseline prefill: {mlstm_baseline.cache.cache_state}"
    )

    mlstm_chunked = mLSTMCell(config, tp_rank=0, tp_size=1).to(device)
    mlstm_chunked.cache.allocate_cache(
        num_cache_blocks=seq_mock.num_sequences,
        dtype=torch.float32,
        device=device,
    )

    batch_chunk_1 = seq_mock.next_chunk([3, 4, 1])
    q_chunk_1 = q[batch_chunk_1.global_positions]
    k_chunk_1 = k[batch_chunk_1.global_positions]
    v_chunk_1 = v[batch_chunk_1.global_positions]
    i_chunk_1 = i[batch_chunk_1.global_positions]
    f_chunk_1 = f[batch_chunk_1.global_positions]

    output_chunk_1 = mlstm_chunked(
        q=q_chunk_1,
        k=k_chunk_1,
        v=v_chunk_1,
        i=i_chunk_1,
        f=f_chunk_1,
        positions=batch_chunk_1.positions,
        cu_seqlens=batch_chunk_1.cu_seqlens_q,
        max_seqlen=batch_chunk_1.max_seqlen_q,
    )
    LOGGER.info(
        f"Output chunk 1 shape: {output_chunk_1.shape}, cache state: {mlstm_chunked.cache.cache_state}"
    )
    assert mlstm_chunked.cache.cache_state.cache_len.tolist() == [3, 4, 1]

    batch_chunk_2 = seq_mock.next_chunk([5, 12, 1])
    q_chunk_2 = q[batch_chunk_2.global_positions]
    k_chunk_2 = k[batch_chunk_2.global_positions]
    v_chunk_2 = v[batch_chunk_2.global_positions]
    i_chunk_2 = i[batch_chunk_2.global_positions]
    f_chunk_2 = f[batch_chunk_2.global_positions]

    output_chunk_2 = mlstm_chunked(
        q=q_chunk_2,
        k=k_chunk_2,
        v=v_chunk_2,
        i=i_chunk_2,
        f=f_chunk_2,
        positions=batch_chunk_2.positions,
        cu_seqlens=batch_chunk_2.cu_seqlens_q,
        max_seqlen=batch_chunk_2.max_seqlen_q,
    )
    LOGGER.info(
        f"Output chunk 2 shape: {output_chunk_2.shape}, cache state: {mlstm_chunked.cache.cache_state}"
    )

    output_chunked = torch.cat([output_chunk_1, output_chunk_2], dim=0)
    LOGGER.info(f"Output baseline shape: {output_baseline.shape}")
    LOGGER.info(f"Output chunked shape: {output_chunked.shape}")
    assert output_baseline.shape == output_chunked.shape
    assert mlstm_chunked.cache.cache_state.cache_len.tolist() == [8, 16, 2]

    reshaped_outputs_positions = reshape_attn_outputs_seqs(
        reference_batch=batch_baseline,
        reference_outputs=output_baseline,
        target_batch_chunks=[batch_chunk_1, batch_chunk_2],
        target_batch_outputs=[output_chunk_1, output_chunk_2],
    )
    output_baseline_reshaped = reshaped_outputs_positions["reference_outputs"]
    output_chunked_reshaped = reshaped_outputs_positions["target_outputs"]

    torch.testing.assert_close(
        output_baseline_reshaped[0], output_chunked_reshaped[0], atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        output_baseline_reshaped[1], output_chunked_reshaped[1], atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        output_baseline_reshaped[2], output_chunked_reshaped[2], atol=1e-3, rtol=1e-3
    )


def test_mlstm_single_prefill_match_to_prefill_and_decode(
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    num_heads=4,
    head_size_qk=16,
    head_size_v=16,
    device="cuda",
):
    """This test verifies that doing a single prefill forward pass with the entire sequence
    matches the output of doing a prefill forward pass followed by several decode steps.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for mLSTM kernel tests")

    torch.manual_seed(0)

    LOGGER.info(
        f"Testing mLSTM single prefill vs prefill + decode. Device: {device}, num_heads: {num_heads}, "
        f"head_size_qk: {head_size_qk}, head_size_v: {head_size_v}"
    )

    device = torch.device(device)
    dtype = torch.float32

    config = mLSTMCellConfig(
        hidden_size=num_heads * head_size_v,
        num_heads=num_heads,
        head_size_qk=head_size_qk,
        head_size_v=head_size_v,
        mlstm_backend=mLSTMBackendConfig(
            chunkwise_kernel="chunkwise--triton_limit_chunk",
            sequence_kernel="native_sequence__triton",
            step_kernel="triton",
            inference_state_dtype="float32",
            mode="inference",
        ),
    )

    seqlens = [8, 16, 6]
    num_decoding_steps = 5
    assert min(seqlens) > num_decoding_steps, (
        "Each sequence must have more tokens than the number of decoding steps for this test."
    )
    seq_mock = SequenceMock(seqlens, device=device)

    batch_baseline = seq_mock.full_batch()
    total_toks = int(batch_baseline.cu_seqlens_q[-1].item())
    q = torch.randn((total_toks, num_heads, head_size_qk), device=device, dtype=dtype)
    k = torch.randn((total_toks, num_heads, head_size_qk), device=device, dtype=dtype)
    v = torch.randn((total_toks, num_heads, head_size_v), device=device, dtype=dtype)
    i = torch.randn((total_toks, num_heads), device=device, dtype=dtype)
    f = torch.randn((total_toks, num_heads), device=device, dtype=dtype)

    mlstm_baseline = mLSTMCell(config, tp_rank=0, tp_size=1).to(device)
    mlstm_baseline.cache.allocate_cache(
        num_cache_blocks=seq_mock.num_sequences,
        dtype=torch.float32,
        device=device,
    )
    LOGGER.info(
        f"Running baseline prefill with full sequences. seqlens: {seqlens}, positions: {batch_baseline.positions}"
    )

    output_baseline = mlstm_baseline(
        q=q,
        k=k,
        v=v,
        i=i,
        f=f,
        positions=batch_baseline.positions,
        cu_seqlens=batch_baseline.cu_seqlens_q,
        max_seqlen=batch_baseline.max_seqlen_q,
    )

    mlstm_chunked = mLSTMCell(config, tp_rank=0, tp_size=1).to(device)
    mlstm_chunked.cache.allocate_cache(
        num_cache_blocks=seq_mock.num_sequences,
        device=device,
        dtype=torch.float32,
    )

    pref_seqlens = [sl - num_decoding_steps for sl in seqlens]
    LOGGER.info(f"Prefill sequence lengths for chunk 1: {pref_seqlens}")
    batch_chunk_1 = seq_mock.next_chunk(pref_seqlens)
    q_chunk_1 = q[batch_chunk_1.global_positions]
    k_chunk_1 = k[batch_chunk_1.global_positions]
    v_chunk_1 = v[batch_chunk_1.global_positions]
    i_chunk_1 = i[batch_chunk_1.global_positions]
    f_chunk_1 = f[batch_chunk_1.global_positions]

    output_chunk_1 = mlstm_chunked(
        q=q_chunk_1,
        k=k_chunk_1,
        v=v_chunk_1,
        i=i_chunk_1,
        f=f_chunk_1,
        positions=batch_chunk_1.positions,
        cu_seqlens=batch_chunk_1.cu_seqlens_q,
        max_seqlen=batch_chunk_1.max_seqlen_q,
    )
    LOGGER.info(f"Output chunk 1 shape: {output_chunk_1.shape}")

    outputs_decode = []
    batches_decode = []
    for step in range(num_decoding_steps):
        batch_decode = seq_mock.next_chunk([1, 1, 1])
        LOGGER.info(
            f"Decode step {step + 1}, batch positions: {batch_decode.positions}, global positions: {batch_decode.global_positions}"
        )

        q_decode = q[batch_decode.global_positions]
        k_decode = k[batch_decode.global_positions]
        v_decode = v[batch_decode.global_positions]
        i_decode = i[batch_decode.global_positions]
        f_decode = f[batch_decode.global_positions]

        output_decode = mlstm_chunked(
            q=q_decode,
            k=k_decode,
            v=v_decode,
            i=i_decode,
            f=f_decode,
            positions=batch_decode.positions,
            cu_seqlens=batch_decode.cu_seqlens_q,
            max_seqlen=batch_decode.max_seqlen_q,
        )
        outputs_decode.append(output_decode)
        batches_decode.append(batch_decode)
        LOGGER.info(f"Output decode step {step + 1} shape: {output_decode.shape}")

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
        atol=6.2e-3,
        rtol=1e-2,
    )

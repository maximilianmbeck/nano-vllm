import json
import logging
from dataclasses import asdict

import numpy as np
import pytest
import torch

from nanovllm.models.xlstm_large import (
    create_xlstm_large_model_config,
    xLSTMLargeForCausalLM,
)
from nanovllm.utils.context import set_context
from nanovllm.utils.loader import load_model, safetensors_to_state_dict, save_model

try:
    from xlstm.xlstm_large.model import xLSTMLarge as xLSTMLargeRef
    from xlstm.xlstm_large.model import xLSTMLargeConfig as xLSTMLargeConfigRef

except ImportError:
    raise ImportError("Please install xlstm package to run the xLSTM large tests.")

from .utils.check_diffs import check_diffs_logits
from .utils.model_forward import compute_logit_diffs_for_tp

LOGGER = logging.getLogger(__name__)


def create_sequences_and_positions(
    lengths: list[int], vocab_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, list[torch.Tensor]]:
    """Create sequences and positions for variable-length inputs."""
    seqs = []
    positions = []
    for length in lengths:
        seq = torch.randint(low=0, high=vocab_size, size=(length,))
        seqs.append(seq)
        positions.extend(range(length))
    cu_seqlens = torch.tensor([0] + lengths).cumsum(0)
    max_seqlen = max(lengths)
    return torch.cat(seqs), torch.tensor(positions), cu_seqlens, max_seqlen, seqs


def instantiate_xlstm_large_ref_model(
    config: xLSTMLargeConfigRef, overwrite_checkpoints: bool, checkpoint_folder: str
) -> tuple[xLSTMLargeRef, xLSTMLargeConfigRef]:
    if checkpoint_folder.exists() and not overwrite_checkpoints:
        # Load the config
        with open(checkpoint_folder / "config.json") as f:
            config_dict = json.load(f)
        xlstm_ref_config = xLSTMLargeConfigRef(**config_dict)
    else:
        # Define model configuration
        xlstm_ref_config = config
    # Instantiate xLSTM large reference model
    xlstm_ref = xLSTMLargeRef(xlstm_ref_config)
    LOGGER.info(
        f"Reference xLSTM large model instantiated with config: {xlstm_ref_config}"
    )
    # Load the checkpoint if it exists, otherwise save a checkpoint for the randomly initialized model for future the test
    if checkpoint_folder.exists() and not overwrite_checkpoints:
        state_dict = safetensors_to_state_dict(
            checkpoint_folder / "model.safetensors", device="cpu"
        )
        xlstm_ref.load_state_dict(state_dict=state_dict, strict=True)
    else:
        save_model(checkpoint_folder, xlstm_ref, exist_ok=overwrite_checkpoints)

    return xlstm_ref, xlstm_ref_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU.")
def test_xlstm_large__xlstm_ref_logit_match__no_tp(
    test_output_folder,
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    seq_lens: list = [2, 17, 5],
    dtype_string: str = "float16",
    overwrite_checkpoints: bool = True,
) -> None:
    torch.manual_seed(42)
    checkpoint_folder = test_output_folder / "xlstm_large_checkpoints/logit_match/"
    xlstm_ref, xlstm_ref_config = instantiate_xlstm_large_ref_model(
        config=xLSTMLargeConfigRef(
            embedding_dim=1024,
            num_heads=4,
            num_blocks=1,
            vocab_size=2048,
            return_last_states=True,
            mode="inference",
            chunkwise_kernel="chunkwise--triton_limit_chunk",  # xl_chunk == TFLA kernels
            sequence_kernel="native_sequence__triton",
            step_kernel="triton",
            weight_mode="single",
            qk_dim_factor=0.5,
            v_dim_factor=1.0,
            chunk_size=64,
        ),
        overwrite_checkpoints=overwrite_checkpoints,
        checkpoint_folder=checkpoint_folder,
    )

    # Create random input sequences
    input_ids, positions, cu_seqlens, max_seqlen, seq_list = (
        create_sequences_and_positions(seq_lens, vocab_size=xlstm_ref_config.vocab_size)
    )

    # Run the model and get reference logits
    # Run each sequence in a separate forward pass with batch_size 1
    dtype = getattr(torch, dtype_string)
    xlstm_ref.to(device="cuda", dtype=dtype)
    ref_logits_list = []
    for seq in seq_list:
        with torch.no_grad():
            ref_logits, _ = xlstm_ref(
                x=seq.to("cuda").unsqueeze(0),
            )
        ref_logits_list.append(ref_logits.squeeze(0))  # (seq_len, vocab_size)

    LOGGER.info(
        f"Reference logits computed. Shape of each: {[(logits.shape) for logits in ref_logits_list]}"
    )

    # Run the nano vLLM xLSTM large model
    xlstm_large_config = create_xlstm_large_model_config(asdict(xlstm_ref_config))
    xlstm_large = xLSTMLargeForCausalLM(xlstm_large_config, tp_rank=0, tp_size=1)

    load_model(
        model=xlstm_large,
        path=checkpoint_folder,
    )

    LOGGER.info("Running nano vLLM xLSTM large model...")
    xlstm_large.to(device="cuda", dtype=dtype)

    input_ids = input_ids.to(device="cuda", dtype=torch.int64, non_blocking=True)
    positions = positions.to(device="cuda", dtype=torch.int64, non_blocking=True)
    cu_seqlens = cu_seqlens.to(device="cuda", dtype=torch.int32, non_blocking=True)

    set_context(
        is_prefill=True,
        cu_seqlens_q=cu_seqlens,
        max_seqlen_q=max_seqlen,
        return_all_logits=True,
    )
    with torch.no_grad():
        hidden_states = xlstm_large(input_ids, positions)
        logits = xlstm_large.compute_logits(hidden_states)

    LOGGER.info(f"Nano vLLM logits computed. Shape: {logits.shape}")

    # Compare the logits with the reference logits
    ref_logits = torch.cat(ref_logits_list, dim=0)
    assert logits.shape == ref_logits.shape, (
        f"Logits shape mismatch: got {logits.shape}, expected {ref_logits.shape}"
    )

    diffs = check_diffs_logits(
        logits_ref=ref_logits,
        logits_test=logits,
        atol=1e-2,
        rtol=3e-2,
        assert_close=True,
        log_to_console=True,
        msg=f"Logit differences between nano vLLM xLSTM large and reference implementation with dtype {dtype_string}",
    )


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Requires at least 2 GPUs for tensor parallelism",
)
@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("seq_lens", [[2, 17, 53], [1, 1, 1, 1, 1]])
def test_xlstm_large_logits_tp(
    test_output_folder,
    test_session_folder,
    tp_size: int,
    seq_lens: list[int],
    overwrite_checkpoints: bool = True,
):

    if tp_size > torch.cuda.device_count():
        pytest.skip(
            f"tp_size={tp_size} > gpu_count={torch.cuda.device_count()}, skipping tp_size={tp_size}"
        )

    torch.manual_seed(42)
    checkpoint_folder = test_output_folder / "xlstm_large_checkpoints/logit_match_tp/"

    LOGGER.info("Creating reference model and checkpoint...")
    # Create reference model and checkpoint
    xlstm_ref, xlstm_ref_config = instantiate_xlstm_large_ref_model(
        config=xLSTMLargeConfigRef(
            embedding_dim=1024,
            num_heads=8,
            num_blocks=1,
            vocab_size=2048,
            return_last_states=True,
            mode="inference",
            chunkwise_kernel="chunkwise--triton_limit_chunk",  # xl_chunk == TFLA kernels
            sequence_kernel="native_sequence__triton",
            step_kernel="triton",
            weight_mode="single",
            qk_dim_factor=0.5,
            v_dim_factor=1.0,
            chunk_size=64,
        ),
        overwrite_checkpoints=overwrite_checkpoints,
        checkpoint_folder=checkpoint_folder,
    )

    # Create nano vLLM model with the same config
    xlstm_large_config = create_xlstm_large_model_config(asdict(xlstm_ref_config))

    # Create random input sequences
    input_ids, positions, cu_seqlens, max_seqlen, seq_list = (
        create_sequences_and_positions(seq_lens, vocab_size=xlstm_ref_config.vocab_size)
    )

    # Compute logit differences between tp_size=1 and tp_size with different dtypes
    dtype_strings = ["float16", "bfloat16"]
    dtype_tolerances = {
        "float16": {"atol": 5e-3, "rtol": 3e-2},
        "bfloat16": {"atol": 1e-2, "rtol": 3e-2},
        None: {"atol": 1e-2, "rtol": 1e-3},
    }

    metrics_results = compute_logit_diffs_for_tp(
        model_specifier="xlstm_large",
        model_config=xlstm_large_config,
        model_checkpoint=checkpoint_folder,
        input_ids=input_ids,
        positions=positions,
        cu_seqlens_qk=cu_seqlens,
        max_seqlen_qk=max_seqlen,
        tp_size=tp_size,
        dtype_strings=dtype_strings,
        dtype_tolerances=dtype_tolerances,
    )

    if tp_size == 2:
        np.testing.assert_allclose(
            metrics_results["float16"]["topk-1_index_match"], 1.0, rtol=1e-3
        )
        np.testing.assert_allclose(
            metrics_results["float16"]["topk-5_index_match"], 1.0, rtol=1e-3
        )
        np.testing.assert_allclose(
            metrics_results["bfloat16"]["topk-1_index_match"], 1.0, rtol=1e-3
        )
        assert metrics_results["bfloat16"]["topk-5_index_match"] > 0.836

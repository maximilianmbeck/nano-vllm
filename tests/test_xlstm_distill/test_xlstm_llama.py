import json
import logging

import pytest
import torch

from nanovllm.models.xlstm_distill import (
    convert_xlstm_distill_checkpoint,
    create_xlstm_distill_config,
    xLSTMDistillConfig,
    xLSTMDistillForCausalLM,
)
from nanovllm.utils.context import get_context, set_context
from nanovllm.utils.loader import load_model, safetensors_to_state_dict, save_model

from ..utils.model_forward import create_sequences_and_positions

try:
    from xlstm_llama import XLSTMLlamaConfig, XLSTMLlamaForCausalLM
except ImportError:
    # Note: The package also runs with torch 2.9.1 and transformers 4.57
    raise ImportError(
        "Please install xlstm-llama package from xlstm-distillation-huggingface to run this test."
    )

LOGGER = logging.getLogger(__name__)

# Test configuration for the reference model
default_attention_config = {
    "custom_attention_type": "llama3_mlstm_swa",
    "window_size": 16,  # Default: 512, reduce for testing
    "num_sink_tokens": 4,
    "use_exp_igate": True,
    "bgate_merged": False,
    "bgate_affine": True,
    "i_gate_init_b": -10.0,
    "i_gate_softcap": 15.0,
    "f_gate_init_b": 3.0,
    "f_gate_softcap": 15.0,
    "b_gate_init_b": 0.0,
    "b_gate_softcap": None,
    "reset_fgate": False,
    "reset_fgate_value": -25.0,
    "match_attn_after_o_proj": False,
    "no_swa_only": False,
    "swa_only": False,
    "joint_swa_mask": True,
    "mlstm_pos_emb": True,
    "bgate_hard_topk": None,
    "use_native_kernel": False,
    "mlstm_kernel_kwargs": {
        "chunkwise_kernel": "chunkwise--triton_limit_chunk",  # "chunkwise--native_custbw",
        "eps": 1e-8,
        "chunk_size": 128,
    },
}
model_config = {
    "bos_token_id": 128000,
    "dtype": "float32",
    "eos_token_id": [128001, 128008, 128009],
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,  # 4096,
    "initializer_range": 0.02,
    "intermediate_size": 7168,  # 14336,
    "max_position_embeddings": 131072,
    "mlp_bias": False,
    "model_type": "xlstm-llama",
    "num_attention_heads": 16,  # 32,
    "num_hidden_layers": 1,  # 32,
    "num_key_value_heads": 4,  # 8,
    "pretraining_tp": 1,
    "return_unused_kwargs": True,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
        "factor": 8.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_theta": 500000.0,
        "rope_type": "llama3",
    },
    "rope_scaling": None,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "transformers_version": "4.57.6",
    "use_cache": True,
    "vocab_size": 128256,
}


def instantiate_xlstm_distill_llama_ref_model(
    config: XLSTMLlamaConfig, overwrite_checkpoints: bool, checkpoint_folder: str
) -> tuple[XLSTMLlamaForCausalLM, XLSTMLlamaConfig]:
    if checkpoint_folder.exists() and not overwrite_checkpoints:
        # Load the config
        with open(checkpoint_folder / "config.json", "rb") as f:
            config_dict = json.load(f)

        xlstm_llama_ref_config = XLSTMLlamaConfig.from_dict(config_dict)
    else:
        # Define model configuration
        xlstm_llama_ref_config = config

    # Instantiate xLSTM large reference model
    xlstm_llama_ref = XLSTMLlamaForCausalLM(xlstm_llama_ref_config)

    # Load the checkpoint if it exists, otherwise save a checkpoint for the randomly initialized model for future the test
    if checkpoint_folder.exists() and not overwrite_checkpoints:
        state_dict = safetensors_to_state_dict(
            checkpoint_folder / "model.safetensors", device="cpu"
        )
        xlstm_llama_ref.load_state_dict(state_dict=state_dict, strict=True)
    else:
        save_model(checkpoint_folder, xlstm_llama_ref, exist_ok=overwrite_checkpoints)

    return xlstm_llama_ref, xlstm_llama_ref_config


def test_checkpoint_conversion_and_loading(
    test_output_folder,
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    overwrite_checkpoints: bool = False,
) -> None:
    """
    This test creates a xLSTM huggingface reference model, saves a checkpoint, converts the checkpoint using the conversion script,
    and tries to load the converted checkpoint into the nano-vLLM xLSTM distill model. The test passes if there are no errors during this process.
    Only for tp_size=1.
    """
    torch.manual_seed(42)
    checkpoint_folder = (
        test_output_folder
        / "xlstm_distill_llama_checkpoints/ckpt_conversion_and_loading/"
    )

    xlstm_llama_ref, xlstm_llama_ref_config = instantiate_xlstm_distill_llama_ref_model(
        config=XLSTMLlamaConfig(
            attention_config=default_attention_config,
            **model_config,
        ),
        overwrite_checkpoints=overwrite_checkpoints,
        checkpoint_folder=checkpoint_folder,
    )

    converted_checkpoint_folder = (
        test_output_folder
        / "xlstm_distill_llama_checkpoints/ckpt_conversion_and_loading__converted/"
    )

    # Convert the checkpoint
    converted_state_dict, config_dict = convert_xlstm_distill_checkpoint(
        input_ckpt_dir=str(checkpoint_folder),
        output_ckpt_dir=str(converted_checkpoint_folder),
        overwrite=overwrite_checkpoints,
    )

    LOGGER.info(
        f"Checkpoint conversion completed. Converted checkpoint saved at {converted_checkpoint_folder}"
    )
    for key, param in converted_state_dict.items():
        LOGGER.info(f"{key}: {param.shape}")

    LOGGER.info(
        "Loading the converted checkpoint into the nano-vLLM xLSTM distill model for sanity check."
    )
    xlstm_distill_config = xLSTMDistillConfig(**config_dict)
    xlstm_distill_model = xLSTMDistillForCausalLM(
        xlstm_distill_config, tp_rank=0, tp_size=1
    )

    for name, param in xlstm_distill_model.named_parameters():
        LOGGER.debug(f"{name}: {param.shape}, device: {param.device}")

    LOGGER.debug(
        f"before model loading: {next(xlstm_distill_model.parameters()).device}"
    )
    load_model(xlstm_distill_model, str(converted_checkpoint_folder))
    LOGGER.debug(
        f"after model loading: {next(xlstm_distill_model.parameters()).device}"
    )

    LOGGER.info("Checkpoint conversion and loading test passed successfully.")
    assert True


def test_xlstm_llama_cache_allocation(test_output_folder, test_session_folder):
    config = XLSTMLlamaConfig(
        attention_config=default_attention_config,
        **model_config,
    )
    xlstm_distill_cfg = create_xlstm_distill_config(config.to_dict())
    xlstm_distill_cfg.num_blocks = 3  # Set num_blocks to 4 for testing
    xlstm_distill_model = xLSTMDistillForCausalLM(
        xlstm_distill_cfg, tp_rank=0, tp_size=1
    )
    num_cache_blocks = 4
    cache_dict = xlstm_distill_model.allocate_cache(num_cache_blocks=num_cache_blocks)
    for key, value in cache_dict.items():
        for tn, tensor in value.items():
            LOGGER.info(
                f"{key} - {tn}: {tensor.shape}, dtype={tensor.dtype}, device={tensor.device}"
            )
    assert len(cache_dict) == xlstm_distill_cfg.num_blocks, (
        f"Expected {num_cache_blocks} cache blocks, got {len(cache_dict)}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU.")
def test_xlstm_llama_ref_logit_match__no_tp(
    test_output_folder,
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    seq_lens: list = [17],  # [2, 17, 5], [33], # TODO get 33 to work
    dtype_string: str = "float16",
    overwrite_checkpoints: bool = False,
) -> None:

    torch.manual_seed(42)
    checkpoint_folder = (
        test_output_folder / "xlstm_distill_llama_checkpoints/logit_match/"
    )

    xlstm_llama_ref, xlstm_llama_ref_config = instantiate_xlstm_distill_llama_ref_model(
        config=XLSTMLlamaConfig(
            attention_config=default_attention_config,
            **model_config,
        ),
        overwrite_checkpoints=overwrite_checkpoints,
        checkpoint_folder=checkpoint_folder,
    )

    # Create random input sequences
    input_ids, positions, cu_seqlens, max_seqlen, seq_list = (
        create_sequences_and_positions(
            seq_lens, vocab_size=xlstm_llama_ref_config.vocab_size
        )
    )

    # Note: What does not work is the

    # Run the model and get reference logits
    # Run each sequence in a separate forward pass with batch_size 1
    dtype = getattr(torch, dtype_string)
    xlstm_llama_ref.to(device="cuda", dtype=dtype)
    ref_logits_list = []
    for seq in seq_list:
        LOGGER.info(f"Running fw for seq {seq.shape}")
        with torch.no_grad():
            outputs = xlstm_llama_ref(
                input_ids=seq.to("cuda").unsqueeze(0),
            )
            ref_logits = outputs.logits
            ref_logits_list.append(ref_logits.squeeze(0))  # (seq_len, vocab_size)

    LOGGER.info(
        f"Reference logits computed. Shape of each: {[logits.shape for logits in ref_logits_list]}"
    )

    converted_checkpoint_folder = (
        test_output_folder / "xlstm_distill_llama_checkpoints/logit_match__converted/"
    )

    # Convert the checkpoint
    LOGGER.info("Converting the checkpoint to nano-vLLM xLSTM distill format.")
    converted_state_dict, config_dict = convert_xlstm_distill_checkpoint(
        input_ckpt_dir=str(checkpoint_folder),
        output_ckpt_dir=str(converted_checkpoint_folder),
        overwrite=overwrite_checkpoints,
    )

    # Run the nano xLSTM distill model and compare the logits
    LOGGER.info(
        "Loading the converted checkpoint into the nano-vLLM xLSTM distill model."
    )
    xlstm_distill_config = xLSTMDistillConfig(**config_dict)
    LOGGER.info(f"Nano vLLM xLSTM distill config created: {xlstm_distill_config}")
    xlstm_distill_model = xLSTMDistillForCausalLM(
        xlstm_distill_config, tp_rank=0, tp_size=1
    )

    load_model(xlstm_distill_model, str(converted_checkpoint_folder))

    LOGGER.info("Running nano vLLM xLSTM distill model and comparing logits...")
    xlstm_distill_model.to(device="cuda", dtype=dtype)
    xlstm_distill_model.allocate_cache(num_cache_blocks=len(seq_lens))

    input_ids = input_ids.to(device="cuda", dtype=torch.int64, non_blocking=True)
    positions = positions.to(device="cuda", dtype=torch.int64, non_blocking=True)
    cu_seqlens = cu_seqlens.to(device="cuda", dtype=torch.int32, non_blocking=True)
    set_context(
        is_prefill=True,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        return_all_logits=True,
    )
    LOGGER.info(f"Context set for prefill with cu_seqlens: {get_context()}")
    with torch.no_grad():
        hidden_states = xlstm_distill_model(input_ids, positions)
        logits = xlstm_distill_model.compute_logits(hidden_states)

    LOGGER.info(f"Nano vLLM logits computed. Shape: {logits.shape}")

    # Compare the logits with the reference logits
    ref_logits = torch.cat(ref_logits_list, dim=0)
    assert logits.shape == ref_logits.shape, (
        f"Logits shape mismatch: got {logits.shape}, expected {ref_logits.shape}"
    )

    # TODO from here
    # TODO get this to work

    # Open Todos:
    # - use the correct normalizer within the mlstm kernel
    # - add the qk feature functions
    # - check if rope is applied correctly

    # diffs = check_diffs_logits(
    #     logits_ref=ref_logits,
    #     logits_test=logits,
    #     atol=1e-2,
    #     rtol=3e-2,
    #     assert_close=True,
    #     log_to_console=True,
    #     msg=f"Logit differences between nano vLLM xLSTM large and reference implementation with dtype {dtype_string}",
    # )

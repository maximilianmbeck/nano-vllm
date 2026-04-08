import json
import logging
from dataclasses import asdict

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams
from nanovllm.models.xlstm_large import (
    create_xlstm_large_model_config,
    xLSTMLargeForCausalLM,
)
from nanovllm.utils.context import get_context, set_context
from nanovllm.utils.loader import load_model, safetensors_to_state_dict, save_model

try:
    from xlstm.xlstm_large.model import xLSTMLarge as xLSTMLargeRef
    from xlstm.xlstm_large.model import xLSTMLargeConfig as xLSTMLargeConfigRef

except ImportError:
    raise ImportError("Please install xlstm package to run the xLSTM large tests.")

from .utils.check_diffs import check_diffs_logits
from .utils.model_forward import (
    compute_logit_diffs_for_tp,
    create_sequences_and_positions,
)

LOGGER = logging.getLogger(__name__)

# XLSTM_7B_CKPT_PATH = "/nfs-gpu/xlstm-distillation/work_max/models/2602/xlstm_7b"
XLSTM_7B_CKPT_PATH = "/nfs-gpu/users_work/beck/cache/huggingface/hub/models--NX-AI--xLSTM-7b/snapshots/9dc507bd0939cf372a4a4f667335651d8e49dddb"


def setup_xlstm_large(
    checkpoint_folder: str, overwrite_checkpoints: bool = False, tp_size: int = 1
) -> tuple[LLM, AutoTokenizer]:

    tokenizer = AutoTokenizer.from_pretrained(XLSTM_7B_CKPT_PATH, use_fast=True)
    xlstm_ref, xlstm_ref_config = instantiate_xlstm_large_ref_model(
        config=xLSTMLargeConfigRef(
            embedding_dim=1024,
            num_heads=4,
            num_blocks=4,
            vocab_size=tokenizer.vocab_size,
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

    llm = LLM(
        model_type="xlstm_large",
        checkpoint_path=checkpoint_folder,
        enforce_eager=True,
        tensor_parallel_size=tp_size,
        tokenizer=tokenizer,
    )
    return llm, tokenizer


def instantiate_xlstm_large_ref_model(
    config: xLSTMLargeConfigRef, overwrite_checkpoints: bool, checkpoint_folder: str
) -> tuple[xLSTMLargeRef, xLSTMLargeConfigRef]:
    if checkpoint_folder.exists() and not overwrite_checkpoints:
        # Load the config
        with open(checkpoint_folder / "config.json", "rb") as f:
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


def test_xlstm_large_generation(
    test_output_folder,
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    examples_qwen3_0_6B,  # Reusing the same examples as qwen3 for generation testing since we don't have reference generations for xlstm large yet
):
    checkpoint_folder = test_output_folder / "xlstm_large_checkpoints/generation/"

    llm, tokenizer = setup_xlstm_large(
        checkpoint_folder=checkpoint_folder,
        overwrite_checkpoints=False,
        tp_size=1,
    )
    LOGGER.info("Testing generation with nano vLLM xLSTM large model...")
    prompts = [
        [tokenizer.bos_token_id, *tokenizer.encode(example["prompt"])]
        for example in examples_qwen3_0_6B
    ]
    print(f"Prompts: {[tokenizer.decode(prompt) for prompt in prompts]}")
    # greedy sampling, temperature = None
    sampling_params = SamplingParams(temperature=None, max_tokens=128)

    completions = llm.generate(prompts, sampling_params)

    llm.exit()
    del llm
    torch.cuda.empty_cache()
    LOGGER.info(
        f"Generated completions: {[completion['text'] for completion in completions]}"
    )


def test_xlstm_large_scaling_law_ckpt_generation(
    test_output_folder,
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    examples_qwen3_0_6B,  # Reusing the same examples as qwen3 for generation testing since we don't have reference generations for xlstm large yet
):
    model_path = "/nfs-gpu/users_work/beck/xlstm_sclaw_ckpts/converted/xlstm_tokenparam/mlstm_v1--tokenparam--ctx-8192--params-2.78B--tokens-612.37B--id-b6nbl9yz"

    tokenizer = AutoTokenizer.from_pretrained("NX-AI/xLSTM-7b")

    llm = LLM(
        model_type="xlstm_large",
        checkpoint_path=model_path,
        enforce_eager=True,
        tensor_parallel_size=1,
        tokenizer=tokenizer,
    )
    LOGGER.info("Testing generation with nano vLLM xLSTM large model...")
    prompts = [
        [tokenizer.bos_token_id, *tokenizer.encode(example["prompt"])]
        for example in examples_qwen3_0_6B
    ]
    print(f"Prompts: {[tokenizer.decode(prompt) for prompt in prompts]}")
    # greedy sampling, temperature = None
    sampling_params = SamplingParams(temperature=None, max_tokens=128)

    completions = llm.generate(prompts, sampling_params)

    llm.exit()
    del llm
    torch.cuda.empty_cache()
    LOGGER.info(
        f"Generated completions: {[completion['text'] for completion in completions]}"
    )


def test_cache_allocation(
    test_output_folder,
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
):

    xlstm_ref_config = xLSTMLargeConfigRef(
        embedding_dim=1024,
        num_heads=4,
        num_blocks=4,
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
    )

    # Run the nano vLLM xLSTM large model
    xlstm_large_config = create_xlstm_large_model_config(asdict(xlstm_ref_config))
    xlstm_large = xLSTMLargeForCausalLM(xlstm_large_config, tp_rank=0, tp_size=1)
    xlstm_large.to(device="cuda", dtype=torch.float16)

    LOGGER.info("Testing cache allocation for nano vLLM xLSTM large model...")
    LOGGER.info(f"Cache size in bytes: {xlstm_large.get_cache_size_in_bytes()}")

    allocated_caches = xlstm_large.allocate_cache(num_cache_blocks=13)
    assert len(allocated_caches) == xlstm_large_config.num_blocks
    total_cache_size_acc = 0
    for layer_idx, cache_dict in allocated_caches.items():
        layer_cache_size = sum(
            tensor.numel() * tensor.element_size() for tensor in cache_dict.values()
        )
        total_cache_size_acc += layer_cache_size
        LOGGER.info(f"Layer {layer_idx} cache size: {layer_cache_size} bytes")
        for tensor_name, tensor in cache_dict.items():
            LOGGER.info(
                f"Layer {layer_idx} - {tensor_name}: shape={tensor.shape}, dtype={tensor.dtype}, device={tensor.device}, bytes={tensor.numel() * tensor.element_size()}"
            )
            assert tensor.shape[0] == 13, (
                f"Cache tensor {tensor_name} in layer {layer_idx} has insufficient cache blocks allocated: expected at least 13, got {tensor.shape[0]}"
            )
    assert total_cache_size_acc == xlstm_large.get_cache_size_in_bytes() * 13, (
        f"Total cache size mismatch: expected {xlstm_large.get_cache_size_in_bytes() * 13} bytes, got {total_cache_size_acc} bytes"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU.")
@pytest.mark.parametrize("seq_lens", [[2, 17, 5, 33], [1, 1, 1, 1]])
def test__xlstm_ref_logit_match__no_tp(
    test_output_folder,
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    seq_lens: list,
    dtype_string: str = "float16",
    overwrite_checkpoints: bool = True,
) -> None:
    torch.manual_seed(42)
    checkpoint_folder = test_output_folder / "xlstm_large_checkpoints/logit_match/"
    xlstm_ref, xlstm_ref_config = instantiate_xlstm_large_ref_model(
        config=xLSTMLargeConfigRef(
            embedding_dim=1024,
            num_heads=4,
            num_blocks=4,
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

    # Allocate more than enough cache blocks for the test sequences
    cache_dict = xlstm_large.allocate_cache(num_cache_blocks=100)

    input_ids = input_ids.to(device="cuda", dtype=torch.int64, non_blocking=True)
    positions = positions.to(device="cuda", dtype=torch.int64, non_blocking=True)
    cu_seqlens = cu_seqlens.to(device="cuda", dtype=torch.int32, non_blocking=True)
    # Dummy cache block table for testing. We add an offset of 10 to ensure the cache slot indices go beyond the number of seqs.
    cache_block_table = (
        torch.arange(len(seq_lens), device="cuda", dtype=torch.int32) + 10
    )
    cache_block_table = cache_block_table.to(
        device="cuda", dtype=torch.int32, non_blocking=True
    )

    set_context(
        is_prefill=True,
        cu_seqlens_q=cu_seqlens,
        max_seqlen_q=max_seqlen,
        return_all_logits=True,
        cache_block_table=cache_block_table,
    )
    LOGGER.info(f"Context set, running forward pass: {get_context()}")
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
@pytest.mark.parametrize("seq_lens", [[2, 17, 53, 33], [1, 1, 1, 1, 1]])
def test_xlstm_large_logits_tp(
    test_output_folder,
    test_session_folder,
    tp_size: int,  # = 2,
    seq_lens: list[int],  # = [1, 1, 1, 1, 1],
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
        logfile=test_session_folder / "pytest.log",
    )

    if tp_size == 2:
        np.testing.assert_allclose(
            metrics_results["float16"]["topk-1_index_match"], 1.0, rtol=1e-3
        )
        np.testing.assert_allclose(
            metrics_results["float16"]["topk-5_index_match"], 1.0, rtol=1e-3
        )
        np.testing.assert_allclose(
            metrics_results["bfloat16"]["topk-1_index_match"], 1.0, atol=0.01, rtol=1e-3
        )
        assert metrics_results["bfloat16"]["topk-5_index_match"] > 0.836


def test_xlstm_large_xlstm7b_generation(
    test_output_folder,
    test_session_folder,  # Does logger setup and provides a unique folder for this test session
    examples_qwen3_0_6B,  # Reusing the same examples as qwen3 for generation testing since we don't have reference generations for xlstm large yet
):
    from pathlib import Path

    from nanovllm.models.xlstm_large import create_xlstm_large_model_config

    tokenizer = AutoTokenizer.from_pretrained(XLSTM_7B_CKPT_PATH, use_fast=True)

    with open(Path(XLSTM_7B_CKPT_PATH) / "config.json") as f:
        config_dict = json.load(f)

    xlstm_large_config = create_xlstm_large_model_config(config_dict)
    xlstm_large_config.chunkwise_kernel = "chunkwise--triton_limit_chunk"  # TODO: there is a core dump with xl_chunk kernel, need to investigate further

    llm = LLM(
        model_type="xlstm_large",
        model_config=xlstm_large_config,
        checkpoint_path=XLSTM_7B_CKPT_PATH,
        enforce_eager=True,
        tensor_parallel_size=1,  # 2 also works
        tokenizer=tokenizer,
    )

    LOGGER.info(
        "Testing loading of Hugging Face xLSTM 7B checkpoint with nano vLLM xLSTM large model..."
    )
    # NOTE: we need the bos_token_id to be the first token, because this is how the model was pretrained.
    prompts = [
        [tokenizer.bos_token_id] + tokenizer.encode(example["prompt"])
        for example in examples_qwen3_0_6B
    ]
    print(prompts)
    # greedy sampling, temperature = None
    sampling_params = SamplingParams(temperature=None, max_tokens=256)

    completions = llm.generate(prompts, sampling_params)

    LOGGER.info(f"Prompts: {[example['prompt'] for example in examples_qwen3_0_6B]}")
    LOGGER.info(
        f"Generated completions: {[completion['text'] for completion in completions]}"
    )

    llm.exit()
    del llm
    torch.cuda.empty_cache()

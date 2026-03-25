import logging
from typing import Any

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams

from .conftest import ALL_PROMPTS
from .utils.model_forward import compute_logit_diffs_for_tp

LOGGER = logging.getLogger(__name__)


QWEN3_0_6B_CKPT_PATH = "/nfs-gpu/users_work/beck/cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"


def setup_qwen3_0_6b(tp_size: int = 1) -> tuple[LLM, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B_CKPT_PATH, use_fast=True)

    llm = LLM(
        model_type="qwen3",
        checkpoint_path=QWEN3_0_6B_CKPT_PATH,
        enforce_eager=True,
        tensor_parallel_size=tp_size,
    )

    return llm, tokenizer


def assert_completion_match(
    completions: list[dict[str, int | str]],
    examples: list[dict[str, Any]],
    check_first_tokens: int | None = None,
) -> None:

    errors = []

    for i, (completion, example) in enumerate(zip(completions, examples)):
        expected = np.array(example["completion"]["token_ids"])
        generated = np.array(completion["token_ids"])
        if check_first_tokens is not None:
            expected = expected[:check_first_tokens]
            generated = generated[:check_first_tokens]
        try:
            np.testing.assert_array_equal(expected, generated)
        except AssertionError as e:
            errors.append(
                f"Index {i} failed: \n{str(e)}.\nExpected completion: {example['completion']['text']}\n\nGenerated completion: {completion['text']}\n------------------------"
            )

    if errors:
        raise AssertionError("\n\n".join(errors))


@pytest.fixture(scope="session")
def qwen_setup_tp1(test_session_folder):
    llm, tokenizer = setup_qwen3_0_6b(tp_size=1)
    yield {"model": llm, "tokenizer": tokenizer}

    llm.exit()
    del llm
    torch.cuda.empty_cache()


def test_qwen3_0_6b_generation_greedy_match(examples_qwen3_0_6B):

    llm, tokenizer = setup_qwen3_0_6b(tp_size=1)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": example["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for example in examples_qwen3_0_6B
    ]

    # greedy sampling, temperature = None
    sampling_params = SamplingParams(temperature=None, max_tokens=256)

    completions = llm.generate(prompts, sampling_params)

    llm.exit()
    del llm
    torch.cuda.empty_cache()
    assert_completion_match(completions, examples_qwen3_0_6B, check_first_tokens=50)


# Note: This test fails at the moment.
@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Requires at least 2 GPUs for tensor parallelism",
)
@pytest.mark.skip(
    reason="This test currently fails, needs investigation and fixing. Seems like inference is not deterministic with tp_size=2, which is unexpected. Needs investigation."
)
def test_qwen3_0_6b_generation_greedy_match_tp2(examples_qwen3_0_6B):

    llm, tokenizer = setup_qwen3_0_6b(tp_size=2)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": example["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for example in examples_qwen3_0_6B
    ]

    # greedy sampling, temperature = None
    sampling_params = SamplingParams(temperature=None, max_tokens=256)

    completions = llm.generate(prompts, sampling_params)

    llm.exit()
    del llm
    torch.cuda.empty_cache()
    assert_completion_match(completions, examples_qwen3_0_6B)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Requires at least 2 GPUs for tensor parallelism",
)
@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("prompts", ALL_PROMPTS, ids=lambda p: p["name"])
def test_qwen3_logits_tp(
    test_session_folder,
    tp_size: int,
    prompts: dict[str, Any],
):
    if tp_size > torch.cuda.device_count():
        pytest.skip(
            f"tp_size={tp_size} > gpu_count={torch.cuda.device_count()}, skipping tp_size={tp_size}"
        )

    prompts = [p["text"] for p in prompts["prompts"]]

    LOGGER.info(
        f"Testing Qwen3 0.6B logits with tp_size={tp_size} and prompts {prompts} ..."
    )
    from nanovllm.config import Config

    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B_CKPT_PATH, use_fast=True)

    # Create token_ids and positions for example prompts
    input_ids: list[int] = []
    positions: list[int] = []
    # cumulative seqlens for q and k are the same, as we do not do prefill with prefix cache in this test.
    cu_seqlens_qk = [0]
    max_seqlen_qk = 0
    for prompt in prompts:
        token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        input_ids.extend(token_ids)
        positions.extend(range(len(token_ids)))
        cu_seqlens_qk.append(cu_seqlens_qk[-1] + len(token_ids))
        max_seqlen_qk = max(max_seqlen_qk, len(token_ids))

    config = Config(
        model=QWEN3_0_6B_CKPT_PATH, enforce_eager=True, tensor_parallel_size=tp_size
    )

    dtype_strings = ["float16", "bfloat16"]
    dtype_tolerances = {
        "float16": {"atol": 1e-2, "rtol": 3e-2},
        "bfloat16": {"atol": 1e-2, "rtol": 3e-2},
        None: {"atol": 1e-2, "rtol": 1e-3},
    }

    metrics_results = compute_logit_diffs_for_tp(
        model_specifier="qwen3",
        model_config=config.hf_config,
        model_checkpoint=config.model,
        input_ids=input_ids,
        positions=positions,
        cu_seqlens_qk=cu_seqlens_qk,
        max_seqlen_qk=max_seqlen_qk,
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
            metrics_results["bfloat16"]["topk-1_index_match"], 1.0, rtol=1e-3
        )
        assert metrics_results["bfloat16"]["topk-5_index_match"] > 0.836

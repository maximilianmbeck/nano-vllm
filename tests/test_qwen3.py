import logging

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams

LOGGER = logging.getLogger(__name__)


QWEN3_0_6B_CKPT_PATH = "/nfs-gpu/users_work/beck/cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"


def setup_qwen3_0_6b(tp_size: int = 1) -> tuple[LLM, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B_CKPT_PATH, use_fast=True)

    llm = LLM(QWEN3_0_6B_CKPT_PATH, enforce_eager=True, tensor_parallel_size=tp_size)

    return llm, tokenizer


def assert_completion_match(completions, examples) -> None:

    for completion, example in zip(completions, examples):
        expected = np.array(example["completion"]["token_ids"])
        generated = np.array(completion["token_ids"])

        np.testing.assert_array_equal(expected, generated)


@pytest.fixture(scope="session")
def qwen_setup_tp1():
    llm, tokenizer = setup_qwen3_0_6b(tp_size=1)
    yield {"model": llm, "tokenizer": tokenizer}

    llm.exit()
    del llm
    torch.cuda.empty_cache()


def test_qwen3_0_6b_generation_greedy_match():

    from .data import examples_qwen3_0_6B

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
    assert_completion_match(completions, examples_qwen3_0_6B)


# Note: This test fails at the moment.
@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Requires at least 2 GPUs for tensor parallelism",
)
def test_qwen3_0_6b_generation_greedy_match_tp2():

    from .data import examples_qwen3_0_6B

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

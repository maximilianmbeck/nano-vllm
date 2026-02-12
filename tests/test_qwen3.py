import pytest
import logging
import torch
from transformers import AutoTokenizer
from nanovllm import LLM, SamplingParams
import numpy as np

LOGGER = logging.getLogger(__name__)


QWEN3_0_6B_CKPT_PATH = "/nfs-gpu/users_work/beck/cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"


@pytest.fixture(scope="session")
def qwen_setup():
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B_CKPT_PATH, use_fast=True)

    llm = LLM(QWEN3_0_6B_CKPT_PATH, enforce_eager=True, tensor_parallel_size=1)
    yield {"model": llm, "tokenizer": tokenizer}

    llm.exit()
    del llm
    torch.cuda.empty_cache()


def test_qwen3_0_6b_generation_greedy_match(qwen_setup):

    from .data import examples_qwen3_0_6B

    llm, tokenizer = qwen_setup["model"], qwen_setup["tokenizer"]
    print(llm)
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

    for completion, example in zip(completions, examples_qwen3_0_6B):
        expected = np.array(example["completion"]["token_ids"])
        generated = np.array(completion["token_ids"])

        np.testing.assert_array_equal(expected, generated)

from types import SimpleNamespace

import torch

import nanovllm.engine.model_runner as model_runner_module
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence


class FakeCudaTensor:
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def cuda(self, non_blocking=True):
        return self

    def __getattr__(self, name):
        return getattr(self.tensor, name)


def _patch_tensor_creation(monkeypatch):
    orig_tensor = torch.tensor

    def fake_tensor(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return FakeCudaTensor(orig_tensor(*args, **kwargs))

    monkeypatch.setattr(model_runner_module.torch, "tensor", fake_tensor)


def _make_runner(
    has_attention_cache: bool, has_fixed_cache: bool, enable_prefix_cache: bool
):
    runner = ModelRunner.__new__(ModelRunner)
    runner.block_size = 4
    runner.config = SimpleNamespace(
        has_attention_cache=has_attention_cache,
        has_fixed_cache=has_fixed_cache,
        enable_prefix_cache=enable_prefix_cache,
    )
    runner.prepared_context = None

    def capture_context(**kwargs):
        runner.prepared_context = kwargs

    runner.prepare_and_set_context = capture_context
    runner.prepare_block_tables = ModelRunner.prepare_block_tables.__get__(
        runner, ModelRunner
    )
    runner.prepare_cache_block_table = ModelRunner.prepare_cache_block_table.__get__(
        runner, ModelRunner
    )
    return runner


def test_prepare_prefill_without_attention_blocks(monkeypatch):
    _patch_tensor_creation(monkeypatch)

    old_block_size = Sequence.block_size
    Sequence.block_size = 4
    try:
        runner = _make_runner(
            has_attention_cache=False,
            has_fixed_cache=True,
            enable_prefix_cache=False,
        )
        seq = Sequence([1, 2, 3, 4, 5])
        seq.cache_block_idx = 3

        input_ids, positions = ModelRunner.prepare_prefill(runner, [seq])

        assert input_ids.tolist() == [1, 2, 3, 4, 5]
        assert positions.tolist() == [0, 1, 2, 3, 4]
        assert runner.prepared_context["slot_mapping"] == []
        assert runner.prepared_context["block_tables"] is None
        assert runner.prepared_context["cache_block_table"].tolist() == [3]
    finally:
        Sequence.block_size = old_block_size


def test_prepare_decode_without_attention_blocks(monkeypatch):
    _patch_tensor_creation(monkeypatch)

    old_block_size = Sequence.block_size
    Sequence.block_size = 4
    try:
        runner = _make_runner(
            has_attention_cache=False,
            has_fixed_cache=True,
            enable_prefix_cache=False,
        )
        seq = Sequence([7, 8, 9])
        seq.cache_block_idx = 1

        input_ids, positions = ModelRunner.prepare_decode(runner, [seq])

        assert input_ids.tolist() == [9]
        assert positions.tolist() == [2]
        assert runner.prepared_context["slot_mapping"] == []
        assert runner.prepared_context["block_tables"] is None
        assert runner.prepared_context["cache_block_table"].tolist() == [1]
    finally:
        Sequence.block_size = old_block_size

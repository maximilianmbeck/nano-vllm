import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from dacite import from_dict
from transformers import PretrainedConfig


class ModelConfigBase(ABC):
    @property
    @abstractmethod
    def max_model_len(self) -> int:
        """Maximum model sequence length."""
        pass


@dataclass
class CacheConfig:
    kv_cache_block_size: int


@dataclass
class Config:
    model_type: str
    """The model type, e.g. "qwen3". If not specified, will be inferred from the model checkpoint directory name or the config file."""

    checkpoint_path: str | None = None
    """Path to the model checkpoint. Should be a local directory containing the model weights and config files."""

    max_num_batched_tokens: int = 16384
    """Maximum number of tokens to generate for each sequence. Will be used in the sampling process."""

    max_num_seqs: int = 512
    """Maximum number of sequences to batch together in a single prefill or decode inference step."""

    max_model_len: int = 4096
    """Maximum model sequence length used by the engine."""

    model_dtype: str = "bfloat16"
    """The data type to use for the model weights and activations. Should be one of "float16", "bfloat16", or "float32"."""

    gpu_memory_utilization: float = 0.9
    """The target GPU memory utilization for the model runner processes.
    Will be used to determine how many blocks to allocate for each sequence in the block manager.
    """

    tensor_parallel_size: int = 1
    """Tensor parallel world size."""

    enforce_eager: bool = False
    """Whether to enforce eager execution and disable graph capture."""

    model_config: ModelConfigBase | None = None
    """Loaded Hugging Face or custom model config."""

    eos: int = -1
    """End of sequence token id. Will be set after loading the tokenizer in the LLMEngine."""

    kv_cache_block_size: int = 256
    """KV cache block size."""

    num_kv_cache_blocks: int = -1
    """Number of KV cache blocks; -1 means auto-calculate with the GPU memory utilization used during warmup."""

    num_fixed_cache_blocks: int = -1
    """Number of fixed-state cache blocks; -1 means use the same capacity as the KV cache blocks."""

    enable_prefix_cache: bool = True
    """Whether prefix cache deduplication is enabled for attention blocks."""

    has_attention_cache: bool = False
    """Whether the loaded model uses attention-style per-token cache blocks."""

    has_fixed_cache: bool = False
    """Whether the loaded model uses fixed-size per-sequence cache slots."""

    def __post_init__(self):
        if self.checkpoint_path is not None:
            assert os.path.isdir(self.checkpoint_path)
        assert self.kv_cache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.max_num_batched_tokens >= self.max_model_len

    def get_max_model_len(self) -> int:
        if self.model_config is not None:
            return min(self.max_model_len, self.model_config.max_model_len)
        return self.max_model_len

    def get_model_config(self) -> ModelConfigBase:
        if self.model_config is not None:
            return self.model_config

        assert self.checkpoint_path is not None, (
            "checkpoint path must be specified in Config if model_config is not provided"
        )
        from nanovllm.models import get_model_class

        model_class = get_model_class(self.model_type)
        assert hasattr(model_class, "config_class"), (
            f"Model class {model_class} must have a config_class attribute pointing to the model config dataclass."
        )

        model_config_class = model_class.config_class

        if issubclass(model_config_class, PretrainedConfig):
            self.model_config = PretrainedConfig.from_pretrained(self.checkpoint_path)
        else:
            with open(Path(self.checkpoint_path) / "config.json") as f:
                config_dict = json.load(f)

            if hasattr(model_class, "config_from_dict_fn"):
                self.model_config = model_class.config_from_dict_fn(config_dict)
            else:
                self.model_config = from_dict(model_config_class, config_dict)
        return self.model_config

    def get_cache_config(self) -> CacheConfig:
        return CacheConfig(kv_cache_block_size=self.kv_cache_block_size)

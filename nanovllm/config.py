import os
from dataclasses import dataclass

from transformers import AutoConfig


@dataclass
class Config:
    model: str
    """Path to the model checkpoint. Should be a local directory containing the model weights and config files."""

    max_num_batched_tokens: int = 16384
    """Maximum number of tokens to generate for each sequence. Will be used in the sampling process."""

    max_num_seqs: int = 512
    """Maximum number of sequences to batch together in a single prefill or decode inference step."""

    max_model_len: int = 4096
    """Maximum model sequence length used by the engine."""

    gpu_memory_utilization: float = 0.9
    """The target GPU memory utilization for the model runner processes.

    Will be used to determine how many blocks to allocate for each sequence in the block manager.
    """

    tensor_parallel_size: int = 1
    """Tensor parallel world size."""

    enforce_eager: bool = False
    """Whether to enforce eager execution and disable graph capture."""

    hf_config: AutoConfig | None = None
    """Loaded Hugging Face model config."""

    eos: int = -1
    """End of sequence token id. Will be set after loading the tokenizer in the LLMEngine."""

    kvcache_block_size: int = 256
    """KV cache block size."""

    num_kvcache_blocks: int = -1
    """Number of KV cache blocks; -1 means auto-calculate with the GPU memory utilization used during warmup."""

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(
            self.max_model_len, self.hf_config.max_position_embeddings
        )
        assert self.max_num_batched_tokens >= self.max_model_len

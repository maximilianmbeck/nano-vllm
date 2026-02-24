import math
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

import torch
from torch import nn

# After refactoring, this test must still pass: pytest tests/test_qwen3.py::test_qwen3_0_6b_generation_greedy_match -s -q


class RotaryType(Enum):
    DEFAULT = "default"
    LLAMA3 = "llama3"


@dataclass
class RotaryEmbeddingConfig:
    head_size: int
    rope_theta: float
    rope_type: str = "default"
    max_position_embeddings: int = 4096 * 32  # = 131072
    extra_args: dict | None = None


def _compute_inv_freq_default(config: RotaryEmbeddingConfig) -> torch.Tensor:
    head_size = config.head_size
    base = config.rope_theta
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_size, 2, dtype=torch.float) / head_size)
    )
    return inv_freq


def _compute_inv_freq_llama3(config: RotaryEmbeddingConfig) -> torch.Tensor:
    """Computes the inverse frequencies for with the llama3 scaling.

    This code is based on the huggingface implementation of llama3 rope scaling.
    """
    assert config.extra_args is not None, (
        "extra_args must be provided for llama3 rope type"
    )
    inv_freq = _compute_inv_freq_default(config)

    factor = config.extra_args["factor"]  # `8` in the original implementation
    low_freq_factor = config.extra_args[
        "low_freq_factor"
    ]  # `1` in the original implementation
    high_freq_factor = config.extra_args[
        "high_freq_factor"
    ]  # `4` in the original implementation
    old_context_len = config.extra_args[
        "original_max_position_embeddings"
    ]  # `8192` in the original implementation

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor

    wavelen = 2 * math.pi / inv_freq
    # wavelen < high_freq_wavelen: do nothing
    # wavelen > low_freq_wavelen: divide by factor
    inv_freq_llama = torch.where(
        wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
    )
    # otherwise: interpolate between the two, using a smooth factor
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    smoothed_inv_freq = (
        1 - smooth_factor
    ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)

    return inv_freq_llama


ROTARY_TYPE_TO_INV_FREQ_FN = {
    RotaryType.DEFAULT.value: _compute_inv_freq_default,
    RotaryType.LLAMA3.value: _compute_inv_freq_llama3,
}


def _compute_inv_freq(config: RotaryEmbeddingConfig) -> torch.Tensor:
    rotary_type = RotaryType(config.rope_type)
    return ROTARY_TYPE_TO_INV_FREQ_FN[rotary_type.value](config)


def compute_rotary_cos_sin_cache(
    config: RotaryEmbeddingConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes the cosine and sine cache for rotary embeddings based on the provided configuration.

    Returns:
        cos, sin: tensors of shape (max_position_embeddings, head_size) containing the cosine and sine values for rotary embeddings.
    """
    max_position_embeddings = config.max_position_embeddings
    t = torch.arange(max_position_embeddings, dtype=torch.float)
    inv_freq = _compute_inv_freq(config)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return cos, sin


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):
    config_class = RotaryEmbeddingConfig

    def __init__(
        self,
        config: RotaryEmbeddingConfig,
    ) -> None:
        super().__init__()
        self.config = config
        cos, sin = compute_rotary_cos_sin_cache(config)
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(1)
def get_rope(
    head_size: int,
    rope_theta: float,
    max_position_embeddings: int = 4096 * 32,
    rope_type: str = "default",
    factor: float | None = None,
    low_freq_factor: float | None = None,
    high_freq_factor: float | None = None,
    original_max_position_embeddings: int | None = None,
):
    config = RotaryEmbeddingConfig(
        head_size=head_size,
        rope_theta=rope_theta,
        max_position_embeddings=max_position_embeddings,
        rope_type=rope_type,
        extra_args={
            "factor": factor,
            "low_freq_factor": low_freq_factor,
            "high_freq_factor": high_freq_factor,
            "original_max_position_embeddings": original_max_position_embeddings,
        }
        if rope_type == RotaryType.LLAMA3.value
        else None,
    )
    rotary_emb = RotaryEmbedding(config)
    return rotary_emb

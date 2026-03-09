"""Attention module for computing self-attention with flash attention and
managing the KV cache for both prefill and decode steps.

Multi-turn conversation is supported via prefix cache.

"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from torch import nn

from nanovllm.layers.interface import Cache, CacheState
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """
    Copies the key and value tensors to the kv cache according to the slot mapping.
    The slot mapping indicates the actual cache slot indices in the allocated kv cache.
    """
    # N = number of tokens
    N, num_heads, head_size = key.shape
    D = num_heads * head_size
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_size and value.stride(1) == head_size
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    # Naively parallelize over tokens, copy the key and value tensors to the kv cache according to the slot mapping.
    store_kvcache_kernel[(N,)](
        key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D
    )


@dataclass
class KVCacheState(CacheState):
    block_size: int

    # The KV cache is stateless for now


class KVCache(Cache[KVCacheState]):
    def __init__(self, num_heads_kv: int, head_size: int, block_size: int):
        self.num_heads_kv = num_heads_kv
        self.head_size = head_size
        self.block_size = block_size
        self.num_cache_blocks: int | None = None

        self._cache_state = KVCacheState(block_size=block_size)

        # shape: (num_cache_blocks, block_size, num_heads_kv, head_size)
        self.k_cache = torch.tensor([])
        self.v_cache = torch.tensor([])

    @classmethod
    def tensor_names(cls) -> list[str]:
        return ["k_cache", "v_cache"]

    def tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        assert self.num_cache_blocks is not None, (
            "Cache must be allocated before getting tensor shapes."
        )
        return {
            "k_cache": (
                self.num_cache_blocks,
                self.block_size,
                self.num_heads_kv,
                self.head_size,
            ),
            "v_cache": (
                self.num_cache_blocks,
                self.block_size,
                self.num_heads_kv,
                self.head_size,
            ),
        }

    def allocate_cache(
        self,
        num_cache_blocks: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        self.num_cache_blocks = num_cache_blocks
        cache_shape = (
            num_cache_blocks,
            self.block_size,
            self.num_heads_kv,
            self.head_size,
        )
        self.k_cache = torch.empty(cache_shape, dtype=dtype, device=device)
        self.v_cache = torch.empty(cache_shape, dtype=dtype, device=device)

        return {
            cache_tensor_name: getattr(self, cache_tensor_name)
            for cache_tensor_name in self.tensor_names()
        }

    def load_cache_(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        slot_mapping: torch.Tensor,
        is_prefill: bool,
        has_prefix: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # shape kv: (N, num_kv_heads, head_size)
        if self.is_cache_allocated:
            # If cache is already allocated, we can directly use the allocated cache tensors.
            store_kvcache(key, value, self.k_cache, self.v_cache, slot_mapping)
        if is_prefill and not has_prefix:
            return key, value
        else:
            # shape: (N_kv_cache_slots, block_size, num_kv_heads, head_size)
            return self.k_cache, self.v_cache

    def update_cache(self, *args, **kwargs):
        # The cache is updated in place in the load_cache_ method, so we don't need to do anything here.
        pass

    def reset(self, *args, **kwargs):
        # The cache does not need to be reset. It will be overwritten in place in the load_cache_ method.
        pass


@dataclass
class AttentionConfig:
    num_heads_q: int
    num_heads_kv: int
    head_size: int
    attn_scaling: float
    kv_cache_block_size: int


class Attention(nn.Module):
    config_class = AttentionConfig

    def __init__(
        self,
        config: AttentionConfig,
    ):
        super().__init__()
        self.config = config
        # The kv cache is allocated in the ModelRunner in the allocate_kv_cache method
        self.cache = KVCache(
            num_heads_kv=config.num_heads_kv,
            head_size=config.head_size,
            block_size=config.kv_cache_block_size,
        )

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        # shape q: (N, num_heads, head_size), kv: (N, num_kv_heads, head_size)
        context = get_context()
        # has_prefix is true in multi-turn conversations. We need to use block tables for flash attention.
        k_cache, v_cache = self.cache.load_cache_(
            key=k,
            value=v,
            slot_mapping=context.slot_mapping,
            is_prefill=context.is_prefill,
            has_prefix=context.block_tables is not None,
        )

        if context.is_prefill:
            if context.block_tables is not None:  # prefix cache
                # In case of prefix cache (multi-turn conversation), we need to use block tables for flash attention.
                # shape: (N_kv_cache_slots, block_size, num_kv_heads, head_size)
                assert k_cache.shape[1:] == (
                    self.config.kv_cache_block_size,
                    self.config.num_heads_kv,
                    self.config.head_size,
                )
            o = flash_attn_varlen_func(
                q,
                k_cache,
                v_cache,
                max_seqlen_q=context.max_seqlen_q,
                cu_seqlens_q=context.cu_seqlens_q,
                max_seqlen_k=context.max_seqlen_k,
                cu_seqlens_k=context.cu_seqlens_k,
                softmax_scale=self.config.attn_scaling,
                causal=True,
                block_table=context.block_tables,
            )
        else:  # decode
            o = flash_attn_with_kvcache(
                q.unsqueeze(1),
                k_cache,
                v_cache,
                cache_seqlens=context.context_lens,
                block_table=context.block_tables,
                softmax_scale=self.config.attn_scaling,
                causal=True,
            )
        return o

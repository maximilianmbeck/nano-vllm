import re
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Generic, Protocol, TypeVar, runtime_checkable

import torch
from torch import nn

from nanovllm.config import CacheConfig


@runtime_checkable
class CacheState(Protocol):
    """
    Protocol for the cache state, which contains meta information about the cache such as cache_lens or cache_idxs for swa cache.
    The cache state is typically identical across layers, and can be used to amortize cache state updates across layers, and to move the cache state update calculation out of the critical path of the forward pass of the layer.
    """

    pass


TCacheState = TypeVar("TCacheState", bound=CacheState)


class Cache(ABC, Generic[TCacheState]):
    """Abstract base class for cache used in sequence mix layers.

    It assumes:
    - The Cache operates at the layer level (not model level), i.e. each layer has its own cache, and the cache is not shared across layers.
      (Though, cache sharing could be implemented on top of this interface, if needed.)

    - A cache has an arbitrary number of tensors, which can be used to store intermediate results during inference.
      The cache tensors can have different shapes, but the same device and dtype.

    - A cache has a cache state, which determines cache meta information such as cache_lens
      (the current length of the cache for each sequence in the batch) or cache_idxs for swa cache.
      --> The cache state is typically identical across layers.
      --> We abstract the cache state to amortize cache state updates across layers, and to move the cache state update calculation out of the critical path of the forward pass of the layer.

    - Every cache has a fixed number of cache blocks, which indicates the maximum number of sequences that can be processed in parallel.
      The cache blocks are stacked in a specific dimension of the cache tensors, which is determined by the implementation of the cache.
      --> The cache block dimension is the same for all cache tensors in the same cache.
      --> Every cache "sees" the cache of all sequences, e.g., cache blocks, in the batch, and the cache update is done for all sequences in the batch at once.
      --> The sequence logic should be handled outside the cache, e.g., by maintaining a mapping from sequence idx to cache block idx, and updating this mapping when sequences are finished and new sequences are added.
      --> The block_idx maps from to the respective cache for a sequence in the batch.


    Some design considerata:
    - We want to have the tensors explicitly defined in the underlying cache implementation.
    - We (probably) prefer individual cache tensors per layer, instead of a monolithic cache tensor for all layers, for better modularity and flexibility.
    - The cache can be allocated from outside the module: Then the cache is `initialized` with the pointers to these tensor,
      or the cache can be allocated internally by the module itself (main use case for testing).
      --> We say we "initialize" the cache tensors when are allocated from outside and passed into the cache, and we "allocate" when the cache tensors are allocated from inside the cache.
    """

    requires_attention_blocks: bool = False
    requires_fixed_cache_blocks: bool = False

    @property
    def cache_state(self) -> TCacheState:
        """
        Returns the cache state, which contains meta information about the cache such as cache_lens or cache_idxs for swa cache.
        The cache state is typically identical across layers, and can be used to amortize cache state updates across layers, and to move the cache state update calculation out of the critical path of the forward pass of the layer.
        """
        return self._cache_state

    @cache_state.setter
    def cache_state(self, cache_state: TCacheState) -> None:
        """
        Sets the cache state, which contains meta information about the cache such as cache_lens or cache_idxs for swa cache.
        The cache state is typically identical across layers, and can be used to amortize cache state updates across layers, and to move the cache state update calculation out of the critical path of the forward pass of the layer.
        """
        self._cache_state = cache_state

    @property
    def dtype(self) -> torch.dtype:
        """
        Returns the dtype of the cache tensors.
        """
        return (
            getattr(self, self.tensor_names()[0]).dtype
            if self.is_cache_allocated
            else None
        )

    @property
    def device(self) -> torch.device:
        """
        Returns the device of the cache tensors.
        """
        return (
            getattr(self, self.tensor_names()[0]).device
            if self.is_cache_allocated
            else None
        )

    @classmethod
    @abstractmethod
    def tensor_names(cls) -> list[str]:
        """
        Returns the names of the cache tensors. The order of the tensor names should be consistent with the order of the cache tensors in the cache methods (e.g. the tensors returned by the `load_cache_` or received by the `update_cache` and `initialize_cache` method).
        """
        pass

    @abstractmethod
    def tensor_shapes(cls) -> dict[str, tuple[int, ...]]:
        """
        Returns the shapes of the cache tensors, excluding the cache block dimension. The keys of the dictionary should be the tensor names returned by the `tensor_names` method.
        """
        pass

    def cache_block_bytes(self, dtype: torch.dtype = None) -> int:
        """Return the cache size (for one block) in bytes, which can be used to determine how many blocks to allocate for each sequence in the block manager based on the target GPU memory utilization."""
        total_bytes = 0
        dtype = dtype or self.dtype
        for _, shape in self.tensor_shapes().items():
            total_bytes += torch.tensor(shape).prod().item() * dtype.itemsize
        return total_bytes

    @property
    def is_cache_allocated(self) -> bool:
        """
        Returns whether the cache has been allocated or initialized from outside, i.e. the cache tensors are ready to be used for inference.
        """
        return all(
            getattr(self, tensor_name) is not None
            and getattr(self, tensor_name).numel() > 0
            for tensor_name in self.tensor_names()
        )

    @abstractmethod
    def reset(self, *args, **kwargs) -> None:
        """
        Resets the cache to its initial state. The arguments can be used to specify how to reset the cache.
        For example, in the mLSTM cell, we need to reset the cell state cache, the normalizer state cache, and the max state cache.
        """
        pass

    @abstractmethod
    def allocate_cache(
        self,
        num_cache_blocks: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Allocates the cache for the module. The cache is used to store intermediate results during inference.
        The number of cache blocks indicates the maximum number of sequences that can be processed in parallel.
        """
        pass

    @abstractmethod
    def load_cache_(self, *args, **kwargs) -> tuple[torch.Tensor, ...]:
        """
        Loads the cache with the given arguments. The arguments can be used to specify how to load the cache.
        If input tensors are provided, they will be modified in-place to load the cache. The method returns input tensors with the loaded cache tensors.
        For example, in the mLSTM cell, we need to load the cell state cache, the normalizer state cache, and the max state cache with the initial states.
        """
        pass

    @abstractmethod
    def update_cache(self, *args, **kwargs) -> None:
        """
        Updates the cache with the given arguments. The arguments can be used to specify how to update the cache.
        For example, in the mLSTM cell, we need to update the cell state cache, the normalizer state cache, and the max state cache with the new states after each time step.
        """
        pass


@runtime_checkable
class LayerWithCache(Protocol):
    cache: Cache | None
    cache_config: CacheConfig | None


class ModelWithCache(nn.Module):
    def iter_caches(self):
        for module in self.modules():
            if isinstance(module, LayerWithCache) and module.cache is not None:
                yield module.cache

    def has_attention_cache(self) -> bool:
        return any(cache.requires_attention_blocks for cache in self.iter_caches())

    def has_fixed_cache(self) -> bool:
        return any(cache.requires_fixed_cache_blocks for cache in self.iter_caches())

    def reset_fixed_cache_block(self, cache_block_idx: int) -> None:
        for cache in self.iter_caches():
            if cache.requires_fixed_cache_blocks:
                cache.reset(cache_block_idx)

    def allocate_cache(
        self,
        num_cache_blocks: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[int, dict[str, torch.Tensor]]:
        """
        Allocates all caches for all modules in the model.

        We parse the layer idx from the module name, and use the layer idx to determine the cache block idx to allocate the cache for.
        Assumes that every cache type occurs only once per layer, and the tensor names are unique across different cache types, so that we can use the tensor names to determine the cache type to allocate the cache for.


        Returns:
            A dictionary of cache tensors for each layer, where the keys are the layer indexes and the values are dictionaries of cache tensors for that layer.
        """
        device = next(self.parameters()).device if device is None else device
        dtype = next(self.parameters()).dtype if dtype is None else dtype

        cache_dict: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)

        layer_idx_pattern = re.compile(r"\.(\d+)\.")

        for name, module in self.named_modules():
            if isinstance(module, LayerWithCache) and module.cache is not None:
                # Parse the layer idx from the module name using regex
                match = layer_idx_pattern.search(name)
                assert match is not None, (
                    f"Module name {name} does not contain a layer index. Expected format: '.*.XXX..*' where XXX is the layer index."
                )

                layer_idx = int(match.group(1))

                module_cache = module.cache.allocate_cache(
                    num_cache_blocks, device=device, dtype=dtype
                )
                # Make sure that tensor names are unique across different cache types, so that we can use the tensor names to determine the cache type to allocate the cache for.
                for tensor_name in module_cache.keys():
                    for existing_tensor_name in cache_dict[layer_idx].keys():
                        assert tensor_name != existing_tensor_name, (
                            f"Tensor name {tensor_name} in module {name} is not unique across different cache types in layer {layer_idx}. Please make sure that tensor names are unique across different cache types, so that we can use the tensor names to determine the cache type to allocate the cache for."
                        )

                cache_dict[layer_idx].update(module_cache)

        return dict(cache_dict)

    def get_cache_size_in_bytes(self) -> int:
        """
        Returns the total cache size in bytes for all caches in the model, which can be used to determine how many blocks to allocate for each sequence in the block manager based on the target GPU memory utilization.
        """
        total_cache_size = 0
        for cache in self.iter_caches():
            if cache is not None:
                cache_dtype = cache.dtype
                if cache_dtype is None:
                    cache_dtype = next(self.parameters()).dtype
                total_cache_size += cache.cache_block_bytes(dtype=cache_dtype)
        return total_cache_size

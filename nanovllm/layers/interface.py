from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

import torch
from torch import nn


class Cache(ABC):
    @property
    @abstractmethod
    def is_cache_allocated(self) -> bool:
        """
        Returns whether the cache has been allocated.
        """
        pass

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
    ) -> None:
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


class ModuleWithCache(ABC, nn.Module):
    def allocate_cache(
        self,
        num_cache_blocks: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """
        Allocates the cache for the module. The cache is used to store intermediate results during inference.
        The number of cache blocks indicates the maximum number of sequences that can be processed in parallel.
        """
        device = next(self.parameters()).device if device is None else device
        dtype = next(self.parameters()).dtype if dtype is None else dtype

        for module in self.modules():
            if isinstance(module, LayerWithCache) and module.cache is not None:
                module.cache.allocate_cache(
                    num_cache_blocks, device=device, dtype=dtype
                )

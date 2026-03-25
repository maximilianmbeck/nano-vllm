import logging

import torch
from torch import nn

from nanovllm.layers.linear import divide

LOGGER = logging.getLogger(__name__)


class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)


class MultiHeadLayerNorm(nn.Module):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        eps: float = 1e-6,
        use_weight: bool = True,
        use_bias: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        super().__init__()
        self.tp_rank = tp_rank if tp_rank is not None else 0
        self.tp_size = tp_size if tp_size is not None else 1
        self.num_heads_total = num_heads
        self.num_heads = divide(num_heads, self.tp_size)
        self.head_size = head_size
        hidden_size = self.num_heads * head_size
        self.hidden_size = hidden_size
        self.eps = eps

        if use_weight:
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.weight.weight_loader = self.weight_loader
        else:
            self.weight = None

        if use_bias:
            self.bias = nn.Parameter(torch.zeros(hidden_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.bias = None

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        param_data = param.data
        shard_size = param_data.shape[0]
        start_idx = self.tp_rank * shard_size
        end_idx = start_idx + shard_size
        LOGGER.debug(
            f"loading mhnorm {param.shape} from {loaded_weight.shape} for rank {self.tp_rank}"
        )
        param_data.copy_(loaded_weight[start_idx:end_idx])

    @torch.compile
    def _apply_weight_bias(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            x = x * self.weight
        if self.bias is not None:
            x = x + self.bias
        return x

    @torch.compile
    def _layer_normalize(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, ..., S,..., D)
        # apply layer norm over the last dimension, i.e. D dimension
        in_dtype = x.dtype
        x = x.float()
        x_centered = x - x.mean(dim=-1, keepdim=True)
        y = x_centered * torch.rsqrt(
            x.var(dim=-1, keepdim=True, unbiased=False) + self.eps
        )
        return y.to(in_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, NH, DH = x.shape
        assert NH == self.num_heads, (
            f"Expected {self.num_heads} heads, got {NH}, input shape: {x.shape}"
        )
        assert DH == self.head_size, (
            f"Expected {self.head_size} head dimension, got {DH}, input shape: {x.shape}"
        )
        x = self._layer_normalize(x)
        # TODO check if we can fuse the reshape and weight/bias application together for better performance
        x = x.reshape(B, S, self.hidden_size)  # (B, S, NH * DH)
        x = self._apply_weight_bias(x)
        return x

    def extra_repr(self) -> str:
        return (
            f"num_heads_total={self.num_heads_total}, num_heads={self.num_heads}, head_size={self.head_size}, eps={self.eps}, "
            f"use_weight={self.weight is not None}, use_bias={self.bias is not None}, "
            f"tp_rank={self.tp_rank}, tp_size={self.tp_size}"
        )

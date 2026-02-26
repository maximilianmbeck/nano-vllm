import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank() if tp_rank is None else tp_rank
        self.tp_size = dist.get_world_size() if tp_size is None else tp_size
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader
        if bias:
            # We initialize bias weights to zeros, to enable packing linear layers with bias and without bias together by filling the bias weights with zeros when bias is not used.
            # The init overhead should be negligible since the bias weights are small compared to the weight matrix.
            self.bias = nn.Parameter(torch.zeros(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        tp_size = dist.get_world_size() if tp_size is None else tp_size
        super().__init__(
            input_size,
            divide(output_size, tp_size),
            bias,
            tp_dim=0,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, *args):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias, tp_rank, tp_size)

    def weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int
    ):
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        tp_size = dist.get_world_size() if tp_size is None else tp_size
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias, tp_rank, tp_size)

    def weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str
    ) -> None:
        """
        Loads the shard of the weight corresponding to the local tp rank and the loaded_shard_id which indicates whether the shard is for q, k or v.

        Args:
            param: the parameter to load the weight shard into.
            loaded_weight: the full weight tensor loaded from the checkpoint.
            loaded_shard_id: a string in ["q", "k", "v"] indicating whether the shard is for q, k or v.
        """
        # Select the correct shard of the local tp rank parameter weight according to the loaded_shard_id
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = (
                self.num_heads * self.head_size + self.num_kv_heads * self.head_size
            )
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # Select the tp rank shard of the full loaded weight
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        # Copy the loaded weight shard to the parameter data
        param_data.copy_(loaded_weight)


class QKVOIFParallelLinear(ColumnParallelLinear):
    """
    A TP linear layer that merges the projection of q, k, v, o-gate pre-activation, i-gate pre-activation
    and f-gate pre-activation in xLSTMLarge into one matrix for better efficiency.

    Order of the merged output: [q_proj, k_proj, v_proj, ogate_preact_proj, igate_preact_proj, fgate_preact_proj]
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads_total: int,
        head_size_v: int,
        head_size_qk: int | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        tp_size = dist.get_world_size() if tp_size is None else tp_size
        # Number of local TP rank heads:
        self.num_heads = divide(num_heads_total, tp_size)
        self.head_size_v = head_size_v
        self.head_size_qk = head_size_qk or head_size_v
        # IMPORTANT: global size here; ColumnParallelLinear will shard by tp_size.
        output_size = num_heads_total * (
            self.head_size_qk * 2  # q and k
            + self.head_size_v * 2  # v and o gate
            + 2  # i gate and f gate
        )
        # The bias is required for the i and f gates in xLSTMLarge, so we set bias to True unconditionally here.
        super().__init__(
            hidden_size, output_size, bias=True, tp_rank=tp_rank, tp_size=tp_size
        )

    def weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str
    ) -> None:
        """
        Select the tp the corresponding tp shard to the param data.
        Args:
            param: the parameter to load the weight shard into.
            loaded_weight: the full weight tensor loaded from the checkpoint.
            loaded_shard_id: a string in ["q", "k", "v", "o", "i", "f"] indicating whether the shard is for q, k, v, o-gate pre-activation, i-gate pre-activation or f-gate pre-activation.
        """
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v", "o", "i", "f"]

        # Weight shard is of shape [output_size, input_size] or [output_size] for bias
        # This works for bias and for weight because the tp_dim is 0.

        # Select the correct shard of the local tp rank parameter weight according to the loaded_shard_id
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size_qk
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_heads * self.head_size_qk
            shard_offset = self.num_heads * self.head_size_qk
        elif loaded_shard_id == "v":
            shard_size = self.num_heads * self.head_size_v
            shard_offset = self.num_heads * self.head_size_qk * 2
        elif loaded_shard_id == "o":
            shard_size = self.num_heads * self.head_size_v
            shard_offset = self.num_heads * (self.head_size_qk * 2 + self.head_size_v)
        elif loaded_shard_id == "i":
            shard_size = self.num_heads * 1
            shard_offset = self.num_heads * (
                self.head_size_qk * 2 + self.head_size_v * 2
            )
        elif loaded_shard_id == "f":
            shard_size = self.num_heads * 1
            shard_offset = self.num_heads * (
                self.head_size_qk * 2 + self.head_size_v * 2 + 1
            )
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)

        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class QKVIFBParallelLinear(ColumnParallelLinear):
    """
    A TP linear layer that merges the projection of q, k, v, i-gate pre-activation, f-gate pre-activation
    and b-gate pre-activaten in xLSTMDistill into one matrix for better efficiency.

    Order of the merged output: [q_proj, k_proj, v_proj, igate_preact_proj, fgate_preact_proj, bgate_preact_proj]
    """

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        num_heads_q_total: int,
        num_heads_kv_total: int,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        tp_size = dist.get_world_size() if tp_size is None else tp_size
        # Number of local TP rank heads:
        self.num_heads_q = divide(num_heads_q_total, tp_size)
        self.num_heads_kv = divide(num_heads_kv_total, tp_size)
        self.hidden_size = hidden_size
        self.head_size = head_size

        # Global output size here; ColumnParallelLinear will shard by tp_size.
        output_size = (
            num_heads_q_total * head_size  # q
            + num_heads_kv_total * head_size * 2  # k and v
            + num_heads_q_total * 2  # i gate and f gate
            + num_heads_q_total * 1  # b gate
        )
        # The bias is required for the i and f gates in xLSTMDistill, so we set bias to True unconditionally here.
        super().__init__(
            hidden_size, output_size, bias=True, tp_rank=tp_rank, tp_size=tp_size
        )

    def weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str
    ) -> None:
        """
        Select the tp the corresponding tp shard to the param data.
        Args:
            param: the parameter to load the weight shard into.
            loaded_weight: the full weight tensor loaded from the checkpoint.
            loaded_shard_id: a string in ["q", "k", "v", "i", "f", "b"] indicating whether the shard is for q, k, v, i-gate pre-activation,
                f-gate pre-activation or b-gate pre-activation.
        """
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v", "i", "f", "b"]

        # Weight shard is of shape [output_size, input_size] or [output_size] for bias
        # This works for bias and for weight because the tp_dim is 0.

        # Select the correct shard of the local tp rank parameter weight according to the loaded_shard_id
        if loaded_shard_id == "q":
            shard_size = self.num_heads_q * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_heads_kv * self.head_size
            shard_offset = self.num_heads_q * self.head_size
        elif loaded_shard_id == "v":
            shard_size = self.num_heads_kv * self.head_size
            shard_offset = (
                self.num_heads_q * self.head_size + self.num_heads_kv * self.head_size
            )
        elif loaded_shard_id == "i":
            shard_size = self.num_heads_q * 1
            shard_offset = (
                self.num_heads_q * self.head_size
                + 2 * self.num_heads_kv * self.head_size
            )
        elif loaded_shard_id == "f":
            shard_size = self.num_heads_q * 1
            shard_offset = (
                self.num_heads_q * (self.head_size + 1)
                + 2 * self.num_heads_kv * self.head_size
            )
        elif loaded_shard_id == "b":
            shard_size = self.num_heads_q * 1
            shard_offset = (
                self.num_heads_q * (self.head_size + 2)
                + 2 * self.num_heads_kv * self.head_size
            )
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)

        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class RowParallelLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        tp_size = dist.get_world_size() if tp_size is None else tp_size
        super().__init__(
            divide(input_size, tp_size),
            output_size,
            bias,
            tp_dim=1,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y

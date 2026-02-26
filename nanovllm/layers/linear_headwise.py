import torch
from torch import nn


class HeadwiseParallelLinear(nn.Module):
    """Per-head linear projection."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int,
        bias: bool = True,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()
        self.tp_dim = 0  # We will shard along the head dimension
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads

        self.weight = nn.Parameter(
            torch.empty(
                num_heads, in_features, out_features, device=device, dtype=dtype
            )
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(num_heads, out_features, device=device, dtype=dtype)
            )
        else:
            self.bias = None

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        # param shape: (num_heads_local, in_features, out_features)
        # loaded_weight shape: (num_heads_total, in_features, out_features)
        param_data = param.data
        num_heads_local = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * num_heads_local
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, num_heads_local)
        with torch.no_grad():
            param_data.copy_(loaded_weight)

    def reset_parameters(self, init_method: str = "zeros") -> None:
        if init_method == "zeros":
            nn.init.zeros_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

        elif init_method == "normal":
            nn.init.normal_(self.weight, mean=0.0, std=0.02)
            if self.bias is not None:
                # nn.init.zeros_(self.bias)
                nn.init.normal_(self.bias, mean=0.0, std=0.02)
        else:
            raise ValueError(f"Unknown init_method: {init_method}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # input x shape: [..., num_heads, input_features]
        # y = torch.matmul(x, self.weight)
        y = torch.einsum("...hd, hdf -> ...hf", x, self.weight)
        # print(f"x shape: {x.shape}")
        # print(f"weight shape: {self.weight.shape}")
        # print(f"y shape after matmul: {y.shape}")
        # print(f"bias shape: {self.bias.shape if self.bias is not None else None}")
        if self.bias is not None:
            bias = self.bias
            # Make bias rank-compatible with y for arbitrary leading dims
            for _ in range(y.ndim - 2):
                bias = bias.unsqueeze(0)
            y = y + bias
        return y


class GateProjB(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        num_heads_q: int,
        num_heads_kv: int,
        bgate_bias: bool = True,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.hidden_size = hidden_size
        self.head_size = head_size
        self.num_heads_q = num_heads_q
        self.num_heads_kv = num_heads_kv
        self.bgate_bias = bgate_bias

        self.q_proj = nn.Linear(
            in_features=hidden_size,
            out_features=num_heads_q * head_size,
            bias=False,
            **factory_kwargs,
        )
        self.k_proj = nn.Linear(
            in_features=hidden_size,
            out_features=num_heads_kv * head_size,
            bias=False,
            **factory_kwargs,
        )
        self.v_proj = nn.Linear(
            in_features=hidden_size,
            out_features=num_heads_kv * head_size,
            bias=False,
            **factory_kwargs,
        )
        self.bgate_preact = HeadwiseParallelLinear(
            in_features=3 * head_size,
            out_features=1,
            num_heads=num_heads_q,
            bias=bgate_bias,
            **factory_kwargs,
        )

        self.weight = nn.Parameter(
            torch.empty(num_heads_q, hidden_size, **factory_kwargs)
        )

        if self.bgate_bias:
            self.bias = nn.Parameter(torch.empty(num_heads_q, **factory_kwargs))
        else:
            self.bias = None

    def reset_parameters(self) -> None:
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.v_proj.reset_parameters()
        self.bgate_preact.reset_parameters(init_method="normal")
        self._merge_weights_and_biases()

    def _merge_weights_and_biases(self) -> torch.Tensor:

        merged_weight, merged_bias = merge_bgate_projection_weights_and_biases(
            w_q=self.q_proj.weight,
            w_k=self.k_proj.weight,
            w_v=self.v_proj.weight,
            w_bgate=self.bgate_preact.weight,
            b_bgate=self.bgate_preact.bias if self.bgate_bias else None,
            num_heads_q=self.num_heads_q,
            num_heads_kv=self.num_heads_kv,
            head_size=self.head_size,
            hidden_size=self.hidden_size,
        )

        with torch.no_grad():
            self.weight.copy_(merged_weight)
            if merged_bias is not None:
                self.bias.copy_(merged_bias.squeeze())

    def _forward_individual(self, x: torch.Tensor) -> torch.Tensor:
        # input: [..., hidden_size]
        q = self.q_proj(x)  # [..., num_heads_q * head_size]
        k = self.k_proj(x)  # [..., num_heads_kv * head_size]
        v = self.v_proj(x)  # [..., num_heads_kv * head_size]

        # reshape
        q = q.view(
            *q.shape[:-1], self.num_heads_q, self.head_size
        )  # [..., num_heads_q, head_size]
        k = k.view(
            *k.shape[:-1], self.num_heads_kv, self.head_size
        )  # [..., num_heads_kv, head_size]
        v = v.view(
            *v.shape[:-1], self.num_heads_kv, self.head_size
        )  # [..., num_heads_kv, head_size]

        # repeat
        k = torch.repeat_interleave(
            k, self.num_heads_q // self.num_heads_kv, dim=-2
        )  # [..., num_heads_q, head_size]
        v = torch.repeat_interleave(
            v, self.num_heads_q // self.num_heads_kv, dim=-2
        )  # [..., num_heads_q, head_size]

        # bgate
        bgate_input = torch.cat((q, k, v), dim=-1)  # [..., num_heads_q, 3 * head_size]
        print(f"bgate_input shape: {bgate_input.shape}")
        print(f"bgate_preact weight shape: {self.bgate_preact.weight.shape}")
        bgate_preact = self.bgate_preact(bgate_input)  # [..., num_heads_q, 1]
        bgate_preact = bgate_preact.squeeze(-1)  # [..., num_heads_q]
        return bgate_preact

    def _forward_merged(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.nn.functional.linear(x, self.weight, self.bias)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_merged(x)


def merge_bgate_projection_weights_and_biases(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_bgate: torch.Tensor,
    b_bgate: torch.Tensor | None,
    num_heads_q: int,
    num_heads_kv: int,
    head_size: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Merges the weights and biases of the q, k, v projections and the headwise bgate
    projection into a single weight and bias for the b gate linear layer.

    Returns:
        The merged weights of shape (num_heads_q, hidden_size) and biases of shape (num_heads_q,)
    """

    # proj weight q [num_heads_q, hidden_size, head_size]
    w_q = w_q.view(num_heads_q, head_size, hidden_size).transpose(1, 2)
    # proj weight k [num_heads_kv, hidden_size, head_size]
    w_k = w_k.view(num_heads_kv, head_size, hidden_size).transpose(1, 2)
    # proj weight v [num_heads_kv, hidden_size, head_size]
    w_v = w_v.view(num_heads_kv, head_size, hidden_size).transpose(1, 2)

    # [num_heads_q, hidden_size, head_size]
    w_k_repeat = torch.repeat_interleave(w_k, num_heads_q // num_heads_kv, dim=0)
    w_v_repeat = torch.repeat_interleave(w_v, num_heads_q // num_heads_kv, dim=0)

    # headwise weight, first head_size for q [num_heads_q, head_size, 1]
    w_bq = w_bgate[:, :head_size, :]
    # headwise weight, second head_size for k [num_heads_q, head_size, 1]
    w_bk = w_bgate[:, head_size : 2 * head_size, :]
    # headwise weight, third head_size for v [num_heads_q, head_size, 1]
    w_bv = w_bgate[:, 2 * head_size :, :]

    weight_q_merged = w_q @ w_bq  # [num_heads_q, hidden_size, 1]
    weight_k_merged = w_k_repeat @ w_bk  # [num_heads_q, hidden_size, 1]
    weight_v_merged = w_v_repeat @ w_bv  # [num_heads_q, hidden_size, 1]

    # [num_heads_q, hidden_size, 1]
    merged_weight = weight_q_merged + weight_k_merged + weight_v_merged
    merged_weight = merged_weight.squeeze(-1)  # [num_heads_q, hidden_size]

    if b_bgate is not None:
        merged_bias = b_bgate.squeeze()  # [num_heads_q]
    else:
        merged_bias = None
    return merged_weight, merged_bias

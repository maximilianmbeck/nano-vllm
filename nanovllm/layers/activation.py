import torch
import torch.nn.functional as F
from torch import nn


class SiluAndMul(nn.Module):
    def __init__(self):
        super().__init__()

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y


@torch.compile
def soft_cap(values: torch.Tensor, cap_value: float | torch.Tensor) -> torch.Tensor:
    """
    Soft caps a tensor to a value.

    Performs a tanh operation on the logits and scales the result to the cap value. Common technique in attention
    and output language heads to prevent large logits from dominating the softmax. See for example Gemma2:
    https://arxiv.org/abs/2408.00118

    Args:
        values: The tensor to cap.
        cap_value: The value to cap the values to. If None, no cap is applied.

    Returns:
        The capped values.
    """
    return cap_value * torch.tanh(values / cap_value)


class SoftCap(nn.Module):
    def __init__(self, cap_value: float | None):
        super().__init__()
        self.enabled = cap_value is not None
        if self.enabled:
            self.register_buffer("cap_value", torch.tensor(cap_value))

    @torch.compile
    def _soft_cap(self, x: torch.Tensor, cap_value: torch.Tensor) -> torch.Tensor:
        assert cap_value is not None, (
            "cap_value must be provided when soft cap is enabled"
        )
        return cap_value * torch.tanh(x / cap_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        return self._soft_cap(x, self.cap_value)

    def extra_repr(self) -> str:
        return f"cap_value={self.cap_value.item() if self.enabled else None}"

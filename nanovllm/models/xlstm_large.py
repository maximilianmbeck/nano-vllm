from dataclasses import dataclass, field

import torch
from torch import nn

from nanovllm.layers.activation import SoftCap
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.feedforward import FeedForward
from nanovllm.layers.linear import QKVOIFParallelLinear, RowParallelLinear, divide
from nanovllm.layers.normalization import MultiHeadLayerNorm, RMSNorm

try:
    from mlstm_kernels.torch.backend_module import (
        BackendModeType,
        ChunkwiseKernelType,
        DtypeType,
        SequenceKernelType,
        StepKernelType,
        mLSTMBackend,
        mLSTMBackendConfig,
    )
except ImportError:
    raise ImportError("Please install mlstm_kernels package to use mLSTM block.")


@dataclass
class xLSTMLargeConfig:
    hidden_size: int
    """Model embedding dimension."""
    num_heads: int
    """Number of mLSTM heads."""
    num_blocks: int
    """Number of model blocks."""
    vocab_size: int
    """Vocabulary size."""
    # feedforward
    ffn_size: int
    """Feedforward network dimension."""

    # mlstm layer
    head_size_v: int
    """Head dimension size of the value tensor."""
    head_size_qk: int | None = None
    """Head dimension size of the query and key tensors."""

    use_bias: bool = False
    """Whether to use bias terms in linear layers."""
    norm_eps: float = 1e-6
    """Epsilon for numerical stability in normalization layers."""

    # mlstm backend
    chunkwise_kernel: ChunkwiseKernelType = "chunkwise--triton_limit_chunk"
    """Kernel used for chunkwise parallel sequence processing.
    Also supports fully parallel (i.e., quadratic) backends for comparison.
    E.g. 'parallel--native_autograd'.
    """
    sequence_kernel: SequenceKernelType = "native_sequence__triton"
    """Kernel used for step-by-step sequence processing.
    Used only for parts of prefill in inference mode.
    """
    step_kernel: StepKernelType = "triton"
    """Kernel used for single-step processing.
    Used for generation in inference mode.
    """
    chunk_size: int = 64
    """Chunk size used by the chunkwise kernel.
    If `mode` is 'train_with_padding', the inputs are padded to multiples of this size.
    """
    autocast_kernel_dtype: DtypeType = "bfloat16"
    """Data type used for kernel autocast behavior.
    If autocast is enabled, all inputs are cast to this dtype before the kernel is called.
    """
    eps: float = 1e-6
    """Epsilon for numerical stability in the kernel."""
    inference_state_dtype: DtypeType = "float32"
    """Data type used for state tensors in inference mode."""

    # capping
    gate_soft_cap: float = 15.0
    """Soft cap value for gates."""
    output_logit_soft_cap: float = 30.0
    """Soft cap value for output logits."""

    # weight tying
    tie_word_embeddings: bool = False
    """Whether to tie the input and output word embedding weights."""


@dataclass
class mLSTMLayerConfig:
    hidden_size: int
    """Embedding dimension of the model."""
    num_heads: int
    """Number of heads."""
    use_bias: bool = False
    """Whether to use bias in linear layers."""
    norm_eps: float = 1e-6
    """Epsilon value for numerical stability in the normalization layers."""

    head_size_v: int = 256
    """Head dimension size of the value tensor."""
    head_size_qk: int | None = None
    """Head dimension size of the query and key tensors."""

    gate_soft_cap: float = 15.0
    """Soft cap value for the gates."""

    mlstm_backend: mLSTMBackendConfig = field(default_factory=mLSTMBackendConfig)
    """Configuration of the mLSTM backend."""


class mLSTMLayer(nn.Module):
    config_class = mLSTMLayerConfig

    def __init__(
        self,
        config: mLSTMLayerConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.qkvoif_proj = QKVOIFParallelLinear(
            hidden_size=config.hidden_size,
            num_heads_total=config.num_heads,
            head_size_qk=config.head_size_qk,
            head_size_v=config.head_size_v,
            bias=True,  # bias is required for the i and f gates
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        self.ogate_act_fn = nn.Sigmoid()
        self.ifgate_soft_cap = SoftCap(config.gate_soft_cap)
        self.mlstm_backend = mLSTMBackend(config.mlstm_backend)
        self.norm_multihead = MultiHeadLayerNorm(
            num_heads=divide(config.num_heads, tp_size),
            head_size=config.head_size_v,
            eps=config.norm_eps,
        )
        self.out_proj = RowParallelLinear(
            input_size=(config.head_size_v * config.num_heads),
            output_size=config.hidden_size,
            bias=config.use_bias,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        # TODO from here
        pass


class xLSTMLargeBlock(nn.Module):
    def __init__(
        self,
        config: xLSTMLargeConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()

        self.norm_mlstm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.mlstm_layer = mLSTMLayer(
            config=mLSTMLayerConfig(
                hidden_size=config.hidden_size,
                num_heads=config.num_heads,
                head_size_v=config.head_size_v,
                head_size_qk=config.head_size_qk,
                gate_soft_cap=config.gate_soft_cap,
                use_bias=config.use_bias,
                norm_eps=config.norm_eps,
                mlstm_backend=mLSTMBackendConfig(
                    chunkwise_kernel=config.chunkwise_kernel,
                    sequence_kernel=config.sequence_kernel,
                    step_kernel=config.step_kernel,
                    chunk_size=config.chunk_size,
                    mode="inference",
                    autocast_kernel_dtype=config.autocast_kernel_dtype,
                    eps=config.eps,
                    inference_state_dtype=config.inference_state_dtype,
                ),
            ),
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        self.norm_ffn = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn = FeedForward(
            hidden_size=config.hidden_size,
            ffn_size=config.ffn_size,
            hidden_act="silu",
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # mLSTM
        if residual is None:
            hidden_states, residual = self.norm_mlstm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.norm_mlstm(hidden_states, residual)

        hidden_states = self.mlstm_layer(positions, hidden_states)
        # MLP / FFN
        hidden_states, residual = self.norm_ffn(hidden_states, residual)
        hidden_states = self.ffn(hidden_states)

        return hidden_states, residual


class xLSTMLargeModel(nn.Module):
    def __init__(
        self,
        config: xLSTMLargeConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, tp_rank=tp_rank, tp_size=tp_size
        )
        self.layers = nn.ModuleList(
            [
                xLSTMLargeBlock(config, tp_rank=tp_rank, tp_size=tp_size)
                for _ in range(config.num_blocks)
            ]
        )

        self.norm_out = RMSNorm(hidden_size=config.hidden_size, eps=config.norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)

        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)

        hidden_states = self.norm_out(hidden_states)

        return hidden_states


class xLSTMLargeForCausalLM(nn.Module):
    config_class = xLSTMLargeConfig

    packed_modules_mapping = {
        "q": ("qkvoif_proj", "q"),
        "k": ("qkvoif_proj", "k"),
        "v": ("qkvoif_proj", "v"),
        "ogate_preact": ("qkvoif_proj", "o"),
        "igate_preact": ("qkvoif_proj", "i"),
        "fgate_preact": ("qkvoif_proj", "f"),
        "proj_up_gate": ("gate_up_proj", "gate_preact"),
        "proj_up": ("gate_up_proj", "up"),
    }

    def __init__(
        self,
        config: xLSTMLargeConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        super().__init__()
        self.config = config
        self.model = xLSTMLargeModel(config, tp_rank=tp_rank, tp_size=tp_size)
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, tp_rank=tp_rank, tp_size=tp_size
        )
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)

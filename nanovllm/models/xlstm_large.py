import sys
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from nanovllm.config import CacheConfig, ModelConfigBase
from nanovllm.layers.activation import SoftCap
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.feedforward import FeedForward
from nanovllm.layers.interface import ModelWithCache
from nanovllm.layers.linear import QKVOIFParallelLinear, RowParallelLinear, divide
from nanovllm.layers.mlstm_cell import mLSTMCell, mLSTMCellConfig
from nanovllm.layers.normalization import RMSNorm
from nanovllm.utils.context import get_context

try:
    from mlstm_kernels.torch.backend_module import (
        ChunkwiseKernelType,
        DtypeType,
        SequenceKernelType,
        StepKernelType,
        mLSTMBackendConfig,
    )
except ImportError:
    raise ImportError("Please install mlstm_kernels package to use mLSTM block.")


@dataclass
class xLSTMLargeConfig(ModelConfigBase):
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

    def __post_init__(self):
        if self.head_size_qk is None:
            self.head_size_qk = self.head_size_v

    @property
    def max_model_len(self) -> int:
        return sys.maxsize  # No fixed maximum model length for xLSTM


class mLSTMLayer(nn.Module):
    config_class = mLSTMCellConfig

    def __init__(
        self,
        config: mLSTMCellConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        assert config.head_size_qk is not None, (
            "head_size_qk must be specified in the config."
        )
        self.head_size_qk: int = config.head_size_qk
        self.head_size_v: int = config.head_size_v
        self.num_heads_total: int = config.num_heads
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.num_heads = (
            divide(self.num_heads_total, self.tp_size)
            if self.tp_size is not None
            else self.num_heads_total
        )

        self.qkvoif_proj = QKVOIFParallelLinear(
            hidden_size=config.hidden_size,
            num_heads_total=self.num_heads_total,
            head_size_qk=config.head_size_qk,
            head_size_v=config.head_size_v,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        # We prefer the act_fn as module, in order to show up in the model summary
        # TODO: make sure this does not cause issues with torch.compile
        self.ogate_act_fn = nn.Sigmoid()
        self.mlstm_cell = mLSTMCell(config, tp_rank=tp_rank, tp_size=tp_size)
        self.out_proj = RowParallelLinear(
            input_size=(config.head_size_v * self.num_heads_total),
            output_size=config.hidden_size,
            bias=config.use_bias,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    @torch.compile
    def _ogate_mul(self, h: torch.Tensor, ogate_preact: torch.Tensor) -> torch.Tensor:
        h = h.flatten(1)  # (N, num_heads, head_size_v) -> (N, num_heads * head_size_v)
        ogate = self.ogate_act_fn(ogate_preact)
        return h * ogate

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        N, D = hidden_states.shape  # (batch_size * seq_len, hidden_size)
        assert D == self.config.hidden_size, (
            f"Expected hidden size {self.config.hidden_size}, got {D}"
        )
        assert positions.shape == (N,), (
            f"Expected positions shape {(N,)}, got {positions.shape}"
        )

        context = get_context()

        # Merged projection for q, k, v, o, i, f:
        qkvoif = self.qkvoif_proj(
            hidden_states
        )  # (N, num_heads * (head_size_qk * 2 + head_size_v * 2 + 2))

        # Split the merged projection
        q, k, v, ogate_preact, igate_preact, fgate_preact = torch.split(
            qkvoif,
            [
                self.num_heads * self.head_size_qk,  # q
                self.num_heads * self.head_size_qk,  # k
                self.num_heads * self.head_size_v,  # v
                self.num_heads * self.head_size_v,  # ogate pre-activation
                self.num_heads * 1,  # igate pre-activation
                self.num_heads * 1,  # fgate pre-activation
            ],
            dim=-1,
        )
        q = q.view(N, self.num_heads, self.head_size_qk)
        k = k.view(N, self.num_heads, self.head_size_qk)
        v = v.view(N, self.num_heads, self.head_size_v)
        # i, f (N, num_heads)

        h = self.mlstm_cell(
            q,
            k,
            v,
            igate_preact,
            fgate_preact,
            positions=positions,
            cu_seqlens=context.cu_seqlens_q,
            max_seqlen=context.max_seqlen_q,
            cache_block_table=context.cache_block_table,
        )  # (N, num_heads, head_size_v)
        output = self._ogate_mul(h, ogate_preact)  # (N, num_heads * head_size_v)
        output = self.out_proj(output)  # (N, hidden_size)
        return output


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
            config=mLSTMCellConfig(
                hidden_size=config.hidden_size,
                num_heads=config.num_heads,
                head_size_v=config.head_size_v,
                head_size_qk=config.head_size_qk,
                gate_soft_cap=config.gate_soft_cap,
                use_post_mlstm_mh_norm=True,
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
        self.blocks = nn.ModuleList(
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
        for block in self.blocks:
            hidden_states, residual = block(positions, hidden_states, residual)

        hidden_states, _ = self.norm_out(hidden_states, residual)

        return hidden_states


def create_xlstm_large_model_config(config_dict: dict[str, Any]) -> xLSTMLargeConfig:
    def round_up_to_next_multiple_of(x: int, multiple_of: int) -> int:
        """Rounds up x to the next multiple of multiple_of."""
        return int(((x + multiple_of - 1) // multiple_of) * multiple_of)

    if "head_size_v" in config_dict and "head_size_qk" in config_dict:
        # This is an xLSTMLargeConfig dict from the nanovllm repo
        return xLSTMLargeConfig(**config_dict)
    else:
        if "transformers_version" in config_dict:
            # This is a transformers config dict, we need to convert it to xLSTMLargeConfig
            hidden_size = config_dict["embedding_dim"]

        elif "qk_dim_factor" in config_dict and "v_dim_factor" in config_dict:
            hidden_size = config_dict["embedding_dim"]
        else:
            raise ValueError(
                f"Unknown config dict format. Given keys: {config_dict.keys()}"
            )

        num_heads = config_dict["num_heads"]
        head_size_v = int(hidden_size * config_dict["v_dim_factor"]) // num_heads
        head_size_qk = int(hidden_size * config_dict["qk_dim_factor"]) // num_heads
        ffn_size = round_up_to_next_multiple_of(
            hidden_size * config_dict["ffn_proj_factor"],
            config_dict["ffn_round_up_to_multiple_of"],
        )
        return xLSTMLargeConfig(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_blocks=config_dict["num_blocks"],
            vocab_size=config_dict["vocab_size"],
            ffn_size=ffn_size,
            head_size_v=head_size_v,
            head_size_qk=head_size_qk,
            use_bias=config_dict.get("use_bias", False),
            norm_eps=config_dict.get("norm_eps", 1e-6),
            chunkwise_kernel=config_dict.get(
                "chunkwise_kernel", "chunkwise--triton_limit_chunk"
            ),
            sequence_kernel=config_dict.get(
                "sequence_kernel", "native_sequence__triton"
            ),
            step_kernel=config_dict.get("step_kernel", "triton"),
            chunk_size=config_dict.get("chunk_size", 64),
            autocast_kernel_dtype=config_dict.get("autocast_kernel_dtype", "bfloat16"),
            eps=config_dict.get("eps", 1e-6),
            inference_state_dtype=config_dict.get("inference_state_dtype", "float32"),
            gate_soft_cap=config_dict.get("gate_soft_cap", 15.0),
            output_logit_soft_cap=config_dict.get("output_logit_soft_cap", 30.0),
            tie_word_embeddings=config_dict.get("tie_word_embeddings", False),
        )


class xLSTMLargeForCausalLM(ModelWithCache):
    config_class = xLSTMLargeConfig
    config_from_dict_fn = create_xlstm_large_model_config

    packed_modules_mapping = {
        ".q": (".qkvoif_proj", "q"),
        ".k": (".qkvoif_proj", "k"),
        ".v": (".qkvoif_proj", "v"),
        ".ogate_preact": (".qkvoif_proj", "o"),
        ".igate_preact": (".qkvoif_proj", "i"),
        ".fgate_preact": (".qkvoif_proj", "f"),
        "proj_up_gate.": ("gate_up_proj.", 0),
        "proj_up.": ("gate_up_proj.", 1),
    }
    modules_mapping = {
        "proj_down": "down_proj",
        "multihead_norm": "mlstm_cell.norm_multihead",
        "out_norm": "norm_out",
        "embedding.": "backbone.embed_tokens.",  # state_dict key for xlstm repo version
        "backbone.embeddings": "backbone.embed_tokens",  # state_dict key huggingface version
    }

    def __init__(
        self,
        config: xLSTMLargeConfig,
        cache_config: CacheConfig | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        super().__init__()
        self.config = config
        self.backbone = xLSTMLargeModel(config, tp_rank=tp_rank, tp_size=tp_size)
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, tp_rank=tp_rank, tp_size=tp_size
        )
        self.logit_soft_cap = SoftCap(config.output_logit_soft_cap)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.backbone.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.backbone(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.lm_head(hidden_states)
        if logits is None:
            # For TP ranks > 0
            return None
        logits = self.logit_soft_cap(logits)
        return logits

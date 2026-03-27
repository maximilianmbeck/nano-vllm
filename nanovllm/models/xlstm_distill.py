import json
import re
import shutil
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from tqdm import tqdm

from nanovllm.config import CacheConfig, ModelConfigBase
from nanovllm.layers.activation import SoftCap
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.feedforward import FeedForward
from nanovllm.layers.interface import ModelWithCache
from nanovllm.layers.linear import QKVIFBParallelLinear, RowParallelLinear, divide
from nanovllm.layers.linear_headwise import (
    HeadwiseParallelLinear,
    merge_bgate_projection_weights_and_biases,
)
from nanovllm.layers.mlstm_cell import mLSTMCell, mLSTMCellConfig
from nanovllm.layers.normalization import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbeddingConfig, get_rope
from nanovllm.layers.swa import SWA, SWAConfig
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
class xLSTMDistillConfig(ModelConfigBase):
    hidden_size: int
    """Model embedding dimension."""
    head_size: int
    """Head dimension size for the attention mechanism and the qkv mLSTM head size."""
    num_heads_q: int
    """Number of query heads for the attention mechanism and number of mLSTM heads."""
    num_heads_kv: int
    """Number of key/value heads for the attention mechanism."""
    num_blocks: int
    """Number of model blocks."""
    vocab_size: int
    """Vocabulary size."""
    # Feedforward layer
    ffn_size: int
    """Feedforward network dimension."""

    # Attention Layer
    window_size: int
    """Attention window size for the sliding window attention mechanism."""
    num_sink_tokens: int
    """Number of sink tokens used in the attention mechanism."""

    rope_type: str
    """Type of RoPE (Rotary Positional Embedding) to use. E.g., 'default', 'llama3', etc."""
    rope_theta: float = 500e3
    """Inverse base frequency of the RoPE (Rotary Positional Embedding)."""
    max_position_embeddings: int = 4096 * 32  # = 131072
    """Maximum number of position embeddings. This is used to precompute the RoPE frequencies."""
    extra_rope_params: dict | None = None
    """Extra parameters for RoPE, used for specific rope types like llama3."""

    qkv_bias_attn: bool = False
    """Whether to use bias in the qkv projections of the attention mechanism."""

    # Other configurations
    use_bias: bool = False
    """Whether to use bias terms in linear layers."""
    norm_eps: float = 1e-5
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
    gate_soft_cap_if: float = 15.0
    """Soft cap value for input and forget gates."""
    output_logit_soft_cap: float = 30.0
    """Soft cap value for output logits."""

    # weight tying
    tie_word_embeddings: bool = False
    """Whether to tie the input and output word embedding weights."""

    @property
    def max_model_len(self) -> int:
        return self.max_position_embeddings


class xLSTMAttentionSWALayer(nn.Module):
    def __init__(
        self,
        config_mlstm_cell: mLSTMCellConfig,
        config_swa: SWAConfig,
        config_rope: RotaryEmbeddingConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()
        assert config_mlstm_cell.hidden_size == config_swa.hidden_size, (
            "The hidden size of the mLSTM cell and SWA must be the same to be compatible."
        )
        assert config_mlstm_cell.head_size_qk == config_swa.head_size, (
            "The head size of the mLSTM cell query/key and SWA must be the same to be compatible."
        )
        assert config_mlstm_cell.head_size_v == config_swa.head_size, (
            "The head size of the mLSTM cell value and SWA must be the same to be compatible."
        )

        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.num_heads_q_total = config_swa.num_heads_q
        self.num_heads_kv_total = config_swa.num_heads_kv
        self.num_heads_q_local = divide(self.num_heads_q_total, tp_size)
        self.num_heads_kv_local = divide(self.num_heads_kv_total, tp_size)
        self.head_size = config_swa.head_size
        self.hidden_size = config_swa.hidden_size

        self.qkvifb_proj = QKVIFBParallelLinear(
            hidden_size=config_mlstm_cell.hidden_size,
            head_size=config_swa.head_size,
            num_heads_q_total=config_swa.num_heads_q,
            num_heads_kv_total=config_swa.num_heads_kv,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        self.rope = get_rope(config=config_rope)
        self.attn_swa = SWA(config=config_swa, tp_rank=tp_rank, tp_size=tp_size)

        self.q_head_proj = HeadwiseParallelLinear(
            in_features=self.head_size,
            out_features=self.head_size,
            num_heads=self.num_heads_q_local,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        # We need to repeat the key and value heads to match the number of query heads for mLSTM.
        # Hence num_heads = num_heads_q_local
        self.k_head_proj = HeadwiseParallelLinear(
            in_features=self.head_size,
            out_features=self.head_size,
            num_heads=self.num_heads_q_local,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        # No value projection.

        self.mlstm_cell = mLSTMCell(config_mlstm_cell, tp_rank=tp_rank, tp_size=tp_size)

        # The bgate input is the concatentation of query, keys and values
        self.out_proj = RowParallelLinear(
            input_size=config_swa.num_heads_q * config_swa.head_size,
            output_size=config_swa.hidden_size,
            bias=False,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        # input shapes: hidden_states: (total_toks, hidden_size) = (batch_size * seq_len, hidden_size),
        # positions: (total_toks,) = (batch_size * seq_len,)
        N, D = hidden_states.shape  # (batch_size * seq_len, hidden_size)
        assert D == self.hidden_size, (
            f"Expected hidden size {self.hidden_size}, got {D}"
        )
        assert positions.shape == (N,), (
            f"Expected positions shape {(N,)}, got {positions.shape}"
        )

        context = get_context()
        # Merged projection for q, k, v, i, f, b:
        qkvifb = self.qkvifb_proj(hidden_states)

        # Split the merged projection
        q, k, v, igate_preact, fgate_preact, bgate_preact = torch.split(
            qkvifb,
            [
                self.num_heads_q_local * self.head_size,  # q
                self.num_heads_kv_local * self.head_size,  # k
                self.num_heads_kv_local * self.head_size,  # v
                self.num_heads_q_local * 1,  # igate pre-activation
                self.num_heads_q_local * 1,  # fgate pre-activation
                self.num_heads_q_local * 1,  # bgate pre-activation
            ],
            dim=-1,
        )
        q = q.view(N, self.num_heads_q_local, self.head_size)
        k = k.view(N, self.num_heads_kv_local, self.head_size)
        v = v.view(N, self.num_heads_kv_local, self.head_size)
        # i, f, b (N, num_heads)

        # Apply RoPE
        # TODO check if the apply rope is identical to the one in the huggingface implementation.
        q, k = self.rope(
            positions=positions,
            query=q,
            key=k,
        )

        # 1) SWA Branch:
        h_swa = self.attn_swa(
            query=q,
            key=k,
            value=v,
            positions=positions,
            is_prefill=context.is_prefill,
            cu_seqlens_q=context.cu_seqlens_q,
            cu_seqlens_k=context.cu_seqlens_k,
            max_seqlen_q=context.max_seqlen_q,
            max_seqlen_k=context.max_seqlen_k,
            cache_block_table=context.cache_block_table,
        )  # (N, num_heads_q_local, head_size)

        # 2) mLSTM Branch:
        # Headwise query and key projections
        q_mlstm = self.q_head_proj(q)  # (N, num_heads_q_local, head_size)
        k_mlstm = torch.repeat_interleave(
            k, repeats=self.num_heads_q_local // self.num_heads_kv_local, dim=1
        )
        k_mlstm = self.k_head_proj(k_mlstm)  # (N, num_heads_q_local, head_size)

        # apply the softmax activation on the head dimension for queries and keys
        q_mlstm = torch.softmax(q_mlstm, dim=1)
        k_mlstm = torch.softmax(k_mlstm, dim=1)

        # Repeat the values to (N, num_heads_q_local, head_size)
        v_mlstm = torch.repeat_interleave(
            v, repeats=self.num_heads_q_local // self.num_heads_kv_local, dim=1
        )

        # mLSTM cell
        h_mlstm = self.mlstm_cell(
            q=q_mlstm,
            k=k_mlstm,
            v=v_mlstm,
            i=igate_preact,
            f=fgate_preact,
            positions=positions,
            cu_seqlens=context.cu_seqlens_q,  # keys and values have the same sequence lengths
            max_seqlen=context.max_seqlen_q,
            cache_block_table=context.cache_block_table,  # (N_seqs,) mapping from sequence index to cache slot index for the mLSTM state
        )  # (N, num_heads_q_local, head_size)

        # 3) Merge branches with blending gate
        o = self._bgate(
            bgate_preact, h_mlstm, h_swa
        )  # (N, num_heads_q_local * head_size)

        # Output projection
        o = self.out_proj(o)  # (N, hidden_size)

        return o  # (N, hidden_size)

    @torch.compile
    def _bgate(
        self, bgate_preact: torch.Tensor, h_mlstm: torch.Tensor, h_swa: torch.Tensor
    ) -> torch.Tensor:
        # bgate_preact: (N, num_heads_q_local)
        bgate = torch.sigmoid(bgate_preact).unsqueeze(-1)  # (N, num_heads_q_local, 1)
        h_merged = (
            bgate * h_mlstm + (1 - bgate) * h_swa
        )  # (N, num_heads_q_local, head_size)
        h_merged = h_merged.flatten(1, 2)  # (N, num_heads_q_local * head_size)
        return h_merged  # (N, num_heads_q_local * head_size)


class xLSTMDistillBlock(nn.Module):
    def __init__(
        self,
        config: xLSTMDistillConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()

        self.norm_attn = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.xlstm_attn_layer = xLSTMAttentionSWALayer(
            config_mlstm_cell=mLSTMCellConfig(
                hidden_size=config.hidden_size,
                num_heads=config.num_heads_q,
                use_post_mlstm_mh_norm=False,
                use_bias=config.use_bias,
                head_size_v=config.head_size,
                head_size_qk=config.head_size,
                gate_soft_cap=config.gate_soft_cap_if,
                mlstm_backend=mLSTMBackendConfig(
                    chunkwise_kernel=config.chunkwise_kernel,
                    sequence_kernel=config.sequence_kernel,
                    step_kernel=config.step_kernel,
                    chunk_size=config.chunk_size,
                    autocast_kernel_dtype=config.autocast_kernel_dtype,
                    eps=config.eps,
                    inference_state_dtype=config.inference_state_dtype,
                ),
            ),
            config_swa=SWAConfig(
                num_heads_q=config.num_heads_q,
                num_heads_kv=config.num_heads_kv,
                head_size=config.head_size,
                window_size=config.window_size,
                num_sink_tokens=config.num_sink_tokens,
            ),
            config_rope=RotaryEmbeddingConfig(
                head_size=config.head_size,
                rope_type=config.rope_type,
                rope_theta=config.rope_theta,
                max_position_embeddings=config.max_position_embeddings,
                extra_args=config.extra_rope_params,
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
        if residual is None:
            hidden_states, residual = self.norm_attn(hidden_states), hidden_states
        else:
            hidden_states, residual = self.norm_attn(hidden_states, residual)

        hidden_states = self.xlstm_attn_layer(hidden_states, positions)

        hidden_states, residual = self.norm_ffn(hidden_states, residual)
        hidden_states = self.ffn(hidden_states)
        return hidden_states, residual


class xLSTMDistillModel(nn.Module):
    def __init__(
        self,
        config: xLSTMDistillConfig,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        super().__init__()

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, tp_rank=tp_rank, tp_size=tp_size
        )
        self.layers = nn.ModuleList(
            [
                xLSTMDistillBlock(config, tp_rank=tp_rank, tp_size=tp_size)
                for _ in range(config.num_blocks)
            ]
        )
        self.norm_out = RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions, hidden_states=hidden_states, residual=residual
            )
        hidden_states, _ = self.norm_out(hidden_states, residual)
        return hidden_states


def create_xlstm_distill_config(config_dict: dict[str, Any]) -> xLSTMDistillConfig:
    native_required_keys = {
        "hidden_size",
        "head_size",
        "num_heads_q",
        "num_heads_kv",
        "num_blocks",
        "vocab_size",
        "ffn_size",
        "window_size",
        "num_sink_tokens",
        "rope_type",
    }
    if native_required_keys.issubset(config_dict):
        # Native xLSTMDistillConfig dict
        return xLSTMDistillConfig(**config_dict)

    if config_dict.get("model_type") not in {"xlstm-llama", None}:
        raise ValueError(
            f"Unknown config dict format. Given keys: {config_dict.keys()}"
        )

    required_root_keys = [
        "hidden_size",
        "num_hidden_layers",
        "vocab_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
    ]
    missing_root_keys = [k for k in required_root_keys if k not in config_dict]
    if missing_root_keys:
        raise ValueError(
            f"Missing required XLSTMLlama config keys: {missing_root_keys}"
        )

    attention_config = config_dict.get("attention_config") or {}
    mlstm_kernel_kwargs = attention_config.get("mlstm_kernel_kwargs", {})
    rope_parameters = config_dict.get("rope_parameters") or {}

    num_heads_q = config_dict["num_attention_heads"]
    num_heads_kv = config_dict["num_key_value_heads"]

    hidden_size = config_dict["hidden_size"]
    num_blocks = config_dict["num_hidden_layers"]
    ffn_size = config_dict["intermediate_size"]

    head_size = config_dict.get("head_size", config_dict.get("head_dim"))
    if head_size is None:
        head_size = hidden_size // num_heads_q

    rope_type = config_dict.get(
        "rope_type", rope_parameters.get("rope_type", "default")
    )
    rope_theta = rope_parameters.get("rope_theta", config_dict.get("rope_theta", 500e3))
    max_position_embeddings = config_dict.get("max_position_embeddings", 4096 * 32)
    extra_rope_params: dict[str, Any] | None = {
        key: value
        for key, value in rope_parameters.items()
        if key not in {"rope_type", "rope_theta"}
    }
    if extra_rope_params is not None and len(extra_rope_params) == 0:
        extra_rope_params = None

    i_gate_softcap = attention_config.get("i_gate_softcap")
    f_gate_softcap = attention_config.get("f_gate_softcap")
    if i_gate_softcap is None and f_gate_softcap is None:
        gate_soft_cap_if = config_dict.get("gate_soft_cap_if", 15.0)
    elif i_gate_softcap is None:
        gate_soft_cap_if = f_gate_softcap
    elif f_gate_softcap is None:
        gate_soft_cap_if = i_gate_softcap
    else:
        if i_gate_softcap != f_gate_softcap:
            raise ValueError(
                "Expected i_gate_softcap and f_gate_softcap to match for "
                "xLSTMDistillConfig.gate_soft_cap_if. Got "
                f"{i_gate_softcap} and {f_gate_softcap}."
            )
        gate_soft_cap_if = i_gate_softcap

    autocast_kernel_dtype = config_dict.get(
        "autocast_kernel_dtype", config_dict.get("dtype", "bfloat16")
    )

    return xLSTMDistillConfig(
        hidden_size=hidden_size,
        head_size=head_size,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        num_blocks=num_blocks,
        vocab_size=config_dict["vocab_size"],
        ffn_size=ffn_size,
        window_size=attention_config.get("window_size", 512),
        num_sink_tokens=attention_config.get("num_sink_tokens", 0),
        rope_type=rope_type,
        rope_theta=rope_theta,
        max_position_embeddings=max_position_embeddings,
        extra_rope_params=extra_rope_params,
        qkv_bias_attn=config_dict.get(
            "qkv_bias_attn", config_dict.get("attention_bias", False)
        ),
        use_bias=config_dict.get("use_bias", config_dict.get("mlp_bias", False)),
        norm_eps=config_dict.get("norm_eps", config_dict.get("rms_norm_eps", 1e-5)),
        chunkwise_kernel=config_dict.get(
            "chunkwise_kernel",
            mlstm_kernel_kwargs.get(
                "chunkwise_kernel", "chunkwise--triton_limit_chunk"
            ),
        ),
        sequence_kernel=config_dict.get(
            "sequence_kernel",
            mlstm_kernel_kwargs.get("sequence_kernel", "native_sequence__triton"),
        ),
        step_kernel=config_dict.get(
            "step_kernel", mlstm_kernel_kwargs.get("step_kernel", "triton")
        ),
        chunk_size=config_dict.get(
            "chunk_size", mlstm_kernel_kwargs.get("chunk_size", 64)
        ),
        autocast_kernel_dtype=autocast_kernel_dtype,
        eps=config_dict.get("eps", mlstm_kernel_kwargs.get("eps", 1e-6)),
        inference_state_dtype=config_dict.get("inference_state_dtype", "float32"),
        gate_soft_cap_if=gate_soft_cap_if,
        output_logit_soft_cap=config_dict.get("output_logit_soft_cap", 30.0),
        tie_word_embeddings=config_dict.get("tie_word_embeddings", False),
    )


class xLSTMDistillForCausalLM(ModelWithCache):
    config_class = xLSTMDistillConfig
    config_from_dict_fn = create_xlstm_distill_config

    packed_modules_mapping = {
        "self_attn.q_proj": ("xlstm_attn_layer.qkvifb_proj", "q"),
        "self_attn.k_proj": ("xlstm_attn_layer.qkvifb_proj", "k"),
        "self_attn.v_proj": ("xlstm_attn_layer.qkvifb_proj", "v"),
        "self_attn.igate_preact": ("xlstm_attn_layer.qkvifb_proj", "i"),
        "self_attn.fgate_preact": ("xlstm_attn_layer.qkvifb_proj", "f"),
        "self_attn.bgate_preact": ("xlstm_attn_layer.qkvifb_proj", "b"),
        "mlp.gate_proj.": ("ffn.gate_up_proj.", 0),
        "mlp.up_proj.": ("ffn.gate_up_proj.", 1),
    }
    # Maps from stored checkpoint keys to model attributes.
    # If the key of this dict is a substring of a checkpoint key,
    # it will be replaced by the corresponding value when loading the checkpoint.
    modules_mapping = {
        ".norm.": ".norm_out.",
        ".mlp.down_proj": ".ffn.down_proj",
        ".input_layernorm.": ".norm_attn.",
        ".post_attention_layernorm.": ".norm_ffn.",
        ".self_attn.head_proj_q": ".xlstm_attn_layer.q_head_proj",
        ".self_attn.head_proj_k": ".xlstm_attn_layer.k_head_proj",
        ".self_attn.o_proj": ".xlstm_attn_layer.out_proj",
    }

    def __init__(
        self,
        config: xLSTMDistillConfig,
        cache_config: CacheConfig | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        super().__init__()
        self.config = config
        self.model = xLSTMDistillModel(config, tp_rank=tp_rank, tp_size=tp_size)
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, tp_rank=tp_rank, tp_size=tp_size
        )
        self.logit_soft_cap = SoftCap(config.output_logit_soft_cap)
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
        logits = self.lm_head(hidden_states)
        if logits is None:
            # For TP ranks > 0
            return None
        logits = self.logit_soft_cap(logits)
        return logits


def convert_xlstm_distill_checkpoint(
    input_ckpt_dir: str,
    output_ckpt_dir: str,
    overwrite: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """
    Converts the state_dict from the original format to the format expected by the xLSTMDistillForCausalLM model.

    It multiplies the b gate projection weights with the q, k, v projection weights, thereby merging the qkv projection
    with the headwise b gate projection.

    This means only the bgate_preact.weight and bgate_preact.bias (if it exists) are changed by this function.

    Returns:
    - converted_state_dict: dict mapping parameter names in the xLSTMDistillForCausalLM model to their corresponding weights.
    - config_dict: dict containing the configuration parameters for the xLSTMDistillForCausalLM model, which is created based on the config.json in the input checkpoint directory.
    """

    input_ckpt_path = Path(input_ckpt_dir)
    output_ckpt_path = Path(output_ckpt_dir)
    if input_ckpt_path.resolve() == output_ckpt_path.resolve():
        raise ValueError("input_ckpt_dir and output_ckpt_dir must be different paths.")

    output_ckpt_path.mkdir(parents=True, exist_ok=True)
    output_checkpoint_exists = any(output_ckpt_path.glob("*"))

    # Load the config parameters
    config_path = input_ckpt_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config file: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        config_dict = json.load(f)
    config = create_xlstm_distill_config(config_dict)

    # Convert the checkpoint
    file_key_map, state_dict = _convert_xlstm_distill_state_dict(
        input_ckpt_dir=str(input_ckpt_path),
        num_heads_q=config.num_heads_q,
        num_heads_kv=config.num_heads_kv,
        head_size=config.head_size,
        hidden_size=config.hidden_size,
        block_list_name="layers",
    )

    if not output_checkpoint_exists or overwrite:
        # Copy the content of the original checkpoint to the new checkpoint, but skip .safetensors files.
        for item in input_ckpt_path.iterdir():
            dst = output_ckpt_path / item.name
            if item.is_dir():
                shutil.copytree(
                    item,
                    dst,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.safetensors"),
                )
                continue
            if item.suffix == ".safetensors":
                continue
            shutil.copy2(item, dst)

        # Save the converted checkpoint
        for file_name, keys in tqdm(
            file_key_map.items(), desc="Saving converted checkpoint files", unit="file"
        ):
            output_file_path = Path(output_ckpt_dir) / file_name
            output_state_dict = {key: state_dict[key] for key in keys}
            save_file(output_state_dict, str(output_file_path))

    return state_dict, asdict(config)


def _convert_xlstm_distill_state_dict(
    input_ckpt_dir: str,
    num_heads_q: int,
    num_heads_kv: int,
    head_size: int,
    hidden_size: int,
    block_list_name: str = "layers",
) -> tuple[dict[str, list[str]], OrderedDict[str, torch.Tensor]]:

    def get_keys_for_block(
        block_idx: int, state_dict: OrderedDict[str, torch.Tensor]
    ) -> list[str]:
        reg = re.compile(rf"{re.escape(block_list_name)}\.{block_idx}\.")
        return [key for key in state_dict.keys() if reg.search(key)]

    def get_num_blocks(state_dict: OrderedDict[str, torch.Tensor]) -> int:
        reg = re.compile(rf"{re.escape(block_list_name)}\.(\d+)\.")
        block_indices = set()
        for key in state_dict.keys():
            match = reg.search(key)
            if match:
                block_indices.add(int(match.group(1)))
        return max(block_indices) + 1 if block_indices else 0

    def get_block_keys_and_weights_for_map(
        block_idx: int,
        load_weight_map: dict[str, str],
        state_dict: OrderedDict[str, torch.Tensor],
    ) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
        """Loads the keys and weights for a specific block and maps the keys according to the provided load_weight_map."""
        keys_for_block = get_keys_for_block(block_idx, state_dict)
        block_keys: OrderedDict[str, str] = OrderedDict()
        block_weights: dict[str, torch.Tensor] = {}
        for key in keys_for_block:
            for target_key, load_key in load_weight_map.items():
                if key.endswith(load_key):
                    block_keys[target_key] = key
                    block_weights[target_key] = state_dict[key]
                    break
        return block_keys, block_weights

    # TODO: support biases in qkv
    load_weight_map = {
        "w_q": "q_proj.weight",
        "w_k": "k_proj.weight",
        "w_v": "v_proj.weight",
        "w_bgate": "bgate_preact.weight",
        "b_bgate": "bgate_preact.bias",
    }

    # Load the whole checkpoint to CPU memory
    file_key_map: dict[str, list] = defaultdict(list)
    state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()
    for file in tqdm(
        Path(input_ckpt_dir).glob("*.safetensors"),
        desc="Loading checkpoint files",
        unit="file",
    ):
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in state_dict:
                    raise ValueError(f"Duplicate key {key} found in checkpoint files.")
                state_dict[key] = f.get_tensor(key)
                file_key_map[file.name].append(key)

    # Iterate over the block list and convert the weights per layer
    # Modify the state dict in place to replace the original weights with the converted weights
    num_blocks = get_num_blocks(state_dict)
    for block_idx in tqdm(
        range(num_blocks), desc="Converting block weights", unit="block"
    ):
        block_key_map, block_tensor_map = get_block_keys_and_weights_for_map(
            block_idx, load_weight_map=load_weight_map, state_dict=state_dict
        )
        prev_dtype = block_tensor_map["w_q"].dtype
        # Merge bgate weights and biases for this block
        merged_w_bgate, merged_b_bgate = merge_bgate_projection_weights_and_biases(
            w_q=block_tensor_map["w_q"].float(),
            w_k=block_tensor_map["w_k"].float(),
            w_v=block_tensor_map["w_v"].float(),
            w_bgate=block_tensor_map["w_bgate"].float(),
            b_bgate=block_tensor_map["b_bgate"].float(),
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_size=head_size,
            hidden_size=hidden_size,
        )

        # Update the state dict in place with the merged weights and biases
        state_dict[block_key_map["w_bgate"]] = merged_w_bgate.to(dtype=prev_dtype)
        state_dict[block_key_map["b_bgate"]] = (
            merged_b_bgate.to(dtype=prev_dtype) if merged_b_bgate is not None else None
        )

    return dict(file_key_map), state_dict

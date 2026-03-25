from .qwen3 import Qwen3Config, Qwen3ForCausalLM  # noqa: F401
from .xlstm_distill import xLSTMDistillConfig, xLSTMDistillForCausalLM  # noqa: F401
from .xlstm_large import xLSTMLargeConfig, xLSTMLargeForCausalLM  # noqa: F401

_model_registry = {
    "qwen3": Qwen3ForCausalLM,
    "xlstm_large": xLSTMLargeForCausalLM,
    "xlstm_distill": xLSTMDistillForCausalLM,
}


def get_model_class(model_name: str) -> type:
    if model_name not in _model_registry:
        raise ValueError(
            f"Unknown model name: {model_name}. Available model names: {list(_model_registry.keys())}"
        )
    return _model_registry[model_name]

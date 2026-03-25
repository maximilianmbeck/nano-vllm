from dataclasses import fields

from nanovllm.config import Config
from nanovllm.engine.llm_engine import LLMEngine


class LLM(LLMEngine):
    def __init__(
        self, model_type: str, checkpoint_path: str, tokenizer=None, **kwargs
    ) -> None:
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(
            model_type=model_type, checkpoint_path=checkpoint_path, **config_kwargs
        )
        super().__init__(config, tokenizer)

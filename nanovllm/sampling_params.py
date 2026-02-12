from dataclasses import dataclass


@dataclass
class SamplingParams:
    temperature: float | None = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self):
        if self.temperature is not None:
            assert self.temperature > 1e-10, (
                "For greedy sampling, set temperature to None instead of 0.0"
            )

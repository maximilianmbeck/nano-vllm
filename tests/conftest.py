from pathlib import Path

import pytest
import yaml

from .utils.fixtures import test_output_folder, test_session_folder  # noqa


def load_yaml(file: Path | str) -> dict:
    with open(file) as f:
        return yaml.safe_load(f)


@pytest.fixture
def examples_qwen3_0_6B() -> list[dict[str, str | list[int]]]:
    examples_file = Path(__file__).parent / "data" / "completions" / "qwen3_0_6B.yaml"
    return load_yaml(examples_file)


PROMPT_DIR = Path(__file__).parent / "data" / "prompts"

basic_prompts = load_yaml(PROMPT_DIR / "basic.yaml")

ALL_PROMPTS = basic_prompts

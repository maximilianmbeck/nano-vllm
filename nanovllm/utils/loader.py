import json
import logging
import os
import re
from collections import OrderedDict
from dataclasses import asdict, is_dataclass
from glob import glob
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from nanovllm.config import CacheConfig, ModelConfigBase
from nanovllm.layers.interface import ModelWithCache
from nanovllm.models import get_model_class

LOGGER = logging.getLogger(__name__)


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    LOGGER.debug(f"Loading model \n {model}\n\n from [{path}]...")
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    modules_mapping = getattr(model, "modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                LOGGER.debug(f"Processing weight {weight_name} from file {file}...")
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        LOGGER.debug(
                            f"Loading packed weight [{weight_name},{f.get_tensor(weight_name).shape}] into module [{param_name},{param.shape}] with mapping {packed_modules_mapping[k]}."
                        )
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    for k in modules_mapping:
                        if k in weight_name:
                            param_name = weight_name.replace(k, modules_mapping[k])
                            param = model.get_parameter(param_name)
                            LOGGER.debug(
                                f"Loading weight [{weight_name},{f.get_tensor(weight_name).shape}] into module [{param_name},{param.shape}] with mapping ({k},{modules_mapping[k]})."
                            )
                            break
                    else:
                        param_name = weight_name
                        param = model.get_parameter(param_name)
                        LOGGER.debug(
                            f"Loading weight [{weight_name},{f.get_tensor(weight_name).shape}] into module [{param_name},{param.shape}] without mapping."
                        )
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, f.get_tensor(weight_name))


def state_dict_to_safetensors(
    state_dict: OrderedDict[str, torch.Tensor],
    output_path: Path | str,
    max_shard_size_bytes: int = 1 << 30,  # 1GB
):

    assert str(output_path).endswith(".safetensors"), (
        "Output path must end with .safetensors"
    )
    output_path = Path(output_path)

    if max_shard_size_bytes is not None:
        keys = list(state_dict)
        shard_size = 0
        idx = 0
        key_idx = 0
        state_dict_shard = {}
        next_tensor = state_dict[keys[key_idx]]
        next_size = int(next_tensor.dtype.itemsize * next_tensor.numel())
        while key_idx < len(list(keys)):
            while shard_size + next_size < max_shard_size_bytes and key_idx < len(
                list(keys)
            ):
                state_dict_shard[keys[key_idx]] = next_tensor
                shard_size += next_size
                key_idx += 1
                if key_idx < len(list(keys)):
                    next_tensor = state_dict[keys[key_idx]]
                    next_size = int(next_tensor.dtype.itemsize * next_tensor.numel())
            if shard_size == 0:
                LOGGER.error("Single tensor is larger than maximal file size.")
                break
            save_file(
                state_dict_shard,
                str(output_path).replace(".safetensors", f"_{idx}.safetensors"),
            )
            state_dict_shard = {}
            shard_size = 0
            idx += 1
    else:
        save_file(state_dict, output_path)

    LOGGER.info(f"Checkpoint saved as {output_path}")


def safetensors_to_state_dict(
    input_path: Path | str,
    device: str | torch.device = "cpu",
) -> OrderedDict[str, torch.Tensor]:
    """
    Loads a state dict from a safetensors checkpoint written by `state_dict_to_safetensors`.

    Supports both:
    - single file checkpoints: `model.safetensors`
    - sharded checkpoints: `model_0.safetensors`, `model_1.safetensors`, ...
    """

    assert str(input_path).endswith(".safetensors"), (
        "Input path must end with .safetensors"
    )
    input_path = Path(input_path)

    files_to_load: list[Path]
    if input_path.exists():
        files_to_load = [input_path]
    else:
        shard_pattern = f"{input_path.stem}_*.safetensors"
        shard_files = list(input_path.parent.glob(shard_pattern))
        if not shard_files:
            raise FileNotFoundError(
                f"No safetensors file found at {input_path} and no shards matching {shard_pattern}."
            )

        def _shard_index(path: Path) -> int:
            match = re.search(r"_(\d+)\.safetensors$", path.name)
            return int(match.group(1)) if match else -1

        files_to_load = sorted(shard_files, key=_shard_index)

    state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()
    for file in files_to_load:
        with safe_open(str(file), "pt", str(device)) as f:
            for key in f.keys():
                if key in state_dict:
                    raise ValueError(f"Duplicate tensor key found while loading: {key}")
                state_dict[key] = f.get_tensor(key)

    LOGGER.info(f"Checkpoint loaded from {len(files_to_load)} file(s): {input_path}")
    return state_dict


def save_model(save_dir: str | Path, model: nn.Module, exist_ok: bool = False) -> None:
    """
    Saves the model checkpoint to the specified directory in safetensors format.

    The directory will have the following structure:

    save_dir/
      model.safetensors (or model_0.safetensors, model_1.safetensors, ... if sharding is needed)
      config.json
    """

    save_dir = Path(save_dir)

    save_dir.mkdir(parents=True, exist_ok=exist_ok)

    # Save the config
    assert hasattr(model, "config"), "Model must have a config attribute to be saved."
    config = model.config
    if is_dataclass(config) and not isinstance(config, type):
        config_dict = asdict(config)
    elif hasattr(config, "to_dict"):
        config_dict = config.to_dict()
    else:
        raise ValueError("Model config must be a dataclass or have a to_dict method.")
    with open(save_dir / "config.json", "w") as f:
        json.dump(config_dict, f)

    # Save the model weights
    state_dict = model.state_dict()
    state_dict_to_safetensors(state_dict, save_dir / "model.safetensors")


def create_and_load_model(
    model_type: str,
    config: ModelConfigBase | None = None,
    cache_config: CacheConfig | None = None,
    checkpoint_path: str | None = None,
    tp_rank: int | None = None,
    tp_size: int | None = None,
) -> ModelWithCache:
    """Creates a model instance of the specified type and loads the checkpoint if provided."""
    from nanovllm.models import get_model_class

    model_class = get_model_class(model_type)

    if config is None:
        assert checkpoint_path is not None, (
            "Checkpoint path must be provided if config is not given."
        )
        config = load_config_from_checkpoint(model_type, checkpoint_path)

    model = model_class(
        config, cache_config=cache_config, tp_rank=tp_rank, tp_size=tp_size
    )

    if checkpoint_path is not None:
        load_model(model, path=checkpoint_path)

    return model


def load_config_from_checkpoint(
    model_type: str, checkpoint_path: str
) -> "ModelConfigBase":
    """Loads the model config from a checkpoint directory."""

    from dacite import from_dict
    from transformers import PretrainedConfig

    model_class = get_model_class(model_type)
    assert hasattr(model_class, "config_class"), (
        f"Model class {model_class} must have a config_class attribute pointing to the model config dataclass."
    )

    model_config_class = model_class.config_class

    if issubclass(model_config_class, PretrainedConfig):
        model_config = PretrainedConfig.from_pretrained(checkpoint_path)
    else:
        with open(Path(checkpoint_path) / "config.json") as f:
            config_dict = json.load(f)

        if hasattr(model_class, "config_from_dict_fn"):
            model_config = model_class.config_from_dict_fn(config_dict)
        else:
            model_config = from_dict(model_config_class, config_dict)

    return model_config

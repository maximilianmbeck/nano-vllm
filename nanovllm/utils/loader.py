import logging
import os
from collections import OrderedDict
from glob import glob
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

LOGGER = logging.getLogger(__name__)


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    LOGGER.debug(f"Loading model \n {model}\n\n from [{path}]...")
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, f.get_tensor(weight_name))


def params_to_safetensors(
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


def save_model(save_dir: str | Path, model: nn.Module, exist_ok: bool = False) -> None:

    save_dir = Path(save_dir)
    assert save_dir.is_dir(), f"{save_dir} is not a valid directory."
    save_dir.mkdir(parents=True, exist_ok=exist_ok)

    #

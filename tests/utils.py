import logging
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.context import set_context
from nanovllm.utils.loader import load_model

from .fixtures import TEST_OUTPUT_FOLDER, TIMESTAMP

LOGGER = logging.getLogger(__name__)


def load_and_run_model(
    config: Config,
    tp_rank: int,
    tp_size: int,
    input_ids: list[int],
    positions: list[int],
    cu_seqlens_qk: list[int],
    max_seqlen_qk: int,
    model_dtype_override: torch.dtype | None = None,
) -> torch.Tensor | None:
    # Only rank 0 returns the logits, other processes return None

    dist.init_process_group(
        "nccl",
        "tcp://localhost:2333",
        world_size=tp_size,
        rank=tp_rank,
        device_id=tp_rank,
    )
    global TIMESTAMP, TEST_OUTPUT_FOLDER
    handlers = [logging.StreamHandler(sys.stdout)]
    if TIMESTAMP is not None:
        logfile = TEST_OUTPUT_FOLDER / TIMESTAMP / "pytest.log"
        file_handler = logging.FileHandler(filename=logfile)
        handlers.append(file_handler)

    logging.basicConfig(
        handlers=handlers,
        level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
        format=f"[R{tp_rank}] " + "%(asctime)s %(name)s %(levelname)s: %(message)s",
        force=True,
    )

    # TODO@maximilianmbeck make sure that model is not initialized twice.
    torch.cuda.set_device(tp_rank)
    default_dtype = torch.get_default_dtype()
    if model_dtype_override is not None:
        torch.set_default_dtype(model_dtype_override)
    else:
        torch.set_default_dtype(config.hf_config.dtype)
    torch.set_default_device("cuda")
    model = Qwen3ForCausalLM(config.hf_config, tp_rank=tp_rank, tp_size=tp_size)
    LOGGER.debug(f"before model loading: {next(model.parameters()).device}")
    load_model(model, config.model)
    LOGGER.debug(f"after model loading: {next(model.parameters()).device}")

    torch.set_default_dtype(default_dtype)
    torch.set_default_device("cpu")
    dist.barrier()  # Ensure all processes have loaded the model before proceeding

    # Prepare context for model forward pass
    input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(
        non_blocking=True
    )
    positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(
        non_blocking=True
    )
    cu_seqlens_q = torch.tensor(cu_seqlens_qk, dtype=torch.int32, pin_memory=True).cuda(
        non_blocking=True
    )
    cu_seqlens_k = torch.tensor(cu_seqlens_qk, dtype=torch.int32, pin_memory=True).cuda(
        non_blocking=True
    )
    max_seqlen_q = max_seqlen_qk
    max_seqlen_k = max_seqlen_qk
    # Set the global context for the model forward pass computation
    set_context(
        is_prefill=True,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        return_all_logits=True,  # We need all logits for correctness testing
    )

    with torch.inference_mode():
        hidden_states = model(input_ids, positions)
        logits = model.compute_logits(hidden_states)

    dist.destroy_process_group()

    return logits


def compute_logits(
    config: Config,
    input_ids: list[int],
    positions: list[int],
    cu_seqlens_qk: list[int],
    max_seqlen_qk: int,
    tp_size: int = 1,
    model_dtype_override: torch.dtype | None = None,
) -> torch.Tensor:
    ps: list[mp.Process] = []

    if tp_size > 1:
        ctx = mp.get_context("spawn")
        # The main process (rank=0) will also run a ModelRunner, so we only need to
        # spawn tensor_parallel_size - 1 processes and start with rank=1.
        for i in range(1, tp_size):
            process = ctx.Process(
                target=load_and_run_model,
                args=(
                    config,
                    i,
                    tp_size,
                    input_ids,
                    positions,
                    cu_seqlens_qk,
                    max_seqlen_qk,
                    model_dtype_override,
                ),
            )
            process.start()
            ps.append(process)

    # Run the model in the main process (rank=0)
    logits = load_and_run_model(
        config,
        0,
        tp_size,
        input_ids,
        positions,
        cu_seqlens_qk,
        max_seqlen_qk,
        model_dtype_override,
    )

    for p in ps:
        p.join()

    return logits

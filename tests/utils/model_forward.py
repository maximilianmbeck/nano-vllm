import logging
import os
import sys
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanovllm.models import get_model_class
from nanovllm.utils.context import set_context
from nanovllm.utils.loader import load_model

from .check_diffs import check_diffs_logits, logit_diff_log_str

LOGGER = logging.getLogger(__name__)


def create_sequences_and_positions(
    lengths: list[int], vocab_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, list[torch.Tensor]]:
    """Create sequences and positions for variable-length inputs."""
    seqs = []
    positions = []
    for length in lengths:
        seq = torch.randint(low=0, high=vocab_size, size=(length,))
        seqs.append(seq)
        positions.extend(range(length))
    cu_seqlens = torch.tensor([0] + lengths).cumsum(0)
    max_seqlen = max(lengths)
    return torch.cat(seqs), torch.tensor(positions), cu_seqlens, max_seqlen, seqs


def load_and_run_model(
    model_specifier: str,
    model_config: Any,
    model_checkpoint: str,
    tp_rank: int,
    tp_size: int,
    input_ids: list[int],
    positions: list[int],
    cu_seqlens_qk: list[int],
    max_seqlen_qk: int,
    model_dtype_override: torch.dtype | None = None,
    logfile: str | None = None,
) -> torch.Tensor | None:
    # Only rank 0 returns the logits, other processes return None

    dist.init_process_group(
        "nccl",
        "tcp://localhost:2333",
        world_size=tp_size,
        rank=tp_rank,
        device_id=tp_rank,
    )
    handlers = [logging.StreamHandler(sys.stdout)]
    if logfile is not None:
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
    elif hasattr(model_config, "dtype"):
        torch.set_default_dtype(model_config.dtype)
    else:
        raise ValueError(
            "Model dtype is not specified. Please set model_config.dtype or provide model_dtype_override."
        )
    torch.set_default_device("cuda")
    ModelClass = get_model_class(model_specifier)
    model = ModelClass(model_config, tp_rank=tp_rank, tp_size=tp_size)
    LOGGER.debug(f"before model loading: {next(model.parameters()).device}")
    load_model(model, model_checkpoint)
    LOGGER.debug(f"after model loading: {next(model.parameters()).device}")

    cache = model.allocate_cache(num_cache_blocks=100)

    torch.set_default_dtype(default_dtype)
    torch.set_default_device("cpu")
    dist.barrier()  # Ensure all processes have loaded the model before proceeding

    # Prepare context for model forward pass
    def _to_cuda_pinned(
        x: list[int] | torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            t = x.detach().to(device="cpu", dtype=dtype, copy=False)
        else:
            t = torch.tensor(x, dtype=dtype)
        if not t.is_pinned():
            t = t.pin_memory()
        return t.cuda(non_blocking=True)

    input_ids = _to_cuda_pinned(input_ids, torch.int64)
    positions = _to_cuda_pinned(positions, torch.int64)
    cu_seqlens_q = _to_cuda_pinned(cu_seqlens_qk, torch.int32)
    cu_seqlens_k = _to_cuda_pinned(cu_seqlens_qk, torch.int32)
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
    model_specifier: str,
    model_config: Any,
    model_checkpoint: str,
    input_ids: list[int],
    positions: list[int],
    cu_seqlens_qk: list[int],
    max_seqlen_qk: int,
    tp_size: int = 1,
    model_dtype_override: torch.dtype | None = None,
    logfile: str | None = None,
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
                    model_specifier,
                    model_config,
                    model_checkpoint,
                    i,
                    tp_size,
                    input_ids,
                    positions,
                    cu_seqlens_qk,
                    max_seqlen_qk,
                    model_dtype_override,
                    logfile,
                ),
            )
            process.start()
            ps.append(process)

    # Run the model in the main process (rank=0)
    logits = load_and_run_model(
        model_specifier,
        model_config,
        model_checkpoint,
        0,
        tp_size,
        input_ids,
        positions,
        cu_seqlens_qk,
        max_seqlen_qk,
        model_dtype_override,
        logfile,
    )

    for p in ps:
        p.join()

    return logits


def compute_logit_diffs_for_tp(
    model_specifier: str,
    model_config: Any,
    model_checkpoint: str,
    input_ids: list[int],
    positions: list[int],
    cu_seqlens_qk: list[int],
    max_seqlen_qk: int,
    tp_size: int,
    dtype_strings: list[str] = ["float16", "bfloat16"],
    dtype_tolerances: dict[str | None, dict[str, float]] = {
        "float16": {"atol": 1e-2, "rtol": 3e-2},
        "bfloat16": {"atol": 1e-2, "rtol": 3e-2},
        None: {"atol": 1e-2, "rtol": 1e-3},
    },
    logfile: str | None = None,
) -> None:
    metrics_results = {}

    for dtype_str in dtype_strings:
        LOGGER.info(f"Running model with TP=1 and dtype override: {dtype_str}")

        # Run baseline with tp_size = 1
        baseline_logits = compute_logits(
            model_specifier=model_specifier,
            model_config=model_config,
            model_checkpoint=model_checkpoint,
            input_ids=input_ids,
            positions=positions,
            cu_seqlens_qk=cu_seqlens_qk,
            max_seqlen_qk=max_seqlen_qk,
            tp_size=1,
            model_dtype_override=(
                getattr(torch, dtype_str) if dtype_str is not None else None
            ),
            logfile=logfile,
        )
        LOGGER.info(f"Running model with TP={tp_size} and dtype override: {dtype_str}")
        # Run test target with tp_size
        target_logits = compute_logits(
            model_specifier=model_specifier,
            model_config=model_config,
            model_checkpoint=model_checkpoint,
            input_ids=input_ids,
            positions=positions,
            cu_seqlens_qk=cu_seqlens_qk,
            max_seqlen_qk=max_seqlen_qk,
            tp_size=tp_size,
            model_dtype_override=(
                getattr(torch, dtype_str) if dtype_str is not None else None
            ),
            logfile=logfile,
        )

        diff_metrics = check_diffs_logits(
            logits_ref=baseline_logits,
            logits_test=target_logits,
            **dtype_tolerances[dtype_str],
            assert_close=False,  # We want to log the diff metrics even if they don't meet the tolerances
            log_to_console=False,  # We log all metrics together at the end
        )
        metrics_results[dtype_str] = diff_metrics

    for dtype_str, diff_metrics in metrics_results.items():
        LOGGER.info(
            f"dtype {dtype_str.upper():<10} :{logit_diff_log_str(diff_metrics)}"
        )

    return metrics_results

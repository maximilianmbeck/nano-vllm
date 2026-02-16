import logging

import torch

LOGGER = logging.getLogger(__name__)


def check_diffs_logits(
    logits_ref: torch.Tensor,
    logits_test: torch.Tensor,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    assert_close: bool = False,
    log_to_console: bool = True,
    msg: str | None = None,
) -> dict[str, float]:
    """Calculate a few metrics to compare the reference and test logits."""

    # compute metrics in float32 for better precision, but keep the original tensors unchanged
    logits_test = logits_test.float()
    logits_ref = logits_ref.float()

    # Calculate absolute and relative differences
    diff = logits_test - logits_ref
    max_abs_diff = diff.abs().max().item()
    mean_abs_diff = diff.abs().mean().item()

    rel_error = (diff.abs() / (logits_ref.abs().clamp(min=1e-8))).max().item()

    metrics = {
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "max_rel_error": rel_error,
    }

    # Mismatched elements
    mismatched = (diff.abs() > atol + rtol * logits_ref.abs()).sum().item()
    total_elements = logits_ref.numel()
    metrics.update(
        {
            "mismatched_elements": mismatched,
            "total_elements": total_elements,
            "mismatch_percentage": mismatched / total_elements * 100,
            "atol": atol,
            "rtol": rtol,
        }
    )

    # KL divergence
    p = torch.log_softmax(logits_ref, dim=-1)  # true distribution (tp_size = 1)
    q = torch.log_softmax(logits_test, dim=-1)  # approx distribution (tp_size > 1)
    kl = (p.exp() * (p - q)).sum(-1).mean().item()

    metrics["kl_divergence(tp1,tpX)"] = kl

    # Cosine similarity between the flattened logits
    global_cos_sim = torch.nn.functional.cosine_similarity(
        logits_ref.flatten(), logits_test.flatten(), dim=0
    ).item()

    metrics["cosine_similarity_global(tp1,tpX)"] = global_cos_sim

    # Top-k index match, topk = 1 is argmax accuracy
    ks = [1, 5, 10]
    for k in ks:
        topk_ref = logits_ref.topk(k=k, dim=-1).indices
        topk_test = logits_test.topk(k=k, dim=-1).indices
        index_match = (topk_ref == topk_test).float().mean().item()
        metrics[f"topk-{k}_index_match"] = index_match

    if assert_close:
        torch.testing.assert_close(
            logits_ref, logits_test, atol=atol, rtol=rtol, msg=msg
        )

    if log_to_console:
        LOGGER.info(logit_diff_log_str(metrics))

    return metrics


def logit_diff_log_str(metrics: dict[str, float]) -> str:

    n_digits_n_elements = len(str(metrics["total_elements"]))

    return (
        f"Abs. diff - max: {metrics['max_abs_diff']:.4f}, mean: {metrics['mean_abs_diff']:.4f}, max_rel_error: {float(metrics['max_rel_error']):9.2f}"
        f"| Mismatched (atol={metrics['atol']:.2e}, rtol={metrics['rtol']:.2e}): {int(metrics['mismatched_elements']):0{n_digits_n_elements}d} / {int(metrics['total_elements'])} ({metrics['mismatch_percentage']:5.2f}%)"
        f"| KL div (tp1 vs tpX): {metrics['kl_divergence(tp1,tpX)']:.4f}"
        f"| Cosine sim (global): {metrics['cosine_similarity_global(tp1,tpX)']:.4f}"
        f"| Top-k index match: k=1:{metrics['topk-1_index_match']:.4f}, k=5: {metrics['topk-5_index_match']:.4f}, k=10: {metrics['topk-10_index_match']:.4f}"
    )

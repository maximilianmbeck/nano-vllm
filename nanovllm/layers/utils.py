import torch


def seqs_to_batch(
    seqs: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    pad_value: float | int,
) -> torch.Tensor:
    """Convert concatenated sequences into a padded batch."""
    bsz = len(cu_seqlens) - 1
    batch = torch.full(
        (bsz, max_seqlen, *seqs.shape[1:]),
        pad_value,
        dtype=seqs.dtype,
        device=seqs.device,
    )
    for i in range(bsz):
        start, end = cu_seqlens[i], cu_seqlens[i + 1]
        length = end - start
        batch[i, :length] = seqs[start:end]
    return batch


def batch_to_seqs(batch: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Convert a padded batch back into concatenated sequences."""
    seqs = []
    for i in range(len(cu_seqlens) - 1):
        start, end = cu_seqlens[i], cu_seqlens[i + 1]
        length = end - start
        seqs.append(batch[i, :length])
    return torch.cat(seqs)

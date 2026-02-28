from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from nanovllm.layers.utils import seqs_to_batch


def reshape_attn_outputs_seqs(
    reference_batch: SequenceBatch,
    reference_outputs: torch.Tensor,
    target_batch_chunks: list[SequenceBatch],
    target_batch_outputs: list[torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Reshape reference and target outputs into a
    (num_seqs, max_seq_len, num_heads_q, head_size)
    format for comparison.
    """
    reference_outputs_reshaped = seqs_to_batch(
        reference_outputs,
        cu_seqlens=reference_batch.cu_seqlens_q,
        max_seqlen=reference_batch.max_seqlen_q,
        pad_value=0.0,
    )
    reference_positions_reshaped = seqs_to_batch(
        reference_batch.positions,
        cu_seqlens=reference_batch.cu_seqlens_q,
        max_seqlen=reference_batch.max_seqlen_q,
        pad_value=-1,
    )
    output_chunked_reshaped = torch.zeros_like(reference_outputs_reshaped)
    output_positions_chunked_reshaped = torch.full_like(
        reference_positions_reshaped, fill_value=-1
    )
    for batch, out in zip(target_batch_chunks, target_batch_outputs):
        for i in range(len(batch.seqlens_q)):
            out_seq_start_idx = batch.cu_seqlens_q[i].item()
            out_seq_end_idx = batch.cu_seqlens_q[i + 1].item()

            output_chunked_reshaped[
                i, batch.positions[out_seq_start_idx:out_seq_end_idx]
            ] = out[out_seq_start_idx:out_seq_end_idx]
            output_positions_chunked_reshaped[
                i, batch.positions[out_seq_start_idx:out_seq_end_idx]
            ] = batch.positions[out_seq_start_idx:out_seq_end_idx]

    return {
        "reference_outputs": reference_outputs_reshaped,
        "reference_positions": reference_positions_reshaped,
        "target_outputs": output_chunked_reshaped,
        "target_positions": output_positions_chunked_reshaped,
    }


@dataclass(frozen=True)
class SequenceBatch:
    """Container for one SWA-ready batch description.

    For the original sequence coordinates we assume the sequences are concatenated in batch order
    E.g. for 2 sequences:
    seqs:             [S0, S0, S0, S1, S1, S1, S1]
    positions:        [0,  1,  2,  0,  1,  2,  3]  (relative to each sequence)
    global_positions: [0,  1,  2,  3,  4,  5,  6]  (absolute in concatenated batch)

    Attributes:
            positions: Flattened token positions for all query tokens in batch order.
            cu_seqlens_q: Cumulative query lengths (shape: num_seqs + 1).
            cu_seqlens_k: Cumulative key/value lengths including prefix (shape: num_seqs + 1).
            max_seqlen_q: Maximum per-sequence query length in the batch.
            max_seqlen_k: Maximum per-sequence key/value length in the batch.
            seqlens_q: Per-sequence query lengths.
            seqlens_k: Per-sequence key/value lengths (prefix-aware).
            starts: Per-sequence start offsets used to build this batch.
            global_positions: Flattened token positions in global batch coordinates.
    """

    positions: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    seqlens_q: list[int]
    seqlens_k: list[int]
    starts: list[int]
    global_positions: torch.Tensor

    def as_swa_inputs(self) -> dict[str, torch.Tensor | int]:
        """Return the fields typically passed to `SWA.forward` as keyword arguments."""
        return {
            "positions": self.positions,
            "cu_seqlens_q": self.cu_seqlens_q,
            "cu_seqlens_k": self.cu_seqlens_k,
            "max_seqlen_q": self.max_seqlen_q,
            "max_seqlen_k": self.max_seqlen_k,
        }

    def create_qkv_inputs(
        self,
        q_shape: Sequence[int],
        kv_shape: Sequence[int],
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Create dummy query/key/value tensors with appropriate shapes for this batch."""
        total_toks = int(self.cu_seqlens_q[-1].item())
        q = torch.randn((total_toks, *q_shape), device=device, dtype=dtype)
        k = torch.randn((total_toks, *kv_shape), device=device, dtype=dtype)
        v = torch.randn((total_toks, *kv_shape), device=device, dtype=dtype)
        return q, k, v

    def select_qkv_inputs(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select the appropriate query/key/value slices for this batch from full tensors."""
        q_selected = q[self.global_positions]
        k_selected = k[self.global_positions]
        v_selected = v[self.global_positions]
        return q_selected, k_selected, v_selected


class SequenceMock:
    """Generates SWA-style sequence metadata for full and chunked forwards.

    `cu_seqlens_k` is prefix-aware and computed as `start + length` per sequence.

    Typical usage:
            1. Build a one-shot baseline with `full_batch()`.
            2. Build chunked forwards with repeated `next_chunk(...)` calls.
            3. Compare outputs/cache behavior between both execution modes.
    """

    def __init__(
        self,
        sequence_lengths: Sequence[int],
        *,
        device: torch.device | str | None = None,
    ) -> None:
        if len(sequence_lengths) == 0:
            raise ValueError("sequence_lengths must contain at least one sequence")

        self._sequence_lengths = [int(length) for length in sequence_lengths]
        if any(length < 0 for length in self._sequence_lengths):
            raise ValueError("sequence lengths must be non-negative")

        self.device = device
        self._cursor = [0 for _ in self._sequence_lengths]

    @property
    def num_sequences(self) -> int:
        """Number of logical sequences tracked by the mock."""
        return len(self._sequence_lengths)

    @property
    def total_lengths(self) -> list[int]:
        """Original full lengths for each logical sequence."""
        return self._sequence_lengths.copy()

    @property
    def cursor(self) -> list[int]:
        """Current consumed-token offset per sequence used by `next_chunk`."""
        return self._cursor.copy()

    @property
    def remaining_lengths(self) -> list[int]:
        """Remaining (not yet consumed) token counts per sequence."""
        return [
            total_length - current_pos
            for total_length, current_pos in zip(self._sequence_lengths, self._cursor)
        ]

    def reset(self) -> None:
        """Reset internal chunk cursor so chunking restarts from position 0."""
        self._cursor = [0 for _ in self._sequence_lengths]

    def full_batch(self) -> SequenceBatch:
        """Build a single-pass batch that contains each sequence in full."""
        return self.make_batch(
            starts=[0] * self.num_sequences,
            lengths=self._sequence_lengths,
            advance=False,
        )

    def next_chunk(self, chunk_lengths: Sequence[int]) -> SequenceBatch:
        """Build the next chunk from the internal cursor and advance it.

        Args:
                chunk_lengths: Per-sequence chunk sizes to take from current cursor.

        Returns:
                A `SequenceBatch` representing one chunked forward step.
        """
        return self.make_batch(starts=self._cursor, lengths=chunk_lengths, advance=True)

    def make_batch(
        self,
        *,
        starts: Sequence[int],
        lengths: Sequence[int],
        advance: bool = False,
    ) -> SequenceBatch:
        """Build a batch for arbitrary subsequences.

        Each sequence contributes tokens in `[start, start + length)`. The returned
        `cu_seqlens_k` is prefix-aware and uses `start + length` per sequence.

        For the original sequence coordinates we assume the sequences are concatenated in batch order
        E.g. for 2 sequences:
        seqs:             [S0, S0, S0, S1, S1, S1, S1]
        positions:        [0,  1,  2,  0,  1,  2,  3]  (relative to each sequence)
        global_positions: [0,  1,  2,  3,  4,  5,  6]  (absolute in concatenated batch)

        Args:
                starts: Per-sequence start offsets in original sequence coordinates.
                lengths: Per-sequence query lengths to include.
                advance: If True, require starts to match the current cursor and then
                        advance cursor to `start + length`.

        Returns:
                A `SequenceBatch` with flattened `positions` and SWA-compatible seqlens.

        Raises:
                ValueError: If dimensions mismatch, indices are invalid, or `advance`
                        constraints are violated.
        """
        starts_list = [int(start) for start in starts]
        lengths_list = [int(length) for length in lengths]

        if len(starts_list) != self.num_sequences:
            raise ValueError(
                f"starts must have length {self.num_sequences}, got {len(starts_list)}"
            )
        if len(lengths_list) != self.num_sequences:
            raise ValueError(
                f"lengths must have length {self.num_sequences}, got {len(lengths_list)}"
            )

        positions_flat: list[int] = []
        seqlens_q: list[int] = []
        seqlens_k: list[int] = []

        global_positions_flat: list[int] = []
        prev_seqs_offset = 0

        for seq_idx, (start, length, total_length) in enumerate(
            zip(starts_list, lengths_list, self._sequence_lengths)
        ):
            if start < 0:
                raise ValueError(
                    f"start must be >= 0 for sequence {seq_idx}, got {start}"
                )
            if length < 0:
                raise ValueError(
                    f"length must be >= 0 for sequence {seq_idx}, got {length}"
                )
            if start > total_length:
                raise ValueError(
                    f"start exceeds sequence length for sequence {seq_idx}: "
                    f"start={start}, sequence_length={total_length}"
                )
            if start + length > total_length:
                raise ValueError(
                    f"subsequence exceeds sequence length for sequence {seq_idx}: "
                    f"start={start}, length={length}, sequence_length={total_length}"
                )
            if advance and start != self._cursor[seq_idx]:
                raise ValueError(
                    "advance=True requires starts to match current cursor values; "
                    f"sequence {seq_idx} has cursor={self._cursor[seq_idx]}, start={start}"
                )

            seqlens_q.append(length)
            seqlens_k.append(start + length)
            positions_flat.extend(range(start, start + length))
            global_positions_flat.extend(
                range(prev_seqs_offset + start, prev_seqs_offset + start + length)
            )
            prev_seqs_offset += total_length

        cu_seqlens_q = torch.tensor(
            [0] + seqlens_q, dtype=torch.int64, device=self.device
        ).cumsum(0)
        cu_seqlens_k = torch.tensor(
            [0] + seqlens_k, dtype=torch.int64, device=self.device
        ).cumsum(0)
        positions = torch.tensor(positions_flat, dtype=torch.int64, device=self.device)
        global_positions = torch.tensor(
            global_positions_flat, dtype=torch.int64, device=self.device
        )

        if advance:
            self._cursor = [
                start + length for start, length in zip(starts_list, lengths_list)
            ]

        return SequenceBatch(
            positions=positions,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max(seqlens_q, default=0),
            max_seqlen_k=max(seqlens_k, default=0),
            seqlens_q=seqlens_q,
            seqlens_k=seqlens_k,
            starts=starts_list,
            global_positions=global_positions,
        )

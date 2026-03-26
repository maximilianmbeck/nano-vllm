from nanovllm.engine.block_manager import BlockManagerNoPrefixCache
from nanovllm.engine.sequence import Sequence


def test_block_manager_no_prefix_cache_attention_only():
    old_block_size = Sequence.block_size
    Sequence.block_size = 4
    try:
        manager = BlockManagerNoPrefixCache(
            num_blocks=8,
            block_size=4,
            use_attention_blocks=True,
            use_fixed_cache_blocks=False,
        )
        seq = Sequence([1, 2, 3, 4, 5, 6])

        assert manager.can_allocate(seq)
        manager.allocate(seq)

        assert seq.block_table == [0, 1]
        assert seq.cache_block_idx == -1
        assert seq.num_cached_tokens == 0

        seq.append_token(7)
        manager.may_append(seq)
        assert seq.block_table == [0, 1]

        seq.append_token(8)
        manager.may_append(seq)
        assert seq.block_table == [0, 1]
        assert manager.blocks[1].token_ids == [5, 6, 7, 8]

        seq.append_token(9)
        assert manager.can_append(seq)
        manager.may_append(seq)
        assert seq.block_table == [0, 1, 2]

        manager.deallocate(seq)
        assert not seq.block_table
        assert sorted(manager.free_block_ids) == list(range(8))
    finally:
        Sequence.block_size = old_block_size


def test_block_manager_no_prefix_cache_fixed_only():
    reset_calls = []
    manager = BlockManagerNoPrefixCache(
        num_blocks=0,
        block_size=4,
        num_fixed_cache_blocks=2,
        use_attention_blocks=False,
        use_fixed_cache_blocks=True,
        reset_fixed_cache_block_fn=reset_calls.append,
    )
    seq = Sequence([1, 2, 3])

    assert manager.can_allocate(seq)
    manager.allocate(seq)

    assert seq.block_table == []
    assert seq.cache_block_idx == 0
    assert reset_calls == [0]
    assert manager.can_append(seq)

    manager.deallocate(seq)
    assert seq.cache_block_idx == -1
    assert sorted(manager.free_fixed_cache_block_ids) == [0, 1]
    assert reset_calls == [0, 0]


def test_block_manager_no_prefix_cache_hybrid():
    reset_calls = []
    old_block_size = Sequence.block_size
    Sequence.block_size = 2
    try:
        manager = BlockManagerNoPrefixCache(
            num_blocks=4,
            block_size=2,
            num_fixed_cache_blocks=4,
            use_attention_blocks=True,
            use_fixed_cache_blocks=True,
            reset_fixed_cache_block_fn=reset_calls.append,
        )
        seq = Sequence([10, 11, 12])

        manager.allocate(seq)

        assert seq.block_table == [0, 1]
        assert seq.cache_block_idx == 0
        assert reset_calls == [0]

        seq.append_token(13)
        manager.may_append(seq)
        assert manager.blocks[1].token_ids == [12, 13]

        seq.append_token(14)
        assert manager.can_append(seq)
        manager.may_append(seq)
        assert seq.block_table == [0, 1, 2]

        manager.deallocate(seq)
        assert seq.block_table == []
        assert seq.cache_block_idx == -1
        assert reset_calls == [0, 0]
    finally:
        Sequence.block_size = old_block_size

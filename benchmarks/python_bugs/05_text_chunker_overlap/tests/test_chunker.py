import pytest

from chunker import chunk_text


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        chunk_text("abcdef", chunk_size=4, overlap=4)
    with pytest.raises(ValueError):
        chunk_text("abcdef", chunk_size=4, overlap=-1)


def test_no_redundant_tail_chunk() -> None:
    # 长度 10, chunk_size=6, overlap=2 -> 期望 ["012345", "456789"]，不应再多出 ["89"]
    assert chunk_text("0123456789", chunk_size=6, overlap=2) == ["012345", "456789"]


def test_short_text_single_chunk() -> None:
    assert chunk_text("hello", chunk_size=10, overlap=2) == ["hello"]

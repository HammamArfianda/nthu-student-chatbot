import pytest

from chatbot.chunking import chunk_document, clean_text, split_text


def test_short_text_is_one_chunk():
    assert split_text("Bring your passport and ARC.", chunk_size=800, overlap=150) == [
        "Bring your passport and ARC."
    ]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n\n  ") == []


def test_long_text_is_split_with_overlap():
    sentences = [f"Sentence number {i} about the ARC renewal process." for i in range(60)]
    text = " ".join(sentences)
    chunks = split_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    # every sentence survives in at least one chunk
    for s in sentences:
        assert any(s in c for c in chunks)
    # consecutive chunks share some text (the overlap)
    assert chunks[0][-30:].split()[-1] in chunks[1]


def test_chinese_text_splits_at_full_stops():
    text = "請攜帶護照和居留證。" * 80
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(c.endswith("。") for c in chunks[:-1])


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=100, overlap=100)


def test_clean_text_collapses_whitespace():
    assert clean_text("ARC   info\n\n\n\nNext") == "ARC info\n\nNext"


def test_chunk_document_keeps_source_and_ids():
    chunks = chunk_document("Some text. " * 200, source="OGA ARC", url="https://example.com", chunk_size=300, overlap=50)
    assert {c.source for c in chunks} == {"OGA ARC"}
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert len({c.id for c in chunks}) == len(chunks)

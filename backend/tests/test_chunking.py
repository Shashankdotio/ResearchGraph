
import pytest

from app.extraction.pdf import ExtractedPage
from app.extraction.chunking import chunk_pages


def test_chunk_pages_splits_long_text():
    text = "word " * 600
    pages = [ExtractedPage(page_number=1, text=text)]

    chunks = chunk_pages(pages, max_chars=500, overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 500 for chunk in chunks)
    assert all(chunk.page_number == 1 for chunk in chunks)


def test_chunk_pages_preserves_overlap():
    text = "word " * 300
    pages = [ExtractedPage(page_number=1, text=text)]

    chunks = chunk_pages(pages, max_chars=200, overlap=30)

    assert len(chunks) > 1

    # The next chunk should start before the previous chunk ends.
    for previous, current in zip(chunks, chunks[1:]):
        assert current.char_start < previous.char_end


def test_chunk_pages_preserves_page_numbers():
    pages = [
        ExtractedPage(page_number=1, text="First page content. " * 20),
        ExtractedPage(page_number=2, text="Second page content. " * 20),
    ]

    chunks = chunk_pages(pages, max_chars=100, overlap=20)

    assert chunks
    assert any(chunk.page_number == 1 for chunk in chunks)
    assert any(chunk.page_number == 2 for chunk in chunks)

    # No chunk should combine text from two different pages.
    for chunk in chunks:
        if chunk.page_number == 1:
            assert "Second page content." not in chunk.text
        else:
            assert "First page content." not in chunk.text


def test_chunk_pages_skips_empty_pages():
    pages = [
        ExtractedPage(page_number=1, text=""),
        ExtractedPage(page_number=2, text="   "),
        ExtractedPage(page_number=3, text="Useful research content."),
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 1
    assert chunks[0].page_number == 3


def test_chunk_pages_assigns_sequential_indexes():
    pages = [
        ExtractedPage(page_number=1, text="Page one. " * 30),
        ExtractedPage(page_number=2, text="Page two. " * 30),
    ]

    chunks = chunk_pages(pages, max_chars=100, overlap=20)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize(
    "max_chars, overlap",
    [
        (0, 0),
        (-1, 0),
        (100, 100),
        (100, 101),
        (100, -1),
    ],
)
def test_chunk_pages_rejects_invalid_settings(max_chars, overlap):
    pages = [ExtractedPage(page_number=1, text="Some text.")]

    with pytest.raises(ValueError):
        chunk_pages(pages, max_chars=max_chars, overlap=overlap)

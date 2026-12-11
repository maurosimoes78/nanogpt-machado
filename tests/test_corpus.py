import pytest

from nanogpt_machado.corpus import (
    MACHADO_DE_ASSIS,
    GutenbergBook,
    build_corpus,
    normalize,
    strip_gutenberg_boilerplate,
)

RAW = (
    "The Project Gutenberg eBook of Dom Casmurro\r\nLicense text\r\n"
    "*** START OF THE PROJECT GUTENBERG EBOOK DOM CASMURRO ***\r\n\r\n"
    "CAPITULO PRIMEIRO   \r\n\r\n\r\n\r\nDo titulo.\r\n"
    "*** END OF THE PROJECT GUTENBERG EBOOK DOM CASMURRO ***\r\nMore license text\r\n"
)


class FakeFetcher:
    def __init__(self):
        self.urls = []

    def fetch(self, url):
        self.urls.append(url)
        return RAW


def test_strip_and_normalize():
    assert normalize(strip_gutenberg_boilerplate(RAW)) == "CAPITULO PRIMEIRO\n\nDo titulo.\n"


def test_missing_markers_are_an_error():
    with pytest.raises(ValueError, match="markers"):
        strip_gutenberg_boilerplate("no markers here")


def test_build_corpus_offline(tmp_path):
    books = (GutenbergBook(1, "a"), GutenbergBook(2, "b"))
    fetcher = FakeFetcher()
    corpus = build_corpus(tmp_path, books, fetcher)
    assert fetcher.urls == [b.url for b in books]
    assert corpus.read_text(encoding="utf-8").count("Do titulo.") == 2
    assert (tmp_path / "pg1.txt").exists()


def test_book_list_is_unique():
    ids = [b.ebook_id for b in MACHADO_DE_ASSIS]
    assert len(ids) == len(set(ids)) >= 5

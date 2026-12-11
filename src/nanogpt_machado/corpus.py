"""Download and clean the public-domain Machado de Assis corpus from Project Gutenberg.

Pattern: **Strategy** — the network access is a ``TextFetcher``; tests swap the HTTP
implementation for an in-memory one, so the cleaning pipeline is tested offline.
"""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class GutenbergBook:
    ebook_id: int
    title: str

    @property
    def url(self) -> str:
        return f"https://www.gutenberg.org/cache/epub/{self.ebook_id}/pg{self.ebook_id}.txt"


# Portuguese editions by Machado de Assis (1839-1908), public domain, hosted by Project Gutenberg.
MACHADO_DE_ASSIS: tuple[GutenbergBook, ...] = (
    GutenbergBook(53101, "A Mão e a Luva (1874)"),
    GutenbergBook(54829, "Memórias Póstumas de Brás Cubas (1881)"),
    GutenbergBook(57001, "Papéis Avulsos (1882)"),
    GutenbergBook(55682, "Quincas Borba (1891)"),
    GutenbergBook(55752, "Dom Casmurro (1899)"),
    GutenbergBook(56737, "Esaú e Jacó (1904)"),
)

_START = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.MULTILINE)
_END = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.MULTILINE)


class TextFetcher(Protocol):
    def fetch(self, url: str) -> str: ...


class HttpFetcher:
    def __init__(self, timeout: float = 60.0) -> None:
        self.timeout = timeout

    def fetch(self, url: str) -> str:
        request = urllib.request.Request(url, headers={"User-Agent": "nanogpt-machado/0.1"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return response.read().decode("utf-8-sig")


def strip_gutenberg_boilerplate(raw: str) -> str:
    """Keep only the text between the Project Gutenberg START and END markers."""
    start, end = _START.search(raw), _END.search(raw)
    if start is None or end is None:
        raise ValueError("Project Gutenberg START/END markers not found")
    return raw[start.end() : end.start()]


def normalize(text: str) -> str:
    """Unify line endings, drop trailing spaces and collapse runs of blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def build_corpus(
    out_dir: Path,
    books: tuple[GutenbergBook, ...] = MACHADO_DE_ASSIS,
    fetcher: TextFetcher | None = None,
) -> Path:
    """Fetch every book, clean it and concatenate everything into ``out_dir/machado.txt``."""
    fetcher = fetcher or HttpFetcher()
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for book in books:
        text = normalize(strip_gutenberg_boilerplate(fetcher.fetch(book.url)))
        (out_dir / f"pg{book.ebook_id}.txt").write_text(text, encoding="utf-8")
        parts.append(text)
    corpus = out_dir / "machado.txt"
    corpus.write_text("\n\n".join(parts), encoding="utf-8")
    return corpus

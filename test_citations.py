"""Citations and multi-document retrieval tests (no network, no model)."""

import io

from document_loader import extract_pages, extract_text
from retrieval import chunk_pages, chunk_text, retrieve_detailed


class FakeUpload:
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def read(self):
        return self._data


def test_chunk_pages_keep_page_and_number():
    chunks = chunk_pages([(1, "alpha " * 30), (2, "beta fact")], "report.pdf")
    assert chunks[-1].label == f"report.pdf, p. 2, chunk {len(chunks)}"
    assert chunks[0].page == 1 and chunks[0].source == "report.pdf"


def test_txt_has_no_page_number():
    pages = extract_pages(FakeUpload("notes.txt", b"hello world"))
    assert pages == [(None, "hello world")]
    assert chunk_pages(pages, "notes.txt")[0].label == "notes.txt, chunk 1"
    assert extract_text(FakeUpload("notes.txt", b"hello")) == "hello"


def test_pdf_pages_are_numbered():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    pages = extract_pages(FakeUpload("a.pdf", buffer.getvalue()))
    assert [page for page, _text in pages] == [1, 2]


def test_multi_document_keyword_retrieval_cites_right_file(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_DISABLED", "1")
    chunks = chunk_pages([(3, "The refund window is thirty days.")], "policy.pdf")
    chunks += chunk_pages([(1, "The office opens at nine.")], "hours.pdf")
    result = retrieve_detailed("refund window days", chunks, top_k=1)
    assert result.mode == "keyword"
    assert result.citations == ("policy.pdf, p. 3, chunk 1",)


def test_semantic_retrieval_preserves_citations(monkeypatch):
    monkeypatch.delenv("EMBEDDINGS_DISABLED", raising=False)
    chunks = chunk_text("cats sleep", source="pets.txt") + chunk_text(
        "dogs bark", source="dogs.txt")

    def embedder(texts):
        return [[1.0, 0.0] if "cats" in t else [0.0, 1.0] for t in texts]

    result = retrieve_detailed("cats", chunks, top_k=1, embedder=embedder)
    assert result.mode == "embeddings"
    assert result.citations == ("pets.txt, chunk 1",)

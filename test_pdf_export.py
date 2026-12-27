"""Tests for pdf_export.build_chat_pdf / build_answer_pdf."""

from datetime import datetime
from io import BytesIO

from pypdf import PdfReader

from pdf_export import build_answer_pdf, build_chat_pdf

FIXED = datetime(2026, 12, 27, 16, 15)


def _text(pdf: bytes) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(pdf)).pages)


def test_chat_pdf_contains_both_sides_of_the_conversation():
    pdf = build_chat_pdf(
        [
            {"role": "user", "content": "What is **semantic search**?"},
            {"role": "assistant", "content": "It matches meaning, not just keywords."},
        ],
        generated_at=FIXED,
    )
    assert pdf.startswith(b"%PDF-")
    text = _text(pdf)
    assert "AI Conversational Chatbot" in text
    assert "27 December 2026" in text
    assert "You" in text
    assert "What is semantic search?" in text
    assert "Assistant" in text
    assert "It matches meaning, not just keywords." in text
    assert "Page 1 of 1" in text


def test_answer_pdf_includes_the_question():
    pdf = build_answer_pdf(
        "Paris is the capital of France.",
        question="What is the capital of France?",
        generated_at=FIXED,
    )
    text = _text(pdf)
    assert "What is the capital of France?" in text
    assert "Paris is the capital of France." in text


def test_empty_chat_still_produces_a_valid_pdf():
    pdf = build_chat_pdf([], generated_at=FIXED)
    assert "No messages yet." in _text(pdf)


def test_long_chat_paginates_and_escapes_pdf_specials():
    long_answer = " ".join(["word (with) \\ specials"] * 400)
    pdf = build_chat_pdf(
        [{"role": "assistant", "content": long_answer}], generated_at=FIXED
    )
    reader = PdfReader(BytesIO(pdf))
    assert len(reader.pages) > 1
    assert "specials" in _text(pdf)


def test_unicode_outside_latin1_does_not_break_the_download():
    pdf = build_answer_pdf("Cafe\u0301 \u20b9500 \u2192 done \U0001f600", generated_at=FIXED)
    text = _text(pdf)
    assert "Rs. 500" in text
    assert "done" in text

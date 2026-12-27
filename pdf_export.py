"""Dependency-free PDF export for chat transcripts and single answers.

The Streamlit app already ships several heavyweight dependencies for
embeddings and document parsing. PDF export only needs wrapped, paginated
text, so it is implemented with the standard library instead of adding
another package to the deployment.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Iterable, Mapping
from datetime import datetime

_PAGE_WIDTH = 595.28  # A4, in PDF points
_PAGE_HEIGHT = 841.89
_MARGIN = 56.0
_BODY_WIDTH = 88  # characters; conservative for 10.5pt Helvetica

# (text, font, size, leading, space_before, grey level 0=black)
_Line = tuple[str, str, float, float, float, float]

_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u2022": "-",
    "\u00a0": " ",
    "\u2192": "->",
    "\u2190": "<-",
    "\u2713": "[ok]",
    "\u20b9": "Rs. ",
}


def _plain_text(text: str) -> str:
    """Turn light Markdown into readable plain text for the PDF."""
    text = str(text or "")
    for source, replacement in _REPLACEMENTS.items():
        text = text.replace(source, replacement)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*```[a-zA-Z0-9_-]*\s*$", "", text, flags=re.MULTILINE)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return text.encode("latin-1", "replace").decode("latin-1")


def _wrapped(text: str, width: int = _BODY_WIDTH) -> list[str]:
    lines: list[str] = []
    for paragraph in _plain_text(text).splitlines() or [""]:
        paragraph = paragraph.rstrip()
        if not paragraph.strip():
            lines.append("")
            continue
        lines.extend(
            textwrap.wrap(
                paragraph,
                width=width,
                break_long_words=True,
                break_on_hyphens=False,
                expand_tabs=True,
            )
            or [""]
        )
    while lines and not lines[-1]:
        lines.pop()
    return lines or ["(empty)"]


def _escape(text: str) -> bytes:
    raw = text.encode("latin-1", "replace")
    out = bytearray()
    for byte in raw:
        if byte in (0x28, 0x29, 0x5C):
            out.append(0x5C)
            out.append(byte)
        elif 32 <= byte < 127:
            out.append(byte)
        else:
            out.extend(f"\\{byte:03o}".encode("ascii"))
    return bytes(out)


def _page_stream(lines: list[_Line], page_number: int, page_count: int) -> bytes:
    commands: list[bytes] = []
    y = _PAGE_HEIGHT - _MARGIN
    for text, font, size, leading, space_before, grey in lines:
        y -= space_before
        if text:
            commands.append(
                b"BT /" + font.encode() + f" {size:g} Tf {grey:g} g ".encode()
                + f"1 0 0 1 {_MARGIN:g} {y:g} Tm (".encode()
                + _escape(text)
                + b") Tj ET"
            )
        y -= leading
    footer = f"Page {page_number} of {page_count}"
    commands.append(
        f"BT /F1 8 Tf 0.45 g 1 0 0 1 {_MARGIN:g} 32 Tm (".encode()
        + _escape(footer)
        + b") Tj ET"
    )
    return b"\n".join(commands)


def _paginate(lines: list[_Line]) -> list[list[_Line]]:
    pages: list[list[_Line]] = [[]]
    y = _PAGE_HEIGHT - _MARGIN
    for line in lines:
        needed = line[3] + line[4]
        if pages[-1] and y - needed < _MARGIN:
            pages.append([])
            y = _PAGE_HEIGHT - _MARGIN
        pages[-1].append(line)
        y -= needed
    return pages


def _render(lines: list[_Line], title: str) -> bytes:
    pages = _paginate(lines)
    objects: list[bytes] = [b"", b"", b"", b"", b""]

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    page_numbers: list[int] = []
    for index, page_lines in enumerate(pages, start=1):
        stream = _page_stream(page_lines, index, len(pages))
        content_number = add(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream"
        )
        page_number = add(
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 {_PAGE_WIDTH:g} {_PAGE_HEIGHT:g}] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> "
            f"/Contents {content_number} 0 R >>".encode()
        )
        page_numbers.append(page_number)
    info_number = add(
        b"<< /Title (" + _escape(_plain_text(title)) + b") "
        b"/Producer (AI Conversational Chatbot) >>"
    )
    kids = " ".join(f"{number} 0 R" for number in page_numbers)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode()
    objects[2] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
    objects[4] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{number} 0 obj\n".encode())
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        out.extend(f"{offset:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R "
        f"/Info {info_number} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


def build_chat_pdf(
    messages: Iterable[Mapping[str, str]],
    *,
    title: str = "AI Conversational Chatbot",
    generated_at: datetime | None = None,
) -> bytes:
    """Build a PDF transcript from role/content message dicts."""
    stamp = (generated_at or datetime.now()).strftime("%d %B %Y, %H:%M")
    lines: list[_Line] = [
        (_plain_text(title), "F2", 18, 24, 0, 0),
        (f"Exported {stamp}", "F3", 9, 20, 0, 0.4),
    ]
    messages = list(messages or [])
    if not messages:
        lines.append(("No messages yet.", "F1", 10.5, 15, 6, 0))
    for message in messages:
        role = str(message.get("role", "")).lower()
        heading = {"user": "You", "assistant": "Assistant"}.get(
            role, role.title() or "Message"
        )
        lines.append((heading, "F2", 11, 16, 14, 0))
        for line in _wrapped(str(message.get("content", ""))):
            lines.append((line, "F1", 10.5, 15, 0, 0))
    return _render(lines, title)


def build_answer_pdf(
    answer: str,
    *,
    question: str | None = None,
    generated_at: datetime | None = None,
) -> bytes:
    """Build a PDF for one answer, including its question when known."""
    messages: list[dict[str, str]] = []
    if question and str(question).strip():
        messages.append({"role": "user", "content": str(question)})
    messages.append({"role": "assistant", "content": str(answer or "")})
    return build_chat_pdf(
        messages,
        title="AI Conversational Chatbot - Answer",
        generated_at=generated_at,
    )

"""Extract text from PDF, TXT and DOCX uploads, keeping PDF page numbers.

``extract_pages`` returns ``[(page_number_or_None, text), ...]`` so an
answer can cite the exact PDF page a chunk came from. TXT and DOCX have
no reliable page numbers, so they return one ``(None, text)`` entry and
are cited by file name and chunk number only.
"""

import io


def extract_pages(uploaded_file):
    name = uploaded_file.name.lower()
    data = uploaded_file.read()
    if name.endswith(".txt"):
        return [(None, data.decode("utf-8", errors="ignore"))]
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [
            (number, page.extract_text() or "")
            for number, page in enumerate(reader.pages, start=1)
        ]
    if name.endswith(".docx"):
        import docx

        document = docx.Document(io.BytesIO(data))
        lines = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        return [(None, "\n".join(lines))]
    raise ValueError(f"Unsupported file type: {uploaded_file.name}")


def extract_text(uploaded_file) -> str:
    """Whole document as one string (kept for compatibility)."""
    return "\n".join(text for _page, text in extract_pages(uploaded_file))

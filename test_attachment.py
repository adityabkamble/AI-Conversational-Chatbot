import ast
import io
from pathlib import Path

from document_loader import extract_text
from pdf_export import build_answer_pdf


class FakeUpload(io.BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name
        self.size = len(data)


def test_attach_cv_pdf_extracts_text():
    cv = build_answer_pdf(
        'Aditya Kamble - Software Engineer. Skills: Python, Streamlit, LangChain. '
        'Experience: built an AI conversational chatbot with document Q and A.'
    )
    upload = FakeUpload('Aditya Kamble CV.pdf', cv)
    text = extract_text(upload)
    assert 'Aditya Kamble' in text
    assert 'Python' in text


def test_chat_attachment_passes_doc_id_and_no_duplicate_uploader():
    source = Path('app.py').read_text()
    assert 'file_uploader' not in source
    tree = ast.parse(source)
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'load_document'
    ]
    assert calls
    assert all(len(call.args) >= 3 for call in calls)

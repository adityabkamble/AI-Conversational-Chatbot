# AI Conversational Chatbot — Document Q&A with Citations

**Live demo:** https://adityabkamble-ai-chatbot.streamlit.app/



A Streamlit chatbot powered by Groq (via LangChain). Chat generally, or
attach documents with the **+** button in the message box and ask
questions about them. Document answers show **source citations** — file
name, PDF page and chunk number — so you can check where an answer came
from.

## Features

- **Multi-document attach:** up to 5 PDF, TXT or DOCX files in one
  message, using only the **+** button in the chat box (no separate
  sidebar uploader).
- **Source citations:** each retrieved chunk is labelled, for example
  `[policy.pdf, p. 3, chunk 7]`. The model is instructed to cite those
  exact labels inline, and the top retrieved sources are also listed
  under the answer. TXT and DOCX have no reliable page numbers, so they
  are cited by file name and chunk only.
- **Semantic retrieval:** FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX)
  embeds the question and chunks; chunks are ranked by cosine
  similarity, and chunk vectors are saved in a **persistent local FAISS
  vector store** (`vector_store.py`, see limits below).
- **Keyword fallback:** if FastEmbed cannot load or encode, ranking
  falls back to keyword overlap and the UI says which mode was used.
- **Sample document** with one-click questions, so the app can be tried
  without uploading anything.
- **Download answer as PDF** (citations are part of the answer text, so
  they are included), chat history in the session, and a mobile-friendly
  layout.

## How document Q&A works

1. `document_loader.extract_pages()` extracts text per PDF page
   (`pypdf`), or as one block for TXT/DOCX (`python-docx`, including
   tables). Page numbers are kept, not thrown away.
2. `retrieval.chunk_pages()` splits each page into overlapping chunks
   (~800 characters). A `Chunk` is a normal string that also remembers
   its source file, page and chunk number — that metadata is the
   citation.
3. `retrieval.retrieve_detailed()` ranks chunks from **all** attached
   documents together: FastEmbed cosine similarity first, keyword
   overlap as fallback. The most relevant chunks go first, up to a
   12,000-character context budget.
4. `app.py` sends the labelled chunks to the Groq model with an
   instruction to cite the labels and never invent document contents,
   then appends the top sources under the answer.

## Project structure

```text
app.py               Streamlit UI, chat flow, citations display
retrieval.py         Chunking, FastEmbed cosine ranking, keyword fallback
document_loader.py   PDF/TXT/DOCX extraction with PDF page numbers
pdf_export.py        Answer-to-PDF export (fpdf2)
test_retrieval.py    Retrieval unit tests (fake embedder, no network)
test_citations.py    Citation and multi-document tests
requirements.txt     Pinned dependencies
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set `GROQ_API_KEY` in the environment or `.streamlit/secrets.toml`, or
paste a key in the sidebar. Optional: `EMBEDDING_MODEL` overrides the
FastEmbed model; `EMBEDDINGS_DISABLED=1` forces the keyword fallback.

## Tests

```bash
python -m pytest -q
```

Tests use a fake embedder and in-memory files, so they need no network,
no API key and no model download. GitHub Actions runs them on every push.

## Limitations (honest list)

- Chat history lives only in the session. Documents, chunks and embeddings are saved in the local FAISS store (below), but on Streamlit Cloud that disk is **ephemeral**: redeploy, reboot or sleep/wake can delete it, so it is not durable backup storage.
  Streamlit session**; chat history is not stored in a database, and a new session
  starts with empty chat history (saved documents may still be restored from local FAISS).
- Scanned/image-only PDFs have no extractable text (no OCR), so they
  cannot be answered from.
- Only the most relevant chunks (up to the context budget) are sent to
  the model, so whole-document summaries of very long files can miss
  detail. Citations point to retrieved chunks; the model can still make
  mistakes, so check the cited page for anything important.
- Attach is capped at 5 files per message to keep retrieval fast.

## Tech stack

Python · Streamlit · LangChain · Groq · FastEmbed (ONNX) · pypdf ·
python-docx · fpdf2

## Persistent vector store (FAISS)

Attached documents are embedded with FastEmbed and saved by `vector_store.py` to `data/vector_store/` (override with `VECTOR_STORE_DIR`): `index.faiss` (FAISS `IndexFlatIP` over normalised vectors, so inner product = cosine similarity) plus `chunks.json` (chunk text, source file, PDF page, chunk number). On a later visit the saved chunks and vectors are restored, so you can ask questions without re-attaching, with the same citations. Remove document deletes the saved store.

Honest limits, especially on Streamlit Community Cloud:

- The store is a local directory on the app server, not a hosted/managed vector database (no Chroma Cloud, Pinecone, etc.).
- Streamlit Cloud filesystem is ephemeral: persistence survives new browser sessions while the same container keeps running, but redeploy, reboot, sleep/wake or container reset can wipe it. Locally it persists until deleted.
- The saved store is shared by everyone who opens the app link, so anyone could query saved documents. Do not upload sensitive files; clear with Remove document when done.
- CV wording that is truthful: "Persistent local FAISS vector store with FastEmbed embeddings and source citations; on Streamlit Cloud persistence is best-effort because the filesystem is ephemeral." Do not claim durable cloud vector database storage.

## Architecture

`upload PDF/TXT/DOCX → extract text → chunk with overlap → FastEmbed embeddings → local FAISS index → retrieve top chunks → Groq (via LangChain) answers with [file, page, chunk] citations`

## Differentiator

Document RAG over files the user supplies — unlike the Agentic AI Research Assistant (live web research) and the Real-time Chat App (Socket.IO transport, no AI).

## Limitations

- The FAISS index is stored locally; on Streamlit Cloud persistence is best-effort and the index can reset when the app restarts.
- Retrieval quality depends on chunking and embedding quality; no formal RAG evaluation set (faithfulness/recall) is included yet.
- Answers depend on the Groq model and API availability.

## Tests

27 pytest tests across `test_citations.py`, `test_retrieval.py`, `test_attachment.py`, `test_pdf_export.py` and `test_vector_store.py`, run in CI.
![AI Conversational Chatbot home screen](https://image.thum.io/get/width/900/https://adityabkamble-ai-chatbot.streamlit.app/)

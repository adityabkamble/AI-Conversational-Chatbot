# AI Conversational Chatbot


![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat)
![Groq](https://img.shields.io/badge/Groq-LLM-orange?style=flat)

A Streamlit chat app that talks to a Groq-hosted large language model through LangChain. You can chat generally, or upload a **PDF, TXT or DOCX** document and ask questions about it: the app extracts the text, splits it into chunks, picks the chunks most relevant to your question, and passes them to the model as context.

> **Retrieval:** document chunks are embedded locally with a lightweight ONNX model (FastEmbed, `BAAI/bge-small-en-v1.5` by default) and ranked by in-memory cosine similarity — no vector database (no FAISS/Chroma) and no document text is sent to an embedding API. If the model cannot be downloaded or loaded, the app falls back to keyword-overlap ranking and says so under the answer. Replies are returned in full rather than streamed token-by-token.

## Screenshots

![AI Conversational Chatbot home screen with document upload and sample questions](assets/screenshot-home.png)

*Home screen: upload a PDF, TXT or DOCX document, or load the built-in sample.*

![Document question answering with a grounded answer in the chat](assets/screenshot-document-qa.png)

*Document Q&A: a sample question answered from the loaded document.*

<img src="assets/screenshot-mobile.png" alt="AI Conversational Chatbot on a mobile screen" width="320">

*The same app on a mobile screen.*

## Features

- Chat with a Groq-hosted LLM via `langchain-groq` (default model: `openai/gpt-oss-20b`, overridable with `GROQ_MODEL`)
- Document Q&A over PDF / TXT / DOCX uploads from the main chat area — upload in the document panel or attach with the + in the message box (ChatGPT-style), ask something about your document, or load the built-in sample document; the sidebar holds settings and export only
- Session conversation history, with a **Clear chat** button in the sidebar
- **PDF download** - download the whole chat from the sidebar, or any single answer (with its question) from under that answer
- Bring-your-own-key support: on a deployment without a server-side key, visitors can paste their own Groq API key in the sidebar (used for that session only, not stored by the app)
- Friendly error messages for unreadable documents, missing keys and failed model requests

## How it works

1. [`document_loader.py`](document_loader.py) extracts text — `pypdf` for PDF, `python-docx` for DOCX, UTF-8 decoding for TXT.
2. [`retrieval.py`](retrieval.py) splits the text into chunks of about 800 characters with 100 characters of overlap.
3. For each question, the question and chunks are embedded with FastEmbed (`BAAI/bge-small-en-v1.5`, downloaded on first document question and cached in-process; chunk vectors for the most recent documents are also cached in memory) and chunks are ranked by cosine similarity. If embedding fails, chunks are ranked by keyword overlap instead. The most relevant chunks are added to the prompt up to a 12,000-character context budget, and the UI caption states which retrieval mode was used.
4. [`app.py`](app.py) sends the system prompt plus the session history to the model and displays the reply.

## Project structure

```text
AI-Conversational-Chatbot/
├── app.py               # Streamlit UI and chat flow
├── document_loader.py   # PDF / TXT / DOCX text extraction
├── retrieval.py         # Chunking + embedding retrieval (keyword fallback)
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container image (e.g. for Hugging Face Spaces)
└── .env.example         # Example environment configuration
```

## Run locally

Prerequisites: Python 3.10+ and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/adityabkamble/AI-Conversational-Chatbot.git
cd AI-Conversational-Chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then set GROQ_API_KEY in .env
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

### Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes, unless visitors enter their own key in the sidebar | Authenticates requests to Groq |
| `GROQ_MODEL` | No | Overrides the default model (`openai/gpt-oss-20b`) |
| `EMBEDDING_MODEL` | No | FastEmbed model for document embeddings (default `BAAI/bge-small-en-v1.5`) |
| `EMBEDDINGS_DISABLED` | No | Set to `1` to force keyword-overlap retrieval instead of embeddings |

Never commit a real `.env` file or API key.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use a fake embedder, so they need no model download or Groq key.

## Deployment

The included `Dockerfile` runs the app on port 8501, which suits container hosts such as Hugging Face Spaces (Docker SDK):

```bash
docker build -t ai-conversational-chatbot .
docker run --rm -p 8501:8501 -e GROQ_API_KEY=your_key_here ai-conversational-chatbot
```

On a public deployment you can either set `GROQ_API_KEY` as a server secret, or leave it unset and let each visitor enter their own key in the sidebar. Note that a static host such as Netlify cannot run this app, because it needs a Python server process.

## Limitations and possible improvements

- Embeddings are computed in-process with no persistent vector store, so the model (~67 MB download) downloads on the first document question after each cold start and chunk vectors are rebuilt after a restart; only the most recent documents' vectors are cached in memory.
- The default embedding model is English-focused; set `EMBEDDING_MODEL` to another FastEmbed-supported model for other languages, or `EMBEDDINGS_DISABLED=1` to force the keyword fallback.
- Only one document is indexed at a time, and it is re-processed on each interaction.
- Scanned/image-only PDFs contain no extractable text, so they will report that no readable text was found.
- There is no authentication, rate limiting or persistent storage, so treat this as a learning/portfolio project rather than a production service.

## Author

Built by [Aditya Kamble](https://github.com/adityabkamble).
**▶ Live demo:** https://adityabkamble-ai-chatbot.streamlit.app/ — bring your own Groq API key in the sidebar.


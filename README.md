# AI Conversational Chatbot


![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat)
![Groq](https://img.shields.io/badge/Groq-LLM-orange?style=flat)

A Streamlit chat app that talks to a Groq-hosted large language model through LangChain. You can chat generally, or attach a **PDF, TXT or DOCX** document using the **+** button in the chat box and ask questions about it: the app extracts the text, splits it into chunks, picks the chunks most relevant to your question, and passes them to the model as context.

> **Retrieval:** document chunks are embedded locally with a lightweight ONNX model (FastEmbed), and the most relevant chunks are found with cosine similarity over in-memory NumPy vectors — no hosted vector database. If embeddings are unavailable, it falls back to keyword-overlap scoring.

![AI Conversational Chatbot home screen with document attached in the chat box](docs/screenshots/home.png)

*Home screen: attach a PDF, TXT or DOCX document using the + button in the chat box, or load the bundled sample document to try document Q&A straight away.*

**Live demo:** https://ai-conversational-chatbot-v1.streamlit.app/

## Features

- General chat with streaming responses, powered by Groq via LangChain
- Document Q&A over PDF/TXT/DOCX documents attached using the **+** button in the chat box only (ChatGPT-style) — ask questions about the document, or load the bundled sample document; the sidebar is for settings and export only
- In-memory semantic retrieval with FastEmbed embeddings (keyword fallback)
- Persistent chat history in the sidebar (SQLite), with rename and delete
- Adjustable temperature and max tokens; download the conversation as Markdown

## Tech stack

- **Frontend:** Streamlit
- **LLM:** Groq API via LangChain (default model `openai/gpt-oss-120b`)
- **Embeddings:** FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX)
- **Document parsing:** PyPDFLoader (PDF), python-docx (DOCX), plain text (TXT)
- **Storage:** SQLite (chat history only)

## Project structure

```
AI-Conversational-Chatbot/
├── app.py                  # Streamlit UI: sidebar, chat, streaming, history
├── config.py               # API keys, model and tuning constants
├── llm.py                  # LangChain/Groq client, prompt building, streaming
├── documents.py            # PDF/TXT/DOCX extraction, chunking, retrieval
├── storage.py              # SQLite chat history (list, save, rename, delete)
├── requirements.txt        # Python dependencies
├── sample_document.txt     # Bundled sample for trying document Q&A
├── docs/screenshots/       # README screenshots
├── .streamlit/config.toml  # Streamlit theme
└── .env.example            # Template for environment variables
```

## Setup

1. **Clone the repository**

```bash
git clone https://github.com/adityabkamble/AI-Conversational-Chatbot.git
cd AI-Conversational-Chatbot
```

2. **Create and activate a virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Configure your API key**

Copy `.env.example` to `.env` and add your [Groq API key](https://console.groq.com/keys):

```bash
cp .env.example .env
```

## Usage

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser. For a quick try, load the bundled sample document and ask a question about it.

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Your Groq API key |
| `GROQ_MODEL` | No | Model name (default `openai/gpt-oss-120b`) |

On Streamlit Cloud, set these under **Settings → Secrets** instead of `.env`.

## Troubleshooting

- **"No Groq API key found"** — check `.env` exists next to `app.py` and contains `GROQ_API_KEY=...`, then restart the app.
- **Port already in use** — run `streamlit run app.py --server.port 8502`.
- **Embeddings fail to load on first run** — FastEmbed downloads the model once; check your connection, or the app falls back to keyword search.
- **Scanned/image-only PDFs return no text** — the app extracts embedded text only; it does not run OCR.

## Notes

- Document chunks and their embeddings live in memory for the session only; chat history is stored in a local SQLite file (`chat_history.db`).
- **Live demo** — a hosted copy is available on Streamlit Community Cloud; the link is in the repository description and the sidebar of the app.

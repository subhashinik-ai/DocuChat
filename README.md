# 📄 DocuChat — RAG-based Document Q&A Assistant

Upload PDF documents and ask natural-language questions that are answered
**strictly from the document content**, with source citations (file name +
page number) for every answer.

**Tech stack:** Python · LangChain · OpenAI API · FAISS · Streamlit

## How it works

```
PDF upload → text extraction (pypdf) → chunking (RecursiveCharacterTextSplitter)
→ embeddings (OpenAI text-embedding-3-small) → FAISS vector store
→ semantic search (top-k) → grounded prompt → GPT answer + citations
```

## Project structure

```
DocuChat/
├── app.py            # Streamlit chat frontend
├── rag_pipeline.py   # Load/chunk PDFs, FAISS index, retrieval + answering
├── config.py         # Env-driven configuration (loads .env)
├── requirements.txt  # Dependencies
├── .env.example      # Template for environment variables
└── .gitignore        # Keeps .env (secrets) out of git
```

## Setup & Run

### 1. Create and activate a virtual environment

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy the template and add your real OpenAI API key:

```powershell
# Windows
Copy-Item .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

Then edit `.env` and set:

```
OPENAI_API_KEY=sk-...your real key...
```

> 🔒 `.env` is listed in `.gitignore`, so your key is never committed.
> If no key is found in the environment, the app also lets you paste one
> in the sidebar (useful for quick demos).

### 4. Run the app

```bash
streamlit run app.py
```

Streamlit opens at **http://localhost:8501**. Then:

1. Upload one or more PDFs in the sidebar.
2. Click **Process documents** (chunks, embeds, and indexes them in FAISS).
3. Ask questions in the chat box — each answer includes an expandable
   **📚 Sources** section showing the file, page, and text snippet used.

## Environment variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` | ✅ yes | — | OpenAI API key for embeddings + chat |
| `DOCUCHAT_CHAT_MODEL` | no | `gpt-4o-mini` | Model that generates answers |
| `DOCUCHAT_EMBEDDING_MODEL` | no | `text-embedding-3-small` | Model that embeds chunks |
| `DOCUCHAT_CHUNK_SIZE` | no | `1000` | Characters per text chunk |
| `DOCUCHAT_CHUNK_OVERLAP` | no | `150` | Overlap between adjacent chunks |
| `DOCUCHAT_TOP_K` | no | `4` | Chunks retrieved per question |
| `DOCUCHAT_TEMPERATURE` | no | `0.0` | LLM temperature (0 = most grounded) |

## Notes

- The FAISS index is **in-memory per session** — re-upload documents after
  restarting the app.
- Answers are grounded: if the information is not in your documents, the
  assistant says so instead of guessing.

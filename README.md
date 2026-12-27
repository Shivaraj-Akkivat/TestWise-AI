# TestWise AI

AI-Powered QA Knowledge Assistant & Evaluation Platform.

Ask a question about Playwright QA testing and get a grounded answer
plus an LLM-as-a-Judge evaluation score. Upload your own QA documents
to extend the knowledge base.

## What it does

1. **Data** — loads and cleans QA knowledge documents, splits them into chunks.
2. **Upload** — lets you add your own `.txt` or `.md` QA documents via the web UI.
3. **RAG** — embeds chunks into ChromaDB, retrieves relevant ones, and
   generates an answer with Gemini.
4. **Evaluation** — scores each answer with DeepEval (AnswerRelevancy,
   Faithfulness) using an LLM-as-a-Judge.
5. **UI** — a Streamlit web app to ask questions, upload documents, and see answers + scores.

## Tech stack

Python, Gemini API, LangChain, ChromaDB, DeepEval, Ragas, Pytest, Streamlit.

## Project structure

```
TestWise-AI/
├── app.py                  # Streamlit web UI
├── src/
│   ├── config.py           # loads the API key from .env
│   ├── data_loader.py      # load, clean, chunk documents
│   ├── rag.py              # embed, retrieve, generate
│   └── evaluation.py       # DeepEval metrics
├── data/
│   ├── playwright_qa_knowledge.txt
│   ├── eval_dataset.json   # 5 question/answer/context examples
│   └── uploads/            # your uploaded QA documents go here
├── tests/                  # Pytest unit + live tests
├── requirements.txt
├── .env.example            # template for your API key
└── CLAUDE.md
```

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install packages:
   ```powershell
   pip install -r requirements.txt
   ```
3. Add your Gemini API key:
   ```powershell
   Copy-Item .env.example .env
   ```
   Then edit `.env` and replace `your_api_key_here` with your real key.
   Get one free at https://aistudio.google.com/app/apikey

## Run the app

```powershell
streamlit run app.py
```

Opens at http://localhost:8501.

## Upload your own QA documents

1. In the app sidebar, click "Browse" under **Upload QA Documents**.
2. Select a `.txt` or `.md` file containing your QA knowledge.
3. Click **"Add to Knowledge Base"** — the document is chunked, embedded, and added to the index.
4. Ask questions about your uploaded content — the assistant will retrieve from both the original Playwright knowledge and your uploads.

**Supported formats:** `.txt` and `.md` files only. Uploads are saved to `data/uploads/` and never overwrite existing files.

## Run the tests

Fast tests (no API calls):
```powershell
pytest tests/ -v
```

Live tests (real Gemini calls, uses your API key):
```powershell
$env:TESTWISE_LIVE=1; pytest tests/ -v -s
```

## Security

- Your API key lives only in `.env`, which is git-ignored.
- Never commit `.env`. The `.env.example` template holds a fake value.

## Models used

- Embeddings: `models/gemini-embedding-001`
- Chat / judge: `gemini-3.5-flash-lite`
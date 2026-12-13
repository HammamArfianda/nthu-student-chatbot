# NTHU Student Chatbot

A chatbot that answers international students' questions about life at National Tsing Hua University (ARC renewal, health insurance, work permits, scholarships, courses, housing) using **only official NTHU documents**, with a link to the source for every answer.

> **Unofficial student project.** Not affiliated with or endorsed by NTHU. Always check important deadlines with the Office of Global Affairs.

## Why

International students ask the same questions every semester, and the answers are spread across many web pages, some only in Chinese. A general chatbot like ChatGPT can't be trusted here: it doesn't know NTHU's rules and will confidently make up an answer.

This project uses **retrieval-augmented generation (RAG)**: the bot first searches NTHU's own documents, then has a language model answer *only* from the passages it found, and cites them. If the documents don't cover a question, it says so and points the student to the right office.

## How it works

```
Once, before launch                           Every question
───────────────────                           ──────────────
NTHU web pages / PDFs                         Student asks a question
        │                                             │
        ▼                                             ▼
Split into ~800-character chunks              Embed the question, find the 4
        │                                     most similar chunks (Chroma)
        ▼                                             │
Embed each chunk (multilingual                        ▼
sentence-transformers model)                  LLM answers from those chunks only
        │                                     (Ollama locally, or Gemini)
        ▼                                             │
Store in a Chroma vector database  ─────────►         ▼
                                              Answer + source links
```

- **Bilingual:** the embedding model is multilingual, so an English question can find a Chinese page and vice versa; the bot replies in the student's language.
- **Local or cloud:** runs a free model on your own laptop with [Ollama](https://ollama.com), or Google's Gemini API.
- **Grounded:** passages below a similarity threshold are dropped, and if nothing relevant is left the LLM isn't called at all.

## Run it

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit it if you use Gemini

# Pick an LLM:
#   Local (free): install Ollama, then
ollama pull qwen2.5:3b
#   Or cloud: set LLM_PROVIDER=gemini and GEMINI_API_KEY in .env

python -m chatbot.fetch          # download the pages in sources.csv to data/raw/
python -m chatbot.ingest         # build the search index
python -m chatbot.chat           # ask questions in the terminal
python -m chatbot.chat "How do I renew my ARC?" --show-passages
```

You can also drop extra `.txt`, `.md` or `.pdf` files into `data/raw/` and re-run `ingest`.

## Project structure

```text
chatbot/
  fetch.py      download source pages, strip HTML to text
  chunking.py   split documents into overlapping chunks
  store.py      embeddings + Chroma vector search
  llm.py        Ollama / Gemini wrapper
  rag.py        retrieve → build prompt → answer, with fallback
  ingest.py     build the index from data/raw/
  chat.py       terminal interface
eval/questions.csv   32 common student questions used to measure accuracy
sources.csv          the NTHU pages the bot reads
tests/               unit tests (run with `pytest`)
```

## Roadmap

- [x] **Step 1:** terminal chatbot that answers from NTHU documents with sources
- [ ] **Step 2:** evaluation script: run `eval/questions.csv`, score accuracy, compare local vs cloud models
- [ ] **Step 3:** connect to LINE (FastAPI webhook + LINE Messaging API)
- [ ] **Step 4:** deploy so it runs 24/7
- [ ] **Step 5:** handover to a human for questions it can't answer, usage logging
- [ ] **Step 6:** prompt-injection tests and a demo video

## Author

Muhammad Hammam Arfianda · Computer Science, National Tsing Hua University · [LinkedIn](https://www.linkedin.com/in/m-hammam-arfianda/)

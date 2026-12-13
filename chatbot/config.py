"""Settings, read from environment variables (or a .env file) with sensible defaults."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent

# Where the source list, downloaded documents and search index live
SOURCES_FILE = ROOT / "sources.csv"
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"
COLLECTION_NAME = "nthu_docs"

# Chunking: how big each searchable piece of text is
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))  # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval: how many chunks to hand to the LLM for each question
TOP_K = int(os.getenv("TOP_K", "4"))

# Embedding model: multilingual, so English and Chinese questions both work
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Which LLM answers: "ollama" (free, runs on your laptop) or "gemini" (cloud API)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Shown when the documents don't contain the answer
FALLBACK_CONTACT = os.getenv(
    "FALLBACK_CONTACT",
    "the Division of Global Students Recruitment and Service (dos@my.nthu.edu.tw)",
)

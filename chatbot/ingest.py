"""Build the search index from everything in data/raw/.

Run:  python -m chatbot.ingest
Re-run it whenever you add or change documents; it rebuilds the index from scratch.
"""

import json
from pathlib import Path

from . import config
from .chunking import chunk_document


def load_documents(raw_dir: Path = config.RAW_DIR) -> list[dict]:
    """Read .txt, .md and .pdf files. A matching <name>.meta.json supplies the source name and URL."""
    docs = []
    for path in sorted(raw_dir.iterdir()):
        if path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            text = "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        else:
            text = path.read_text(encoding="utf-8")
        docs.append({"text": text, "source": meta.get("source", path.stem), "url": meta.get("url", path.name)})
    return docs


def main() -> None:
    from .store import VectorStore

    docs = load_documents()
    if not docs:
        print(f"No documents in {config.RAW_DIR}. Run `python -m chatbot.fetch` first, or add files by hand.")
        return
    chunks = [
        c
        for d in docs
        for c in chunk_document(d["text"], d["source"], d["url"], config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    ]
    print(f"{len(docs)} documents -> {len(chunks)} chunks. Embedding (the first run downloads the model)...")
    store = VectorStore()
    store.reset()
    store.add(chunks)
    print(f"Index ready: {store.count()} chunks in {config.INDEX_DIR}")


if __name__ == "__main__":
    main()

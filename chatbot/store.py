"""The search index: turns chunks into embeddings and finds the ones closest to a question."""

from dataclasses import dataclass

from . import config
from .chunking import Chunk


@dataclass
class SearchResult:
    text: str
    source: str
    url: str
    score: float  # cosine similarity, higher = more relevant


class Embedder:
    """Wraps a sentence-transformers model. Loaded lazily because it takes a few seconds."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


class VectorStore:
    """A persistent Chroma collection of document chunks."""

    def __init__(self, embedder=None, path=config.INDEX_DIR, name: str = config.COLLECTION_NAME):
        import chromadb

        self.embedder = embedder or Embedder()
        self.client = chromadb.PersistentClient(path=str(path))
        self.name = name
        self.collection = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def reset(self) -> None:
        self.client.delete_collection(self.name)
        self.collection = self.client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.collection.add(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=self.embedder.embed([c.text for c in batch]),
                metadatas=[{"source": c.source, "url": c.url, "index": c.index} for c in batch],
            )

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, k: int = config.TOP_K) -> list[SearchResult]:
        res = self.collection.query(query_embeddings=self.embedder.embed([query]), n_results=k)
        return [
            SearchResult(text=doc, source=meta["source"], url=meta["url"], score=1 - dist)
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

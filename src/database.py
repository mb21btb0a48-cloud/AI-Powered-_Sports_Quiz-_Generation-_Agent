"""ChromaDB-backed storage and retrieval for sports facts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sports_facts.json"
DB_PATH = BASE_DIR / "chroma_db"


class SportsDatabase:
    """Persistent vector database for sports facts and semantic retrieval."""

    def __init__(self, collection_name: str = "sports_history") -> None:
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(DB_PATH), settings=Settings(allow_reset=True))
        # Do not instantiate heavy embedding models at init time — lazy load when needed.
        self.embedding_model = None
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def _load_facts(self) -> list[dict[str, Any]]:
        """Load sports facts from the local JSON file."""
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Facts file not found: {DATA_PATH}")

        with DATA_PATH.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        if not isinstance(data, list):
            raise ValueError("sports_facts.json must contain a list of facts")

        return data

    def seed_facts(self) -> None:
        """Load facts from disk and store them in ChromaDB if not already present."""
        facts = self._load_facts()

        if not facts:
            return

        existing_result = self.collection.get(include=["metadatas"])
        existing_ids = set(existing_result.get("ids", []))

        documents = []
        metadatas = []
        ids = []

        for fact in facts:
            fact_id = str(fact.get("id") or f"fact_{len(ids) + 1}")
            if fact_id in existing_ids:
                continue

            text = fact.get("fact", "")
            sport = fact.get("sport", "unknown")
            documents.append(text)
            metadatas.append({"sport": sport, "source": "local_json"})
            ids.append(fact_id)

        if documents:
            # Try to compute embeddings with SentenceTransformer; if it fails (torch meta tensor
            # errors or device mapping issues), fall back to adding documents without embeddings
            # and rely on metadata filtering for retrieval.
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer("all-MiniLM-L6-v2")
                embeddings = model.encode(documents).tolist()
                self.collection.add(
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    ids=ids,
                )
            except Exception:
                # Add without embeddings; retrieval will use metadata filtering instead.
                self.collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids,
                )

    def query_by_sport(self, sport: str, limit: int = 5) -> list[dict[str, Any]]:
        """Retrieve relevant facts for a given sport."""
        if not sport or not sport.strip():
            raise ValueError("Sport query cannot be empty")

        # Prefer semantic search using embeddings. If embeddings are unavailable or
        # encoding fails (e.g., torch meta tensor issues), fall back to metadata filtering.
        query_text = f"sports facts about {sport}"
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("all-MiniLM-L6-v2")
            query_embedding = model.encode([query_text])[0].tolist()

            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                include=["documents", "metadatas", "distances"],
            )

            relevant_facts: list[dict[str, Any]] = []
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

            for document, metadata, distance in zip(documents, metadatas, distances, strict=False):
                relevant_facts.append(
                    {
                        "fact": document,
                        "sport": metadata.get("sport", "unknown"),
                        "source": metadata.get("source", "unknown"),
                        "distance": distance,
                    }
                )

            return relevant_facts
        except Exception:
            # Metadata-only fallback: fetch documents whose metadata matches the sport.
            try:
                results = self.collection.get(where={"sport": sport}, include=["documents", "metadatas"])
                documents = results.get("documents", [])
                metadatas = results.get("metadatas", [])
            except Exception:
                return []

            facts: list[dict[str, Any]] = []
            for doc, meta in zip(documents, metadatas, strict=False):
                facts.append({"fact": doc, "sport": meta.get("sport", "unknown"), "source": meta.get("source", "unknown"), "distance": None})

            return facts[:limit]

    def get_all_facts(self) -> list[dict[str, Any]]:
        """Return all stored facts."""
        result = self.collection.get(include=["documents", "metadatas"])
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])

        facts: list[dict[str, Any]] = []
        for document, metadata in zip(documents, metadatas, strict=False):
            facts.append({"fact": document, "sport": metadata.get("sport", "unknown")})

        return facts

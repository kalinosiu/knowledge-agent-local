from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from knowledge_agent.config import (
    CHROMA_DIR,
    UPLOADS_DIR,
    AgentSettings,
    ensure_data_dirs,
)


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source_id: str
    title: str
    source_type: str
    source_ref: str
    chunk_index: int
    distance: float


class KnowledgeStore:
    """Isolated local vector store; it never opens the Severin collections."""

    def __init__(
        self,
        path: Path = CHROMA_DIR,
        settings_getter: Callable[[], AgentSettings] | None = None,
    ) -> None:
        ensure_data_dirs()
        self._lock = threading.RLock()
        self._settings_getter = settings_getter or AgentSettings
        self.client = chromadb.PersistentClient(path=str(path))
        settings = self._settings_getter()
        self._embedding_settings = settings
        self.collection = self._open_collection(settings)
        self._migrate_legacy_collection()

    @staticmethod
    def embedding_signature(settings: AgentSettings) -> str:
        if settings.embedding_provider == "local":
            return "local-minilm-l6-v2-384-v1"
        material = "|".join(
            [
                settings.embedding_provider,
                settings.embedding_api_base_url.strip().rstrip("/"),
                settings.embedding_model.strip(),
            ]
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def collection_name(cls, settings: AgentSettings) -> str:
        return f"knowledge_agent_{cls.embedding_signature(settings)}"

    @staticmethod
    def _embedding_function(settings: AgentSettings):
        if settings.embedding_provider == "local":
            return embedding_functions.DefaultEmbeddingFunction()
        if not settings.embedding_api_key:
            raise ValueError(
                "Wybrano zewnętrzne embeddingi, ale nie podano ich klucza API."
            )
        base_url = settings.embedding_api_base_url.strip().rstrip("/")
        if settings.embedding_provider == "openai_compatible" and not base_url:
            raise ValueError("API zgodne z OpenAI dla embeddingów wymaga bazowego URL.")
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=settings.embedding_api_key,
            api_base=(base_url + "/") if base_url else None,
            model_name=settings.embedding_model.strip() or "text-embedding-3-small",
        )

    def _open_collection(self, settings: AgentSettings):
        return self.client.get_or_create_collection(
            name=self.collection_name(settings),
            metadata={"hnsw:space": "cosine"},
            embedding_function=self._embedding_function(settings),
        )

    def _migrate_legacy_collection(self) -> None:
        """One-time copy from the first MVP collection into the configured embedder."""
        if self.collection.count() > 0:
            return
        try:
            legacy = self.client.get_collection(name="knowledge_agent_chunks")
        except Exception:  # noqa: BLE001 - Chroma changed its not-found exception across releases
            return
        if legacy.count() == 0:
            return
        data = legacy.get(include=["documents", "metadatas"])
        if data.get("ids"):
            self.collection.upsert(
                ids=data["ids"],
                documents=data.get("documents"),
                metadatas=data.get("metadatas"),
            )

    def reconfigure_embeddings(self, settings: AgentSettings) -> dict:
        """Re-embed every chunk when provider/model/base URL changes."""
        with self._lock:
            old_collection = self.collection
            old_name = old_collection.name
            new_name = self.collection_name(settings)
            new_collection = self._open_collection(settings)
            migrated = 0
            if new_name != old_name:
                data = old_collection.get(include=["documents", "metadatas"])
                ids = data.get("ids") or []
                existing_ids = new_collection.get(include=[]).get("ids") or []
                if existing_ids:
                    new_collection.delete(ids=existing_ids)
                if ids:
                    new_collection.upsert(
                        ids=ids,
                        documents=data.get("documents"),
                        metadatas=data.get("metadatas"),
                    )
                    migrated = len(ids)
            self.collection = new_collection
            self._embedding_settings = settings
        return {"collection": new_name, "reembedded_chunks": migrated}

    def embedding_status(self) -> dict:
        settings = self._embedding_settings
        model = (
            "all-MiniLM-L6-v2"
            if settings.embedding_provider == "local"
            else settings.embedding_model
        )
        dimension: int | None = 384 if settings.embedding_provider == "local" else None
        if self.collection.count() and dimension is None:
            sample = self.collection.get(limit=1, include=["embeddings"])
            embeddings = sample.get("embeddings")
            if embeddings is not None and len(embeddings):
                dimension = len(embeddings[0])
        return {
            "provider": settings.embedding_provider,
            "model": model,
            "dimension": dimension,
            "collection": self.collection.name,
        }

    def test_embeddings(self) -> dict:
        function = self._embedding_function(self._embedding_settings)
        vectors = function(["test połączenia embeddingów"])
        if not vectors or not len(vectors[0]):
            raise RuntimeError("Model embeddingów zwrócił pusty wektor.")
        return {
            "ok": True,
            "provider": self._embedding_settings.embedding_provider,
            "model": self.embedding_status()["model"],
            "dimension": len(vectors[0]),
        }

    @staticmethod
    def source_id(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:24]

    def add_source(
        self,
        *,
        title: str,
        source_type: str,
        source_ref: str,
        full_text: str,
        chunks: list[str],
        uploaded_path: str = "",
    ) -> dict:
        if not chunks:
            raise ValueError("Źródło nie zawiera tekstu do indeksowania.")
        source_id = self.source_id(full_text)
        created_at = datetime.now(UTC).isoformat()
        ids = [f"{source_id}:{index:05d}" for index in range(len(chunks))]
        metadatas = [
            {
                "source_id": source_id,
                "title": title[:500],
                "source_type": source_type[:80],
                "source_ref": source_ref[:1500],
                "uploaded_path": uploaded_path[:1500],
                "chunk_index": index,
                "chunk_total": len(chunks),
                "char_count": len(full_text),
                "created_at": created_at,
            }
            for index in range(len(chunks))
        ]
        with self._lock:
            self.collection.delete(where={"source_id": source_id})
            self.collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        return {
            "id": source_id,
            "title": title,
            "source_type": source_type,
            "source_ref": source_ref,
            "chunks": len(chunks),
            "characters": len(full_text),
            "created_at": created_at,
        }

    def query(self, text: str, top_k: int = 7) -> list[RetrievedChunk]:
        with self._lock:
            count = self.collection.count()
            if count == 0:
                return []
            result = self.collection.query(
                query_texts=[text],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        rows: list[RetrievedChunk] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            meta = metadata or {}
            rows.append(
                RetrievedChunk(
                    text=str(document or ""),
                    source_id=str(meta.get("source_id") or ""),
                    title=str(meta.get("title") or "Bez tytułu"),
                    source_type=str(meta.get("source_type") or "unknown"),
                    source_ref=str(meta.get("source_ref") or ""),
                    chunk_index=int(meta.get("chunk_index") or 0),
                    distance=float(distance or 0.0),
                )
            )
        return rows

    def list_sources(self) -> list[dict]:
        with self._lock:
            result = self.collection.get(include=["metadatas"])
        sources: dict[str, dict] = {}
        for metadata in result.get("metadatas") or []:
            meta = metadata or {}
            source_id = str(meta.get("source_id") or "")
            if not source_id or source_id in sources:
                continue
            sources[source_id] = {
                "id": source_id,
                "title": str(meta.get("title") or "Bez tytułu"),
                "source_type": str(meta.get("source_type") or "unknown"),
                "source_ref": str(meta.get("source_ref") or ""),
                "chunks": int(meta.get("chunk_total") or 0),
                "characters": int(meta.get("char_count") or 0),
                "created_at": str(meta.get("created_at") or ""),
            }
        return sorted(
            sources.values(), key=lambda row: row["created_at"], reverse=True
        )

    def delete_source(self, source_id: str) -> bool:
        with self._lock:
            existing = self.collection.get(
                where={"source_id": source_id}, include=["metadatas"]
            )
            metadatas = existing.get("metadatas") or []
            if not metadatas:
                return False
            uploaded_path = str((metadatas[0] or {}).get("uploaded_path") or "")
            self.collection.delete(where={"source_id": source_id})

        if uploaded_path:
            candidate = Path(uploaded_path).resolve()
            uploads_root = UPLOADS_DIR.resolve()
            if candidate.is_relative_to(uploads_root) and candidate.is_file():
                candidate.unlink(missing_ok=True)
        return True

    def stats(self) -> dict:
        sources = self.list_sources()
        return {
            "sources": len(sources),
            "chunks": self.collection.count(),
            "characters": sum(row["characters"] for row in sources),
            "embeddings": self.embedding_status(),
        }

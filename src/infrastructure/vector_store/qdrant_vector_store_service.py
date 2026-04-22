from __future__ import annotations

import hashlib

from qdrant_client import QdrantClient
from qdrant_client.models import (
    BinaryQuantization,
    BinaryQuantizationConfig,
    Distance,
    FieldCondition,
    Filter,
    HnswConfigDiff,
    MatchText,
    MatchValue,
    PointStruct,
    QuantizationSearchParams,
    Range,
    SearchParams,
    TextIndexParams,
    TokenizerType,
    VectorParams,
)

from config.settings import settings
from src.domain.entities.chunk import RetrievedChunk
from src.domain.interfaces.services.i_vector_store_service import IVectorStoreService
from src.infrastructure.observability.app_logger import logger


# Keys that are always present in the payload — everything else is service metadata
_CORE_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {"text", "source_pdf", "page_number", "file_hash", "parent_chunk_id", "parent_text"}
)


class QdrantVectorStoreService(IVectorStoreService):
    """Concrete Qdrant implementation of IVectorStoreService."""

    def __init__(self) -> None:
        self.client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self.vector_size = settings.EMBEDDING_VECTOR_SIZE
        self._ensure_collection()
        self._apply_bq_if_missing()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection and text payload index when they do not already exist."""
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                    hnsw_config=HnswConfigDiff(
                        m=settings.HNSW_M,
                        ef_construct=settings.HNSW_EF_CONSTRUCT,
                    ),
                    quantization_config=BinaryQuantization(
                        binary=BinaryQuantizationConfig(
                            always_ram=settings.BQ_ALWAYS_RAM,
                        )
                    ),
                ),
            )
        # Full-text index on the text field enables keyword search via MatchText.
        # Qdrant silently ignores this call if the index already exists.
        try:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="text",
                field_schema=TextIndexParams(
                    type="text",
                    tokenizer=TokenizerType.WORD,
                    lowercase=True,
                ),
            )
        except Exception as exc:
            logger.debug(f"Text payload index skipped (may already exist): {exc}")
        logger.info(f"Qdrant collection ready: {self.collection_name}")

    def _apply_bq_if_missing(self) -> None:
        """Apply Binary Quantization to an existing collection that was created without it.

        Qdrant rebuilds the quantization index in the background — no vectors
        are deleted or re-ingested. Safe to call on every startup.
        """
        info = self.client.get_collection(self.collection_name)
        if info.config.quantization_config is not None:
            logger.debug("BQ already configured on collection — skipping migration.")
            return

        self.client.update_collection(
            collection_name=self.collection_name,
            quantization_config=BinaryQuantization(
                binary=BinaryQuantizationConfig(
                    always_ram=settings.BQ_ALWAYS_RAM,
                )
            ),
        )
        logger.info(
            f"Binary quantization applied to existing collection '{self.collection_name}'. "
            "Qdrant is rebuilding the quantization index in the background."
        )

    @staticmethod
    def _chunk_point_id(file_hash: str, index: int) -> int:
        """Return a deterministic integer ID for a chunk."""
        hex_digest = hashlib.sha256(f"{file_hash}_{index}".encode()).hexdigest()
        return int(hex_digest[:16], 16)

    # ------------------------------------------------------------------
    # IVectorStoreService interface
    # ------------------------------------------------------------------

    _UPSERT_BATCH_SIZE = 200

    def upsert(
        self,
        chunks: list[RetrievedChunk],
        file_hash: str,
        vectors: list[list[float]],
    ) -> None:
        """Upsert chunks with their corresponding embedding vectors.

        Points are sent in batches of _UPSERT_BATCH_SIZE to avoid Qdrant
        request-size limits on large documents.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Length mismatch: {len(chunks)} chunks vs {len(vectors)} vectors."
            )

        points: list[PointStruct] = [
            PointStruct(
                id=self._chunk_point_id(file_hash, i),
                vector=vector,
                payload={
                    "text": chunk.text,
                    "source_pdf": chunk.source_pdf,
                    "page_number": chunk.page_number,
                    "file_hash": file_hash,
                    "parent_chunk_id": chunk.parent_chunk_id,
                    "parent_text": chunk.parent_text,
                    **chunk.metadata,  # service metadata: category, pricing_model, chunk_type, etc.
                },
            )
            for i, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]

        for batch_start in range(0, len(points), self._UPSERT_BATCH_SIZE):
            batch = points[batch_start : batch_start + self._UPSERT_BATCH_SIZE]
            self.client.upsert(collection_name=self.collection_name, points=batch)

        logger.info(f"Upserted {len(chunks)} chunks for file_hash={file_hash[:8]}")

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return the top-k most similar chunks for the given query vector.

        Only chunks with a relevance score >= settings.SCORE_THRESHOLD are
        returned; lower-scoring results are filtered server-side by Qdrant.
        """
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=settings.SCORE_THRESHOLD,
            search_params=SearchParams(
                quantization=QuantizationSearchParams(
                    ignore=False,
                    rescore=settings.BQ_RESCORE,
                    oversampling=settings.BQ_OVERSAMPLING,
                )
            ),
        )

        chunks = [
            RetrievedChunk(
                text=result.payload["text"],
                source_pdf=result.payload["source_pdf"],
                page_number=result.payload["page_number"],
                relevance_score=result.score,
                parent_chunk_id=result.payload.get("parent_chunk_id", ""),
                parent_text=result.payload.get("parent_text", ""),
                metadata={k: v for k, v in result.payload.items() if k not in _CORE_PAYLOAD_KEYS},
            )
            for result in results
        ]

        logger.debug(
            f"Qdrant search returned {len(chunks)}/{top_k} chunks above "
            f"score_threshold={settings.SCORE_THRESHOLD}, "
            f"top score={results[0].score if results else 0}"
        )
        return chunks

    def sample_by_source(self, query_vector: list[float], top_sources: int) -> list[RetrievedChunk]:
        """Return the best-matching chunk from each unique source_pdf, up to top_sources sources.

        Uses Qdrant search_groups so the GREETING stage gets one representative
        chunk per document regardless of how many files are in the collection.
        """
        results = self.client.search_groups(
            collection_name=self.collection_name,
            query_vector=query_vector,
            group_by="source_pdf",
            limit=top_sources,
            group_size=2,
            search_params=SearchParams(
                quantization=QuantizationSearchParams(
                    ignore=False,
                    rescore=settings.BQ_RESCORE,
                    oversampling=settings.BQ_OVERSAMPLING,
                )
            ),
        )
        chunks: list[RetrievedChunk] = []
        for group in results.groups:
            for hit in group.hits:
                chunks.append(
                    RetrievedChunk(
                        text=hit.payload["text"],
                        source_pdf=hit.payload["source_pdf"],
                        page_number=hit.payload["page_number"],
                        relevance_score=hit.score,
                        parent_chunk_id=hit.payload.get("parent_chunk_id", ""),
                        parent_text=hit.payload.get("parent_text", ""),
                        metadata={k: v for k, v in hit.payload.items() if k not in _CORE_PAYLOAD_KEYS},
                    )
                )
        logger.info(
            f"sample_by_source | {len(results.groups)} sources × up to 2 chunks "
            f"= {len(chunks)} total chunks sampled"
        )
        return chunks

    def search_with_filter(
        self, query_vector: list[float], top_k: int, filters: dict
    ) -> list[RetrievedChunk]:
        """Semantic search with Qdrant metadata pre-filtering.

        ``filters`` is a plain dict with these key conventions:
          - ``has_free_tier: True/False``         → exact boolean match
          - ``category: "CRM"``                   → exact string match
          - ``pricing_model: "subscription"``     → exact string match
          - ``price_range_lte: 50``               → price_range_max <= 50
          - ``price_range_gte: 10``               → price_range_min >= 10

        Falls back to unfiltered search when no valid conditions are produced.
        """
        conditions: list[FieldCondition] = []
        for key, value in filters.items():
            if key == "price_range_lte":
                conditions.append(
                    FieldCondition(key="price_range_max", range=Range(lte=float(value)))
                )
            elif key == "price_range_gte":
                conditions.append(
                    FieldCondition(key="price_range_min", range=Range(gte=float(value)))
                )
            elif isinstance(value, bool):
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
            elif isinstance(value, str):
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))

        if not conditions:
            return self.search(query_vector, top_k)

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_filter=Filter(must=conditions),
            limit=top_k,
            score_threshold=settings.SCORE_THRESHOLD,
            search_params=SearchParams(
                quantization=QuantizationSearchParams(
                    ignore=False,
                    rescore=settings.BQ_RESCORE,
                    oversampling=settings.BQ_OVERSAMPLING,
                )
            ),
        )
        chunks = [
            RetrievedChunk(
                text=r.payload["text"],
                source_pdf=r.payload["source_pdf"],
                page_number=r.payload["page_number"],
                relevance_score=r.score,
                parent_chunk_id=r.payload.get("parent_chunk_id", ""),
                parent_text=r.payload.get("parent_text", ""),
                metadata={k: v for k, v in r.payload.items() if k not in _CORE_PAYLOAD_KEYS},
            )
            for r in results
        ]
        logger.debug(
            f"search_with_filter | filters={filters} | {len(chunks)} chunks returned"
        )
        return chunks

    def search_keyword(self, keywords: list[str], top_k: int) -> list[RetrievedChunk]:
        """Full-text keyword search using Qdrant's text payload index.

        Returns points whose ``text`` field contains any of the supplied keywords.
        Requires the text payload index created in ``_ensure_collection``.
        Results are unscored (relevance_score=0.5 as placeholder for RRF).
        """
        if not keywords:
            return []

        conditions = [
            FieldCondition(key="text", match=MatchText(text=kw))
            for kw in keywords
        ]
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(should=conditions),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        chunks = [
            RetrievedChunk(
                text=p.payload["text"],
                source_pdf=p.payload["source_pdf"],
                page_number=p.payload["page_number"],
                relevance_score=0.5,  # placeholder — RRF uses rank position, not this score
                parent_chunk_id=p.payload.get("parent_chunk_id", ""),
                parent_text=p.payload.get("parent_text", ""),
                metadata={k: v for k, v in p.payload.items() if k not in _CORE_PAYLOAD_KEYS},
            )
            for p in points
        ]
        logger.debug(f"search_keyword | keywords={keywords} | {len(chunks)} chunks returned")
        return chunks

    def delete_by_file_hash(self, file_hash: str) -> None:
        """Delete all points whose payload ``file_hash`` matches the given value."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="file_hash",
                        match=MatchValue(value=file_hash),
                    )
                ]
            ),
        )
        logger.info(f"Deleted chunks for file_hash={file_hash[:8]}")

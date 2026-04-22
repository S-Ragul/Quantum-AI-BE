import re

from src.application.graph.state import AgentState
from src.domain.entities.chunk import RetrievedChunk
from src.domain.interfaces.services.i_embedding_service import IEmbeddingService
from src.domain.interfaces.services.i_vector_store_service import IVectorStoreService
from src.domain.value_objects.conversation_stage import ConversationStage, CTA_ACTIVE_STAGES
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer
from config.settings import settings

# ---------------------------------------------------------------------------
# Helpers for hybrid search
# ---------------------------------------------------------------------------

_STOP_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "in", "on", "at", "to", "for", "of", "and", "or",
    "with", "my", "me", "we", "i", "it", "its", "that", "this", "what", "how",
    "which", "do", "does", "have", "can", "need", "want", "looking", "show",
    "tell", "give", "help", "about", "are", "was", "will", "get", "use",
    "please", "just", "some", "any", "all", "more", "also", "very", "well",
})


def _extract_keywords(query: str, max_keywords: int = 5) -> list[str]:
    """Extract meaningful tokens from the query for BM25-style keyword search."""
    words = re.findall(r"\b[a-zA-Z0-9]+\b", query.lower())
    return [w for w in words if len(w) > 2 and w not in _STOP_WORDS][:max_keywords]


def _extract_filters(query: str) -> dict:
    """Extract structured metadata filters from natural language using simple heuristics.

    Returns a dict understood by IVectorStoreService.search_with_filter:
      has_free_tier   → True
      price_range_lte → float (monthly USD cap)
    """
    filters: dict = {}
    q = query.lower()

    if re.search(r"\bfree\b|\bno[\s-]cost\b|\bfree[\s-]tier\b|\bfree[\s-]plan\b", q):
        filters["has_free_tier"] = True

    price_match = re.search(
        r"(?:under|below|less\s+than|cheaper\s+than|max|at\s+most)\s*\$?\s*(\d+)"
        r"|\$\s*(\d+)\s*(?:or\s+)?(?:less|below|max)",
        q,
    )
    if price_match:
        amount = next(g for g in price_match.groups() if g is not None)
        filters["price_range_lte"] = float(amount)

    return filters


def _rrf_merge(
    dense: list[RetrievedChunk],
    keyword: list[RetrievedChunk],
    top_k: int,
    k: int = 60,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion of dense and keyword result lists.

    RRF score = Σ 1/(k + rank+1) across both lists.
    Using text[:200] as the deduplication key.
    """
    scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense):
        key = chunk.text[:200]
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        chunk_map[key] = chunk

    for rank, chunk in enumerate(keyword):
        key = chunk.text[:200]
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        if key not in chunk_map:
            chunk_map[key] = chunk

    top_keys = sorted(scores, key=scores.__getitem__, reverse=True)[:top_k]
    result: list[RetrievedChunk] = []
    for key in top_keys:
        c = chunk_map[key]
        c.relevance_score = round(scores[key], 6)
        result.append(c)
    return result


def create_retrieval_node(embedding_service: IEmbeddingService, vector_store: IVectorStoreService):
    def retrieval_node(state: AgentState) -> dict:
        if not state.get("is_safe", True):
            return {"retrieved_chunks": []}

        # ── CTA short-circuit ────────────────────────────────────────────────
        # During CTA data collection the user is typing their name/email/time —
        # not asking a product question. Skip embedding + Qdrant entirely.
        stage_str = state.get("conversation_stage", "")
        try:
            stage = ConversationStage(stage_str)
        except ValueError:
            stage = ConversationStage.GREETING
        if stage in CTA_ACTIVE_STAGES:
            logger.info(f"retrieval | CTA stage={stage.value} — skipping retrieval | session={state.get('session_id','')[:8]}")
            return {"retrieved_chunks": []}

        trigger_type = state.get("trigger_type", "")
        raw_query = state["user_input"].strip()
        query = state.get("search_query") or raw_query

        span = tracer.span(
            tracer.get_current_trace(),
            name="node.retrieval",
            input_data={
                "query": query[:300],
                "trigger_type": trigger_type,
                "stage": stage_str,
            },
        )

        # ── Greeting init ────────────────────────────────────────────────────
        # Sample one representative chunk per source document so the GREETING
        # response can give a broad overview of all available products.
        if trigger_type == "greeting_init":
            try:
                overview_vec = embedding_service.embed_query(
                    "products services solutions features overview"
                )
                chunks = vector_store.sample_by_source(
                    query_vector=overview_vec,
                    top_sources=settings.RETRIEVAL_TOP_K,
                )
                chunk_dicts = [
                    {
                        "text": c.text,
                        "source_pdf": c.source_pdf,
                        "page_number": c.page_number,
                        "relevance_score": c.relevance_score,
                        "parent_chunk_id": c.parent_chunk_id,
                    }
                    for c in chunks
                ]
                logger.info(f"retrieval | greeting_init sample_by_source | {len(chunks)} chunks from diverse sources")
                if span:
                    span.update(output={"chunks_retrieved": len(chunk_dicts), "method": "sample_by_source"})
                return {"retrieved_chunks": chunk_dicts}
            except Exception as e:
                logger.error(f"retrieval sample_by_source error: {e}")
                if span:
                    span.update(output={"chunks_retrieved": 0, "error": str(e)})
                return {"retrieved_chunks": []}

        # ── Hybrid search: dense + keyword with RRF ──────────────────────────
        try:
            vector = embedding_service.embed_query(query)
            filters = _extract_filters(query)
            keywords = _extract_keywords(query)

            # Dense path — apply metadata pre-filter when present
            if filters:
                dense_chunks = vector_store.search_with_filter(
                    query_vector=vector, top_k=settings.RETRIEVAL_TOP_K, filters=filters
                )
                logger.debug(f"retrieval | filters={filters} | dense_filtered={len(dense_chunks)}")
            else:
                dense_chunks = vector_store.search(
                    query_vector=vector, top_k=settings.RETRIEVAL_TOP_K
                )

            # Keyword path — exact term matching via text payload index
            keyword_chunks: list[RetrievedChunk] = []
            if keywords:
                try:
                    keyword_chunks = vector_store.search_keyword(
                        keywords=keywords, top_k=settings.RETRIEVAL_TOP_K
                    )
                except Exception as kw_err:
                    logger.warning(f"retrieval | keyword search failed: {kw_err}")

            # Merge with RRF when keyword results are available
            if keyword_chunks:
                chunks = _rrf_merge(dense_chunks, keyword_chunks, top_k=settings.RETRIEVAL_TOP_K)
                method = "hybrid_rrf"
            else:
                chunks = dense_chunks
                method = "dense_only" if not filters else "dense_filtered"

            chunk_dicts = [
                {
                    "text": c.text,
                    "source_pdf": c.source_pdf,
                    "page_number": c.page_number,
                    "relevance_score": c.relevance_score,
                    "parent_chunk_id": c.parent_chunk_id,
                }
                for c in chunks
            ]
            top_score = chunks[0].relevance_score if chunks else 0.0
            logger.info(
                f"retrieval | query='{query[:50]}' | {len(chunks)} chunks"
                f" | method={method} | top_score={top_score:.4f}"
            )
            if span:
                span.update(output={
                    "chunks_retrieved": len(chunk_dicts),
                    "top_score": round(top_score, 6),
                    "method": method,
                    "filters": filters,
                    "keywords": keywords,
                })
            return {"retrieved_chunks": chunk_dicts}
        except Exception as e:
            logger.error(f"retrieval error: {e}")
            if span:
                span.update(output={"chunks_retrieved": 0, "error": str(e)})
            return {"retrieved_chunks": []}

    return retrieval_node

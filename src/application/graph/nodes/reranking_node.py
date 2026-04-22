from collections import defaultdict

from src.application.graph.state import AgentState
from src.domain.interfaces.services.i_reranker_service import IRerankerService
from src.domain.entities.chunk import RetrievedChunk
from src.domain.value_objects.conversation_stage import ConversationStage, CTA_ACTIVE_STAGES
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer
from config.settings import settings


def _dict_to_chunk(c: dict) -> RetrievedChunk:
    return RetrievedChunk(
        text=c["text"],
        source_pdf=c["source_pdf"],
        page_number=c["page_number"],
        relevance_score=c["relevance_score"],
        parent_chunk_id=c.get("parent_chunk_id", ""),
        parent_text="",  # parent_text is not stored in state; only parent_chunk_id is needed
    )


def _chunk_to_dict(c: RetrievedChunk, from_sibling_expansion: bool = False) -> dict:
    return {
        "text": c.text,
        "source_pdf": c.source_pdf,
        "page_number": c.page_number,
        "relevance_score": c.relevance_score,
        "parent_chunk_id": c.parent_chunk_id,
        "from_sibling_expansion": from_sibling_expansion,
    }


def create_reranking_node(reranker_service: IRerankerService):
    def reranking_node(state: AgentState) -> dict:
        chunks_data = state.get("retrieved_chunks", [])
        if not chunks_data:
            return {"retrieved_chunks": []}

        # ── CTA short-circuit ────────────────────────────────────────────────
        # retrieval_node already returns [] for CTA stages, but guard here too
        # in case state has leftover chunks from a previous turn.
        stage_str = state.get("conversation_stage", "")
        try:
            stage = ConversationStage(stage_str)
        except ValueError:
            stage = ConversationStage.GREETING
        if stage in CTA_ACTIVE_STAGES:
            logger.info(f"reranking | CTA stage={stage.value} — skipping rerank | session={state.get('session_id','')[:8]}")
            return {"retrieved_chunks": []}

        # ── Greeting init ────────────────────────────────────────────────────
        # Chunks are already diverse samples (one per source from search_groups).
        # Reranking with the generic greeting query is meaningless and destroys diversity.
        if state.get("trigger_type") == "greeting_init":
            logger.info(f"reranking | greeting_init — skipping rerank, returning {len(chunks_data)} sampled chunks")
            return {"retrieved_chunks": chunks_data}

        # ── Normal reranking + parent-sibling expansion ──────────────────────
        chunks = [_dict_to_chunk(c) for c in chunks_data]

        # Use rewritten query for reranking when available
        query = state.get("search_query") or state["user_input"]

        span = tracer.span(
            tracer.get_current_trace(),
            name="node.reranking",
            input_data={
                "input_chunks": len(chunks),
                "query": query[:200],
            },
        )

        try:
            reranked = reranker_service.rerank(query=query, chunks=chunks, top_k=settings.RERANKER_TOP_K)

            # Build a map: parent_chunk_id → all candidate chunks sharing that parent
            parent_to_siblings: dict[str, list[RetrievedChunk]] = defaultdict(list)
            for c in chunks:
                if c.parent_chunk_id:
                    parent_to_siblings[c.parent_chunk_id].append(c)

            # Track which chunk texts are already in the top-k result
            included_texts: set[str] = {c.text for c in reranked}

            # For each top-k chunk that has a parent, append any sibling chunks
            # that did NOT make it into top-k (e.g., table chunks demoted by reranker)
            expansion: list[RetrievedChunk] = []
            for top_chunk in reranked:
                pid = top_chunk.parent_chunk_id
                if not pid:
                    continue
                for sibling in parent_to_siblings[pid]:
                    if sibling.text not in included_texts:
                        expansion.append(sibling)
                        included_texts.add(sibling.text)
                        logger.debug(
                            f"reranking | parent-expansion added sibling chunk "
                            f"(parent_id={pid[:8]}) from {sibling.source_pdf}"
                        )

            final_chunks = reranked + expansion
            reranked_dicts = (
                [_chunk_to_dict(c) for c in reranked]
                + [_chunk_to_dict(c, from_sibling_expansion=True) for c in expansion]
            )

            top_score = reranked[0].relevance_score if reranked else 0.0
            logger.info(
                f"reranking | {len(chunks)} → {len(reranked)} reranked "
                f"+ {len(expansion)} parent-expanded = {len(final_chunks)} total | "
                f"top_score={top_score:.3f}"
            )
            if span:
                span.update(output={
                    "reranked": len(reranked),
                    "expanded": len(expansion),
                    "total_output": len(final_chunks),
                    "top_score": round(top_score, 4),
                })
            return {"retrieved_chunks": reranked_dicts}

        except Exception as e:
            logger.error(f"reranking error: {e}")
            if span:
                span.update(output={"error": str(e)})
            return {"retrieved_chunks": chunks_data[:settings.RERANKER_TOP_K]}

    return reranking_node

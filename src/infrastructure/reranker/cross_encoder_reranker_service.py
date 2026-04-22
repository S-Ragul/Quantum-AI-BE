from __future__ import annotations

import dataclasses

from sentence_transformers import CrossEncoder

from config.settings import settings
from src.domain.entities.chunk import RetrievedChunk
from src.domain.interfaces.services.i_reranker_service import IRerankerService
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer


class CrossEncoderRerankerService(IRerankerService):

    def __init__(self) -> None:
        self.model = CrossEncoder(settings.RERANKER_MODEL_NAME)
        logger.debug(f"Reranker model loaded | model: {settings.RERANKER_MODEL_NAME}")

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        pairs = [(query, chunk.text) for chunk in chunks]

        span = tracer.span(
            None,
            name="cross_encoder.rerank",
            input_data={"chunk_count": len(chunks), "top_k": top_k},
        )
        try:
            scores: list[float] = self.model.predict(pairs).tolist()
            if span is not None:
                span.update(output={"scored_count": len(scores)})
        except Exception as exc:
            logger.error(f"Error during model.predict(): {exc}")
            raise

        scored_chunks = sorted(
            zip(chunks, scores),
            key=lambda item: item[1],
            reverse=True,
        )

        results = [
            dataclasses.replace(chunk, relevance_score=score)
            for chunk, score in scored_chunks[:top_k]
        ]

        logger.debug(f"Reranked {len(chunks)} chunks → top {top_k}")
        return results

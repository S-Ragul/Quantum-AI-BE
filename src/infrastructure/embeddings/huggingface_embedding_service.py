from __future__ import annotations

from sentence_transformers import SentenceTransformer

from config.settings import settings
from src.domain.interfaces.services.i_embedding_service import IEmbeddingService
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class HuggingFaceEmbeddingService(IEmbeddingService):

    def __init__(self) -> None:
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
        logger.debug(f"Embedding model loaded | model: {settings.EMBEDDING_MODEL_NAME}")

    def embed_query(self, text: str) -> list[float]:
        prefixed = _BGE_QUERY_PREFIX + text
        span = tracer.span(None, name="huggingface.embed_query", input_data={"text_length": len(text)})
        try:
            vector = self.model.encode(prefixed).tolist()
            if span is not None:
                span.update(output={"vector_length": len(vector)})
            logger.debug(f"Embedded query | length: {len(text)}")
            return vector
        except Exception as exc:
            logger.error(f"Error during embed_query(): {exc}")
            raise

    def embed_passage(self, text: str) -> list[float]:
        span = tracer.span(None, name="huggingface.embed_passage", input_data={"text_length": len(text)})
        try:
            vector = self.model.encode(text).tolist()
            if span is not None:
                span.update(output={"vector_length": len(vector)})
            logger.debug(f"Embedded passage | length: {len(text)}")
            return vector
        except Exception as exc:
            logger.error(f"Error during embed_passage(): {exc}")
            raise

    def embed(self, text: str) -> list[float]:
        span = tracer.span(None, name="huggingface.embed", input_data={"text_length": len(text)})
        try:
            vector = self.embed_passage(text)
            if span is not None:
                span.update(output={"vector_length": len(vector)})
            logger.debug(f"Embedded text | length: {len(text)}")
            return vector
        except Exception as exc:
            logger.error(f"Error during embed(): {exc}")
            raise

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts in a single model.encode() call (batch_size=64).

        Significantly faster than calling embed() in a loop for large chunk sets.
        """
        span = tracer.span(None, name="huggingface.embed_batch", input_data={"batch_size": len(texts)})
        try:
            vectors = self.model.encode(
                texts,
                batch_size=64,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).tolist()
            if span is not None:
                span.update(output={"batch_size": len(vectors)})
            logger.debug(f"Embedded batch | count: {len(texts)}")
            return vectors
        except Exception as exc:
            logger.error(f"Error during embed_batch(): {exc}")
            raise

from __future__ import annotations

from src.domain.interfaces.repositories.i_document_repository import IDocumentRepository
from src.domain.interfaces.services.i_embedding_service import IEmbeddingService
from src.domain.interfaces.services.i_vector_store_service import IVectorStoreService
from src.domain.interfaces.services.i_file_storage_service import IFileStorageService
from src.domain.interfaces.services.i_document_loader import IDocumentLoader


class IngestBrochuresUseCase:

    def __init__(
        self,
        file_storage: IFileStorageService,
        embedding_service: IEmbeddingService,
        vector_store: IVectorStoreService,
        document_repository: IDocumentRepository,
    ) -> None:
        self._file_storage = file_storage
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._document_repository = document_repository

    def execute(
        self,
        file_bytes: bytes,
        filename: str,
        file_hash: str,
        loader: IDocumentLoader,
    ) -> dict:
        """Chunk, embed, and upsert a document into Qdrant.

        Returns:
            dict with:
              chunk_count  (int)  — number of chunks indexed
              sample_text  (str)  — first ~1500 chars of content for summary generation
        """
        chunks = loader.load(file_bytes, filename)

        if not chunks:
            raise ValueError(f"No content extracted from {filename}")

        vectors = self._embedding_service.embed_batch([chunk.text for chunk in chunks])
        self._vector_store.upsert(chunks=chunks, file_hash=file_hash, vectors=vectors)

        # Collect a text sample from the first few chunks for summary generation upstream
        sample_parts = [c.text for c in chunks[:3]]
        sample_text = "\n\n".join(sample_parts)[:1500]

        return {"chunk_count": len(chunks), "sample_text": sample_text}

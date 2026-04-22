from __future__ import annotations

import hashlib
from typing import Callable

from src.domain.interfaces.repositories.i_document_repository import IDocumentRepository
from src.domain.interfaces.services.i_file_storage_service import IFileStorageService
from src.domain.interfaces.services.i_llm_service import ILLMService
from src.domain.interfaces.services.i_vector_store_service import IVectorStoreService
from src.domain.entities.document import Document
from src.application.use_cases.ingest_brochures_use_case import IngestBrochuresUseCase
from src.application.exceptions import DuplicateDocumentError
from src.infrastructure.observability.app_logger import logger

_SUMMARY_SYSTEM = (
    "You are a document summariser. Read the text and write ONE sentence (max 20 words) "
    "that describes what the document covers and who it is for. "
    "Reply with ONLY the summary sentence — no labels, no punctuation at the start."
)


class UploadBrochureUseCase:

    def __init__(
        self,
        file_storage: IFileStorageService,
        document_repository: IDocumentRepository,
        ingest_use_case: IngestBrochuresUseCase,
        loader_factory: Callable,
        vector_store: IVectorStoreService,
        llm_service: ILLMService,
    ) -> None:
        self._file_storage = file_storage
        self._document_repository = document_repository
        self._ingest_use_case = ingest_use_case
        self._loader_factory = loader_factory
        self._vector_store = vector_store
        self._llm = llm_service

    def execute(self, file_bytes: bytes, filename: str, force: bool = False) -> dict:
        if not filename.lower().endswith(".pdf"):
            raise ValueError("Unsupported file type")

        file_hash = hashlib.sha256(file_bytes).hexdigest()

        existing = self._document_repository.get_by_hash(file_hash)
        if existing is not None:
            if not force:
                raise DuplicateDocumentError(
                    existing_filename=existing.filename,
                    uploaded_at=str(existing.uploaded_at)
                )
            self._vector_store.delete_by_file_hash(file_hash)
            self._file_storage.delete(existing.minio_path)
            self._document_repository.delete(existing.id)

        minio_path = self._file_storage.upload(file_bytes, filename)
        loader = self._loader_factory(filename)
        result = self._ingest_use_case.execute(file_bytes, filename, file_hash, loader)
        chunk_count = result["chunk_count"]
        sample_text = result.get("sample_text", "")

        summary = self._generate_summary(filename, sample_text)

        doc = Document(
            filename=filename,
            file_hash=file_hash,
            minio_path=minio_path,
            chunk_count=chunk_count,
            summary=summary,
        )
        self._document_repository.save(doc)
        logger.info(f"Brochure uploaded: {filename} | {chunk_count} chunks | summary={summary[:60]!r}")

        return {
            "filename": filename,
            "chunks_indexed": chunk_count,
            "minio_path": minio_path,
            "status": "success",
        }

    def _generate_summary(self, filename: str, sample_text: str) -> str:
        """Generate a one-sentence summary of the document using the LLM."""
        if not sample_text.strip():
            return ""
        try:
            summary = self._llm.complete(
                system_prompt=_SUMMARY_SYSTEM,
                user_message=sample_text,
                metadata={"node": "upload_brochure_summary"},
            ).strip().strip('"').strip("'")
            return summary[:300]
        except Exception as exc:
            logger.warning(f"UploadBrochureUseCase | summary generation failed for {filename}: {exc!r}")
            return ""

from __future__ import annotations

import hashlib
from urllib.parse import urlparse

_MIN_CHUNK_CHARS = 150  # drop nav/footer noise from web pages

from src.application.exceptions import DuplicateDocumentError
from src.application.services.service_extractor import ServiceExtractor
from src.domain.entities.document import Document
from src.domain.interfaces.repositories.i_document_repository import IDocumentRepository
from src.domain.interfaces.services.i_embedding_service import IEmbeddingService
from src.domain.interfaces.services.i_vector_store_service import IVectorStoreService
from src.domain.interfaces.services.i_web_scraper_service import IWebScraperService
from src.infrastructure.observability.app_logger import logger


class IngestUrlUseCase:

    def __init__(
        self,
        web_scraper: IWebScraperService,
        embedding_service: IEmbeddingService,
        vector_store: IVectorStoreService,
        document_repo: IDocumentRepository,
        service_extractor: ServiceExtractor,
    ) -> None:
        self._web_scraper = web_scraper
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._document_repo = document_repo
        self._service_extractor = service_extractor

    def execute(self, url: str, max_depth: int | None = None, force: bool = False) -> dict:
        """
        Scrape a URL, extract structured service metadata via LLM, chunk by
        section, embed, and upsert into Qdrant.

        Returns dict with url, domain, chunks_indexed, pages_scraped.
        Raises DuplicateDocumentError if the same content is already indexed
        and force=False.
        """
        domain = self._extract_domain(url)

        # ── 1. Scrape ────────────────────────────────────────────────────────
        raw_chunks = self._web_scraper.scrape(url)
        if not raw_chunks:
            raise ValueError(f"No content could be scraped from: {url}")

        # ── 2. Deduplication (hash raw text — stable across extraction changes) ──
        joined_text = "\n".join(chunk.text for chunk in raw_chunks)
        file_hash = hashlib.sha256(joined_text.encode("utf-8")).hexdigest()

        existing = self._document_repo.get_by_hash(file_hash)
        if existing is not None:
            if not force:
                raise DuplicateDocumentError(
                    existing_filename=existing.filename,
                    uploaded_at=str(existing.uploaded_at),
                )
            self._vector_store.delete_by_file_hash(file_hash)
            self._document_repo.delete(existing.id)

        # ── 3. LLM extraction — get structured metadata only ─────────────────
        service_record = self._service_extractor.extract(url, joined_text)
        base_metadata = service_record.to_metadata()

        # ── 4. Deduplicate and filter raw chunks, then attach metadata ────────
        seen: set[str] = set()
        filtered_chunks: list = []
        for chunk in raw_chunks:
            if len(chunk.text.strip()) < _MIN_CHUNK_CHARS:
                continue
            text_hash = hashlib.md5(chunk.text.encode("utf-8")).hexdigest()
            if text_hash in seen:
                continue
            seen.add(text_hash)
            chunk.metadata = base_metadata
            filtered_chunks.append(chunk)

        chunks_to_index = filtered_chunks
        logger.info(
            f"IngestUrlUseCase | raw chunks + metadata | n={len(chunks_to_index)} "
            f"(from {len(raw_chunks)} raw, deduped) | url={url}"
        )

        # ── 5. Embed and upsert ──────────────────────────────────────────────
        vectors = self._embedding_service.embed_batch([c.text for c in chunks_to_index])
        self._vector_store.upsert(chunks=chunks_to_index, file_hash=file_hash, vectors=vectors)

        # ── 6. Persist document record ───────────────────────────────────────
        summary = self._build_summary(service_record, domain)
        doc = Document(
            filename=domain,
            file_hash=file_hash,
            minio_path=url,
            chunk_count=len(chunks_to_index),
            summary=summary,
        )
        self._document_repo.save(doc)

        pages_scraped = len({chunk.source_pdf for chunk in raw_chunks})
        return {
            "url": url,
            "domain": domain,
            "chunks_indexed": len(chunks_to_index),
            "pages_scraped": pages_scraped,
        }

    def _extract_domain(self, url: str) -> str:
        try:
            parsed = urlparse(url)
            return parsed.netloc or url
        except Exception:
            return url

    @staticmethod
    def _build_summary(service_record, domain: str) -> str:
        """Build a one-sentence summary from the already-extracted ServiceRecord.
        Costs nothing — we reuse data the ServiceExtractor already produced.
        """
        parts: list[str] = []
        name = service_record.service_name or service_record.provider_name
        if name:
            parts.append(name)
        if service_record.category:
            parts.append(f"({service_record.category})")
        description = (service_record.sections or {}).get("description", "") or ""
        if description:
            # Take the first sentence only
            first_sentence = description.split(".")[0].strip()
            if first_sentence:
                parts.append("—")
                parts.append(first_sentence)
        summary = " ".join(parts).strip()
        return summary[:300] if summary else domain

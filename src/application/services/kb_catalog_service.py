from __future__ import annotations

import os
import re
from urllib.parse import urlparse

from src.domain.interfaces.repositories.i_document_repository import IDocumentRepository
from src.infrastructure.observability.app_logger import logger


def _friendly_label(filename: str) -> str:
    """Convert a filename or domain into a human-readable topic label."""
    if filename.startswith("http://") or filename.startswith("https://"):
        try:
            host = urlparse(filename).netloc or filename
            return host.replace("www.", "").split(":")[0]
        except Exception:
            return filename
    name = os.path.splitext(os.path.basename(filename))[0]
    name = re.sub(r"[_\-]?20\d\d$", "", name)
    name = re.sub(
        r"[_\-]?(brochure|solutions|services|platform|guide|report|data\s*sheet)$",
        "", name, flags=re.IGNORECASE,
    )
    return name.replace("_", " ").replace("-", " ").strip() or filename


class KbCatalogService:
    """Reads all ingested documents from the repository and builds a
    structured catalog used by the greeting node to list available topics.

    The catalog is cheap to build (one SQLite scan) and is called:
      - once at server startup
      - once after every successful ingest (to stay current)
    """

    def __init__(self, document_repository: IDocumentRepository) -> None:
        self._repo = document_repository

    def build(self) -> list[dict]:
        """Return a list of catalog entries, one per ingested document.

        Each entry:
            label   — human-readable topic name  (e.g. "roadmap.sh")
            summary — one-sentence description   (e.g. "Backend dev roadmaps…")
            source  — raw filename/domain stored in DB
        """
        try:
            docs = self._repo.get_all()
        except Exception as exc:
            logger.warning(f"KbCatalogService.build | failed to read documents: {exc!r}")
            return []

        catalog: list[dict] = []
        seen_labels: set[str] = set()

        for doc in docs:
            label = _friendly_label(doc.filename)
            if label in seen_labels:
                continue
            seen_labels.add(label)
            catalog.append({
                "label": label,
                "summary": doc.summary or "",
                "source": doc.filename,
            })

        logger.info(f"KbCatalogService | catalog built | {len(catalog)} topics")
        return catalog

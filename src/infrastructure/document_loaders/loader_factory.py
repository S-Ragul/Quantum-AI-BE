from __future__ import annotations

import os
from typing import Optional

from src.domain.interfaces.services.i_document_loader import IDocumentLoader
from src.infrastructure.document_loaders.pdf_loader import PdfLoader
from src.infrastructure.observability.app_logger import logger

LOADER_REGISTRY: dict[str, type] = {
    ".pdf": PdfLoader,
}


def get_loader(filename: str, embed_model: Optional[object] = None) -> IDocumentLoader:
    """Return a document loader for *filename*.

    Args:
        filename: The file to load (extension determines loader type).
        embed_model: Optional shared SentenceTransformer instance passed to
                     PdfLoader to avoid loading a duplicate model in memory.
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext not in LOADER_REGISTRY:
        raise ValueError(
            f"Unsupported file type: {ext}. Supported: {list(LOADER_REGISTRY.keys())}"
        )
    loader_class = LOADER_REGISTRY[ext]
    logger.debug(f"Loader selected for {filename}: {loader_class.__name__}")
    if loader_class is PdfLoader and embed_model is not None:
        return loader_class(embed_model=embed_model)
    return loader_class()

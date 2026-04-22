from __future__ import annotations

import hashlib
import io
from typing import Optional

import fitz
from PIL import Image
import pytesseract

from config.settings import settings
from src.domain.entities.chunk import RetrievedChunk
from src.domain.interfaces.services.i_document_loader import IDocumentLoader
from src.infrastructure.observability.app_logger import logger

# ---------------------------------------------------------------------------
# Optional semantic-chunking dependencies — loaded once, used if available
# ---------------------------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False
    logger.warning("PdfLoader | sentence_transformers not installed — semantic chunking disabled, falling back to fixed-size chunking")

try:
    import nltk
    _NLTK_AVAILABLE = True
    # Ensure punkt tokenizer is present; download silently if not
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
except ImportError:
    _NLTK_AVAILABLE = False
    logger.warning("PdfLoader | nltk not installed — falling back to simple sentence splitting")

try:
    from sklearn.metrics.pairwise import cosine_similarity as _sk_cosine_similarity
    import numpy as np
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    logger.warning("PdfLoader | scikit-learn not installed — semantic chunking disabled, falling back to fixed-size chunking")


def _default_threshold() -> float:
    """Return SEMANTIC_CHUNK_THRESHOLD from settings, defaulting to 0.5 if absent."""
    return float(getattr(settings, "SEMANTIC_CHUNK_THRESHOLD", 0.5))


class PdfLoader(IDocumentLoader):

    def __init__(self, embed_model: Optional[object] = None) -> None:
        """
        Args:
            embed_model: An already-loaded SentenceTransformer instance to share.
                         When provided, PdfLoader skips loading its own copy of the
                         model (avoids the duplicate 1.5 GB RAM cost).
                         When None, PdfLoader loads its own instance as before.
        """
        self.chunk_size = settings.PDF_CHUNK_SIZE
        self.overlap = settings.PDF_CHUNK_OVERLAP
        self._embed_model: Optional[object] = None  # SentenceTransformer | None

        # Semantic chunking requires sklearn for cosine_similarity
        if not _SKLEARN_AVAILABLE:
            self._semantic_available = False
            return

        if embed_model is not None:
            # Use the shared model instance — no duplicate load
            self._embed_model = embed_model
            self._semantic_available = True
            logger.info("PdfLoader | semantic chunking enabled with shared embedding model")
        elif _ST_AVAILABLE:
            try:
                self._embed_model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
                self._semantic_available = True
                logger.info(f"PdfLoader | semantic chunking enabled with model '{settings.EMBEDDING_MODEL_NAME}'")
            except Exception as exc:
                logger.warning(f"PdfLoader | failed to load embedding model — disabling semantic chunking: {exc}")
                self._semantic_available = False
        else:
            self._semantic_available = False

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def load(self, file_bytes: bytes, filename: str) -> list[RetrievedChunk]:
        try:
            doc = fitz.open(stream=io.BytesIO(file_bytes), filetype="pdf")
        except Exception as e:
            logger.error(f"PdfLoader | failed to open PDF {filename}: {e}")
            return []

        chunks: list[RetrievedChunk] = []

        try:
            for page_num, page in enumerate(doc):
                parts = []

                # 1. Plain text
                text = page.get_text().strip()
                if text:
                    parts.append(text)

                # 2. Tables
                table_md = self._extract_tables(page)
                if table_md:
                    parts.append(table_md)

                # 3. Image OCR
                ocr_text = self._extract_images_ocr(page, doc)
                if ocr_text:
                    parts.append(ocr_text)

                # 4. Scanned page fallback
                if not parts:
                    scanned = self._handle_scanned_page(page)
                    if scanned:
                        parts.append(scanned)

                if not parts:
                    continue

                page_content = "\n\n".join(parts)
                chunks.extend(self._semantic_chunk(page_content, filename, page_num))

        except Exception as e:
            logger.error(f"PdfLoader | error processing {filename} page {page_num + 1}: {e}")

        logger.info(f"Loaded {len(chunks)} chunks from {filename}")
        return chunks

    # ------------------------------------------------------------------
    # Semantic chunking (replaces _chunk_text)
    # ------------------------------------------------------------------

    def _semantic_chunk(
        self,
        text: str,
        filename: str,
        page_num: int,
    ) -> list[RetrievedChunk]:
        """
        Segment *text* into semantically coherent parent chunks using cosine
        similarity between consecutive sentence embeddings, then split any
        oversized parent into overlapping child chunks.

        Returns a flat list of child RetrievedChunk objects, each carrying
        parent_chunk_id and parent_text metadata.

        Falls back to fixed-size character chunking on any error.
        """
        if not self._semantic_available or self._embed_model is None:
            return self._fallback_chunk(text, filename, page_num)

        try:
            sentences = self._split_sentences(text)
            if not sentences:
                return []

            # Single-sentence pages bypass similarity comparison
            if len(sentences) == 1:
                parent_chunks = [sentences[0]]
            else:
                embeddings = self._embed_model.encode(
                    sentences, show_progress_bar=False, convert_to_numpy=True
                )
                parent_chunks = self._group_by_similarity(sentences, embeddings)

            result: list[RetrievedChunk] = []
            threshold = _default_threshold()  # used in grouping; logged for traceability

            for parent_idx, parent_text in enumerate(parent_chunks):
                parent_text = parent_text.strip()
                if not parent_text:
                    continue

                parent_chunk_id = self._make_parent_id(filename, page_num, parent_idx)

                child_chunks = self._split_parent_to_children(parent_text)

                for child_text in child_chunks:
                    if len(child_text) < settings.PDF_MIN_CHUNK_LENGTH:
                        logger.debug(
                            f"PdfLoader | skipped short chunk ({len(child_text)} chars "
                            f"< {settings.PDF_MIN_CHUNK_LENGTH})"
                        )
                        continue
                    result.append(
                        RetrievedChunk(
                            text=child_text,
                            source_pdf=filename,
                            page_number=page_num + 1,
                            relevance_score=0.0,
                            parent_chunk_id=parent_chunk_id,
                            parent_text=parent_text,
                        )
                    )

            return result

        except Exception as exc:
            logger.warning(
                f"PdfLoader | semantic chunking failed for {filename} p{page_num + 1} "
                f"({exc}) — falling back to fixed-size chunking"
            )
            return self._fallback_chunk(text, filename, page_num)

    # ------------------------------------------------------------------
    # Sentence splitting
    # ------------------------------------------------------------------

    def _split_sentences(self, text: str) -> list[str]:
        """Split *text* into sentences using nltk if available, else simple split."""
        if _NLTK_AVAILABLE:
            try:
                from nltk.tokenize import sent_tokenize
                return [s.strip() for s in sent_tokenize(text) if s.strip()]
            except Exception as exc:
                logger.debug(f"PdfLoader | nltk sent_tokenize failed ({exc}), using simple split")

        # Simple fallback: split on period/newline boundaries
        import re
        raw = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
        return [s.strip() for s in raw if s.strip()]

    # ------------------------------------------------------------------
    # Similarity-based grouping
    # ------------------------------------------------------------------

    def _group_by_similarity(
        self,
        sentences: list[str],
        embeddings,  # numpy ndarray shape (N, D)
    ) -> list[str]:
        """
        Group consecutive sentences into parent chunks.
        A new chunk begins when cosine similarity between sentence[i] and
        sentence[i+1] drops below SEMANTIC_CHUNK_THRESHOLD.
        """
        threshold = _default_threshold()
        groups: list[list[str]] = [[sentences[0]]]

        for i in range(1, len(sentences)):
            sim = float(
                _sk_cosine_similarity(
                    embeddings[i - 1].reshape(1, -1),
                    embeddings[i].reshape(1, -1),
                )[0][0]
            )
            if sim >= threshold:
                groups[-1].append(sentences[i])
            else:
                groups.append([sentences[i]])

        return [" ".join(group) for group in groups]

    # ------------------------------------------------------------------
    # Parent → children splitting
    # ------------------------------------------------------------------

    def _split_parent_to_children(self, parent_text: str) -> list[str]:
        """
        If *parent_text* fits within PDF_CHUNK_SIZE, return it as-is (it is
        its own child).  Otherwise, split with PDF_CHUNK_OVERLAP overlap.
        """
        if len(parent_text) <= self.chunk_size:
            return [parent_text]

        children: list[str] = []
        start = 0
        text_length = len(parent_text)

        while start < text_length:
            end = start + self.chunk_size
            child = parent_text[start:end]
            children.append(child)
            start += self.chunk_size - self.overlap
            if self.overlap >= self.chunk_size:
                # Guard against infinite loop with bad settings
                break

        return children

    # ------------------------------------------------------------------
    # Parent chunk ID generation
    # ------------------------------------------------------------------

    @staticmethod
    def _make_parent_id(filename: str, page_num: int, parent_idx: int) -> str:
        """Return first 16 hex chars of SHA-256(filename_pagenum_parentidx)."""
        raw = f"{filename}_{page_num}_{parent_idx}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    # ------------------------------------------------------------------
    # Fixed-size fallback (preserved from original _chunk_text)
    # ------------------------------------------------------------------

    def _fallback_chunk(
        self,
        text: str,
        filename: str,
        page_num: int,
    ) -> list[RetrievedChunk]:
        """
        Original character-based chunking used when semantic chunking is
        unavailable or fails.  Parent == child in this mode.
        """
        result: list[RetrievedChunk] = []
        start = 0
        text_length = len(text)
        chunk_idx = 0

        while start < text_length:
            end = start + self.chunk_size
            chunk = text[start:end]

            if len(chunk) >= settings.PDF_MIN_CHUNK_LENGTH:
                parent_chunk_id = self._make_parent_id(filename, page_num, chunk_idx)
                result.append(
                    RetrievedChunk(
                        text=chunk,
                        source_pdf=filename,
                        page_number=page_num + 1,
                        relevance_score=0.0,
                        parent_chunk_id=parent_chunk_id,
                        parent_text=chunk,  # self-referential in fallback mode
                    )
                )
            else:
                logger.debug(
                    f"PdfLoader | skipped short chunk ({len(chunk)} chars "
                    f"< {settings.PDF_MIN_CHUNK_LENGTH})"
                )

            start += self.chunk_size - self.overlap
            chunk_idx += 1

        return result

    # ------------------------------------------------------------------
    # Extraction helpers (unchanged from original)
    # ------------------------------------------------------------------

    def _extract_tables(self, page) -> str:
        try:
            finder = page.find_tables()
            table_parts: list[str] = []

            for table in finder.tables:
                rows = table.extract()
                if len(rows) < 2:
                    continue
                md = self._rows_to_markdown(rows)
                if md:
                    table_parts.append(md)

            if not table_parts:
                return ""

            return "[TABLE]\n" + "\n\n".join(table_parts)
        except Exception as exc:
            logger.warning(f"Table extraction failed: {exc}")
            return ""

    def _rows_to_markdown(self, rows: list[list]) -> str:
        cleaned_rows: list[list[str]] = []
        for row in rows:
            cleaned = [str(cell or "").strip() for cell in row]
            if any(cell for cell in cleaned):
                cleaned_rows.append(cleaned)

        if not cleaned_rows:
            return ""

        def format_row(cells: list[str]) -> str:
            return "| " + " | ".join(cells) + " |"

        header = cleaned_rows[0]
        separator = "| " + " | ".join("---" for _ in header) + " |"

        lines = [format_row(header), separator]
        for row in cleaned_rows[1:]:
            lines.append(format_row(row))

        return "\n".join(lines)

    def _extract_images_ocr(self, page, doc) -> str:
        try:
            images = page.get_images(full=True)
            ocr_results: list[str] = []

            for img in images:
                xref = img[0]
                try:
                    image_data = doc.extract_image(xref)
                    pil_img = Image.open(io.BytesIO(image_data["image"]))
                    if pil_img.width < 100 or pil_img.height < 100:
                        continue
                    ocr_result = pytesseract.image_to_string(pil_img).strip()
                    if ocr_result:
                        ocr_results.append(ocr_result)
                except Exception as exc:
                    logger.warning(f"OCR failed for image xref={xref}: {exc}")

            if not ocr_results:
                return ""

            return "[IMAGE TEXT]\n" + "\n\n".join(ocr_results)
        except Exception as exc:
            logger.warning(f"Image OCR extraction failed (pytesseract may not be installed): {exc}")
            return ""

    def _handle_scanned_page(self, page) -> str:
        try:
            mat = fitz.Matrix(2, 2)
            pix = page.get_pixmap(matrix=mat)
            pil_img = Image.open(io.BytesIO(pix.tobytes("png")))
            result = pytesseract.image_to_string(pil_img).strip()
            return result
        except Exception as exc:
            logger.warning(f"Scanned page OCR failed: {exc}")
            return ""

from __future__ import annotations

import asyncio
import concurrent.futures
import re

import requests
from bs4 import BeautifulSoup
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy

from config.settings import settings
from src.domain.entities.chunk import RetrievedChunk
from src.domain.interfaces.services.i_web_scraper_service import IWebScraperService
from src.infrastructure.observability.app_logger import logger

# Minimum chars for a paragraph to be worth indexing
_MIN_PARA_CHARS = 120

# If >70% of lines in a paragraph are short (nav/menu items), discard it
_NAV_LINE_MAX = 40
_NAV_LINE_RATIO = 0.70


class WebScraper(IWebScraperService):

    def scrape(self, url: str) -> list[RetrievedChunk]:
        """
        Crawl the given URL and all linked pages under the same domain.
        Returns chunked RetrievedChunk list from all pages combined.
        """
        try:
            # Run in a separate thread to avoid "asyncio.run() cannot be called
            # from a running event loop" error when called from FastAPI context.
            def _run():
                import sys
                if sys.platform == "win32":
                    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
                return asyncio.run(self._deep_crawl(url))

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_run)
                chunks = future.result(timeout=120)
            if chunks:
                logger.info(f"WebScraper | deep crawl returned {len(chunks)} chunks from {url}")
                return chunks
        except Exception as e:
            logger.warning(f"WebScraper | crawl4ai failed: {e} — falling back to BeautifulSoup4")

        return self._bs4_scrape(url)

    async def _deep_crawl(self, url: str) -> list[RetrievedChunk]:
        """Use crawl4ai BFS deep crawl to scrape multiple pages under the same domain."""
        strategy = BFSDeepCrawlStrategy(
            max_depth=settings.WEB_CRAWL_MAX_DEPTH,
            max_pages=settings.WEB_CRAWL_MAX_PAGES,
            include_external=False,
        )
        config = CrawlerRunConfig(deep_crawl_strategy=strategy)

        all_chunks: list[RetrievedChunk] = []

        async with AsyncWebCrawler() as crawler:
            results = await crawler.arun(url=url, config=config)

        # crawl4ai returns a list for deep crawl, or a single result for single page
        if not isinstance(results, list):
            results = [results]

        logger.info(f"WebScraper | crawl4ai returned {len(results)} pages from {url}")

        for result in results:
            if not result.success:
                logger.warning(f"WebScraper | failed to crawl {getattr(result, 'url', '?')}: {result.error_message}")
                continue
            content = result.markdown or result.extracted_content or ""
            if not content.strip():
                continue
            page_url = getattr(result, "url", url)
            cleaned = self._clean_markdown(content)
            chunks = self._chunk_text(cleaned, source=page_url)
            all_chunks.extend(chunks)

        return all_chunks

    def _bs4_scrape(self, url: str) -> list[RetrievedChunk]:
        """BeautifulSoup4 fallback — scrapes a single page only."""
        try:
            response = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            if not text.strip():
                logger.warning(f"WebScraper | BS4 returned empty content for {url}")
                return []
            chunks = self._chunk_text(text, source=url)
            logger.info(f"WebScraper | BS4 scraped {len(chunks)} chunks from {url}")
            return chunks
        except Exception as e:
            logger.error(f"WebScraper | BS4 fallback failed for {url}: {e}")
            return []

    # ------------------------------------------------------------------
    # Markdown cleaning
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_markdown(text: str) -> str:
        """Strip markdown formatting artifacts so embeddings operate on clean prose."""
        # Remove image tags entirely — alt text is useless for retrieval
        text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
        # Replace hyperlinks with their anchor text only
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
        # Strip heading markers but keep the heading text
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        # Strip bold / italic markers
        text = re.sub(r'\*{1,3}([^*\n]+)\*{1,3}', r'\1', text)
        # Strip inline code backticks
        text = re.sub(r'`([^`\n]+)`', r'\1', text)
        # Collapse 3+ consecutive blank lines → two
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    # ------------------------------------------------------------------
    # Paragraph-aware chunking
    # ------------------------------------------------------------------

    def _chunk_text(self, text: str, source: str) -> list[RetrievedChunk]:
        """
        Paragraph-aware chunking.

        1. Split on blank lines to get natural paragraphs.
        2. Drop paragraphs that are too short or look like navigation menus.
        3. Merge consecutive paragraphs until the target chunk size is reached,
           then start a new chunk (with one paragraph of overlap for context).
        4. Oversized single paragraphs are split with character overlap as a
           last resort.
        """
        chunk_size = settings.PDF_CHUNK_SIZE
        overlap = settings.PDF_CHUNK_OVERLAP
        min_length = settings.PDF_MIN_CHUNK_LENGTH

        # Split into paragraphs and filter noise
        paragraphs = [p.strip() for p in re.split(r'\n{2,}', text)]
        paragraphs = [
            p for p in paragraphs
            if len(p) >= _MIN_PARA_CHARS and not self._is_nav_noise(p)
        ]

        chunks: list[RetrievedChunk] = []
        current_parts: list[str] = []
        current_len = 0

        for para in paragraphs:
            # If a single paragraph is larger than chunk_size, split it first
            if len(para) > chunk_size:
                # Flush current buffer first
                if current_parts:
                    chunk_text = "\n\n".join(current_parts)
                    if len(chunk_text) >= min_length:
                        chunks.append(RetrievedChunk(
                            text=chunk_text, source_pdf=source,
                            page_number=0, relevance_score=0.0,
                        ))
                    current_parts = []
                    current_len = 0
                # Character-split the oversized paragraph with overlap
                start = 0
                while start < len(para):
                    piece = para[start: start + chunk_size]
                    if len(piece) >= min_length:
                        chunks.append(RetrievedChunk(
                            text=piece, source_pdf=source,
                            page_number=0, relevance_score=0.0,
                        ))
                    start += chunk_size - overlap
                continue

            # Would adding this paragraph exceed the chunk size?
            addition = len(para) + (2 if current_parts else 0)
            if current_parts and current_len + addition > chunk_size:
                # Emit current chunk
                chunk_text = "\n\n".join(current_parts)
                if len(chunk_text) >= min_length:
                    chunks.append(RetrievedChunk(
                        text=chunk_text, source_pdf=source,
                        page_number=0, relevance_score=0.0,
                    ))
                # Keep last paragraph as overlap context for next chunk
                current_parts = [current_parts[-1]]
                current_len = len(current_parts[0])

            current_parts.append(para)
            current_len += len(para) + 2

        # Flush remaining
        if current_parts:
            chunk_text = "\n\n".join(current_parts)
            if len(chunk_text) >= min_length:
                chunks.append(RetrievedChunk(
                    text=chunk_text, source_pdf=source,
                    page_number=0, relevance_score=0.0,
                ))

        return chunks

    @staticmethod
    def _is_nav_noise(text: str) -> bool:
        """
        Return True if the paragraph looks like a navigation/menu block.
        Heuristic: most lines are very short (single words or icon labels).
        """
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) < 4:
            return False
        short = sum(1 for ln in lines if len(ln) <= _NAV_LINE_MAX)
        return (short / len(lines)) >= _NAV_LINE_RATIO

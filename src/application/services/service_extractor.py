from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from src.domain.entities.chunk import RetrievedChunk
from src.domain.interfaces.services.i_llm_service import ILLMService
from src.infrastructure.observability.app_logger import logger

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a structured data extraction assistant. "
    "Extract service or product information from webpage content. "
    "Return only valid JSON with no extra commentary."
)

_USER_TEMPLATE = """\
Analyze the webpage content below and extract service/product information.
Return ONLY a valid JSON object — no markdown fences, no explanation.

{{
  "service_name": "string or null",
  "provider_name": "string or null",
  "category": "string or null",
  "pricing_model": "subscription|usage_based|project_based|freemium|one_time|custom|contact_us or null",
  "has_free_tier": true/false/null,
  "price_range_min": monthly_usd_number_or_null,
  "price_range_max": monthly_usd_number_or_null,
  "pricing_tiers": [
    {{"tier_name": "string", "price": "string", "billing": "string", "features": ["string"]}}
  ],
  "target_audience": "string or null",
  "key_use_cases": ["string"],
  "sections": {{
    "description": "2-3 sentence factual summary of what this page/resource covers and who it is for — describe the ACTUAL content type (e.g. SaaS product, educational resource, documentation, API, marketplace, etc.). Base this strictly on the content provided, not on what a typical product page looks like. Do not use generic business-speak.",
    "features": "comma-separated key features, or null",
    "pricing": "human-readable pricing summary, or null",
    "faq": "FAQ content, or null",
    "use_cases": "use case descriptions, or null"
  }}
}}

Source URL: {url}

Webpage content:
{content}"""

# Qdrant payload keys that are NOT service metadata — excluded when restoring metadata from payload
CORE_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {"text", "source_pdf", "page_number", "file_hash", "parent_chunk_id", "parent_text"}
)

# Max characters of raw text sent to the LLM (keeps token cost predictable)
_MAX_CONTENT_CHARS = 12_0000

# Section order for chunk generation
_SECTION_ORDER = ("description", "features", "pricing", "faq", "use_cases")


# ---------------------------------------------------------------------------
# ServiceRecord
# ---------------------------------------------------------------------------


@dataclass
class ServiceRecord:
    service_name: Optional[str] = None
    provider_name: Optional[str] = None
    category: Optional[str] = None
    pricing_model: Optional[str] = None
    has_free_tier: Optional[bool] = None
    price_range_min: Optional[float] = None
    price_range_max: Optional[float] = None
    pricing_tiers_json: str = "[]"
    target_audience: Optional[str] = None
    key_use_cases: list[str] = field(default_factory=list)
    sections: dict[str, Optional[str]] = field(default_factory=dict)

    def to_metadata(self) -> dict:
        """Return a flat dict of non-null fields for Qdrant payload storage."""
        raw = {
            "service_name": self.service_name,
            "provider_name": self.provider_name,
            "category": self.category,
            "pricing_model": self.pricing_model,
            "has_free_tier": self.has_free_tier,
            "price_range_min": self.price_range_min,
            "price_range_max": self.price_range_max,
            "pricing_tiers_json": self.pricing_tiers_json if self.pricing_tiers_json != "[]" else None,
            "target_audience": self.target_audience,
            "key_use_cases": ", ".join(self.key_use_cases) if self.key_use_cases else None,
        }
        return {k: v for k, v in raw.items() if v is not None}


# ---------------------------------------------------------------------------
# ServiceExtractor
# ---------------------------------------------------------------------------


class ServiceExtractor:
    """
    Use an LLM to extract structured service/product info from any scraped webpage.

    Works regardless of URL structure — the LLM reads whatever the scraper returns
    and normalises it into a ServiceRecord with typed section chunks.
    """

    def __init__(self, llm_service: ILLMService) -> None:
        self._llm = llm_service

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, url: str, raw_text: str) -> ServiceRecord:
        """
        Extract a ServiceRecord from raw page text.
        Always returns a ServiceRecord — falls back to an empty one on failure.
        """
        content = raw_text[:_MAX_CONTENT_CHARS]
        user_message = _USER_TEMPLATE.format(url=url, content=content)

        try:
            response = self._llm.complete(
                system_prompt=_SYSTEM_PROMPT,
                user_message=user_message,
                metadata={"node": "service_extractor"},
            )
            record = self._parse(response)
            logger.info(
                f"ServiceExtractor | url={url} | service='{record.service_name}' "
                f"category='{record.category}' pricing_model='{record.pricing_model}'"
            )
            return record
        except Exception as exc:
            logger.warning(f"ServiceExtractor | extraction failed for {url}: {exc}")
            return ServiceRecord()

    def build_section_chunks(
        self,
        record: ServiceRecord,
        source_url: str,
        base_metadata: dict,
    ) -> list[RetrievedChunk]:
        """
        Build one RetrievedChunk per non-empty section from the ServiceRecord.

        Each chunk gets chunk_type in its metadata so retrieval can filter by
        section (e.g. only search pricing chunks when the user asks about price).
        Returns an empty list if no sections have content (caller falls back to
        raw character-split chunks).
        """
        chunks: list[RetrievedChunk] = []

        for section_type in _SECTION_ORDER:
            content = (record.sections or {}).get(section_type)
            if not content or not content.strip():
                continue

            embed_text = _build_embed_text(record, section_type, content)
            chunks.append(
                RetrievedChunk(
                    text=embed_text,
                    source_pdf=source_url,
                    page_number=0,
                    metadata={**base_metadata, "chunk_type": section_type},
                )
            )

        return chunks

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse(self, response: str) -> ServiceRecord:
        # Strip markdown fences the LLM may still emit despite instructions
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip(), flags=re.MULTILINE)
        data = json.loads(cleaned)

        tiers = data.get("pricing_tiers") or []
        tiers_json = json.dumps(tiers) if tiers else "[]"

        return ServiceRecord(
            service_name=data.get("service_name"),
            provider_name=data.get("provider_name"),
            category=data.get("category"),
            pricing_model=data.get("pricing_model"),
            has_free_tier=data.get("has_free_tier"),
            price_range_min=_to_float(data.get("price_range_min")),
            price_range_max=_to_float(data.get("price_range_max")),
            pricing_tiers_json=tiers_json,
            target_audience=data.get("target_audience"),
            key_use_cases=data.get("key_use_cases") or [],
            sections=data.get("sections") or {},
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _to_float(value: object) -> Optional[float]:
    try:
        return float(value) if value is not None else None  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _build_embed_text(record: ServiceRecord, section_type: str, content: str) -> str:
    """
    Prefix section content with service identity so the embedding is anchored
    to the specific service rather than drifting toward generic category matches.
    """
    parts: list[str] = []
    if record.service_name:
        parts.append(record.service_name)
    if record.provider_name and record.provider_name != record.service_name:
        parts.append(f"by {record.provider_name}")
    if record.category:
        parts.append(f"({record.category})")

    prefix = " ".join(parts)
    label = section_type.replace("_", " ").title()

    if prefix:
        return f"{prefix} — {label}:\n{content}"
    return f"{label}:\n{content}"

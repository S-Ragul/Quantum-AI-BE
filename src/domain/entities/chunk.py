from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RetrievedChunk:
    text: str
    source_pdf: str
    page_number: int
    relevance_score: float = field(default=0.0)
    parent_chunk_id: str = field(default="")
    parent_text: str = field(default="")
    metadata: dict = field(default_factory=dict)

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


@dataclass
class Document:
    filename: str
    file_hash: str
    minio_path: str
    chunk_count: int
    id: str = field(default_factory=lambda: str(uuid4()))
    uploaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    summary: str = ""   # one-sentence description generated at ingest time

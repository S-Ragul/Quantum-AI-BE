from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


@dataclass
class Lead:
    name: str
    session_id: str
    # At least one of email / phone must be non-empty.
    # Invariant enforced in CollectLeadUseCase, not here (entity stays a pure data holder).
    email: str = field(default="")
    phone: str = field(default="")
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GuardrailResult:
    is_safe: bool
    reason: str = field(default="")
    category: str = field(default="")

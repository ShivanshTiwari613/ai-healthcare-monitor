from __future__ import annotations

from enum import Enum


class RiskLevel(str, Enum):
    NORMAL = "normal"
    WATCH = "watch"
    CRITICAL = "critical"

    @classmethod
    def parse(cls, value: str) -> "RiskLevel":
        return cls(value.lower())

    @property
    def is_alert(self) -> bool:
        return self in (RiskLevel.WATCH, RiskLevel.CRITICAL)

    @property
    def severity(self) -> int:
        return {RiskLevel.NORMAL: 0, RiskLevel.WATCH: 1, RiskLevel.CRITICAL: 2}[self]

"""Numbers from the expense policy, loaded from data/policy/limits.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from ..config import DATA_DIR


@dataclass(frozen=True)
class Limit:
    per: str  # person | night | claim
    amount_pkr: Decimal


@dataclass(frozen=True)
class PolicyConfig:
    fx_to_pkr: dict[str, Decimal]
    receipt_required_above_pkr: Decimal
    late_after_days: int
    limits: dict[str, Limit]
    high_severity_ratio: Decimal

    @classmethod
    def load(cls, path: Path | None = None) -> PolicyConfig:
        path = path or DATA_DIR / "policy" / "limits.json"
        raw = json.loads(Path(path).read_text())
        return cls(
            fx_to_pkr={k: Decimal(str(v)) for k, v in raw["fx_to_pkr"].items()},
            receipt_required_above_pkr=Decimal(str(raw["receipt_required_above_pkr"])),
            late_after_days=int(raw["late_after_days"]),
            limits={
                cat: Limit(per=v["per"], amount_pkr=Decimal(str(v["amount"])))
                for cat, v in raw["limits_pkr"].items()
            },
            high_severity_ratio=Decimal(str(raw["high_severity_ratio"])),
        )

    def to_pkr(self, amount: Decimal, currency: str) -> Decimal:
        rate = self.fx_to_pkr[currency]
        return (amount * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

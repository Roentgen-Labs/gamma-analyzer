"""Result containers shared by the profile and depth-dose analyses."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Value:
    """One reported parameter."""

    key: str
    label: str
    value: float | None
    unit: str  # "mm", "%", "%/mm", "cm" or "" (ratio)
    group: str = ""  # protocol family the definition comes from, e.g. "AERB FFF", "IEC 60976", "NCS-33"
    note: str = ""  # how it was computed, when not obvious

    def formatted(self, digits: int | None = None) -> str:
        if self.value is None:
            return "n/a"
        if digits is None:
            digits = {"mm": 2, "%": 2, "%/mm": 2, "cm": 3, "": 3}.get(self.unit, 3)
        return f"{self.value:.{digits}f}"


class Values(dict):
    """Ordered ``key -> Value`` mapping with convenience accessors."""

    def add(self, key: str, label: str, value: float | None, unit: str, group: str = "", note: str = "") -> None:
        if value is not None:
            value = float(value)
        self[key] = Value(key=key, label=label, value=value, unit=unit, group=group, note=note)

    def number(self, key: str) -> float | None:
        v = self.get(key)
        return None if v is None else v.value

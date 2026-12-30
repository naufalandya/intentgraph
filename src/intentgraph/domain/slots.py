from __future__ import annotations

import re
from typing import Protocol

# Built-in bilingual operational slot patterns (IDs require >= 1 digit to avoid false word matches)
DEFAULT_SLOT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "order_id",
        re.compile(
            r"(?:#|(?:order|pesanan)\s*(?:id|no\.?|nomor)?\s*[:#]?\s*|resi\s*(?:jne|jnt|sicepat|anteraja|pos)?\s*[:#]?\s*|booking\s*(?:code|kode)?\s*[:#]?\s*|no\.?\s+)((?=[A-Z0-9-]*\d)[A-Z0-9-]{4,14})\b",
            re.IGNORECASE,
        ),
    ),
    ("email", re.compile(r"\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b")),
    ("phone", re.compile(r"\b((?:\+62|62|08)[0-9\-]{8,14})\b")),
    ("size", re.compile(r"\b(?:ukuran|size)\s*(XXXL|XXL|XL|XS|S|M|L|\d{2})\b", re.IGNORECASE)),
    ("party_size", re.compile(r"\b(\d{1,2})\s*(?:orang|org|pax|guests?|people|kursi|meja)\b", re.IGNORECASE)),
    ("amount", re.compile(r"\b((?:Rp\.?\s*[\d.,]+(?:\s*(?:rb|ribu|jt|juta))?)|(?:\$\s*[\d.,]+))\b", re.IGNORECASE)),
    (
        "date_ref",
        re.compile(
            r"\b(hari\s+ini|besok|lusa|minggu\s+depan|senin|selasa|rabu|kamis|jumat|sabtu|minggu|today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "city",
        re.compile(
            r"\b(?:ke|di|from|to|in)\s+(Jakarta|Bandung|Surabaya|Semarang|Yogyakarta|Jogja|Medan|Bali|Denpasar|Makassar|Bekasi|Tangerang|Depok|Bogor|Malang|Singapore|Tokyo|Boston|New\s+York|London|Paris)\b",
            re.IGNORECASE,
        ),
    ),
)


class SlotExtractor(Protocol):
    """Pluggable slot / entity extraction port (supports regex, GLiNER ONNX, spaCy, or custom NER)."""

    def extract(self, text: str) -> dict[str, str]: ...


class RegexSlotExtractor:
    """Zero-dependency deterministic bilingual slot extractor with extensible custom patterns."""

    def __init__(self, *, extra_patterns: dict[str, str | re.Pattern[str]] | None = None) -> None:
        patterns: list[tuple[str, re.Pattern[str]]] = list(DEFAULT_SLOT_PATTERNS)
        if extra_patterns:
            for name, pat in extra_patterns.items():
                compiled = pat if isinstance(pat, re.Pattern) else re.compile(pat, re.IGNORECASE)
                patterns.append((name, compiled))
        self.patterns: tuple[tuple[str, re.Pattern[str]], ...] = tuple(patterns)

    def extract(self, text: str) -> dict[str, str]:
        slots: dict[str, str] = {}
        for name, pat in self.patterns:
            m = pat.search(text)
            if m:
                slots[name] = m.group(1).strip() if m.lastindex else m.group(0).strip()
        return slots


class CompositeSlotExtractor:
    """Chains multiple SlotExtractors in order (later extractors enrich or override earlier ones)."""

    def __init__(self, extractors: list[SlotExtractor]) -> None:
        self.extractors = list(extractors)

    def extract(self, text: str) -> dict[str, str]:
        merged: dict[str, str] = {}
        for ext in self.extractors:
            found = ext.extract(text)
            if found:
                merged.update(found)
        return merged


_DEFAULT_EXTRACTOR = RegexSlotExtractor()


def extract_slots(text: str) -> dict[str, str]:
    """Convenience helper using the default deterministic bilingual RegexSlotExtractor."""
    return _DEFAULT_EXTRACTOR.extract(text)

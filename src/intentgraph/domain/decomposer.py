from __future__ import annotations

import re

from intentgraph.domain.models import ClauseSpan, DiscourseRelation

# Strip invisible Unicode zero-width / BiDi / control characters for adversarial hygiene
_INVISIBLE_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")

# Pure connector-only orphan fragments (never emit as standalone clauses)
_ORPHAN_CONNECTOR_RE = re.compile(
    r"^(?:and\s+then|and\s+also|and|then|also|plus|next|finally|lalu|terus|trus|kemudian|dan|sama|sekalian|abis\s+itu|setelah\s+itu|oh\s+ya|btw|kalau|jika|if)[\s,]*$",
    re.IGNORECASE,
)

# Numbered/bulleted list prefix (e.g. "1. cek saldo", "2) ganti pin", "- cek promo")
_LIST_SPLIT_RE = re.compile(r"(?:^|\n)\s*(?:\d+[\.\)]\s+|[-*•]\s+)")

# Protect decimals (e.g. 16.5, 24.04) and abbreviations (e.g. Rp. 50.000, Dr., No.) from sentence splitting
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?<!No)(?<!no)(?<!Dr)(?<!dr)(?<!Rp)(?<!rp)[\.\!\?\;\n]+(?:\s+|$)")

# Ordered from most specific multi-word discourse markers to single-word connectors
_CLAUSE_BOUNDARY_RE = re.compile(
    r"""
    (?P<cancel>
        (?:,\s*)?\b(?:eh\s+gak\s+jadi|eh\s+ga\s+jadi|eh\s+nggak\s+jadi|gak\s+jadi|ga\s+jadi|nggak\s+jadi|ga\s+usah|gak\s+usah|skip\s+aja|batalin\s+aja|batalin|batalkan|cancel\s+aja|actually\s+cancel|never\s*mind|forget\s+about|skip\s+the)\b
    )
    |(?P<prioritize>
        (?:,\s*)?\b(?:yang\s+paling\s+penting|paling\s+penting|paling\s+urgent|prioritasin|prioritaskan|most\s+importantly|top\s+priority)\b
    )
    |(?P<conditional>
        (?:,\s*)?(?:(?:and\s+then|lalu|terus|trus|then)\s+)?\b(?:kalau\s+emang|kalau\s+memang|kalo\s+emang|kalau|kalo|jika|apabila|(?<!check\s)(?<!see\s)(?<!know\s)(?<!ask\s)(?<!wonder\s)if)\b
    )
    |(?P<sequential>
        (?:,\s*)?\b(?:setelah\s+itu|abis\s+itu|habis\s+itu|sesudah\s+itu|baru\s+kemudian|and\s+then|after\s+that|lalu|kemudian|then|next|finally|(?<!naik\s)(?<!turun\s)(?<!jalan\s)(?<!muter\s)(?<!error\s)(?<!loading\s)(?<!macet\s)(?<!hujan\s)(?<!rusak\s)(?:terus|trus))\b
    )
    |(?P<parallel>
        ,\s*\bsama\b
        |(?:,\s*)?\b(?:oh\s+ya|oh\s+iya|oia|satu\s+lagi|selain\s+itu|dan\s+juga|sama\s+mau|sama\s+tolong|sama\s+cek|sama\s+ganti|sama\s+tanya|sama\s+cari|sama\s+ubah|sama\s+hapus|sekalian|btw|by\s+the\s+way|and\s+also|as\s+well\s+as|also|plus)\b
        |,\s*(?:and\s+)?(?=(?:list|show|play|find|book|add|rate|get|check|give|tell|search|what|how|where|when|can|could|please|tolong|cek|mau|minta|ganti|ubah|hapus|batal|pesan|booking|tanya|kirim|ajuin|ajukan|blokir|transfer|cari)\b)
        |\s+and\s+(?=(?:list|show|play|find|book|add|rate|get|check|give|tell|search|what\s+is|what's|how\s+many|how\s+much|can\s+you|please|i\s+want|i\s+need|i'd\s+like)\b)
        |\s+dan\s+(?=(?:tolong|cek|mau|minta|ganti|ubah|hapus|batal|pesan|booking|tanya|kirim|ajuin|ajukan|blokir|transfer|cari|berapa|dimana|kapan|apakah)\b)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Inside a conditional sentence ("kalau barangnya hilang, sekalian ajuin refund"), split condition from action
_COND_ACTION_SPLIT_RE = re.compile(
    r"(?:,\s*(?:maka|sekalian|tolong|langsung|baru|then)?\s*|\s+(?:maka|sekalian|langsung|baru|then)\s+)",
    re.IGNORECASE,
)

_ORDINAL_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(?:pertama|first|firstly|1st)\b", re.IGNORECASE), 1),
    (re.compile(r"\b(?:kedua|second|secondly|2nd)\b", re.IGNORECASE), 2),
    (re.compile(r"\b(?:ketiga|third|thirdly|3rd)\b", re.IGNORECASE), 3),
    (re.compile(r"\b(?:keempat|fourth|4th)\b", re.IGNORECASE), 4),
    (re.compile(r"\b(?:kelima|fifth|5th)\b", re.IGNORECASE), 5),
    (re.compile(r"\b(?:terakhir|finally|lastly)\b", re.IGNORECASE), 99),
)

_URGENT_SUFFIX_RE = re.compile(r"\b(?:dulu\s+ya|duluan|sekarang\s+juga|segera|asap|right\s+now|first)\b", re.IGNORECASE)

# Lightweight deterministic bilingual slot extractors (IDs must contain at least one digit!)
_SLOT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("order_id", re.compile(r"(?:#|(?:order|pesanan)\s*(?:id|no\.?|nomor)?\s*[:#]?\s*|resi\s*(?:jne|jnt|sicepat|anteraja|pos)?\s*[:#]?\s*|booking\s*(?:code|kode)?\s*[:#]?\s*|no\.?\s+)((?=[A-Z0-9-]*\d)[A-Z0-9-]{4,14})\b", re.IGNORECASE)),
    ("email", re.compile(r"\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b")),
    ("phone", re.compile(r"\b((?:\+62|62|08)[0-9\-]{8,14})\b")),
    ("size", re.compile(r"\b(?:ukuran|size)\s*(XXXL|XXL|XL|XS|S|M|L|\d{2})\b", re.IGNORECASE)),
    ("party_size", re.compile(r"\b(\d{1,2})\s*(?:orang|org|pax|guests?|people|kursi|meja)\b", re.IGNORECASE)),
    ("amount", re.compile(r"\b((?:Rp\.?\s*[\d.,]+(?:\s*(?:rb|ribu|jt|juta))?)|(?:\$\s*[\d.,]+))\b", re.IGNORECASE)),
    ("date_ref", re.compile(r"\b(hari\s+ini|besok|lusa|minggu\s+depan|senin|selasa|rabu|kamis|jumat|sabtu|minggu|today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?)\b", re.IGNORECASE)),
    ("city", re.compile(r"\b(?:ke|di|from|to|in)\s+(Jakarta|Bandung|Surabaya|Semarang|Yogyakarta|Jogja|Medan|Bali|Denpasar|Makassar|Bekasi|Tangerang|Depok|Bogor|Malang|Singapore|Tokyo|Boston|New\s+York|London|Paris)\b", re.IGNORECASE)),
)


def extract_slots(text: str) -> dict[str, str]:
    """Deterministically extract common operational slots (order/tracking IDs, sizes, dates, cities, etc.)."""
    slots: dict[str, str] = {}
    for name, pat in _SLOT_PATTERNS:
        m = pat.search(text)
        if m:
            slots[name] = m.group(1).strip()
    return slots


def _detect_explicit_rank(text: str) -> int | None:
    for pat, rank in _ORDINAL_PATTERNS:
        if pat.search(text):
            return rank
    return None


def _clean_clause(text: str) -> str:
    return re.sub(r"^[\s,;:.\-–—]+|[\s,;:\-–—]+$", "", text).strip()


def _split_sentence_on_discourse(sentence: str, base_offset: int) -> list[tuple[str, int, int, DiscourseRelation, str | None, str | None]]:
    """Split one sentence into atomic discourse-linked fragments while preserving relations."""
    matches = list(_CLAUSE_BOUNDARY_RE.finditer(sentence))
    if not matches:
        clean = _clean_clause(sentence)
        return [(clean, base_offset, base_offset + len(sentence), DiscourseRelation.ROOT, None, None)] if clean else []

    raw_pieces: list[tuple[str, int, int, DiscourseRelation, str | None]] = []
    cursor = 0
    current_rel = DiscourseRelation.ROOT
    current_marker: str | None = None

    for m in matches:
        before = sentence[cursor : m.start()]
        # Avoid splitting tiny 1-word prefixes unless it's a control/conditional marker at start of sentence
        if len(before.split()) >= 2:
            raw_pieces.append((before, base_offset + cursor, base_offset + m.start(), current_rel, current_marker))
            cursor = m.start()
        elif cursor == 0 and not before.strip():
            cursor = m.start()
        else:
            # Too short to stand alone — keep attached unless it's a strong discourse pivot
            if m.lastgroup not in {"cancel", "prioritize", "conditional"}:
                continue
            if before.strip():
                raw_pieces.append((before, base_offset + cursor, base_offset + m.start(), current_rel, current_marker))
                cursor = m.start()

        grp = m.lastgroup
        marker_txt = m.group(0).strip(" ,")
        if grp == "cancel":
            current_rel = DiscourseRelation.CONTROL_CANCEL
        elif grp == "prioritize":
            current_rel = DiscourseRelation.CONTROL_PRIORITIZE
        elif grp == "conditional":
            current_rel = DiscourseRelation.CONDITIONAL
        elif grp == "sequential":
            current_rel = DiscourseRelation.SEQUENTIAL
        else:
            current_rel = DiscourseRelation.PARALLEL
        current_marker = marker_txt

    tail = sentence[cursor:]
    if tail.strip():
        raw_pieces.append((tail, base_offset + cursor, base_offset + len(sentence), current_rel, current_marker))

    # Merge adjacent conditional-antecedent + action pair (e.g. "kalau emang hilang" + "sekalian ajuin refund")
    merged_pieces: list[tuple[str, int, int, DiscourseRelation, str | None, str | None]] = []
    idx = 0
    while idx < len(raw_pieces):
        txt, s_off, e_off, rel, marker = raw_pieces[idx]
        clean = _clean_clause(txt)
        if not clean:
            idx += 1
            continue
        if rel == DiscourseRelation.CONDITIONAL:
            parts = _COND_ACTION_SPLIT_RE.split(clean, maxsplit=1)
            if len(parts) == 2 and len(parts[0].split()) >= 2 and len(parts[1].split()) >= 2:
                merged_pieces.append((_clean_clause(parts[1]), s_off, e_off, DiscourseRelation.CONDITIONAL, marker, _clean_clause(parts[0])))
                idx += 1
                continue
            # Only merge conditional antecedent with an explicit consequence marker (sekalian/baru/maka/then/langsung),
            # NOT an unrelated parallel intent starting with "sama", "oh ya", "btw", "selain itu", "abis itu".
            _CONSEQUENCE_MARKERS = {"sekalian", "maka", "baru", "then", "langsung"}
            if (
                idx + 1 < len(raw_pieces)
                and raw_pieces[idx + 1][4]
                and raw_pieces[idx + 1][4].lower().strip() in _CONSEQUENCE_MARKERS
            ):
                next_txt, _, next_e, _, next_marker = raw_pieces[idx + 1]
                act_clean = _clean_clause(next_txt)
                if next_marker:
                    stripped_act = re.sub(r"^(?:,\s*)?" + re.escape(next_marker) + r"\b[\s,]*", "", act_clean, count=1, flags=re.IGNORECASE).strip()
                    if len(stripped_act.split()) >= 2:
                        act_clean = stripped_act
                merged_pieces.append((act_clean, s_off, next_e, DiscourseRelation.CONDITIONAL, marker, clean))
                idx += 2
                continue
        # Strip leading pure connector words for cleaner embedding match (keep cancel/prioritize words for detection)
        if rel in {DiscourseRelation.PARALLEL, DiscourseRelation.SEQUENTIAL} and marker:
            stripped = re.sub(r"^(?:,\s*)?" + re.escape(marker) + r"\b[\s,]*", "", clean, count=1, flags=re.IGNORECASE).strip()
            if len(stripped.split()) >= 2:
                clean = stripped
        merged_pieces.append((clean, s_off, e_off, rel, marker, None))
        idx += 1

    return merged_pieces


class DiscourseClauseDecomposer:
    """Bilingual (Bahasa Indonesia + English) Discourse-Aware Atomic Clause Decomposer.

    Splits messy 1..32 intent messages into atomic `ClauseSpan` units while preserving
    explicit sequential, conditional, parallel, cancellation, and prioritization relations.
    Enforces input length and clause-count bounds against adversarial/DoS payloads.
    """

    def __init__(self, *, max_text_chars: int = 8192, max_clauses: int = 32) -> None:
        self.max_text_chars = max_text_chars
        self.max_clauses = max_clauses

    def decompose(self, text: str) -> list[ClauseSpan]:
        if not text or not text.strip():
            return []
        text = _INVISIBLE_CTRL_RE.sub("", text)[: self.max_text_chars]
        if not text.strip():
            return []

        # Step 1: Check if text uses numbered/bulleted multi-line items
        list_blocks: list[tuple[str, int, int | None]] = []
        if re.search(r"(?:^|\n)\s*(?:\d+[\.\)]|[-*•])\s+", text):
            raw_items = [x.strip() for x in _LIST_SPLIT_RE.split(text) if x.strip()]
            offset = 0
            for idx, item in enumerate(raw_items, start=1):
                pos = text.find(item, offset)
                start = pos if pos >= 0 else offset
                list_blocks.append((item, start, idx))
                offset = start + len(item)
        else:
            # Step 2: Split on sentence boundaries while tracking character offsets
            cursor = 0
            for m in _SENTENCE_SPLIT_RE.finditer(text):
                seg = text[cursor : m.start()].strip()
                if seg:
                    list_blocks.append((seg, cursor, None))
                cursor = m.end()
            rem = text[cursor:].strip()
            if rem:
                list_blocks.append((rem, cursor, None))

        spans: list[ClauseSpan] = []
        span_counter = 0
        for sent_idx, (sent, base_off, list_rank) in enumerate(list_blocks):
            pieces = _split_sentence_on_discourse(sent, base_off)
            for p_idx, (ctext, s_off, e_off, rel, marker, cond_txt) in enumerate(pieces):
                if len(ctext) < 2 or _ORPHAN_CONNECTOR_RE.match(ctext):
                    continue
                if len(spans) >= self.max_clauses:
                    return spans
                # Sentence 2+ without explicit marker defaults to PARALLEL unless prior was ROOT
                effective_rel = rel
                if sent_idx > 0 and p_idx == 0 and rel == DiscourseRelation.ROOT:
                    effective_rel = DiscourseRelation.PARALLEL
                explicit_rank = list_rank if list_rank is not None else _detect_explicit_rank(ctext)
                if effective_rel == DiscourseRelation.CONTROL_PRIORITIZE or (
                    _URGENT_SUFFIX_RE.search(ctext) and explicit_rank is None and effective_rel != DiscourseRelation.CONTROL_CANCEL
                ):
                    if effective_rel == DiscourseRelation.CONTROL_PRIORITIZE:
                        explicit_rank = 0
                spans.append(
                    ClauseSpan(
                        span_id=span_counter,
                        text=ctext,
                        start_char=s_off,
                        end_char=e_off,
                        relation=effective_rel,
                        marker=marker,
                        condition_text=cond_txt,
                        explicit_priority_rank=explicit_rank,
                        extracted_slots=extract_slots(ctext),
                    )
                )
                span_counter += 1

        return spans

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import io
import re
import tempfile

import pymupdf
from fontTools.ttLib import TTFont

CHAPTER_RE = re.compile(
    r"^\s*(?:chapter|chapitre)\s+"
    r"([0-9]+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty)\b",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[A-Za-z']{2,}")
COMMON_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "have", "was", "were",
    "are", "his", "her", "she", "him", "they", "you", "not", "but", "all",
    "can", "had", "has", "their", "what", "when", "where", "who", "will",
    "about", "into", "over", "after", "before", "software", "engineer",
    "experience", "development", "university", "chapter", "page",
}


@dataclass
class PageText:
    page_number: int
    text: str
    chapter: str | None


def readability_score(text: str) -> float:
    words = WORD_RE.findall(text.lower())
    if not words:
        return 0.0
    hits = sum(1 for word in words if word in COMMON_WORDS)
    return hits / len(words)


def looks_garbled(text: str) -> bool:
    if len(text.strip()) < 40:
        return False
    return readability_score(text) < 0.08


def _gid_to_unicode(font_bytes: bytes) -> dict[int, int]:
    font = TTFont(io.BytesIO(font_bytes))
    cmap = font.getBestCmap() or {}
    if not cmap:
        return {}
    name_to_gid = {name: index for index, name in enumerate(font.getGlyphOrder())}
    mapping: dict[int, int] = {}
    for codepoint, glyph_name in cmap.items():
        gid = name_to_gid.get(glyph_name)
        if gid is None:
            continue
        previous = mapping.get(gid)
        if previous is None or (codepoint < 128 <= previous):
            mapping[gid] = codepoint
    return mapping


def _utf16_hex(codepoint: int) -> str:
    if codepoint <= 0xFFFF:
        return f"{codepoint:04X}"
    codepoint -= 0x10000
    high = 0xD800 + (codepoint >> 10)
    low = 0xDC00 + (codepoint & 0x3FF)
    return f"{high:04X}{low:04X}"


def _build_tounicode_cmap(mapping: dict[int, int], two_byte: bool) -> bytes:
    width = 4 if two_byte else 2
    lines = [
        "/CIDInit /ProcSet findresource begin",
        "12 dict begin",
        "begincmap",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
        "/CMapName /Adobe-Identity-UCS def",
        "/CMapType 2 def",
        "1 begincodespacerange",
        f"<{'0' * width}><{'F' * width}>",
        "endcodespacerange",
        f"{len(mapping)} beginbfchar",
    ]
    for gid, codepoint in sorted(mapping.items()):
        lines.append(f"<{gid:0{width}X}><{_utf16_hex(codepoint)}>")
    lines.extend(
        [
            "endbfchar",
            "endcmap",
            "CMapName currentdict /CMap defineresource pop",
            "end",
            "end",
        ]
    )
    return ("\n".join(lines) + "\n").encode("ascii")


def _tounicode_xref(doc: pymupdf.Document, font_xref: int) -> int | None:
    match = re.search(r"/ToUnicode\s+(\d+)\s+0\s+R", doc.xref_object(font_xref))
    return int(match.group(1)) if match else None


def repair_font_maps(doc: pymupdf.Document) -> bool:
    repaired = False
    seen: set[int] = set()
    for page in doc:
        for item in page.get_fonts(full=True):
            font_xref, _ext, subtype, _base, _name, encoding, *_rest = item
            if font_xref in seen:
                continue
            seen.add(font_xref)
            try:
                font_bytes = doc.extract_font(font_xref)[3]
            except Exception:
                continue
            if not font_bytes:
                continue
            try:
                mapping = _gid_to_unicode(font_bytes)
            except Exception:
                continue
            if not mapping:
                continue

            cmap = _build_tounicode_cmap(
                mapping,
                two_byte=(subtype == "Type0" or encoding == "Identity-H"),
            )
            tounicode_xref = _tounicode_xref(doc, font_xref)
            if tounicode_xref is None:
                tounicode_xref = doc.get_new_xref()
                doc.update_object(tounicode_xref, "<<>>")
                doc.xref_set_key(font_xref, "ToUnicode", f"{tounicode_xref} 0 R")
            doc.update_stream(tounicode_xref, cmap)
            repaired = True
    return repaired


def _page_texts(doc: pymupdf.Document) -> list[str]:
    return [(page.get_text("text") or "") for page in doc]


def _extract_raw_pages(pdf_path: Path) -> list[str]:
    with pymupdf.open(pdf_path) as doc:
        original = _page_texts(doc)
        if not looks_garbled("\n".join(original)):
            return original
        if not repair_font_maps(doc):
            return original

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            repaired_path = Path(tmp.name)
        doc.save(repaired_path)

    try:
        with pymupdf.open(repaired_path) as repaired_doc:
            repaired = _page_texts(repaired_doc)
    finally:
        repaired_path.unlink(missing_ok=True)

    if readability_score("\n".join(repaired)) > readability_score("\n".join(original)):
        return repaired
    return original


def extract_pages(pdf_path: str | Path) -> list[PageText]:
    pages: list[PageText] = []
    current_chapter: str | None = None

    for index, text in enumerate(_extract_raw_pages(Path(pdf_path)), start=1):
        for line in text.splitlines():
            match = CHAPTER_RE.match(line.strip())
            if match:
                current_chapter = line.strip()
                break
        pages.append(PageText(page_number=index, text=text, chapter=current_chapter))

    return pages

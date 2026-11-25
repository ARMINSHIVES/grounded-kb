"""PDF page extraction for build_knowledge.py: PyMuPDF4LLM by default, pypdf as fallback and as the check text.

Per page:
1. pypdf `extract_text()` is the raw text layer. Scanned pages (under OCR_MIN_CHARS) take import-ocr's text.
2. PyMuPDF4LLM (layout mode, OCR off) gives Markdown with headings and tables in reading order. It is used when it
   finds text; otherwise, or when it fails on the file, the page keeps the pypdf text.
3. Pages whose layout boxes include a table, or text in two side-by-side columns, are flagged for Docling, the
   strongest of the free extractors on tables in the author's comparison. Docling output, once imported for a
   page, replaces PyMuPDF4LLM's.
4. Every number in a Markdown table row must also appear in the page's raw text. Numbers that don't are listed in a
   header segment at the top of the document, and the page segment carries them as a 4th element so the chunks
   that hold them can be kept out of exact-figure answers.

Licences: PyMuPDF4LLM is AGPL-3.0, so it is an optional install (requirements-agpl.txt), never a dependency of this
MIT code; without it every page takes the pypdf path. Docling is MIT.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

OCR_MIN_CHARS = 50
COLUMN_MAX_FRAC = 0.55  # a text box narrower than this share of the page width can be one column of two
# A numeral as a table cell shows it: 12, -3.5, 1,024, 0.887, 45%. Digits glued to letters (v2, H2O) are not figures.
NUM_RE = re.compile(r"(?<![\w.])[-+−]?\d+(?:[.,]\d+)*(?![\w])")


def _fix_surrogates(text: str) -> str:
    # pypdf can return math letters (U+1D400 block) as split surrogate pairs; rejoin them, drop lone halves
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def pypdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader
    out = []
    for page in PdfReader(str(path)).pages:
        try:
            out.append(_fix_surrogates(page.extract_text() or ""))
        except Exception:  # pypdf raises many types on damaged pages; the page then has no text
            out.append("")
    return out


def markdown_pages(path: Path) -> dict[int, dict] | None:
    """{page number: {"text", "boxes", "width"}} from PyMuPDF4LLM, or None if it can't read the file."""
    try:
        import pymupdf
        import pymupdf4llm
    except ImportError:   # the optional AGPL extra isn't installed: every page takes the pypdf path
        return None
    try:
        with pymupdf.open(str(path)) as doc:
            widths = [p.rect.width for p in doc]
            pages = pymupdf4llm.to_markdown(doc, page_chunks=True, show_progress=False, use_ocr=False)
    except Exception as e:  # damaged or encrypted files, and anything the layout model chokes on
        print(f"  ! pymupdf4llm failed on {path.name} ({e.__class__.__name__}); using pypdf")
        return None
    out = {}
    for p in pages:
        n = p["metadata"].get("page_number")
        if isinstance(n, int) and 1 <= n <= len(widths):
            out[n] = {"text": p.get("text") or "", "boxes": p.get("page_boxes") or [], "width": widths[n - 1]}
    return out


def layout_flags(boxes: list[dict], width: float) -> list[str]:
    """"table" if a layout box is a table; "columns" if narrow text boxes sit side by side (left and right halves,
    overlapping vertically), where reading order is easy to get wrong."""
    flags = []
    if any(b.get("class") == "table" for b in boxes):
        flags.append("table")
    narrow = [b["bbox"] for b in boxes if b.get("class") == "text" and len(b.get("bbox") or ()) == 4
              and b["bbox"][2] - b["bbox"][0] < COLUMN_MAX_FRAC * width]
    mid = width / 2
    left = [b for b in narrow if b[2] <= mid + 0.05 * width]
    right = [b for b in narrow if b[0] >= mid - 0.05 * width]
    if any(l[1] < r[3] and r[1] < l[3] for l in left for r in right):
        flags.append("columns")
    return flags


def table_numbers(md: str) -> list[str]:
    nums = []
    for line in md.splitlines():
        s = html.unescape(line).strip()   # Docling writes "|" inside a cell as "&#124;"; 124 is not a figure
        if s.startswith("|") and not re.fullmatch(r"[|:\-\s]+", s):   # a table row, not the |---| rule
            nums += NUM_RE.findall(s)
    return nums


def unverified_numbers(md: str, raw: str) -> list[str]:
    """Table numbers that the raw text layer doesn't contain (whitespace ignored, so "0. 887" matches "0.887")."""
    flat = re.sub(r"\s+", "", raw).replace("−", "-")
    out = []
    for n in table_numbers(md):
        bare = n.replace("−", "-").lstrip("+")
        if bare not in flat and bare.lstrip("-") not in flat and n not in out:
            out.append(n)
    return out


def extract(path: Path, ocr: list[str] | None = None, docling: dict[str, str] | None = None):
    """Returns (segments, flagged). Segments are (label, text, False) or, for a page with unverified table numbers,
    (label, text, False, [numbers]); a ("unverified", ...) header comes first when there are any.
    flagged: {page number: [reasons]} for pages to re-extract with Docling (none for pages Docling already did)."""
    raw_pages = pypdf_pages(path)
    md_pages = markdown_pages(path)
    segs, flagged, held = [], {}, {}
    for i, raw in enumerate(raw_pages, 1):
        if ocr and i <= len(ocr) and len(raw.strip()) < OCR_MIN_CHARS:
            raw = ocr[i - 1]
        md, page = None, (md_pages or {}).get(i)
        if docling and docling.get(str(i), "").strip():
            md = docling[str(i)]
        elif page and len(page["text"].strip()) >= OCR_MIN_CHARS:
            md = page["text"]
            if reasons := layout_flags(page["boxes"], page["width"]):
                flagged[i] = reasons
        text = md if md is not None else re.sub(r"(\w)-\n(\w)", r"\1\2", raw)  # re-join hyphenated breaks
        bad = unverified_numbers(md, raw) if md is not None else []
        if bad:
            held[i] = bad
            segs.append((f"p.{i}", text, False, bad))
        else:
            segs.append((f"p.{i}", text, False))
    if held:
        lines = "; ".join(f"p.{i}: {', '.join(v)}" for i, v in held.items())
        segs.insert(0, ("unverified", "Unverified values: these table numbers were not found in the page's text "
                                      f"layer, so they are held out of exact-figure answers. {lines}", False))
    return segs, flagged

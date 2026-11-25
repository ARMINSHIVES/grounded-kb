"""pdf_extract: PyMuPDF4LLM when installed, pypdf fallback, Docling flags, and table numbers checked against the text
layer. Tests that build PDFs with PyMuPDF skip unless the optional AGPL extras (requirements-agpl.txt) are installed."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pdf_extract as px  # noqa: E402

BODY = ("Retrieval quality depends on chunk size and on the overlap between chunks. " * 6).strip()


def make_pdf(path: Path, pages: list[list[str]]):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for line in lines:
            page.insert_text((72, y), line, fontsize=10)
            y += 14
    doc.save(str(path))
    doc.close()


def test_layout_flags():
    w = 600
    one_col = [{"class": "text", "bbox": [50, 50, 550, 200]}, {"class": "text", "bbox": [50, 210, 550, 400]}]
    assert px.layout_flags(one_col, w) == []
    two_col = [{"class": "text", "bbox": [50, 50, 290, 700]}, {"class": "text", "bbox": [310, 50, 550, 700]}]
    assert px.layout_flags(two_col, w) == ["columns"]
    stacked_narrow = [{"class": "text", "bbox": [50, 50, 290, 100]}, {"class": "text", "bbox": [310, 120, 550, 200]}]
    assert px.layout_flags(stacked_narrow, w) == []          # no vertical overlap: not two columns
    assert px.layout_flags([{"class": "table", "bbox": [50, 50, 550, 300]}], w) == ["table"]


def test_unverified_numbers():
    md = "| Tool | Table score | s/page |\n|---|---|---|\n| Docling | 0.887 | 0.76 |\n| MinerU | 0.873 | 5.96 |"
    raw = "Tool Table score s/page Docling 0. 887 0.76 MinerU 0.837 5.96"
    assert px.table_numbers(md) == ["0.887", "0.76", "0.873", "5.96"]
    assert px.unverified_numbers(md, raw) == ["0.873"]       # the extractor misread 0.837
    assert px.unverified_numbers("No table here: 0.873.", raw) == []
    # Docling escapes a pipe inside a cell; found on a real regression table (Economics/1711_00832.pdf p.26)
    assert px.table_numbers("| coef | P>&#124;t&#124; | [0.025 |") == ["0.025"]


def test_extract_uses_pymupdf_and_falls_back_to_pypdf(tmp_path, monkeypatch):
    pdf = tmp_path / "a.pdf"
    make_pdf(pdf, [[BODY[:90], BODY[90:180], BODY[180:270]], []])
    segs, flagged = px.extract(pdf)
    assert [s[0] for s in segs] == ["p.1", "p.2"]
    assert "chunk size" in segs[0][1] and segs[1][1].strip() == ""
    assert flagged == {}
    # PyMuPDF4LLM failing on the file leaves the pypdf text.
    monkeypatch.setattr(px, "markdown_pages", lambda path: None)
    segs2, _ = px.extract(pdf)
    assert "chunk size" in segs2[0][1]


def test_docling_page_with_a_misread_number_is_held(tmp_path):
    pdf = tmp_path / "t.pdf"
    make_pdf(pdf, [["Results", "Docling 0.887 0.76", "MinerU 0.837 5.96", BODY[:90]]])
    docling = {"1": "Results\n\n| Tool | A | B |\n|---|---|---|\n| Docling | 0.887 | 0.76 |\n| MinerU | 0.873 | 5.96 |"}
    segs, flagged = px.extract(pdf, docling=docling)
    assert segs[0][0] == "unverified" and "p.1: 0.873" in segs[0][1]
    assert segs[1] == ("p.1", docling["1"], False, ["0.873"])
    assert flagged == {}                                      # Docling already did this page


def test_build_marks_chunks_and_queues_flagged_pages(tmp_path, monkeypatch):
    import build_knowledge as bk
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    make_pdf(raw / "paper.pdf", [["Results", "Docling 0.887 0.76", BODY[:90]]])
    monkeypatch.setattr(bk, "RAW_DIR", raw.resolve())
    monkeypatch.setattr(bk, "CACHE_DIR", out / "cache")
    monkeypatch.setattr(bk, "DOCLING_QUEUE", out / "cache" / "docling_queue.jsonl")
    real = px.markdown_pages

    def with_table(path):   # the layout model's boxes are hard to steer from a test PDF, so add a table box
        pages = real(path)
        pages[1]["boxes"].append({"class": "table", "bbox": [72, 60, 300, 100]})
        pages[1]["text"] += "\n\n| Tool | A | B |\n|---|---|---|\n| Docling | 0.887 | 0.67 |"
        return pages

    monkeypatch.setattr(px, "markdown_pages", with_table)
    docs, chunks = bk.collect_chunks()
    held = [c for c in chunks if c.get("unverified")]
    assert held and held[0]["unverified"] == ["0.67"] and held[0]["section"] == "p.1"
    assert any(c["section"] == "unverified" for c in chunks)
    q = [json.loads(x) for x in (out / "cache" / "docling_queue.jsonl").read_text(encoding="utf-8").splitlines()]
    assert q[0]["path"] == "paper.pdf" and q[0]["pages"] == {"1": ["table"]}
    # The export zips the flagged PDF; an import replaces the page and clears the held number.
    bk.export_docling(tmp_path / "in.zip")
    res = tmp_path / "res"
    res.mkdir()
    (res / "x.json").write_text(json.dumps({"source_sha": q[0]["sha256"], "pages": {
        "1": "Results\n\n| Tool | A | B |\n|---|---|---|\n| Docling | 0.887 | 0.76 |"}}), encoding="utf-8")
    bk.import_docling(res)
    _, chunks = bk.collect_chunks()
    assert not any(c.get("unverified") for c in chunks)
    assert "| Docling | 0.887 | 0.76 |" in " ".join(c["text"] for c in chunks)


def plain_pdf(path: Path, lines: list[str]):
    """A one-page PDF with a Helvetica text layer, written by hand so the pypdf path needs no PDF library."""
    text = "".join(f"BT /F1 10 Tf 72 {720 - 14 * i} Td ({s}) Tj ET\n" for i, s in enumerate(lines)).encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(text) + text + b"endstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for n, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % n + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(bytes(out))


def test_plain_pdf_extracts_with_or_without_the_agpl_extras(tmp_path):
    pdf = tmp_path / "plain.pdf"
    plain_pdf(pdf, ["Retrieval quality depends on chunk size.", "Overlap between chunks matters too."])
    segs, flagged = px.extract(pdf)
    assert [s[0] for s in segs] == ["p.1"] and "chunk size" in segs[0][1] and flagged == {}

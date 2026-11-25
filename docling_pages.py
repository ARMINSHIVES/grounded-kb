"""Re-extract flagged PDF pages (tables, two columns) with Docling (MIT), for build_knowledge.py import-docling.

  python build_knowledge.py export-docling gpu_offload/docling_in.zip     # locally
  # Few pages: run here, in any Python that has docling.  Many pages: on Kaggle,
  #   !pip install docling
  #   !python docling_pages.py docling_in.zip /kaggle/working/docling_out
  python docling_pages.py docling_in.zip docling_out                      # -> docling_out/<sha256>.json per PDF
  python build_knowledge.py import-docling docling_out                    # then build

Each JSON: {"source_sha", "path", "tool": "docling <version>", "pages": {"3": markdown}, "seconds"}.
OCR is off (scans go through ocr_on_gpu.py); table structure is on. PDFs already in the output folder are skipped,
so a rerun resumes.  --limit N: only the first N PDFs.
"""
import argparse
import importlib.metadata
import json
import tempfile
import time
import zipfile
from pathlib import Path


def converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def pages_markdown(conv, pdf: Path, pages: list[int]) -> dict[str, str]:
    out = {}
    for p in pages:   # one page per call: a page range would also convert the unflagged pages between them
        doc = conv.convert(str(pdf), page_range=(p, p)).document
        out[str(p)] = doc.export_to_markdown(page_no=p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="export-docling's zip")
    ap.add_argument("out", help="output folder")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tool = f"docling {importlib.metadata.version('docling')}"
    conv = converter()
    with zipfile.ZipFile(args.src) as z, tempfile.TemporaryDirectory() as tmp:
        queue = json.loads(z.read("queue.json"))
        for n, (sha, q) in enumerate(queue.items()):
            if args.limit is not None and n >= args.limit:
                break
            dest = out / f"{sha}.json"
            if dest.exists():
                continue
            pdf = Path(z.extract(q["path"], tmp))
            t0 = time.time()
            try:
                pages = pages_markdown(conv, pdf, q["pages"])
            except Exception as e:   # one bad PDF must not stop the batch
                print(f"  ! {q['path']}: {e.__class__.__name__}: {e}")
                continue
            secs = round(time.time() - t0, 1)
            dest.write_text(json.dumps({"source_sha": sha, "path": q["path"], "tool": tool, "pages": pages,
                                        "seconds": secs}), encoding="utf-8")
            print(f"  {q['path']}: {len(pages)} pages in {secs} s")


if __name__ == "__main__":
    main()

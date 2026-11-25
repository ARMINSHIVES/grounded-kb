"""OCR scanned PDFs on a GPU (Kaggle/Colab) with GOT-OCR 2.0, math as LaTeX, for build_knowledge.py import-ocr.

  python build_knowledge.py export-scanned gpu_offload/scanned_pdfs.zip      # locally
  # in the notebook:  !pip install "transformers>=4.49" pypdfium2
  #                   !python ocr_on_gpu.py <scanned_pdfs.zip or a folder of PDFs> /kaggle/working/ocr_out
  #   -> ocr_out/<sha256>.json per PDF, then ocr_out.zip next to the folder
  python build_knowledge.py import-ocr ocr_out.zip                           # locally, then build

Each JSON: {"source_sha": sha256 of the PDF bytes, "model", "path", "pages": [text per page],
"plain_pages": [page numbers that fell back to plain-text OCR]}.

Model: stepfun-ai/GOT-OCR-2.0-hf (580M params, built into transformers >= 4.49, no extra packages; fits a
T4/P100 easily). Formatted mode writes formulas as LaTeX; a page whose formatted run fails or never stops
(a repetition loop) is redone in plain-text mode. Runs in float32: the model was trained in bf16, which a
T4 lacks, and fp16 risks overflow; at 580M params fp32 is still fast enough for a few hundred pages.
PDFs already in the output folder are skipped, so a rerun resumes.

  --max-pages N   only the first N pages of each PDF (smoke test)    --limit N   only the first N PDFs
  --patches N     tiles per page (default PATCHES; 0 = one 1024px view, faster but misreads dense pages)
"""
import argparse
import gc
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch allocates

import pypdfium2 as pdfium
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "stepfun-ai/GOT-OCR-2.0-hf"
MAX_NEW_TOKENS = 4096
PATCHES = 3  # crop each page into up to N 1024px tiles (+ a thumbnail); 0 = whole page at 1024px.
# 6 ran out of memory on every page on a 16 GB T4 (2026-11-04 run), so each page wasted one attempt
DPI = 200  # the processor resizes to 1024x1024 anyway; 200 dpi keeps handwriting sharp before that

ap = argparse.ArgumentParser()
ap.add_argument("src", help="zip of PDFs (from export-scanned) or a folder searched recursively for PDFs")
ap.add_argument("out", help="output folder; <out>.zip is written next to it")
ap.add_argument("--max-pages", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--patches", type=int, default=PATCHES)
args = ap.parse_args()

src, out = Path(args.src), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
if src.is_dir():
    pdfs = [(p.relative_to(src).as_posix(), p.read_bytes) for p in sorted(src.rglob("*.pdf"))]
else:
    zf = zipfile.ZipFile(src)
    pdfs = [(n, lambda n=n: zf.read(n)) for n in sorted(zf.namelist()) if n.lower().endswith(".pdf")]
if args.limit:
    pdfs = pdfs[:args.limit]

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(MODEL)
try:  # SDPA avoids materialising the 4096x4096 vision attention per tile (eager fp32 OOMs a T4 at 7 tiles)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, attn_implementation="sdpa")
except (ValueError, ImportError) as e:
    print(f"  sdpa not available ({e}); using default attention")
    model = AutoModelForImageTextToText.from_pretrained(MODEL)
model = model.to(device, torch.float32).eval()
print(f"{MODEL} on {device}; {len(pdfs)} PDFs")
# tile counts to try, largest first; each OOM steps down one (0 = whole page as one 1024px view)
PATCH_STEPS = sorted({args.patches, min(args.patches, 3), min(args.patches, 1), 0}, reverse=True)


def free_gpu():
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def ocr(image, formatted, patches):
    """Return (text, finished); finished is False when generation hit the token limit (usually a loop)."""
    crop = {"crop_to_patches": True, "max_patches": patches} if patches else {}
    inputs = processor(image, return_tensors="pt", format=formatted, **crop).to(device)
    with torch.inference_mode():
        ids = model.generate(**inputs, do_sample=False, tokenizer=processor.tokenizer,
                             stop_strings="<|im_end|>", max_new_tokens=MAX_NEW_TOKENS)
    new = ids[0, inputs["input_ids"].shape[1]:]
    text = processor.decode(new, skip_special_tokens=True)
    return text.replace("<|im_end|>", "").strip(), len(new) < MAX_NEW_TOKENS


def drop_repeats(text):
    """Collapse runs of identical lines, the usual shape of a decoding loop."""
    lines = text.split("\n")
    return "\n".join(l for i, l in enumerate(lines) if i == 0 or not l.strip() or l != lines[i - 1])


def run_page(image, rel, page, formatted):
    """OCR one page, stepping down the tile count on CUDA OOM. The error is only noted inside `except`, and
    memory is freed after the block ends, because the live traceback keeps the failed call's tensors alive."""
    mode = "formatted" if formatted else "plain"
    for patches in PATCH_STEPS:
        err = None
        try:
            return ocr(image, formatted, patches)
        except torch.cuda.OutOfMemoryError:
            err = "oom"
        except Exception as e:  # an odd page: processor or generation error; fewer tiles won't help
            print(f"  ! {rel} p.{page}: {mode} OCR failed ({e.__class__.__name__}: {e})")
            free_gpu()
            return "", False
        free_gpu()
        print(f"  ! {rel} p.{page}: {mode} OCR out of GPU memory at {patches} tiles; retrying with fewer")
    return "", False


for n, (rel, read) in enumerate(pdfs, 1):
    data = read()
    digest = hashlib.sha256(data).hexdigest()
    dest = out / f"{digest}.json"
    if dest.exists():
        continue
    doc = pdfium.PdfDocument(data)
    pages, plain = [], []
    for i in range(len(doc) if not args.max_pages else min(len(doc), args.max_pages)):
        image = doc[i].render(scale=DPI / 72).to_pil().convert("RGB")
        text, finished = run_page(image, rel, i + 1, formatted=True)
        if not finished or not text:
            plain.append(i + 1)
            text, _ = run_page(image, rel, i + 1, formatted=False)
        pages.append(drop_repeats(text))
    doc.close()
    dest.write_text(json.dumps({"source_sha": digest, "model": MODEL, "path": rel, "pages": pages,
                                "plain_pages": plain}, ensure_ascii=False), encoding="utf-8")
    chars = sum(len(t) for t in pages)
    print(f"[{n}/{len(pdfs)}] {rel}: {len(pages)} pages, {chars} chars, plain fallback on {plain or 'none'}")

zip_path = shutil.make_archive(str(out), "zip", out)
print(f"-> {zip_path}")

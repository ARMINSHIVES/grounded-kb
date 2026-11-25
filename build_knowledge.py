"""Build the knowledge graph + vector index from ./Knowledge_Raw into ./Knowledge_Vectorized.

Everything runs locally (sentence-transformers embeddings, TF-IDF entity extraction,
networkx graph), so a normal build costs zero Claude tokens. `--llm` optionally adds
typed entities/relations from Claude Haiku; those results are cached per chunk, so a
chunk is only ever paid for once.

Supported raw inputs: .pdf, .pptx, .docx, .txt/.md/.rst/.tex/.csv, .ipynb, and text
files containing GitHub links (the repo is shallow-cloned and its docs + code indexed).

Usage:
  python build_knowledge.py                              # incremental build (cached extraction/embeddings)
  python build_knowledge.py --rebuild                    # re-extract + re-embed everything
  python build_knowledge.py add paper.pdf slides.pptx    # copy into Knowledge_Raw, then build
  python build_knowledge.py add --move ../Other_Agent/notes.txt
  python build_knowledge.py add https://github.com/owner/repo https://arxiv.org/pdf/1706.03762
  python build_knowledge.py add --text "pasted text..." --name my_notes   (--text - reads stdin)
  python build_knowledge.py add paper.pdf https://github.com/owner/repo --dest Topic_Name   # into Knowledge_Raw/Topic_Name/
  python build_knowledge.py --llm --llm-max-chunks 300   # optional paid enrichment (Claude Haiku)
  python build_knowledge.py export-missing missing.jsonl # GPU offload: dump uncached chunks (not during a build),
  python build_knowledge.py import-vectors missing.npy missing_keys.json   # then merge embed_on_gpu.py's output
  python build_knowledge.py import-vectors emb_out/        #   (or a folder of <stem>.npy + <stem>_keys.json parts)
  python build_knowledge.py export-scanned scanned_pdfs.zip   # zip the PDFs with no extractable text (scans)
  python build_knowledge.py import-ocr ocr_out.zip       # store ocr_on_gpu.py's page texts in cache/ocr/; a build
                                                         #   then uses them for pages where pypdf finds no text
  python build_knowledge.py export-docling docling_in.zip    # zip the PDFs whose table/multi-column pages a build
                                                         #   flagged (cache/docling_queue.jsonl), for docling_pages.py
  python build_knowledge.py import-docling docling_out.zip   # store its page Markdown in cache/docling/; a build then
                                                         #   re-extracts those PDFs with the Docling pages
  python build_knowledge.py index-extras                 # rebuild BM25 + entity lookup from the outputs (no embedding)

PDFs: PyMuPDF4LLM per page, pypdf as fallback, table numbers checked against the text layer (pdf_extract.py).
New PDFs get this; PDFs already in the text cache keep their pypdf text until --rebuild (which re-extracts all).

Env vars: KB_RAW_DIR / KB_OUT_DIR override the input/output folders (testing), KB_BUILD_LOCK the lock file; KB_EMBED_SLICE (default 2048)
sets how many chunks are embedded between cache checkpoints, so an interrupted build resumes where it stopped.
A build prints each stage's time; entity extraction runs in up to 8 worker processes.

Outputs (Knowledge_Vectorized/):
  KNOWLEDGE_SUMMARY.md   compact overview for agents to read first
  chunks.jsonl           chunk text + source + entity keys (every TF-IDF term chosen for the chunk)
  embeddings.npy / index.faiss   normalized chunk vectors (cosine = inner product)
  entities.json / entity_embeddings.npy   graph entities: terms chosen in >= ENTITY_MIN_CHUNKS chunks
  graph.json             nodes (document/chunk/entity) + edges, one per line (kb_index.graph_edges streams it);
                         co_occurs edges only for pairs sharing >= COOC_MIN_WEIGHT chunks. Doc -> doc edges come
                         from transcript header lines (docs with a `Video ID:` line):
                         part_of_series (each lecture -> the series' lowest-numbered one, "series" attribute),
                         next_lecture (by `Lecture:` number within a `Series:`), slides_of (the KB file named by
                         `Slides:` -> the lecture; a URL makes no edge)
  topics.json            entity communities (Louvain over those co_occurs edges)
  manifest.json          build metadata
  bm25/ / entity_index.npz / extras.json   query-time side-indexes (kb_index.py); a build writes them at the
                         end, `index-extras` rebuilds them from the files above in minutes (needs bm25s + PyStemmer)
  taxonomy.json, topic_prototypes.npy, topic_stats.json, assignments.npz, hub_reports.jsonl, topic_graph.json
                         topic hubs (kb_topics.py / kb_hubs.py); a build re-labels chunks when taxonomy.json exists
  cache/                extracted text, embedding cache, cloned repos, LLM results, ocr/ (import-ocr results,
                         keyed by the PDF's sha256; not cleared by --rebuild since they come from the GPU)
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

import pdf_extract
from wiki_math import OPEN_RE, clean_math

AGENT_DIR = Path(__file__).resolve().parent
RAW_DIR = Path(os.environ.get("KB_RAW_DIR") or AGENT_DIR / "Knowledge_Raw").resolve()
OUT_DIR = Path(os.environ.get("KB_OUT_DIR") or AGENT_DIR / "Knowledge_Vectorized").resolve()
CACHE_DIR = OUT_DIR / "cache"
EMBED_SLICE = int(os.environ.get("KB_EMBED_SLICE", 2048))  # embeddings are checkpointed after each slice

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_BATCH = 128  # fastest of 32/64/128 on the Ryzen laptop (ONNX Runtime fp32/int8 benchmarked: not worth it)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LLM_MODEL = "claude-haiku-5-5"
LLM_PRICE_PER_MTOK = (0.10, 0.50)  # input, output (USD) for the cost printout
EXTRACT_VERSION = 1  # bump to invalidate cached text extraction
MATH_VERSION = 1  # bump when wiki_math.clean_math changes, to re-extract the text files it applies to
DOCLING_QUEUE = CACHE_DIR / "docling_queue.jsonl"  # PDF pages load_pdf flagged (tables, columns) for Docling

CHUNK_CHARS = 1200
CHUNK_OVERLAP = 150
TERMS_PER_CHUNK = 6
TERMS_PER_DOC = 12
SIMILAR_ENTITY_COS = 0.88
ENTITY_MIN_CHUNKS = 3  # a term becomes a graph entity only if chosen in this many chunks (see build())
SIMILAR_MAX_ENTITIES = 150_000  # synonym matching runs over this many most-mentioned entities
COOC_MIN_WEIGHT = 2 # co_occurs edges (and Louvain) keep entity pairs that share at least this many chunks

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".tex", ".csv"}
CODE_EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp", ".cc", ".cu",
             ".go", ".rs", ".rb", ".jl", ".r", ".scala", ".kt", ".swift", ".sh", ".toml", ".yaml", ".yml"}
REPO_SKIP_DIRS = {".git", ".github", "node_modules", "vendor", "dist", "build", "__pycache__",
                  ".venv", "venv", "site-packages", "third_party", "external"}
REPO_MAX_FILE_BYTES = 200_000
REPO_MAX_TOTAL_BYTES = 3_000_000
LINK_FILE_EXTS = {".txt", ".md", ".url", ".link", ".github"}
GITHUB_RE = re.compile(r"https?://(?:www\.)?github\.com/([\w.-]+)/([\w.-]+)")

# (not imported from sklearn: loading sklearn before torch breaks torch's DLLs on Windows)
STOPWORDS = set("""
a about above across after afterwards again against all almost alone along already although always am among
amongst an and another any anyhow anyone anything anyway anywhere are around as at be became because become
becomes becoming been before beforehand behind being below beside besides between beyond both but by can cannot
could did do does doing done down due during each eg either else elsewhere enough etc even ever every everyone
everything everywhere except few first for former formerly from further get gets got had has have having he
hence her here hereafter hereby herein hers herself him himself his how however i ie if in indeed instead into
is it its itself just last latter least less many may me meanwhile might mine more moreover most mostly much
must my myself namely neither never nevertheless next no nobody noone nor not nothing now nowhere of off often
on once only onto or other others otherwise our ours ourselves out over own per perhaps please put rather re
really same see seem seemed seeming seems several she should since so some somehow someone something sometime
sometimes somewhere still such than that the their theirs them themselves then thence there thereafter thereby
therefore therein thereupon these they this those though through throughout thru thus to together too toward
towards under until up upon us very via was we well were what whatever when whence whenever where whereafter
whereas whereby wherein whereupon wherever whether which while who whoever whole whom whose why will with within
without would yet you your yours yourself yourselves s t can't don't it's i'm we're
""".split()) | {
    "use", "used", "using", "uses", "also", "et", "al", "fig", "figure", "table", "section", "paper",
    "example", "new", "based", "way", "like", "just", "let", "make", "need", "want", "able", "given",
    "different", "following", "shown", "show", "shows", "result", "results", "work", "one", "two",
    "self", "def", "return", "import", "true", "false", "none", "null", "int", "str", "var", "const",
    "elif", "else", "pass", "args", "kwargs", "http", "https", "www", "com", "org", "html", "pdf",
}
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-_'][A-Za-z0-9]+)*")
FRAG_SPLIT = re.compile(r"[^\w\s'\-]+|\n")

# Topic labels skip entity names that say nothing to a reader (see label_ok). Labels only: the entities, their
# communities and every embedding stay as they are.
LABEL_POOL = 40  # how many of a community's top-ranked entities a label may come from
LATEX_WORDS = frozenset("""
displaystyle textstyle scriptstyle boldsymbol mathscr pmatrix bmatrix eqnarray bracehtipdownright bracehtipupleft frac dfrac tfrac mathbf mathcal mathrm mathbb mathit mathsf mathfrak bf rm it
cdot cdots ldots dots vdots ddots left right begin end textbf textit text emph mbox hbox operatorname sqrt hat bar
tilde vec overline underline widehat widetilde infty partial nabla sum prod int oint lim sup inf max min leq geq neq
le ge ne approx equiv sim simeq propto subset subseteq supset cup cap setminus emptyset forall exists mapsto
rightarrow leftarrow longrightarrow quad qquad label ref eqref cite hline item itemize enumerate equation align
array tabular langle rangle lvert rvert lVert rVert top intercal prime varepsilon vartheta varpi varrho
varsigma varphi
""".split())
GREEK = frozenset("""alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma
tau upsilon phi chi psi omega""".split())  # noise alone ("theta"), fine in a phrase ("zeta function")
CODE_WORDS = frozenset("""
assert await async import def elif lambda void public private protected static final println printf sprintf cout
cin endl std np plt pd df tf nn idx cfg ctx args kwargs dtype param params div img src href span const
nullptr sizeof typedef struct enum bool namespace boolean self cls return
""".split())
CONTROL_NAMES = frozenset("NUL SOH STX ETX EOT ENQ BEL DLE DC1 DC2 DC3 DC4 NAK SYN ETB ESC".split())
BOILERPLATE = frozenset("""
arxiv preprint proceedings journal copyright license licensed apache phys rev vol doi isbn aspx pip install
print bash sudo npm url github youtube wikipedia txt pdf html automodule autoclass autofunction undoc-members
show-inheritance
""".split())
LIGATURES = ("ffi", "ffl", "ff", "fi", "fl")  # PDF text often loses these: "e ect" (effect), "nite" (finite)
LOWER_CAMEL_RE = re.compile(r"^[a-z]+[A-Z]")  # dashedName, assertEqual, toBe


def label_ok(name: str, vocab=None) -> bool:
    """Whether an entity name reads as a topic label. vocab: {single-word entity key: chunk count}, used to spot
    ligature-broken fragments ("con dence" -> "confidence", "nite" -> "finite")."""
    words = name.split()
    low = [w.lower() for w in words]
    if not words or all(w in STOPWORDS for w in low):
        return False
    for w, lw in zip(words, low):
        if lw in CODE_WORDS or w.count("-") >= 2 and w.islower():  # "numpy as np", "trl-internal-testing"
            return False
        if lw in STOPWORDS:  # stopwords only sit inside a phrase ("Journal of Economics")
            continue
        if (len(w) == 1 or (len(w) == 2 and w.islower()) or (len(words) == 1 and len(w) <= 3 and w.islower())
                or len(set(lw)) == 1 or "_" in w or LOWER_CAMEL_RE.match(w)
                or (w.islower() and any(ch.isdigit() for ch in w))
                or lw in LATEX_WORDS or (len(words) == 1 and lw in GREEK) or lw in CODE_WORDS or lw in BOILERPLATE or w in CONTROL_NAMES):
            return False
    if vocab:
        n_of = lambda w: vocab.get(normalize_word(w), 0)
        for a, b in zip(low, low[1:]):
            if any(n_of(a + lig + b) for lig in LIGATURES):
                return False
        for w in low:
            if len(w) >= 3 and any(n_of(lig + w) > 3 * n_of(w) for lig in LIGATURES):
                return False
    return True


def topic_label(names, titles=(), vocab=None, n=3) -> str:
    """Up to n of the ranked entity names that pass label_ok; if fewer than 2 pass, the passing ones plus the
    most common words of the topic's document titles."""
    picked = [s for s in names[:LABEL_POOL] if label_ok(s, vocab)][:n]
    if len(picked) < 2:
        counts, first = Counter(), {}
        for t in titles:
            for w in dict.fromkeys(WORD_RE.findall(t.replace("_", " "))):
                if len(w) >= 4 and not any(ch.isdigit() for ch in w) and label_ok(w, vocab):
                    counts[w.lower()] += 1
                    first.setdefault(w.lower(), w)
        have = {p.lower() for p in picked}
        picked += [first[w] for w, _ in counts.most_common() if w not in have][:n - len(picked)]
    return ", ".join(picked) or ", ".join(names[:n])


# ----------------------------------------------------------------------------- utils

def sha(data: bytes | str, n: int = 16) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8", "ignore")
    return hashlib.sha256(data).hexdigest()[:n]


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path, obj, indent=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent), encoding="utf-8")
    tmp.replace(path)


def clean(text: str, code: bool = False) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    if code:
        return re.sub(r"[ \t]+\n", "\n", text).strip("\n")
    text = re.sub(r"[ \t\f\v ]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _rm_readonly(func, path, _exc):  # git object files are read-only on Windows
    os.chmod(path, stat.S_IWRITE)
    func(path)


def rmtree(path: Path):
    if path.exists():
        shutil.rmtree(path, onerror=_rm_readonly)


def load_embedder(name: str = EMBED_MODEL):
    import logging
    logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


# ----------------------------------------------------------------------------- loaders
# Each loader returns a list of segments: (section_label, text, is_code)

def load_pdf(path: Path, ocr=None, docling=None):
    """PyMuPDF4LLM per page, pypdf as fallback and check text (pdf_extract.py). `ocr`: page texts from import-ocr,
    used for pages where pypdf finds (almost) no text. `docling`: {page: markdown} from import-docling.
    Runs only on a cache miss, so PDFs already in the text cache keep their pypdf extraction until --rebuild.
    Table and multi-column pages are queued in cache/docling_queue.jsonl for export-docling."""
    segs, flagged = pdf_extract.extract(path, ocr, docling)
    if flagged:
        rec = {"path": path.relative_to(RAW_DIR).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "pages": flagged}
        DOCLING_QUEUE.parent.mkdir(parents=True, exist_ok=True)
        with open(DOCLING_QUEUE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    return [(s[0], clean(s[1]), *s[2:]) for s in segs]


def _ooxml_paragraphs(xml: str, para_end: str, text_tag: str):
    pat = re.compile(rf"<{text_tag}(?:\s[^>]*)?>([^<]*)</{text_tag}>")
    paras = ("".join(html.unescape(t) for t in pat.findall(p)) for p in xml.split(para_end))
    return "\n".join(p for p in paras if p.strip())


def load_pptx(path: Path):
    segs = []
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        slides = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                        key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)))
        for idx, name in enumerate(slides, 1):
            text = _ooxml_paragraphs(z.read(name).decode("utf-8", "ignore"), "</a:p>", "a:t")
            rels = name.replace("slides/", "slides/_rels/") + ".rels"
            if rels in names:
                m = re.search(r'Target="\.\./notesSlides/(notesSlide\d+\.xml)"', z.read(rels).decode("utf-8", "ignore"))
                if m and f"ppt/notesSlides/{m.group(1)}" in names:
                    notes = _ooxml_paragraphs(z.read(f"ppt/notesSlides/{m.group(1)}").decode("utf-8", "ignore"), "</a:p>", "a:t")
                    notes = "\n".join(l for l in notes.splitlines() if not l.strip().isdigit())  # drop slide-number field
                    if notes.strip():
                        text += "\n\nSpeaker notes:\n" + notes
            segs.append((f"slide {idx}", clean(text), False))
    return segs


def load_docx(path: Path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "ignore")
    xml = xml.replace("<w:tab/>", "<w:t>\t</w:t>")
    return [("", clean(_ooxml_paragraphs(xml, "</w:p>", "w:t")), False)]


def load_ipynb(path: Path):
    nb = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    segs = []
    for i, cell in enumerate(nb.get("cells", []), 1):
        src = "".join(cell.get("source", []))
        if src.strip():
            is_code = cell.get("cell_type") == "code"
            segs.append((f"cell {i}", clean(src, is_code), is_code))
    return segs


def load_text(path: Path, code: bool = False):
    text = path.read_text(encoding="utf-8", errors="replace")
    if not code:
        text = clean_math(text)  # Wikipedia's MathML spill + `{\displaystyle ...}` alt text -> $...$
    if code or path.suffix.lower() not in {".md", ".markdown"}:
        return [("", clean(text, code), code)]
    # markdown: one segment per heading so results can cite the section
    segs, heading, buf = [], "", []
    for line in text.splitlines():
        m = re.match(r"#{1,6}\s+(.*)", line)
        if m and buf:
            segs.append((heading, clean("\n".join(buf)), False))
            buf = []
        if m:
            heading = m.group(1).strip()[:80]
        buf.append(line)
    if buf:
        segs.append((heading, clean("\n".join(buf)), False))
    return segs


def github_urls(path: Path):
    """If `path` is a small text file that is essentially just GitHub link(s), return them."""
    if path.suffix.lower() not in LINK_FILE_EXTS or path.stat().st_size > 4000:
        return [], ""
    text = path.read_text(encoding="utf-8", errors="ignore")
    urls = []
    for owner, repo in GITHUB_RE.findall(text):
        repo = repo.rstrip(".").removesuffix(".git")
        url = f"https://github.com/{owner}/{repo}"
        if url not in urls:
            urls.append(url)
    leftover = GITHUB_RE.sub("", text)
    leftover = re.sub(r"(?im)^\s*(\[InternetShortcut\]|URL=|Icon\w*=.*)", "", leftover)
    leftover = re.sub(r"(?m)^/\S*", "", leftover).strip()  # trailing /tree/main/... paths
    if urls and len(leftover) < 300:
        return urls, leftover
    return [], ""


def fetch_repo(url: str, refresh: bool):
    owner, repo = GITHUB_RE.match(url).groups()
    dest = CACHE_DIR / "repos" / f"{owner}__{repo}"
    if refresh:
        rmtree(dest)
    if not dest.exists():
        print(f"  cloning {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--quiet", "--no-checkout", url, str(dest)],
                       check=True, timeout=900)
        _checkout_portable(dest)
    commit = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    return dest, commit


_WIN_RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.I)


def _checkout_portable(dest: Path):
    """Write a --no-checkout clone's files to disk, leaving out paths Windows can't hold (e.g. a folder
    named `aux`), which would otherwise make `git checkout` abort entirely. Uses `git archive` + tarfile."""
    import io
    import tarfile
    # protectNTFS off only for archive (it writes a stream, not files); names are filtered below instead
    tar = subprocess.run(["git", "-c", "core.protectNTFS=false", "-C", str(dest), "archive", "--format=tar", "HEAD"],
                         capture_output=True, check=True, timeout=900).stdout
    skipped = []
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        for m in tf:
            parts = m.name.split("/")
            if any(p in ("", "..", ".git") or _WIN_RESERVED.match(p) or re.search(r'[:*?"<>|\\]', p)
                   or p.endswith((" ", ".")) for p in parts if p != "") or m.name.startswith("/"):
                skipped.append(m.name)
                continue
            if m.isfile():
                out = dest.joinpath(*parts)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(tf.extractfile(m).read())
    if skipped:
        print(f"  left out {len(skipped)} path(s) Windows can't hold, e.g. {skipped[0]}")


def load_repo(root: Path):
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in REPO_SKIP_DIRS and not d.startswith("."))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            ext = p.suffix.lower()
            if ext not in TEXT_EXTS | CODE_EXTS | {".ipynb"} or p.stat().st_size > REPO_MAX_FILE_BYTES:
                continue
            files.append(p)
    # docs first (README at the top), then code; stop at the total size budget
    files.sort(key=lambda p: (not p.name.lower().startswith("readme"),
                              p.suffix.lower() not in TEXT_EXTS, len(p.relative_to(root).parts), str(p)))
    segs, total = [], 0
    for p in files:
        total += p.stat().st_size
        if total > REPO_MAX_TOTAL_BYTES:
            print(f"  repo size budget reached; skipped remaining files after {p.relative_to(root)}")
            break
        rel = p.relative_to(root).as_posix()
        if p.suffix.lower() == ".ipynb":
            subsegs = load_ipynb(p)
        else:
            subsegs = load_text(p, code=p.suffix.lower() in CODE_EXTS)
        segs.extend(((f"{rel} > {s}" if s else rel), t, c) for s, t, c in subsegs)
    return segs


LOADERS = {".pdf": ("pdf", load_pdf), ".pptx": ("slides", load_pptx), ".docx": ("docx", load_docx),
           ".ipynb": ("notebook", load_ipynb)}


def load_raw_file(path: Path, refresh_repos: bool):
    """Return a list of docs ({id, title, kind, path, source, segments}) for one raw file (cached)."""
    rel = path.relative_to(RAW_DIR).as_posix()
    ext = path.suffix.lower()
    urls, note = github_urls(path)
    if urls:
        docs = []
        for url in urls:
            repo_dir, commit = fetch_repo(url, refresh_repos)
            key = sha(f"{EXTRACT_VERSION}|{url}|{commit}")
            segs = _cached_segments(key, lambda: load_repo(repo_dir))
            if note:
                segs = [("note", note, False)] + segs
            docs.append({"id": f"{rel}#{url.split('github.com/')[1]}", "title": url.split("github.com/")[1],
                         "kind": "github", "path": rel, "source": url, "segments": segs})
        return docs
    if ext in LOADERS:
        kind, loader = LOADERS[ext]
    elif ext in TEXT_EXTS:
        kind, loader = "text", load_text
    elif ext in CODE_EXTS:
        kind, loader = "code", lambda p: load_text(p, code=True)
    else:
        print(f"  ! unsupported file type, skipped: {rel}")
        return []
    data = path.read_bytes()
    ocr = ocr_pages(data) if ext == ".pdf" else None
    dl = docling_pages(data) if ext == ".pdf" else None
    # OCR and Docling text join the key only when they exist, so every other file keeps its cached extraction
    tag = f"ocr:{sha(json.dumps(ocr))}|" if ocr else ""
    tag += f"docling:{sha(json.dumps(dl, sort_keys=True))}|" if dl else ""
    if ext in TEXT_EXTS and OPEN_RE.search(data.decode("utf-8", "replace")):
        tag += f"math:{MATH_VERSION}|"  # only pages with Wikipedia math are re-extracted when wiki_math changes
    key = sha(f"{EXTRACT_VERSION}|{tag}".encode() + data)
    if ext == ".pdf":
        segs = _cached_segments(key, lambda: loader(path, ocr, dl))
    else:
        segs = _cached_segments(key, lambda: loader(path))
    return [{"id": rel, "title": path.stem.replace("_", " "), "kind": kind, "path": rel, "source": "", "segments": segs}]


def ocr_pages(pdf_bytes: bytes):
    """Page texts stored by import-ocr for this exact PDF, or None."""
    return read_json(CACHE_DIR / "ocr" / f"{hashlib.sha256(pdf_bytes).hexdigest()}.json", {}).get("pages")


def docling_pages(pdf_bytes: bytes):
    """{page number as str: markdown} stored by import-docling for this exact PDF, or None."""
    return read_json(CACHE_DIR / "docling" / f"{hashlib.sha256(pdf_bytes).hexdigest()}.json", {}).get("pages")


def _cached_segments(key: str, extract):
    cache_file = CACHE_DIR / "text" / f"{key}.json"
    segs = read_json(cache_file, None)
    if segs is None:
        segs = [s for s in extract() if s[1].strip()]
        write_json(cache_file, segs)
    return [tuple(s) for s in segs]


# ----------------------------------------------------------------------------- chunking

def chunk_text(text: str, code: bool = False, max_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP):
    pieces = []  # (joiner, text): paragraphs joined by blank lines, sentences/lines by space/newline
    for para in re.split(r"\n\s*\n", text):
        if not para.strip():
            continue
        if len(para) <= max_chars:
            pieces.append(("\n\n", para))
            continue
        parts = para.split("\n") if code else re.split(r"(?<=[.!?;:])\s+|\n", para)
        first = True
        for part in parts:
            if not part.strip():
                continue
            for i in range(0, len(part), max_chars):
                pieces.append(("\n\n" if first else ("\n" if code else " "), part[i:i + max_chars]))
                first = False
    chunks, cur = [], ""
    for joiner, piece in pieces:
        if cur and len(cur) + len(joiner) + len(piece) > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cut = tail.find("\n" if code else " ")
            cur = tail[cut + 1:].strip() if cut != -1 else ""
        cur = f"{cur}{joiner}{piece}" if cur else piece
    if cur.strip():
        chunks.append(cur)
    return [c.strip() for c in chunks if c.strip()]


# ----------------------------------------------------------------------------- embeddings

def save_npz(path: Path, keys, vecs):
    """Keys + vectors in one file, replaced atomically, so they can never get out of step."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, keys=np.array(keys, dtype="S32"), vecs=vecs)
    os.replace(tmp, path)


class EmbeddingCache:
    """Embeddings keyed by text hash, so unchanged text is never re-embedded.

    cache/emb_<slug>.npz holds the pruned cache from the last finished build; each embedded slice is
    also checkpointed to its own emb_<slug>_part_*.npz, so an interrupted build resumes where it stopped.
    """

    def __init__(self, model_name: str = EMBED_MODEL):
        self.slug = re.sub(r"\W+", "_", model_name)
        self.path = CACHE_DIR / f"emb_{self.slug}.npz"
        self.model_name = model_name
        keys, vecs = [], []
        legacy_keys = read_json(CACHE_DIR / f"emb_{self.slug}_keys.json", [])  # pre-npz format
        legacy_vecs = CACHE_DIR / f"emb_{self.slug}.npy"
        if legacy_keys and legacy_vecs.exists():
            v = np.load(legacy_vecs)
            if len(v) == len(legacy_keys):
                keys += legacy_keys
                vecs.append(v)
        for p in [self.path, *sorted(CACHE_DIR.glob(f"emb_{self.slug}_part_*.npz"))]:
            if not p.exists():
                continue
            try:
                with np.load(p) as z:
                    k, v = z["keys"], z["vecs"]
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
                print(f"  ! ignoring unreadable embedding checkpoint {p.name}: {e}")
                continue
            if len(k) == len(v):
                keys += [x.decode() for x in k]
                vecs.append(v)
        # merge, keeping the first vector per key (any vector for a key is valid: same text, same model)
        self.index = {}
        for i, k in enumerate(keys):
            self.index.setdefault(k, i)
        rows = list(self.index.values())
        self.keys = [keys[i] for i in rows]
        self.vecs = None
        if vecs:  # avoid extra copies: the cache can be several GB
            self.vecs = vecs[0] if len(vecs) == 1 else np.vstack(vecs)
            if len(rows) < len(self.vecs):
                self.vecs = self.vecs[rows]
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.used = set()
        self._model = None

    def missing(self, texts):
        """{key: text} for texts not in the cache (deduplicated, in order)."""
        return {k: t for k, t in ((sha(t, 32), t) for t in texts) if k not in self.index}

    def add(self, keys, vecs, checkpoint=True):
        if checkpoint:
            save_npz(CACHE_DIR / f"emb_{self.slug}_part_{keys[0]}.npz", keys, vecs)
        for k in keys:
            self.index[k] = len(self.keys)
            self.keys.append(k)
        self.vecs = vecs if self.vecs is None else np.vstack([self.vecs, vecs])

    def embed(self, texts):
        """Return (normalized vectors for `texts`, number newly embedded)."""
        keys = [sha(t, 32) for t in texts]
        todo = self.missing(texts)
        if todo:
            from tqdm import tqdm
            if self._model is None:
                self._model = load_embedder(self.model_name)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            miss = sorted(todo, key=lambda k: -len(todo[k]))  # similar lengths per batch = less padding
            with tqdm(total=len(miss), unit="chunk", desc="  embedding", disable=len(miss) <= 256) as bar:
                for s in range(0, len(miss), EMBED_SLICE):
                    part, new = miss[s:s + EMBED_SLICE], []
                    for b in range(0, len(part), 4 * EMBED_BATCH):
                        sub = [todo[k] for k in part[b:b + 4 * EMBED_BATCH]]
                        new.append(self._model.encode(sub, batch_size=EMBED_BATCH, normalize_embeddings=True))
                        bar.update(len(sub))
                    self.add(part, np.vstack(new).astype(np.float32))
        self.used.update(keys)
        if not keys:
            return np.zeros((0, self.vecs.shape[1] if self.vecs is not None else 384), dtype=np.float32), 0
        return self.vecs[[self.index[k] for k in keys]], len(todo)

    def save(self):
        """Persist only the vectors used by this build, so the cache doesn't grow forever, then drop checkpoints."""
        keep = [k for k in self.keys if k in self.used]
        if self.vecs is None or not keep:
            return
        vecs = self.vecs if len(keep) == len(self.keys) else self.vecs[[self.index[k] for k in keep]]
        save_npz(self.path, keep, vecs)
        for p in [*CACHE_DIR.glob(f"emb_{self.slug}_part_*.npz"), CACHE_DIR / f"emb_{self.slug}.npy",
                  CACHE_DIR / f"emb_{self.slug}_keys.json"]:
            p.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- entities (local, free)

def normalize_word(w: str) -> str:
    if len(w) > 4 and w.endswith("ies") and w not in {"series", "species"}:
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as", "os")):
        return w[:-1]
    return w


def term_key(phrase: str) -> str:
    return " ".join(normalize_word(w.lower()) for w in WORD_RE.findall(phrase))


def extract_terms(text: str, surfaces=None) -> Counter:
    """Count candidate 1-3 word terms (no stopword at either end, no crossing punctuation)."""
    counts = Counter()
    text = text.replace("’", "'").replace("‘", "'")
    for frag in FRAG_SPLIT.split(text):
        raw = WORD_RE.findall(frag)
        if not raw:
            continue
        low = [w.lower() for w in raw]
        norm = [normalize_word(w) for w in low]
        for n in (1, 2, 3):
            for i in range(len(raw) - n + 1):
                if low[i] in STOPWORDS or low[i + n - 1] in STOPWORDS or "'" in low[i] or "'" in low[i + n - 1]:
                    continue
                if n == 1 and len(low[i]) < 3:
                    continue
                key = " ".join(norm[i:i + n])
                counts[key] += 1
                if surfaces is not None:
                    surfaces[key][" ".join(raw[i:i + n])] += 1
    return counts


def _term_id(key: str) -> int:
    """Stable 64-bit term hash (same in every worker process) with the word count in the low 2 bits."""
    h = int.from_bytes(hashlib.blake2b(key.encode("utf-8", "ignore"), digest_size=8).digest(), "little", signed=True)
    return (h & -4) | (key.count(" ") + 1)


def _terms_pass(texts):
    """Worker: per text, (term ids, term counts)."""
    out = []
    for t in texts:
        cnt = extract_terms(t)
        out.append((np.fromiter((_term_id(k) for k in cnt), np.int64, len(cnt)),
                    np.fromiter(cnt.values(), np.int32, len(cnt))))
    return out


def _choose_pass(batch):
    """Worker: per (text, [(term id, score, df)] best first), the chosen [(key, score)]."""
    out = []
    for text, top in batch:
        if not top:
            out.append([])
            continue
        key_of = {_term_id(k): k for k in extract_terms(text)}
        top = [(key_of[i], s, d) for i, s, d in top]
        chosen = []
        for t, s, d in top:
            # drop a term that (almost) only ever appears inside a longer chosen phrase
            if any(o != t and f" {t} " in f" {o} " and od >= 0.8 * d for o, _, od in top):
                continue
            chosen.append((t, round(s, 3)))
            if len(chosen) == TERMS_PER_CHUNK:
                break
        out.append(chosen)
    return out


_NAME_KEYS = frozenset()


def _set_name_keys(keys):
    global _NAME_KEYS
    _NAME_KEYS = keys


def _surfaces_pass(texts):
    """Worker: surface-form counts of the terms in _NAME_KEYS."""
    surfaces = defaultdict(Counter)
    for t in texts:
        extract_terms(t, surfaces)
    return {k: v for k, v in surfaces.items() if k in _NAME_KEYS}


def _pool(**kw):
    import multiprocessing
    return multiprocessing.get_context("spawn").Pool(min(8, os.cpu_count() or 1), **kw)


def _batches(items, size=2000):
    return [items[i:i + size] for i in range(0, len(items), size)]


def extract_entities(chunks):
    """TF-IDF keyphrases per chunk: per-chunk [(key, score)], best first.

    Built for ~650k chunks (a corpus-wide dict of every 1-3 gram took >16 GB): pass 1 keeps only term
    hashes + counts per chunk, document frequencies come from numpy, and pass 2 re-reads each chunk to
    turn its top-scoring hashes back into strings. Both passes run in worker processes."""
    texts = [c["text"] for c in chunks]
    with _pool() as pool:
        per_chunk = [r for part in pool.imap(_terms_pass, _batches(texts)) for r in part]
        ptr = np.cumsum([0] + [len(i) for i, _ in per_chunk])
        ids = np.concatenate([i for i, _ in per_chunk])
        tfs = np.concatenate([t for _, t in per_chunk])
        del per_chunk
        _, inv, df = np.unique(ids, return_inverse=True, return_counts=True)
        df = df[inv]  # per occurrence
        del inv
        n = len(chunks)
        max_df = max(2, int(0.5 * n)) if n >= 10 else n
        score = (1 + np.log(tfs)) * (np.log((n + 1) / (df + 1)) + 1) * np.where((ids & 3) > 1, 1.3, 1.0)
        score[((df < 2) & (tfs < 2)) | (df > max_df)] = -1  # not a candidate
        del tfs
        tops = []
        for a, b in zip(ptr[:-1], ptr[1:]):
            top = [a + j for j in np.argsort(-score[a:b], kind="stable")[:20] if score[a + j] >= 0]
            tops.append([(int(ids[j]), float(score[j]), int(df[j])) for j in top])
        del ids, df, score
        return [r for part in pool.imap(_choose_pass, _batches(list(zip(texts, tops)))) for r in part]


def entity_names(chunks, keys):
    """{key: most common surface form across the corpus} for `keys`."""
    surfaces = defaultdict(Counter)
    with _pool(initializer=_set_name_keys, initargs=(frozenset(keys),)) as pool:
        for part in pool.imap(_surfaces_pass, _batches([c["text"] for c in chunks])):
            for k, v in part.items():
                surfaces[k].update(v)
    return {k: v.most_common(1)[0][0] for k, v in surfaces.items()}


# ----------------------------------------------------------------------------- optional LLM enrichment (paid)

LLM_SYSTEM = (
    "Extract a knowledge graph from each numbered text chunk. Entities are specific concepts, methods, "
    "models, algorithms, datasets, people, organizations, tools or metrics; skip generic words. "
    "type is one short lowercase word. Relations are short lowercase verb phrases between entities "
    "of the same chunk. At most 8 entities and 6 relations per chunk. Be terse."
)
LLM_SCHEMA = {
    "type": "object",
    "properties": {"chunks": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "entities": {"type": "array", "items": {
                "type": "object", "properties": {"name": {"type": "string"}, "type": {"type": "string"}},
                "required": ["name", "type"], "additionalProperties": False}},
            "relations": {"type": "array", "items": {
                "type": "object",
                "properties": {"source": {"type": "string"}, "relation": {"type": "string"},
                               "target": {"type": "string"}},
                "required": ["source", "relation", "target"], "additionalProperties": False}},
        },
        "required": ["id", "entities", "relations"], "additionalProperties": False}}},
    "required": ["chunks"], "additionalProperties": False,
}


def llm_enrich(chunks, model: str, max_chunks: int, batch_size: int = 10):
    """Return {chunk_text_hash: {"entities": [...], "relations": [...]}} for all chunks with cached results."""
    cache_path = CACHE_DIR / ("llm_" + re.sub(r"\W+", "_", model) + ".json")
    cache = read_json(cache_path, {})
    todo = [c for c in chunks if c["hash"] not in cache][:max_chunks]
    if not todo:
        print(f"  LLM: all {len(chunks)} chunks already cached (0 tokens)")
        return cache
    import anthropic
    client = anthropic.Anthropic()
    tok_in = tok_out = 0
    print(f"  LLM: extracting {len(todo)} uncached chunks with {model} ({len(chunks) - len(todo)} cached)")
    for b in range(0, len(todo), batch_size):
        batch = todo[b:b + batch_size]
        body = "\n\n".join(f'<chunk id="{i}">\n{c["text"]}\n</chunk>' for i, c in enumerate(batch))
        try:
            resp = client.messages.create(
                model=model, max_tokens=8000, system=LLM_SYSTEM,
                thinking={"type": "disabled"},
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": LLM_SCHEMA}},
                messages=[{"role": "user", "content": body}],
            )
        except anthropic.APIError as e:
            print(f"  ! LLM batch failed ({e.__class__.__name__}: {e}); will retry next build")
            continue
        tok_in += resp.usage.input_tokens
        tok_out += resp.usage.output_tokens
        if resp.stop_reason != "end_turn":
            print(f"  ! LLM batch stopped with {resp.stop_reason}; will retry next build")
            continue
        try:
            data = json.loads(next(blk.text for blk in resp.content if blk.type == "text"))
        except (StopIteration, json.JSONDecodeError):
            continue
        for item in data.get("chunks", []):
            if 0 <= item.get("id", -1) < len(batch):
                cache[batch[item["id"]]["hash"]] = {"entities": item["entities"], "relations": item["relations"]}
        write_json(cache_path, cache)  # save after each batch so an interrupted run never pays twice
    cost = tok_in / 1e6 * LLM_PRICE_PER_MTOK[0] + tok_out / 1e6 * LLM_PRICE_PER_MTOK[1]
    print(f"  LLM: {tok_in:,} input + {tok_out:,} output tokens (~${cost:.4f} at Haiku 5.5 rates)")
    remaining = sum(1 for c in chunks if c["hash"] not in cache)
    if remaining:
        print(f"  LLM: {remaining} chunks still not enriched (raise --llm-max-chunks to include them)")
    return cache


# ----------------------------------------------------------------------------- build

def collect_chunks(refresh_repos=False):
    """Load every raw file and split it into chunks. Returns (docs, chunks); chunks is empty if there's no text."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(p for p in RAW_DIR.rglob("*") if p.is_file()
                       and not any(part.startswith((".", "~$")) for part in p.relative_to(RAW_DIR).parts))
    if not raw_files:
        print(f"Knowledge_Raw is empty ({RAW_DIR}); nothing to build.")
        return [], []
    print(f"Loading {len(raw_files)} raw files")
    docs = []
    for p in raw_files:
        try:
            docs.extend(load_raw_file(p, refresh_repos))
        except Exception as e:
            print(f"  ! skipped {p.relative_to(RAW_DIR).as_posix()}: {e.__class__.__name__}: {e}")

    chunks = []
    for d in docs:
        n_before = len(chunks)
        for section, text, is_code, *held in d["segments"]:
            for piece in chunk_text(text, code=is_code):
                cid = sha(f"{d['id']}|{section}|{len(chunks) - n_before}|{piece}")
                c = {"id": cid, "doc": d["id"], "title": d["title"], "section": section,
                     "i": len(chunks) - n_before, "text": piece, "hash": sha(piece, 32)}
                # table numbers the page's text layer doesn't confirm (pdf_extract.py): no exact-figure answers
                if held and (bad := [n for n in held[0] if n in piece]):
                    c["unverified"] = bad
                chunks.append(c)
        d["n_chunks"] = len(chunks) - n_before
        if d["n_chunks"] == 0:
            print(f"  ! no text extracted from {d['id']} (scanned PDF / image-only?)")
    if raw_files and not chunks:
        print("No text could be extracted; nothing to build.")
    elif chunks:
        print(f"  {len(docs)} documents -> {len(chunks)} chunks")
    return docs, chunks


def embed_input(c) -> str:
    return f"{c['title']}{' - ' + c['section'] if c['section'] else ''}\n{c['text']}"


def _lap_timer(t0):
    last = [t0]

    def lap(stage):
        now = time.time()
        print(f"  [{now - last[0]:6.1f}s] {stage}", flush=True)
        last[0] = now
    return lap


def similar_pairs(vecs, min_cos, k=3):
    """[(i, j, cos)] with i < j: each row's k nearest other rows with cosine >= min_cos. Exact, in row
    blocks of ~256 MB; only the scores above the threshold (a tiny share) are sorted."""
    n = len(vecs)
    rows = max(1, (1 << 26) // max(n, 1))
    found = {}
    for s in range(0, n, rows):
        sims = vecs[s:s + rows] @ vecs.T
        sims[np.arange(len(sims)), np.arange(s, s + len(sims))] = -1
        r, c = np.nonzero(sims >= min_cos)
        if not len(r):
            continue
        v = sims[r, c]
        order = np.lexsort((-v, r))
        r, c, v = r[order], c[order], v[order]
        starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
        rank = np.arange(len(r)) - np.repeat(starts, np.diff(np.r_[starts, len(r)]))
        for i, j, x in zip((r[rank < k] + s).tolist(), c[rank < k].tolist(), v[rank < k].tolist()):
            found[(min(i, j), max(i, j))] = round(x, 3)
    return [(i, j, x) for (i, j), x in found.items()]


DOC_HEADER_RE = re.compile(r"^(Video ID|Series|Lecture|Slides): *(.+?) *$", re.M)


def doc_links(docs):
    """Doc -> doc edges (part_of_series, next_lecture, slides_of) from transcript header lines, which sit in
    each transcript's first segment."""
    heads = {}
    for d in docs:
        if d["segments"]:
            fields = dict(DOC_HEADER_RE.findall(d["segments"][0][1][:2000]))
            if "Video ID" in fields:
                heads[d["id"]] = fields
    edges, series = [], defaultdict(list)
    for doc, f in heads.items():
        if f.get("Series"):
            m = re.match(r"\d+(?:\.\d+)?", f.get("Lecture", ""))
            series[f["Series"]].append((float(m.group()) if m else math.inf, doc))
    for name, members in series.items():
        members.sort()
        anchor = members[0][1]
        edges += [{"source": f"doc:{doc}", "target": f"doc:{anchor}", "type": "part_of_series", "series": name}
                  for _, doc in members[1:]]
        numbered = [m for m in members if m[0] != math.inf]
        edges += [{"source": f"doc:{a}", "target": f"doc:{b}", "type": "next_lecture"}
                  for (na, a), (nb, b) in zip(numbered, numbered[1:]) if na != nb]
    by_name = defaultdict(list)
    for d in docs:
        by_name[d["path"].lower()].append(d["id"])
        by_name[d["path"].rsplit("/", 1)[-1].lower()].append(d["id"])
    for doc, f in heads.items():
        target = f.get("Slides", "").strip()
        hits = by_name.get(target.replace("\\", "/").lower(), []) if target and "://" not in target else []
        if len(set(hits)) == 1:
            edges.append({"source": f"doc:{hits[0]}", "target": f"doc:{doc}", "type": "slides_of"})
    return edges


def write_graph(path, nodes, edges):
    """Stream graph.json ({"nodes": [...], "edges": [...]}, one item per line); returns the edge count."""
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for head, items in (('{"nodes": [', nodes), ('],\n"edges": [', edges)):
            f.write(head)
            sep = "\n"
            for item in items:
                f.write(sep + json.dumps(item, ensure_ascii=False))
                sep = ",\n"
                n += head.endswith('"edges": [')
        f.write("\n]}\n")
    tmp.replace(path)
    return n


def build(rebuild=False, refresh_repos=False, use_llm=False, llm_model=LLM_MODEL, llm_max_chunks=500):
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if rebuild:
        rmtree(CACHE_DIR / "text")
        for p in CACHE_DIR.glob("emb_*"):
            p.unlink()
    docs, chunks = collect_chunks(refresh_repos)
    if not chunks:
        return

    lap = _lap_timer(t0)
    lap("load + chunk")

    # entities: local TF-IDF keyphrases, plus optional cached LLM extraction
    chunk_terms = extract_entities(chunks)
    lap("entity extraction")
    llm_names, ent_types, llm_rel = {}, {}, Counter()
    if use_llm:
        llm = llm_enrich(chunks, llm_model, llm_max_chunks)
        for c, terms in zip(chunks, chunk_terms):
            res = llm.get(c["hash"])
            if not res:
                continue
            have = {t for t, _ in terms}
            for e in res["entities"]:
                k = term_key(e["name"])
                if not k:
                    continue
                llm_names.setdefault(k, e["name"].strip())
                ent_types[k] = e["type"].strip().lower()
                if k not in have:
                    terms.append((k, 1.0))
                    have.add(k)
            for r in res["relations"]:
                s, o = term_key(r["source"]), term_key(r["target"])
                if s and o and s != o and s in have and o in have:
                    llm_rel[(s, r["relation"].strip().lower(), o)] += 1

    # Graph-level stages (entity nodes, vectors, synonyms, topics) use only entities chosen in at least
    # ENTITY_MIN_CHUNKS chunks, plus LLM-typed ones; chunks.jsonl still lists every chosen term per chunk.
    n_chunks_of = Counter(t for terms in chunk_terms for t, _ in terms)
    ent_keys = sorted(k for k, m in n_chunks_of.items() if m >= ENTITY_MIN_CHUNKS or k in ent_types)
    ent_pos = {k: i for i, k in enumerate(ent_keys)}
    n_ent = len(ent_keys)
    print(f"  {len(n_chunks_of)} distinct terms; {n_ent} in >= {ENTITY_MIN_CHUNKS} chunks become entities")
    del n_chunks_of
    ent_names = {**llm_names, **entity_names(chunks, ent_keys)}  # the corpus surface form wins, as before
    lap("entity names")

    ent_chunks = defaultdict(list)
    doc_scores = defaultdict(Counter)
    pairs = []
    for c, terms in zip(chunks, chunk_terms):
        c["entities"] = sorted({t for t, _ in terms})
        idx = sorted({ent_pos[t] for t, _ in terms if t in ent_pos})
        for t, s in terms:
            if t in ent_pos:
                ent_chunks[t].append((c["id"], s))
                doc_scores[c["doc"]][t] += s
        pairs.extend(a * n_ent + b for i, a in enumerate(idx) for b in idx[i + 1:])
    del chunk_terms
    pair_ids, weights = np.unique(np.asarray(pairs, np.int64), return_counts=True)
    del pairs
    keep = weights >= COOC_MIN_WEIGHT  # pairs seen together only once are mostly noise, and most of the edges
    cooc = list(zip((pair_ids[keep] // max(n_ent, 1)).tolist(), (pair_ids[keep] % max(n_ent, 1)).tolist(),
                    weights[keep].tolist()))
    print(f"  {len(pair_ids)} co-occurring entity pairs; {len(cooc)} seen in >= {COOC_MIN_WEIGHT} chunks kept")
    del pair_ids, weights, keep
    lap("entity index + co-occurrence")

    # vectors (local model, cached by text hash); loaded after extraction so the two memory peaks don't add up
    emb_cache = EmbeddingCache(EMBED_MODEL)
    chunk_vecs, n_new = emb_cache.embed([embed_input(c) for c in chunks])
    print(f"  embedded {n_new} new chunks ({len(chunks) - n_new} from cache)")
    ent_vecs, n_new = emb_cache.embed([ent_names[k] for k in ent_keys])
    print(f"  embedded {n_new} new entity names ({n_ent - n_new} from cache)")
    emb_cache.save()
    del emb_cache
    # chunk vectors (+ their faiss copy) are written now and freed: the later stages need the memory.
    # They go to .tmp files that replace the live ones together with chunks.jsonl at the end.
    vec_files = ["embeddings.npy", "entity_embeddings.npy"]
    for name, vecs in zip(vec_files, (chunk_vecs, ent_vecs)):
        with open(OUT_DIR / f"{name}.tmp", "wb") as f:
            np.save(f, vecs)
    try:
        import faiss
        index = faiss.IndexFlatIP(chunk_vecs.shape[1])
        index.add(chunk_vecs)
        faiss.write_index(index, str(OUT_DIR / "index.faiss.tmp"))
        vec_files.append("index.faiss")
        del index
    except ImportError:
        pass
    del chunk_vecs
    lap("embeddings")

    # synonyms: exact all-pairs is O(n^2) (~8 min for 300k names here), so only the most-mentioned entities
    sel = np.sort(np.argsort([-len(ent_chunks[k]) for k in ent_keys], kind="stable")[:SIMILAR_MAX_ENTITIES])
    similar = [(int(sel[i]), int(sel[j]), s) for i, j, s in similar_pairs(ent_vecs[sel], SIMILAR_ENTITY_COS)]
    del ent_vecs
    lap(f"synonyms ({len(similar)} pairs among {len(sel)} entities)")

    # topics: Louvain communities over the entity co-occurrence graph (entity positions as nodes)
    import networkx as nx
    from networkx.algorithms.community import louvain_communities
    eg = nx.Graph()
    eg.add_weighted_edges_from(cooc)
    community, topics = {}, []
    if eg.number_of_edges():
        comms = sorted(louvain_communities(eg, weight="weight", seed=42), key=len, reverse=True)
        for cid, members in enumerate(comms):
            for m in members:
                community[ent_keys[m]] = cid
            if len(members) < 3:
                continue
            ranked = [ent_keys[m] for m in sorted(members, key=lambda m: -eg.degree(m, weight="weight"))]
            topics.append({"id": cid, "label": "", "entities": [ent_names[m] for m in ranked[:15]],
                           "size": len(members), "members": ranked})
    del eg
    chunk_doc = {c["id"]: c["doc"] for c in chunks}
    doc_title = {d["id"]: d["title"] for d in docs}
    vocab = {k: len(ent_chunks[k]) for k in ent_keys if " " not in k}
    for t in topics:
        members = t.pop("members")
        t["docs"] = [d for d, _ in Counter(chunk_doc[cid] for m in members for cid, _ in ent_chunks[m]).most_common(5)]
        t["label"] = topic_label([ent_names[m] for m in members[:LABEL_POOL]], [doc_title[d] for d in t["docs"]], vocab)
    del vocab
    lap(f"topics ({len(topics)})")

    entities = []
    for k in ent_keys:
        docs_of = sorted({chunk_doc[cid] for cid, _ in ent_chunks[k]})
        entities.append({"key": k, "name": ent_names[k], "type": ent_types.get(k, "term"),
                         "chunks": len(ent_chunks[k]), "docs": docs_of[:20], "community": community.get(k, -1)})

    # graph.json is streamed: at this scale a list of every node and edge dict would take several GB
    def graph_nodes():
        for d in docs:
            yield {"id": f"doc:{d['id']}", "type": "document", "title": d["title"], "kind": d["kind"],
                   "path": d["path"], "source": d["source"], "n_chunks": d["n_chunks"]}
        for c in chunks:
            yield {"id": f"chunk:{c['id']}", "type": "chunk", "doc": c["doc"], "section": c["section"]}
        for e in entities:
            yield {"id": f"ent:{e['key']}", "type": "entity", **{f: e[f] for f in ("name", "type", "chunks", "community")}}

    links = doc_links(docs)
    if links:
        print(f"  {len(links)} doc links ({', '.join(f'{n} {t}' for t, n in Counter(e['type'] for e in links).items())})")

    def graph_edges():
        for d in docs:
            for t, s in doc_scores[d["id"]].most_common(TERMS_PER_DOC):
                yield {"source": f"doc:{d['id']}", "target": f"ent:{t}", "type": "about", "weight": round(s, 3)}
        yield from links
        prev = None
        for c in chunks:
            yield {"source": f"doc:{c['doc']}", "target": f"chunk:{c['id']}", "type": "contains"}
            if prev and prev["doc"] == c["doc"]:
                yield {"source": f"chunk:{prev['id']}", "target": f"chunk:{c['id']}", "type": "next"}
            prev = c
        for k in ent_keys:
            for cid, s in ent_chunks[k]:
                yield {"source": f"chunk:{cid}", "target": f"ent:{k}", "type": "mentions", "weight": s}
        for a, b, w in cooc:
            yield {"source": f"ent:{ent_keys[a]}", "target": f"ent:{ent_keys[b]}", "type": "co_occurs", "weight": w}
        for a, b, s in similar:
            yield {"source": f"ent:{ent_keys[a]}", "target": f"ent:{ent_keys[b]}", "type": "similar", "weight": s}
        for (s, rel, o), w in llm_rel.items():
            if s in ent_pos and o in ent_pos:
                yield {"source": f"ent:{s}", "target": f"ent:{o}", "type": "relation", "relation": rel, "weight": w}

    # write outputs
    with open(OUT_DIR / "chunks.jsonl.tmp", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({k: c[k] for k in ("id", "doc", "title", "section", "i", "text", "entities")},
                               ensure_ascii=False) + "\n")
    (OUT_DIR / "chunks.jsonl.tmp").replace(OUT_DIR / "chunks.jsonl")
    for name in vec_files:
        (OUT_DIR / f"{name}.tmp").replace(OUT_DIR / name)
    write_json(OUT_DIR / "entities.json", entities)
    n_edges = write_graph(OUT_DIR / "graph.json", graph_nodes(), graph_edges())
    write_json(OUT_DIR / "topics.json", topics, indent=1)
    lap("write chunks, vectors, graph")
    built_at = datetime.now().isoformat(timespec="seconds")
    from kb_index import write_extras
    write_extras(OUT_DIR, chunks, graph_edges(), ent_keys, built_at)
    lap("index extras (entity index + BM25)")
    write_json(OUT_DIR / "manifest.json", {
        "built_at": built_at, "embed_model": EMBED_MODEL,
        "query_prefix": QUERY_PREFIX, "llm_model": llm_model if use_llm else None,
        "counts": {"documents": len(docs), "chunks": len(chunks), "entities": len(entities), "edges": n_edges,
                   "topics": len(topics)},
        "documents": [{k: d[k] for k in ("id", "title", "kind", "path", "source", "n_chunks")} for d in docs],
    }, indent=1)
    write_summary(docs, doc_scores, ent_names, topics, len(chunks), len(entities))
    if (OUT_DIR / "taxonomy.json").exists():  # topic hubs: label new chunks against the frozen prototypes
        try:
            import kb_topics
            kb_topics.assign(OUT_DIR)
        except Exception as e:  # the index itself is written; labels can be redone with kb_topics.py assign
            print(f"  ! topic assignment failed ({e!r}); run: python kb_topics.py assign")
        lap("topic hub assignment")
    print(f"Built {len(docs)} docs, {len(chunks)} chunks, {len(entities)} entities, {n_edges} edges, "
          f"{len(topics)} topics in {time.time() - t0:.1f}s -> {OUT_DIR}")


def write_summary(docs, doc_scores, ent_names, topics, n_chunks, n_entities):
    lines = [
        "# Knowledge Base Summary",
        f"_Auto-generated {datetime.now():%Y-%m-%d %H:%M} by build_knowledge.py - do not edit._",
        "",
        f"{len(docs)} documents, {n_chunks} chunks, {n_entities} entities.",
        'Search: `python query_knowledge.py "question" -k 5`  |  '
        'Entity: `--entity "name"`  |  Topics: `--topics`',
        "",
        "## Documents",
    ]
    for d in docs:
        top = ", ".join(ent_names[t] for t, _ in doc_scores[d["id"]].most_common(8))
        lines.append(f"- **{d['title']}** ({d['kind']}, {d['n_chunks']} chunks): {top}")
    if topics:
        lines += ["", "## Topics"]
        lines += [f"- {', '.join(t['entities'][:8])}" for t in topics[:25]]
    (OUT_DIR / "KNOWLEDGE_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- add

def _unique_dest(name: str, root: Path = RAW_DIR) -> Path:
    dest = root / name
    stem, suffix, n = dest.stem, dest.suffix, 2
    while dest.exists():
        dest = root / f"{stem}_{n}{suffix}"
        n += 1
    return dest


def _slug(text: str, n: int = 60) -> str:
    return re.sub(r"[^\w-]+", "_", text.strip())[:n].strip("_") or "item"


def add(items, text=None, name=None, move=False, dest_dir=None):
    if dest_dir and (Path(dest_dir).anchor or ".." in Path(dest_dir).parts):
        sys.exit(f"--dest must be a relative subfolder inside Knowledge_Raw, got: {dest_dir}")
    root = RAW_DIR / dest_dir if dest_dir else RAW_DIR
    root.mkdir(parents=True, exist_ok=True)
    existing = {sha(p.read_bytes()): p for p in RAW_DIR.rglob("*") if p.is_file()}
    for item in items:
        m = GITHUB_RE.match(item)
        if m:
            owner, repo = m.group(1), m.group(2).removesuffix(".git")
            dest = root / f"github_{owner}__{repo}.txt"
            dest.write_text(f"https://github.com/{owner}/{repo}\n", encoding="utf-8")
            print(f"  + {dest.relative_to(RAW_DIR).as_posix()}")
        elif re.match(r"https?://", item):
            import requests
            r = requests.get(item, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            if "pdf" not in r.headers.get("content-type", "") and not r.content.startswith(b"%PDF"):
                print(f"  ! {item} is not a PDF or GitHub repo; save its text with `add --text` instead")
                continue
            fname = _slug(name or item.rstrip("/").split("/")[-1].removesuffix(".pdf")) + ".pdf"
            dest = _unique_dest(fname, root)
            dest.write_bytes(r.content)
            print(f"  + {dest.relative_to(RAW_DIR).as_posix()}")
        else:
            src = Path(item).expanduser().resolve()
            if not src.is_file():
                print(f"  ! not found: {item}")
                continue
            h = sha(src.read_bytes())
            if h in existing:
                print(f"  = {src.name} already in Knowledge_Raw as {existing[h].relative_to(RAW_DIR).as_posix()}")
                if move and existing[h].resolve() != src:
                    src.unlink()
                continue
            dest = _unique_dest(src.name, root)
            (shutil.move if move else shutil.copy2)(str(src), str(dest))
            existing[h] = dest
            print(f"  + {dest.relative_to(RAW_DIR).as_posix()}{' (moved)' if move else ''}")
    if text is not None:
        if text == "-":
            text = sys.stdin.read()
        if text.strip():
            dest = _unique_dest(_slug(name or " ".join(text.split()[:8])) + ".txt", root)
            dest.write_text(text, encoding="utf-8")
            print(f"  + {dest.relative_to(RAW_DIR).as_posix()}")


# ----------------------------------------------------------------------------- GPU offload (don't run during a build)
# Kaggle walkthrough: gpu_offload/KAGGLE_STEPS.md

def export_missing(out_path):
    _, chunks = collect_chunks()
    todo = EmbeddingCache(EMBED_MODEL).missing([embed_input(c) for c in chunks])
    with open(out_path, "w", encoding="utf-8") as f:
        for k, t in todo.items():
            f.write(json.dumps({"key": k, "text": t}, ensure_ascii=False) + "\n")
    print(f"  wrote {len(todo)} uncached chunks to {out_path} (model {EMBED_MODEL})")


def import_vectors(src, keys_path=None):
    """Merge embed_on_gpu.py output: one .npy + its keys .json, or a folder of <stem>.npy + <stem>_keys.json parts.
    float16 vectors (smaller download) are widened to float32 and re-normalized."""
    src = Path(src)
    pairs = [(p, p.with_name(f"{p.stem}_keys.json")) for p in sorted(src.glob("*.npy"))] if src.is_dir() \
        else [(src, Path(keys_path) if keys_path else src.with_name(f"{src.stem}_keys.json"))]
    if not pairs:
        sys.exit(f"no .npy files in {src}")
    cache = EmbeddingCache(EMBED_MODEL)
    known = set(cache.index)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    n_new = n_old = 0
    for vecs_path, kpath in pairs:
        vecs = np.load(vecs_path).astype(np.float32)
        meta = read_json(kpath, {})
        keys = meta.get("keys", [])
        if meta.get("model") != EMBED_MODEL:
            sys.exit(f"{kpath.name}: model mismatch: {meta.get('model')!r} != {EMBED_MODEL!r}")
        if vecs.ndim != 2 or vecs.shape != (len(keys), 384):
            sys.exit(f"{vecs_path.name}: expected {len(keys)} x 384 vectors, got {vecs.shape}")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        if not np.allclose(norms, 1, atol=1e-2):
            sys.exit(f"{vecs_path.name}: vectors are not normalized (encode with normalize_embeddings=True)")
        vecs /= norms
        new = [i for i, k in enumerate(keys) if k not in known]
        # written straight to checkpoint parts (not EmbeddingCache.add, whose vstack per slice is quadratic)
        for s in range(0, len(new), EMBED_SLICE):
            rows = new[s:s + EMBED_SLICE]
            save_npz(CACHE_DIR / f"emb_{cache.slug}_part_{keys[rows[0]]}.npz", [keys[i] for i in rows], vecs[rows])
        known.update(keys)
        n_new, n_old = n_new + len(new), n_old + len(keys) - len(new)
        print(f"  {vecs_path.name}: {len(new)} new vectors")
    print(f"  imported {n_new} vectors ({n_old} already cached); run a build to use them")


def export_scanned(zip_path):
    """Zip the PDFs that yield no text (scanned/image-only), with paths relative to Knowledge_Raw, for ocr_on_gpu.py."""
    pdfs = sorted(p for p in RAW_DIR.rglob("*.pdf") if p.is_file()
                  and not any(part.startswith((".", "~$")) for part in p.relative_to(RAW_DIR).parts))
    scanned = []
    for p in pdfs:
        try:
            if not any(d["segments"] for d in load_raw_file(p, False)):
                scanned.append(p)
        except Exception as e:
            print(f"  ! skipped {p.relative_to(RAW_DIR).as_posix()}: {e.__class__.__name__}: {e}")
    Path(zip_path).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:  # PDFs are already compressed
        for p in scanned:
            z.write(p, p.relative_to(RAW_DIR).as_posix())
            print(f"  + {p.relative_to(RAW_DIR).as_posix()}")
    print(f"  {len(scanned)} of {len(pdfs)} PDFs have no text -> {zip_path}")


def import_ocr(zip_path):
    """Store ocr_on_gpu.py results as cache/ocr/<sha256 of the PDF>.json; the next build uses them in load_pdf."""
    out = CACHE_DIR / "ocr"
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            try:
                rec = json.loads(z.read(name))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                print(f"  ! {name}: not valid JSON ({e})")
                continue
            src, pages = (rec.get("source_sha"), rec.get("pages")) if isinstance(rec, dict) else (None, None)
            if not (isinstance(src, str) and re.fullmatch(r"[0-9a-f]{64}", src) and isinstance(pages, list)
                    and all(isinstance(t, str) for t in pages)):
                print(f"  ! {name}: needs source_sha (sha256 hex) and pages (list of strings), skipped")
                continue
            write_json(out / f"{src}.json", rec)
            n += 1
    print(f"  stored OCR for {n} PDFs in {out}; run a build to index them")


def export_docling(zip_path):
    """Zip the PDFs with pages queued for Docling, plus queue.json ({sha256: {path, pages}}), for docling_pages.py.
    Pages already in cache/docling/ are left out."""
    queue = {}
    for line in DOCLING_QUEUE.read_text(encoding="utf-8").splitlines() if DOCLING_QUEUE.exists() else ():
        rec = json.loads(line)
        done = set(read_json(CACHE_DIR / "docling" / f"{rec['sha256']}.json", {}).get("pages") or {})
        pages = sorted({int(p) for p in rec["pages"]} - {int(p) for p in done})
        if pages and (RAW_DIR / rec["path"]).is_file():
            queue[rec["sha256"]] = {"path": rec["path"], "pages": pages}
    Path(zip_path).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("queue.json", json.dumps(queue, indent=1))
        for q in queue.values():
            z.write(RAW_DIR / q["path"], q["path"])
    n_pages = sum(len(q["pages"]) for q in queue.values())
    print(f"  {len(queue)} PDFs, {n_pages} flagged pages -> {zip_path}")


def import_docling(src):
    """Store docling_pages.py results (<sha256>.json in a zip or folder) as cache/docling/; the next build re-extracts
    those PDFs with the Docling pages in place. Results merge with pages imported earlier."""
    src = Path(src)
    if src.is_dir():
        items = [(p.name, p.read_bytes()) for p in src.glob("*.json")]
    else:
        with zipfile.ZipFile(src) as z:
            items = [(n, z.read(n)) for n in z.namelist() if n.endswith(".json")]
    n = 0
    for name, data in items:
        try:
            rec = json.loads(data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        sha_ = rec.get("source_sha") if isinstance(rec, dict) else None
        pages = rec.get("pages") if isinstance(rec, dict) else None
        if not (isinstance(sha_, str) and re.fullmatch(r"[0-9a-f]{64}", sha_) and isinstance(pages, dict)
                and all(isinstance(t, str) for t in pages.values())):
            print(f"  ! {name}: needs source_sha (sha256 hex) and pages ({{page: markdown}}), skipped")
            continue
        out = CACHE_DIR / "docling" / f"{sha_}.json"
        old = read_json(out, {}).get("pages") or {}
        write_json(out, {**rec, "pages": {**old, **pages}})
        n += 1
    print(f"  stored Docling pages for {n} PDFs; run a build to index them")


# ----------------------------------------------------------------------------- cli

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argv = sys.argv[1:]
    if argv[:1] == ["export-missing"] and len(argv) == 2:
        return export_missing(argv[1])
    if argv[:1] == ["import-vectors"] and len(argv) in (2, 3):
        return import_vectors(*argv[1:])
    if argv[:1] == ["export-scanned"] and len(argv) == 2:
        return export_scanned(argv[1])
    if argv[:1] == ["import-ocr"] and len(argv) == 2:
        return import_ocr(argv[1])
    if argv[:1] == ["export-docling"] and len(argv) == 2:
        return export_docling(argv[1])
    if argv[:1] == ["import-docling"] and len(argv) == 2:
        return import_docling(argv[1])
    if argv == ["index-extras"]:
        from kb_index import build_from_outputs
        return build_from_outputs(OUT_DIR)
    adding = bool(argv) and argv[0] == "add"
    ap = argparse.ArgumentParser(description="Build the local knowledge graph + vector index.")
    if adding:
        argv = argv[1:]
        ap.add_argument("items", nargs="*", help="files, GitHub URLs or PDF URLs to add to Knowledge_Raw")
        ap.add_argument("--text", help="pasted text to save as a .txt (use - to read stdin)")
        ap.add_argument("--name", help="file name for --text / PDF URL")
        ap.add_argument("--move", action="store_true", help="move files instead of copying")
        ap.add_argument("--no-build", action="store_true", help="only add, don't rebuild")
        ap.add_argument("--dest", help="subfolder of Knowledge_Raw to add into (created if needed), e.g. Topic_Name")
    ap.add_argument("--rebuild", action="store_true", help="ignore extraction/embedding caches")
    ap.add_argument("--refresh-repos", action="store_true", help="re-clone GitHub repos to pick up new commits")
    ap.add_argument("--llm", action="store_true", help="enrich graph with Claude-extracted entities/relations (paid, cached)")
    ap.add_argument("--llm-model", default=LLM_MODEL)
    ap.add_argument("--llm-max-chunks", type=int, default=500, help="cap on uncached chunks sent to Claude per build")
    args = ap.parse_args(argv)
    if adding:
        add(args.items, args.text, args.name, args.move, args.dest)
        if args.no_build:
            return
    with build_lock():
        build(args.rebuild, args.refresh_repos, args.llm, args.llm_model, args.llm_max_chunks)


BUILD_LOCK = Path(os.environ.get("KB_BUILD_LOCK") or Path(__file__).resolve().parent / ".build.lock")  # tests use their own


def _pid_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes   # os.kill(pid, 0) would terminate the process on Windows
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
    k32.CloseHandle(h)
    return bool(ok) and code.value == 259   # STILL_ACTIVE


class build_lock:
    """Refuse to start a second build while one is running (two builds write the same output files)."""

    def __enter__(self):
        for _ in range(2):
            try:
                fd = os.open(BUILD_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    pid = int(BUILD_LOCK.read_text().strip() or 0)
                except (OSError, ValueError):
                    pid = 0
                if pid and _pid_alive(pid):
                    sys.exit(f"Another knowledge build is running (pid {pid}); wait for it to finish. "
                             f"Lock: {BUILD_LOCK}")
                BUILD_LOCK.unlink(missing_ok=True)   # stale lock from a build that died
        sys.exit(f"Could not take the build lock {BUILD_LOCK}.")

    def __exit__(self, *exc):
        BUILD_LOCK.unlink(missing_ok=True)
        return False


if __name__ == "__main__":
    main()

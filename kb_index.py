"""Retrieval side-indexes, built from the main build's outputs without re-embedding anything.

  bm25/               BM25 index (bm25s) over "title section text" of every chunk, in chunks.jsonl order
  entity_index.npz    entity -> chunk postings and entity <-> entity edges as CSR arrays, so queries
                      never parse graph.json
  extras.json         built_at of the manifest these were built from (stale extras are ignored)

`python build_knowledge.py index-extras` rebuilds them from Knowledge_Vectorized/; a normal build
writes them at the end from what it already holds in memory.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

BM25_DIR = "bm25"
ENT_FILE = "entity_index.npz"
EXTRAS_FILE = "extras.json"
EDGE_TYPES = ("co_occurs", "similar", "relation")  # entity <-> entity edge types, by code 0/1/2


def bm25_text(c) -> str:
    return f"{c['title']} {c['section']}\n{c['text']}"


def _stemmer():
    import Stemmer
    return Stemmer.Stemmer("english")


def bm25_tokenize(texts, return_ids: bool):
    import bm25s
    return bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer(), return_ids=return_ids, show_progress=False)


class BM25:
    """Thin wrapper: load once, score one query against every chunk."""

    def __init__(self, path: Path):
        import bm25s
        self.model = bm25s.BM25.load(str(path), show_progress=False)
        self.stemmer = _stemmer()

    def scores(self, query: str) -> np.ndarray | None:
        import bm25s
        toks = bm25s.tokenize(query, stopwords="en", stemmer=self.stemmer, return_ids=False, show_progress=False)[0]
        ids = self.model.get_tokens_ids(toks)
        if not ids:
            return None
        return self.model.get_scores(ids)


def entity_index(edges, chunk_pos: dict, ent_pos: dict):
    """CSR arrays from graph edges: ec_* = entity -> (chunk position, weight) via `mentions`;
    ee_* = entity -> neighbour entity (both directions; ee_out marks the stored edge's source side)."""
    n_ent = len(ent_pos)
    m_ent, m_pos, m_w = [], [], []
    e_src, e_dst, e_type, e_w, e_rel = [], [], [], [], []
    rel_names, rel_code = [], {}
    codes = {t: i for i, t in enumerate(EDGE_TYPES)}
    for e in edges:
        t = e["type"]
        if t == "mentions":
            m_ent.append(ent_pos[e["target"][4:]])
            m_pos.append(chunk_pos[e["source"][6:]])
            m_w.append(e.get("weight", 0))
        elif t in codes:
            e_src.append(ent_pos[e["source"][4:]])
            e_dst.append(ent_pos[e["target"][4:]])
            e_type.append(codes[t])
            e_w.append(e.get("weight", 1))
            if t == "relation":
                rel = e["relation"]
                if rel not in rel_code:
                    rel_code[rel] = len(rel_names)
                    rel_names.append(rel)
                e_rel.append(rel_code[rel])
            else:
                e_rel.append(-1)

    def csr(keys, n):
        keys = np.asarray(keys, dtype=np.int64)
        order = np.argsort(keys, kind="stable")
        ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(keys, minlength=n), out=ptr[1:])
        return order, ptr

    order, ec_ptr = csr(m_ent, n_ent)
    out = {"ec_ptr": ec_ptr, "ec_pos": np.asarray(m_pos, np.int32)[order], "ec_w": np.asarray(m_w, np.float32)[order]}
    src, dst = np.asarray(e_src, np.int32), np.asarray(e_dst, np.int32)
    both = lambda a, dtype: np.concatenate([np.asarray(a, dtype)] * 2)
    order, ee_ptr = csr(np.concatenate([src, dst]), n_ent)
    out.update(ee_ptr=ee_ptr, ee_nbr=np.concatenate([dst, src])[order],
               ee_type=both(e_type, np.int8)[order], ee_w=both(e_w, np.float32)[order],
               ee_rel=both(e_rel, np.int32)[order],
               ee_out=np.concatenate([np.ones(len(src), bool), np.zeros(len(src), bool)])[order])
    return out, rel_names


def write_extras(out_dir: Path, chunks, edges, ent_keys, built_at: str):
    """Write bm25/, entity_index.npz and extras.json. `chunks` are dicts with id/title/section/text."""
    t0 = time.time()
    chunk_pos = {c["id"]: i for i, c in enumerate(chunks)}
    arrays, rel_names = entity_index(edges, chunk_pos, {k: i for i, k in enumerate(ent_keys)})
    tmp = out_dir / (ENT_FILE + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(out_dir / ENT_FILE)
    has_bm25 = False
    try:
        import bm25s
    except ImportError:
        print("  ! bm25s not installed (pip install bm25s PyStemmer); skipping the BM25 index")
    else:
        retriever = bm25s.BM25()
        retriever.index(bm25_tokenize([bm25_text(c) for c in chunks], return_ids=True), show_progress=False)
        tmp_dir = out_dir / (BM25_DIR + ".tmp")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        retriever.save(str(tmp_dir), show_progress=False)
        shutil.rmtree(out_dir / BM25_DIR, ignore_errors=True)
        tmp_dir.replace(out_dir / BM25_DIR)
        has_bm25 = True
    (out_dir / EXTRAS_FILE).write_text(json.dumps(
        {"built_at": built_at, "n_chunks": len(chunks), "bm25": has_bm25, "relations": rel_names}), encoding="utf-8")
    print(f"  index extras: entity index{' + BM25' if has_bm25 else ''} for {len(chunks)} chunks "
          f"in {time.time() - t0:.1f}s")


def graph_edges(path: Path, types=None):
    """Edges of graph.json (optionally only `types`), streamed: a build writes one node/edge per line,
    so the multi-GB file is never parsed whole. Older single-line files are parsed whole."""
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        head = f.readline()
        if head.strip() != '{"nodes": [':
            edges = json.loads(head + f.read())["edges"]
        else:
            edges = (json.loads(line.rstrip().rstrip(",")) for line in f if line.startswith('{"source"'))
        for e in edges:
            if types is None or e["type"] in types:
                yield e


def build_from_outputs(out_dir: Path):
    """The `index-extras` post-step: rebuild the side-indexes from an existing build's files."""
    from build_knowledge import read_json
    manifest = read_json(out_dir / "manifest.json", None)
    if not manifest:
        sys.exit(f"No build found in {out_dir} - run build_knowledge.py first")
    with open(out_dir / "chunks.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    ent_keys = [e["key"] for e in read_json(out_dir / "entities.json", [])]
    edges = graph_edges(out_dir / "graph.json", {"mentions", *EDGE_TYPES})
    write_extras(out_dir, chunks, edges, ent_keys, manifest["built_at"])


def load_extras(out_dir: Path, manifest):
    """(entity arrays, relation names, BM25 or None) if the extras match this build, else None."""
    meta = json.loads((out_dir / EXTRAS_FILE).read_text(encoding="utf-8")) if (out_dir / EXTRAS_FILE).exists() else None
    if not meta or meta.get("built_at") != manifest.get("built_at"):
        if meta:
            print("  ! index extras are stale; run: python build_knowledge.py index-extras", file=sys.stderr)
        return None
    with np.load(out_dir / ENT_FILE) as z:
        arrays = {k: z[k] for k in z.files}
    bm25 = BM25(out_dir / BM25_DIR) if meta.get("bm25") else None
    return arrays, meta.get("relations", []), bm25

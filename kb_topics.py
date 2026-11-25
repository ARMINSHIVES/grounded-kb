"""Topic hubs: a category hierarchy over the knowledge base, with chunks and documents assigned by meaning.

  python kb_topics.py build        # (re)build taxonomy.json, prototypes and assignments (~5-10 min CPU)
  python kb_topics.py assign       # incremental: score only new chunks against the frozen prototypes
  python kb_topics.py reports      # hub summaries (hub_reports.jsonl) via `claude -p` (kb_hubs.py)
  python kb_topics.py export       # topic_graph.json for the console + taxonomy_outline.md

A normal `build_knowledge.py` run calls `assign` at the end once taxonomy.json exists.

Method (from the author's research notes on knowledge organization, not published):
  * bge-small vectors are anisotropic (mean-vector norm 0.76), so every score uses centered vectors
    x' = normalize(x - mu), mu = mean of all chunk vectors (frozen per taxonomy version).
  * A topic prototype starts from its seed texts (label, aliases, seed phrases, children's labels): the
    top SEED_TOPK chunks of each seed by plain retrieval cosine, averaged in centered space; then one refinement
    step averages the topic's top REFINE_TOPK chunks under that prototype. Folder centroids are never used.
  * A node the KB doesn't hold is left out: if the mean retrieval cosine of the top chunks for its label and
    description is below SEED_MIN_COS (measured: covered topics 0.75-0.90, absent OpenAlex fields such as
    Dentistry 0.60-0.68) and no descendant passes, it is marked unsupported. Curated nodes always count.
  * Chunks are ranked against topics by centered cosine s (comparable across topics); the per-topic z-score
    (corpus mean/sd of s) is a second gate, because a narrow topic's z inflates fast.
  * Documents first: a doc gets topic t if >= DOC_MIN_HITS chunks (or >= DOC_MIN_FRAC of its chunks) have
    z >= DOC_TAU, or t is the best match for the doc's centroid. Then chunks: up to MAX_LABELS topics with
    s >= S_MIN, z >= TAU and s within DELTA of the chunk's best s (DOC_BOOST / ALIAS_BOOST added when the doc
    has t or the chunk names an alias of t), dropping a topic when a descendant is also kept. "negative"
    seeds (financial derivatives for calculus derivatives) are competing prototypes, never labels.
  * Labels are stored on the most specific node; ancestors get members by propagation. Nodes with fewer
    than MIN_CHUNKS members or MIN_DOCS docs are marked "empty" (kept, ids never reused).

Files in Knowledge_Vectorized/: taxonomy.json, topic_prototypes.npy, topic_stats.json, assignments.npz,
hub_reports.jsonl, taxonomy_changelog.jsonl; human edits go in taxonomy_overrides.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(AGENT_DIR))
from build_knowledge import EMBED_MODEL, OUT_DIR, QUERY_PREFIX, load_embedder, read_json, term_key, write_json  # noqa: E402

SOURCES = AGENT_DIR / "taxonomy_sources"
OVERRIDES = AGENT_DIR / "taxonomy_overrides.json"
TAX_FILE, PROTO_FILE, STATS_FILE, ASSIGN_FILE = "taxonomy.json", "topic_prototypes.npy", "topic_stats.json", "assignments.npz"
CHANGELOG = "taxonomy_changelog.jsonl"

SEED_TOPK = 40        # chunks taken per seed phrase by retrieval cosine
REFINE_TOPK = 300     # chunks averaged in the refinement step
STATS_SAMPLE = 100_000
K_CAND = 8            # candidate topics kept per chunk (enough to re-select after masking empty nodes)
BLOCK = 50_000
S_MIN, TAU, DELTA, MAX_LABELS = 0.15, 1.0, 0.05, 3  # tuned on the 950k-chunk KB (eval/run_hub_eval.py)
# Labels with cosine >= STRONG_COS count as hub members (hub sizes, --hub, --topic). Weaker labels (mostly code and
# boilerplate, judged precision under 10% in a 50-chunk sample) are kept only so each chunk has a nearest topic.
STRONG_COS = 0.33
DOC_TAU, DOC_MIN_HITS, DOC_MIN_FRAC = 3.0, 5, 0.02
DOC_LABEL_SHARE = 0.25
DOC_BOOST, ALIAS_BOOST = 0.02, 0.02  # cosine units
SEED_MIN_COS = 0.69
MIN_CHUNKS, MIN_DOCS = 30, 2
NEG = "#neg"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


# ---------------------------------------------------------------- taxonomy

def seed_nodes():
    """Nodes from OpenAlex + MSC2020 + the curated list, before overrides and history are applied."""
    import csv
    import topic_seeds as S
    oa = json.loads((SOURCES / "openalex_compact.json").read_text(encoding="utf-8"))
    nodes = []

    def add(**n):
        n.setdefault("aliases", [])
        n.setdefault("seeds", [])
        n.setdefault("negative", [])
        n.setdefault("related", [])
        n.setdefault("crosswalk", {})
        n.setdefault("broader", [n["parent"]] if n.get("parent") else [])
        nodes.append(n)

    for d in oa["domains"]:
        add(id=S.DOMAIN_SLUGS[d["id"]], label=d["name"], parent=None, description=d["description"],
            crosswalk={"openalex": f"domains/{d['id']}"}, source="openalex")
    for f in oa["fields"]:
        add(id=S.FIELD_SLUGS[f["id"]], label=f["name"], parent=S.DOMAIN_SLUGS[f["domain"]], description=f["description"],
            crosswalk={"openalex": f"fields/{f['id']}"}, source="openalex")
    for s in oa["subfields"]:
        if s["field"] not in S.SUBFIELD_FIELDS:
            continue
        nid = S.SUBFIELD_SLUGS.get(s["id"]) or f"{S.FIELD_SLUGS[s['field']]}.{slug(s['name'])}"
        cw = {"openalex": f"subfields/{s['id']}"}
        if s.get("wikidata"):
            cw["wikidata"] = s["wikidata"]
        add(id=nid, label=s["name"], parent=S.FIELD_SLUGS[s["field"]], description=s["description"],
            aliases=list(s["alt"]), crosswalk=cw, source="openalex")
    msc_csv = SOURCES / "MSC_2020.csv"
    rows = []
    if msc_csv.exists():
        with open(msc_csv, encoding="utf-8", errors="replace") as f:
            rows = list(csv.reader(f, delimiter="\t"))[1:]
    else:
        print("  ! taxonomy_sources/MSC_2020.csv missing (python scripts/fetch_msc2020.py): no MSC math classes")
    clean = lambda t: re.sub(r"\s*\[See also.*?\]|\s*\{.*?\}", "", t).strip()
    for code, text, _ in rows:
        if code.endswith("-XX") and code[:2] in S.MSC_GROUP:
            subs = [clean(t) for c, t, _ in rows if re.fullmatch(code[:2] + r"[A-Z]xx", c)]
            add(id=f"math.msc{code[:2]}", label=clean(text), parent=S.MSC_GROUP[code[:2]],
                aliases=S.MSC_ALIASES.get(code[:2], []), seeds=[s for s in subs if s][:12], crosswalk={"msc": [code]},
                source="msc2020")
    have = {n["id"] for n in nodes} | {n["id"] for n in S.CURATED}
    for n in S.CURATED:
        parent = n.get("parent")
        if parent and parent.startswith("math.msc") and parent not in have:
            parent = S.MSC_GROUP[parent[len("math.msc"):]]
        related = [r for r in n.get("related", ()) if r in have]
        add(**{**n, "parent": parent, "related": related, "source": "curated"})
    return nodes


def node_texts(n, children):
    """Seed phrases that define a node: its label/description/aliases/seeds and its children's labels."""
    head = n["label"] + (f": {n['description']}" if n.get("description") else "")
    return list(dict.fromkeys([head, *n["aliases"], *n["seeds"], *(c["label"] for c in children)]))


def merge_history(new_nodes, old_tax, overrides):
    """Apply overrides; keep every old id (deprecated if gone from the seeds); bump the version if anything changed."""
    by_id = {n["id"]: n for n in new_nodes}
    for nid, ov in overrides.get("nodes", {}).items():
        if nid in by_id:
            by_id[nid].update(ov)
        else:
            by_id[nid] = {"id": nid, "aliases": [], "seeds": [], "negative": [], "related": [], "crosswalk": {},
                          "broader": [ov["parent"]] if ov.get("parent") else [], "source": "override", **ov}
    old = {n["id"]: n for n in (old_tax or {}).get("nodes", [])}
    version = (old_tax or {}).get("version", 0)
    sig = lambda n: hashlib.sha1(json.dumps({k: n.get(k) for k in ("label", "parent", "broader", "aliases", "seeds", "negative",
                                                                   "description", "status")}, sort_keys=True).encode()).hexdigest()
    for n in by_id.values():
        n.setdefault("status", "active")
    changes = []
    for nid, n in by_id.items():
        if nid not in old:
            changes.append({"op": "added", "id": nid})
        elif sig(n) != old[nid].get("sig"):
            changes.append({"op": "moved" if n.get("parent") != old[nid].get("parent") else "changed", "id": nid})
    for nid, o in old.items():
        if nid not in by_id:
            by_id[nid] = {**o, "status": o.get("status") if o.get("status") in ("deprecated", "replaced") else "deprecated"}
            if o.get("status") not in ("deprecated", "replaced"):
                changes.append({"op": "deprecated", "id": nid})
    new_version = version + 1 if changes or not old_tax else version
    for n in by_id.values():
        n["sig"] = sig(n)
        n["version_added"] = old.get(n["id"], {}).get("version_added", new_version)
    nodes = list(by_id.values())
    check_dag(nodes)
    return nodes, new_version, changes


def check_dag(nodes):
    ids = {n["id"] for n in nodes}
    parents = {}
    for n in nodes:
        n["broader"] = list(dict.fromkeys([*( [n["parent"]] if n.get("parent") else []), *n.get("broader", [])]))
        n["primary_parent"] = n.get("parent")
        missing = [p for p in n["broader"] if p not in ids]
        if missing:
            raise ValueError(f"topic {n['id']} has unknown parent(s) {missing}")
        parents[n["id"]] = n["broader"]
    state = {}

    def visit(u, path):
        if state.get(u) == 1:
            raise ValueError(f"cycle in taxonomy: {' -> '.join(path + [u])}")
        if state.get(u) == 2:
            return
        state[u] = 1
        for p in parents[u]:
            visit(p, path + [u])
        state[u] = 2
    for u in parents:
        visit(u, [])
    level = {}

    def lv(u):
        if u not in level:
            level[u] = 0 if not parents[u] else 1 + min(lv(p) for p in parents[u])
        return level[u]
    for n in nodes:
        n["level"] = lv(n["id"])


def ancestor_matrix(nodes):
    """A[i, j] = node j is a proper ancestor of node i (over all `broader` links)."""
    pos = {n["id"]: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)), dtype=bool)
    par = [[pos[p] for p in n["broader"]] for n in nodes]

    def fill(i, seen):
        for p in par[i]:
            if not A[i, p]:
                A[i, p] = True
                fill(p, seen)
                A[i] |= A[p]
    for i in range(len(nodes)):
        fill(i, None)
    return A


# ---------------------------------------------------------------- corpus access

def chunk_meta(out_dir: Path, keep_keys=frozenset()):
    """(chunk ids, doc index per chunk, doc ids, entity keys per chunk that are in keep_keys), from chunks.jsonl."""
    ids, docs, ents, doc_pos = [], [], [], {}
    with open(out_dir / "chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            head, _, tail = line.partition(', "title": ')
            try:
                h = json.loads(head + "}")
            except json.JSONDecodeError:
                h = json.loads(line)
            ids.append(h["id"])
            docs.append(doc_pos.setdefault(h["doc"], len(doc_pos)))
            ents.append([k for k in json.loads(line.rstrip().rsplit('"entities": ', 1)[1][:-1]) if k in keep_keys]
                        if keep_keys else [])
    return np.array(ids, dtype="S16"), np.array(docs, dtype=np.int32), list(doc_pos), ents


def center(X, mu):
    X = np.asarray(X, dtype=np.float32) - mu
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def global_mean(E):
    mu = np.zeros(E.shape[1], dtype=np.float64)
    for i in range(0, len(E), BLOCK):
        mu += np.asarray(E[i:i + BLOCK], dtype=np.float64).sum(0)
    return (mu / len(E)).astype(np.float32)


def top_rows(E, mu, P, k, rows=None):
    """Indices of the k best chunks per prototype row of P (centered scores), streaming over E."""
    rows = np.arange(len(E)) if rows is None else rows
    best_s = np.full((len(P), 0), -np.inf, dtype=np.float32)
    best_i = np.zeros((len(P), 0), dtype=np.int64)
    for i in range(0, len(rows), BLOCK):
        r = rows[i:i + BLOCK]
        S = P @ center(E[r], mu).T
        kk = min(k, S.shape[1])
        j = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        best_s = np.concatenate([best_s, np.take_along_axis(S, j, 1)], 1)
        best_i = np.concatenate([best_i, r[j]], 1)
        if best_s.shape[1] > k:
            j = np.argpartition(-best_s, k - 1, axis=1)[:, :k]
            best_s, best_i = np.take_along_axis(best_s, j, 1), np.take_along_axis(best_i, j, 1)
    return best_i


def prototypes(E, mu, texts_per_row, embed):
    """(centered prototype per row, support per row). Prototype: seed retrieval, then one refinement over the
    row's top chunks. Support: mean retrieval cosine of the top 20 chunks for the row's first text."""
    seed_topk, refine_topk = SEED_TOPK, REFINE_TOPK
    flat = [t for ts in texts_per_row for t in ts]
    Q = embed(flat)  # raw query vectors: retrieval cosine picks the seed chunks
    owner = np.repeat(np.arange(len(texts_per_row)), [len(ts) for ts in texts_per_row])
    seed_idx = top_rows_raw(E, Q, seed_topk)
    first = np.r_[0, np.cumsum([len(ts) for ts in texts_per_row])[:-1]]
    support = np.array([np.sort(np.asarray(E[np.sort(seed_idx[f])], dtype=np.float32) @ Q[f])[::-1][:20].mean()
                        for f in first])
    P0 = np.zeros((len(texts_per_row), E.shape[1]), dtype=np.float32)
    for r in range(len(texts_per_row)):
        idx = np.unique(seed_idx[owner == r].ravel())
        P0[r] = center(E[np.sort(idx)], mu).mean(0)
    P0 /= np.linalg.norm(P0, axis=1, keepdims=True)
    top = top_rows(E, mu, P0, refine_topk)
    P = np.stack([center(E[np.sort(top[r])], mu).mean(0) for r in range(len(P0))]) + P0
    return (P / np.linalg.norm(P, axis=1, keepdims=True)).astype(np.float32), support


def top_rows_raw(E, Q, k):
    """Top-k chunks per query by plain cosine (the retrieval ranking)."""
    if len(Q) > 512:  # bounds the score block at 512 x BLOCK floats
        return np.concatenate([top_rows_raw(E, Q[i:i + 512], k) for i in range(0, len(Q), 512)])
    best_s = np.full((len(Q), 0), -np.inf, dtype=np.float32)
    best_i = np.zeros((len(Q), 0), dtype=np.int64)
    for i in range(0, len(E), BLOCK):
        S = Q @ np.asarray(E[i:i + BLOCK], dtype=np.float32).T
        kk = min(k, S.shape[1])
        j = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        best_s = np.concatenate([best_s, np.take_along_axis(S, j, 1)], 1)
        best_i = np.concatenate([best_i, j + i], 1)
        if best_s.shape[1] > k:
            j = np.argpartition(-best_s, k - 1, axis=1)[:, :k]
            best_s, best_i = np.take_along_axis(best_s, j, 1), np.take_along_axis(best_i, j, 1)
    return best_i


def score_stats(E, mu, P, rng_seed=0):
    rows = np.sort(np.random.default_rng(rng_seed).choice(len(E), min(STATS_SAMPLE, len(E)), replace=False))
    S = np.concatenate([center(E[rows[i:i + BLOCK]], mu) @ P.T for i in range(0, len(rows), BLOCK)])
    return S.mean(0), np.maximum(S.std(0), 1e-6)


def candidates(E, mu, P, m, sd, rows, chunk_doc, n_docs):
    """Top K_CAND topic rows by centered cosine per chunk in `rows` (row, z, s), plus each doc's sum of vectors."""
    k = min(K_CAND, len(P))
    ct = np.zeros((len(rows), k), dtype=np.int16)
    cz = np.zeros((len(rows), k), dtype=np.float16)
    cs = np.zeros((len(rows), k), dtype=np.float16)
    dsum = np.zeros((n_docs, E.shape[1]), dtype=np.float64)
    for i in range(0, len(rows), BLOCK):
        r = rows[i:i + BLOCK]
        X = center(E[r], mu)
        np.add.at(dsum, chunk_doc[r], X) if len(r) < 2000 else _add_by_doc(dsum, chunk_doc[r], X)
        S = X @ P.T
        j = np.argpartition(-S, k - 1, axis=1)[:, :k]
        ss = np.take_along_axis(S, j, 1)
        o = np.argsort(-ss, axis=1)
        j, ss = np.take_along_axis(j, o, 1), np.take_along_axis(ss, o, 1)
        ct[i:i + BLOCK], cs[i:i + BLOCK], cz[i:i + BLOCK] = j, ss, (ss - m[j]) / sd[j]
    return ct, cz, cs, dsum


def _add_by_doc(dsum, docs, X):
    from scipy.sparse import csr_matrix
    u, inv = np.unique(docs, return_inverse=True)
    onehot = csr_matrix((np.ones(len(docs)), (inv, np.arange(len(docs)))), shape=(len(u), len(docs)))
    dsum[u] += onehot @ X


# ---------------------------------------------------------------- selection (pure numpy, unit-tested)

def doc_labels(ct, cz, chunk_doc, n_docs, doc_cz_best, active, label_ok):
    """Doc -> topic labels: hit counts (z >= DOC_TAU) per (doc, topic), plus each doc's best centroid topic.
    Returns sorted int64 codes doc * T + t and a dict code -> hits."""
    T = len(active)
    ok = (cz >= DOC_TAU) & active[ct] & label_ok[ct]
    codes, hits = np.unique(chunk_doc[:, None].astype(np.int64).repeat(ct.shape[1], 1)[ok] * T + ct[ok], return_counts=True)
    n_chunks = np.bincount(chunk_doc, minlength=n_docs)
    d = codes // T
    keep = (hits >= DOC_MIN_HITS) | ((hits / n_chunks[d] >= DOC_MIN_FRAC) & ((hits >= 2) | (n_chunks[d] < 5)))
    out = dict(zip(codes[keep].tolist(), hits[keep].tolist()))
    for doc, t in enumerate(doc_cz_best):
        if t >= 0:
            out.setdefault(doc * T + int(t), 0)
    return out


def select(ct, cz, cs, chunk_doc, doc_codes, alias_codes, active, label_ok, A):
    """Final chunk labels (CSR ptr, topic, boosted cosine) from candidate lists. See the module docstring."""
    N, K = ct.shape
    T = len(active)
    ct64 = ct.astype(np.int64)
    z = cs.astype(np.float32)
    z = z + DOC_BOOST * np.isin(chunk_doc[:, None].astype(np.int64) * T + ct64, doc_codes)
    if len(alias_codes):
        z = z + ALIAS_BOOST * np.isin(np.arange(N, dtype=np.int64)[:, None] * T + ct64, alias_codes)
    valid = active[ct]
    z = np.where(valid, z, -np.inf)
    best = z.max(1, keepdims=True)
    keep = (z >= S_MIN) & (cz >= TAU) & (z >= best - DELTA) & label_ok[ct]
    for i in range(K):  # drop a topic when one of its descendants is kept too
        for j in range(K):
            if i != j:
                keep[:, i] &= ~(keep[:, j] & A[ct[:, j], ct[:, i]])
    z = np.where(keep, z, -np.inf)
    o = np.argsort(-z, axis=1, kind="stable")[:, :MAX_LABELS]
    zt = np.take_along_axis(z, o, 1)
    tt = np.take_along_axis(ct, o, 1)
    mask = np.isfinite(zt)
    ptr = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(mask.sum(1), out=ptr[1:])
    return ptr, tt[mask].astype(np.int16), zt[mask].astype(np.float16)


def propagate_counts(ptr, lab, chunk_doc, A, n_docs):
    """Member chunk and doc counts per node, each chunk counted once per ancestor."""
    from scipy.sparse import csr_matrix
    T = A.shape[0]
    N = len(ptr) - 1
    M = csr_matrix((np.ones(len(lab), dtype=np.float32), lab.astype(np.int64), ptr), shape=(N, T))
    up = csr_matrix((A | np.eye(T, dtype=bool)).astype(np.float32))
    P = (M @ up).tocsc()
    P.data[:] = 1
    n_chunks = np.asarray(P.sum(0)).ravel().astype(np.int64)
    D = csr_matrix((np.ones(N, dtype=np.float32), (chunk_doc, np.arange(N))), shape=(n_docs, N)) @ P
    n_docs_t = np.asarray((D > 0).sum(0)).ravel().astype(np.int64)
    return n_chunks, n_docs_t


# ---------------------------------------------------------------- build / assign

def _embedder():
    model = load_embedder(EMBED_MODEL)
    return lambda texts: model.encode([QUERY_PREFIX + t for t in texts], normalize_embeddings=True,
                                      batch_size=64, show_progress_bar=False).astype(np.float32)


def build(out_dir: Path = OUT_DIR, embed=None):
    """Full rebuild: taxonomy version, prototypes, stats, then assignment of every chunk."""
    t0 = time.time()
    manifest = read_json(out_dir / "manifest.json", None)
    if not manifest:
        sys.exit(f"No knowledge base in {out_dir}")
    old_tax = read_json(out_dir / TAX_FILE, None)
    nodes, version, changes = merge_history(seed_nodes(), old_tax, read_json(OVERRIDES, {}))
    kids = {n["id"]: [] for n in nodes}
    for n in nodes:
        for p in n["broader"]:
            kids[p].append(n)
    rows, texts = [], []
    for n in nodes:
        if n["status"] == "active" or n["status"] == "empty":
            rows.append(n["id"])
            texts.append(node_texts(n, kids[n["id"]]))
            if n["negative"]:
                rows.append(n["id"] + NEG)
                texts.append(n["negative"])
    E = np.load(out_dir / "embeddings.npy", mmap_mode="r")
    mu = global_mean(E)
    print(f"  taxonomy v{version}: {len(nodes)} nodes, {len(rows)} prototypes; global mean norm {np.linalg.norm(mu):.3f}")
    P, support = prototypes(E, mu, texts, embed or _embedder())
    sup = {r: float(v) for r, v in zip(rows, support) if not r.endswith(NEG)}
    by_id = {n["id"]: n for n in nodes}
    kid_ok = set()
    for n in sorted(nodes, key=lambda n: -n["level"]):  # children first, so a parent sees its children's result
        n["support"] = round(sup.get(n["id"], 0.0), 3)
        n["supported"] = n.get("source") in ("curated", "override") or n["support"] >= SEED_MIN_COS or n["id"] in kid_ok
        if n["supported"]:
            kid_ok.update(n["broader"])
    print(f"  {sum(not n['supported'] for n in nodes)} nodes unsupported by the KB (seed cosine < {SEED_MIN_COS})")
    m, sd = score_stats(E, mu, P)
    print(f"  prototypes + stats in {time.time() - t0:.0f}s")
    np.save(out_dir / PROTO_FILE, P)
    write_json(out_dir / STATS_FILE, {"rows": rows, "mean": m.tolist(), "sd": sd.tolist(), "mu": mu.tolist(),
                                      "embed_model": EMBED_MODEL, "taxonomy_version": version})
    tax = {"version": version, "embed_model": EMBED_MODEL, "nodes": nodes}
    write_json(out_dir / TAX_FILE, tax, indent=1)
    if changes:
        with open(out_dir / CHANGELOG, "a", encoding="utf-8") as f:
            stamp = datetime.now().isoformat(timespec="seconds")
            for c in changes:
                f.write(json.dumps({"version": version, "at": stamp, **c}) + "\n")
    (out_dir / ASSIGN_FILE).unlink(missing_ok=True)  # new prototypes: every chunk is rescored
    return assign(out_dir)


def assign(out_dir: Path = OUT_DIR):
    """Score chunks not yet scored under this taxonomy version, then redo doc and chunk selection (cheap)."""
    t0 = time.time()
    tax = read_json(out_dir / TAX_FILE, None)
    stats = read_json(out_dir / STATS_FILE, None)
    manifest = read_json(out_dir / "manifest.json", {})
    if not tax or not stats:
        print("  topics: no taxonomy yet (run: python kb_topics.py build)")
        return None
    if stats["embed_model"] != manifest.get("embed_model", EMBED_MODEL) or stats["taxonomy_version"] != tax["version"]:
        print("  ! topics: embed model or taxonomy version changed; running a full topic build")
        return build(out_dir)
    nodes = tax["nodes"]
    pos = {n["id"]: i for i, n in enumerate(nodes)}
    rows = stats["rows"]
    row_node = np.array([pos[r.removesuffix(NEG)] for r in rows], dtype=np.int64)
    row_is_label = np.array([not r.endswith(NEG) for r in rows])
    P = np.load(out_dir / PROTO_FILE)
    mu = np.asarray(stats["mu"], np.float32)
    m, sd = np.asarray(stats["mean"], np.float32), np.asarray(stats["sd"], np.float32)
    E = np.load(out_dir / "embeddings.npy", mmap_mode="r")
    alias_keys = {term_key(a) for n in nodes for a in [n["label"], *n.get("aliases", [])]} - {""}
    ids, chunk_doc, doc_ids, ents = chunk_meta(out_dir, alias_keys)
    if len(ids) != len(E):
        raise RuntimeError(f"chunks.jsonl ({len(ids)}) and embeddings.npy ({len(E)}) disagree; rerun the build")
    n_docs = len(doc_ids)

    old = None
    if (out_dir / ASSIGN_FILE).exists():
        with np.load(out_dir / ASSIGN_FILE, allow_pickle=False) as z:
            if int(z["taxonomy_version"]) == tax["version"]:
                old = {k: z[k] for k in ("chunk_ids", "cand_t", "cand_z", "cand_s", "doc_ids", "doc_cent")}
    ct = np.zeros((len(ids), min(K_CAND, len(P))), dtype=np.int16)
    cz = np.zeros(ct.shape, dtype=np.float16)
    cs = np.zeros(ct.shape, dtype=np.float16)
    new_rows = np.arange(len(ids))
    doc_cent = np.zeros((n_docs, E.shape[1]), dtype=np.float32)
    redo_docs = np.ones(n_docs, dtype=bool)
    if old is not None:
        old_pos = {cid: i for i, cid in enumerate(old["chunk_ids"].tolist())}
        hit = np.array([old_pos.get(c, -1) for c in ids.tolist()])
        for arr, k in ((ct, "cand_t"), (cz, "cand_z"), (cs, "cand_s")):
            arr[hit >= 0] = old[k][hit[hit >= 0]]
        new_rows = np.flatnonzero(hit < 0)
        old_doc = {d: i for i, d in enumerate(old["doc_ids"].tolist())}
        changed = set(chunk_doc[new_rows].tolist())
        for d, name in enumerate(doc_ids):
            if d not in changed and name in old_doc:
                doc_cent[d] = old["doc_cent"][old_doc[name]]
                redo_docs[d] = False
    # docs whose centroid must be recomputed need all their chunks scored for the sum
    need = np.union1d(new_rows, np.flatnonzero(redo_docs[chunk_doc]))
    if len(need):
        c_t, c_z, c_s, dsum = candidates(E, mu, P, m, sd, need, chunk_doc, n_docs)
        ct[need], cz[need], cs[need] = c_t, c_z, c_s
        d_red = np.flatnonzero(redo_docs)
        doc_cent[d_red] = (dsum[d_red] / np.maximum(np.linalg.norm(dsum[d_red], axis=1, keepdims=True), 1e-8)).astype(np.float32)
    print(f"  topics: scored {len(need)} of {len(ids)} chunks ({len(new_rows)} new) in {time.time() - t0:.0f}s")

    # map prototype rows -> nodes; negatives stay as rows that can win "best" but are never labels
    T = len(rows)
    A_nodes = ancestor_matrix(nodes)
    A = A_nodes[row_node][:, row_node]
    status = np.array([nodes[i]["status"] for i in row_node])
    active = np.isin(status, ("active", "empty")) & np.array([nodes[i].get("supported", True) for i in row_node])
    label_ok = row_is_label.copy()
    DZ = (doc_cent @ P.T)
    dz = (DZ - DZ.mean(0)) / np.maximum(DZ.std(0), 1e-6)
    alias_codes = _alias_codes(nodes, rows, row_is_label, ents)
    for _ in range(4):  # mask nodes left with too little content, then reselect
        masked_dz = np.where((active & label_ok)[None, :], DZ, -np.inf)  # cosine, like the chunk ranking
        best_doc = masked_dz.argmax(1)
        dl = doc_labels(ct, cz, chunk_doc, n_docs, best_doc, active, label_ok)
        doc_codes = np.array(sorted(dl), dtype=np.int64)
        ptr, lab, labz = select(ct, cz, cs, chunk_doc, doc_codes, alias_codes, active, label_ok, A)
        strong = labz.astype(np.float32) >= STRONG_COS
        sptr = np.zeros_like(ptr)
        np.cumsum(np.add.reduceat(np.r_[strong, False].astype(np.int64), ptr[:-1]) * (np.diff(ptr) > 0), out=sptr[1:])
        n_ch, n_dc = propagate_counts(sptr, lab[strong], chunk_doc, A, n_docs)
        empty = active & label_ok & ((n_ch < MIN_CHUNKS) | (n_dc < MIN_DOCS))
        if not empty.any():
            break
        active &= ~empty
    for i, r in enumerate(rows):
        if row_is_label[i]:
            n = nodes[row_node[i]]
            n["n_chunks"], n["n_docs"] = int(n_ch[i]), int(n_dc[i])
            if n["status"] in ("active", "empty"):
                n["status"] = "active" if active[i] else "empty"
    # a doc also gets every label that a DOC_LABEL_SHARE of its chunks ended up with (short docs, mixed docs)
    lab_codes, lab_n = np.unique(np.repeat(chunk_doc, np.diff(ptr)).astype(np.int64) * T + lab, return_counts=True)
    share = lab_n / np.bincount(chunk_doc, minlength=n_docs)[lab_codes // T]
    for c, k in zip(lab_codes[share >= DOC_LABEL_SHARE].tolist(), lab_n[share >= DOC_LABEL_SHARE].tolist()):
        dl[c] = max(dl.get(c, 0), k)
    built_at = manifest.get("built_at", "")
    codes = np.array(sorted(dl), dtype=np.int64)
    dd, dt = codes // T, codes % T
    order = np.lexsort((-np.array([dl[c] for c in codes]), dd))
    dd, dt = dd[order], dt[order]
    dptr = np.zeros(n_docs + 1, dtype=np.int64)
    np.cumsum(np.bincount(dd, minlength=n_docs), out=dptr[1:])
    tmp = out_dir / (ASSIGN_FILE + ".tmp.npz")
    np.savez(tmp, chunk_ids=ids, cand_t=ct, cand_z=cz, cand_s=cs, lab_ptr=ptr, lab_t=lab, lab_z=labz,
             doc_ids=np.array(doc_ids), doc_cent=doc_cent.astype(np.float16), dlab_ptr=dptr, dlab_t=dt.astype(np.int16),
             dlab_hits=np.array([dl[c] for c in codes[order]], dtype=np.int32), dlab_z=dz[dd, dt].astype(np.float32),
             taxonomy_version=np.int64(tax["version"]), embed_model=np.str_(EMBED_MODEL), built_at=np.str_(built_at),
             params=np.str_(json.dumps({"S_MIN": S_MIN, "STRONG_COS": STRONG_COS, "TAU": TAU, "DELTA": DELTA, "MAX_LABELS": MAX_LABELS, "DOC_TAU": DOC_TAU,
                                        "DOC_MIN_HITS": DOC_MIN_HITS, "DOC_MIN_FRAC": DOC_MIN_FRAC})))
    tmp.replace(out_dir / ASSIGN_FILE)
    tax["assigned_at"] = built_at
    write_json(out_dir / TAX_FILE, tax, indent=1)
    covered = float((np.diff(ptr) > 0).mean())
    covered_strong = float((np.diff(sptr) > 0).mean())
    n_active = int((active & label_ok).sum())
    print(f"  topics: {n_active} active hubs; {covered:.1%} of chunks labelled, {covered_strong:.1%} with a "
          f"member label (cosine >= {STRONG_COS}); {time.time() - t0:.0f}s total")
    return {"coverage": covered, "coverage_strong": covered_strong, "active": n_active}


def _alias_codes(nodes, rows, row_is_label, ents):
    """Sorted codes chunk * T + row for chunks whose entity keys include an alias (or label) of the row's node."""
    T = len(rows)
    by_key, by_id = {}, {n["id"]: n for n in nodes}
    for i, r in enumerate(rows):
        if not row_is_label[i]:
            continue
        n = by_id[r]
        for a in [n["label"], *n["aliases"]]:
            k = term_key(a)
            if k:
                by_key.setdefault(k, []).append(i)
    codes = [c * T + t for c, keys in enumerate(ents) for k in keys if k in by_key for t in by_key[k]]
    return np.unique(np.array(codes, dtype=np.int64))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("build", "assign"):
        from build_knowledge import build_lock
        with build_lock():
            build() if cmd == "build" else assign()
    elif cmd == "reports":
        import kb_hubs
        kb_hubs.write_reports(OUT_DIR, force="--force" in sys.argv)
    elif cmd == "export":
        import kb_hubs
        kb_hubs.export(OUT_DIR)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

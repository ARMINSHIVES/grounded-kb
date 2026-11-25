"""Search the knowledge base built by build_knowledge.py. Runs locally - no Claude tokens are spent
on retrieval, and the output is kept short so agents only read what they need.

  python query_knowledge.py "how does a paged KV cache work"        # top 5 chunks, 700 chars each
  python query_knowledge.py "rotary embeddings" -k 3 --chars 400 --doc paper
  python query_knowledge.py "ArcFace margin" --mode bm25             # dense | bm25 | hybrid (dense+BM25 by RRF)
  python query_knowledge.py "value iteration" --neighbors 1          # widen each hit with the chunks around it
  python query_knowledge.py "question" --rerank auto                 # cross-encoder rerank when the top is close
  python query_knowledge.py "question" --server                      # use kb_service.py if it is running
  python query_knowledge.py --entity "rotary embedding"              # graph neighbourhood of an entity
  python query_knowledge.py --topics                                 # entity-cluster overview (Louvain)
  python query_knowledge.py --hub calculus                           # topic hub: summary, sub-topics, top documents
  python query_knowledge.py --hubs --depth 2                         # the hub tree with sizes
  python query_knowledge.py "chain rule" --topic calculus            # search fused with the hub-restricted search
  python query_knowledge.py "question" --route                       # boost chunks of the hubs the query points at
  python query_knowledge.py "question" --json                        # machine-readable, with a confidence block

`--topic` restricts a second hybrid search to the hub's chunks (the hub and all its sub-topics, from any
folder) and fuses it with the unrestricted search by RRF, so a wrong hub can't hide the answer. `--route`
does the same with weight ROUTE_WEIGHT for the hubs the query embedding points at (kb_hubs.ROUTE_MIN_COS).

`--doc` keeps only documents whose id/path or title contains the text, and is applied before ranking,
over the whole index. Confidence: top_score is the cosine of the best hit, margin the cosine gap to the
second (negative when fusion ranked a lower-cosine chunk first); top_score below NOT_IN_KB_COS (0.70) means
"probably not in KB" (full-KB eval: no in-KB query below it, 22 of 30 off-topic queries below it). A hit from a
YouTube lecture transcript (youtube_* document) counts from TRANSCRIPT_COS (0.66) instead: transcripts are
conversational and match questions less closely.

From Python (e.g. another agent's script):
  sys.path.insert(0, "<path>/grounded-kb"); from query_knowledge import KnowledgeBase
  kb = KnowledgeBase(); kb.search("question", k=5, mode="hybrid", neighbors=1)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_knowledge import CHUNK_OVERLAP, OUT_DIR, extract_terms, load_embedder, read_json  # noqa: E402
from kb_index import EDGE_TYPES, entity_index, graph_edges, load_extras  # noqa: E402

import numpy as np  # noqa: E402

ENTITY_MATCH_COS = 0.80
ENTITY_BOOST = 0.03  # added to a chunk's cosine score per matched query entity it mentions (max 3)
MODES = ("dense", "bm25", "hybrid")
DEFAULT_MODE = "hybrid"  # full-KB eval (657k chunks): best nDCG@10 without rerank (0.842 vs dense 0.830, bm25 0.828)
POOL = 100  # candidates taken from each ranker before fusion
RRF_K = 60
ROUTE_WEIGHT = 0.5  # RRF weight of the hub-restricted list when a hub comes from routing, not --topic
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_POOL = 30
RERANK_MARGIN = 0.005  # --rerank auto reranks below this top-1/top-2 cosine margin (0.02 reranked 43/66 eval queries
                       # for no gain; 0.005 reranks 25/66 with recall@5 0.912 vs 0.907)
NOT_IN_KB_COS = 0.70  # a best-hit cosine below this usually means the KB doesn't cover the question
TRANSCRIPT_COS = 0.66  # the same cutoff for hits from YouTube lecture transcripts (set 2026-11-05)


def cutoff(doc: str) -> float:
    """NOT_IN_KB_COS, or TRANSCRIPT_COS for a youtube_* transcript document."""
    return TRANSCRIPT_COS if (doc or "").replace("\\", "/").rsplit("/", 1)[-1].lower().startswith("youtube_") \
        else NOT_IN_KB_COS
SERVICE_PORT = int(os.environ.get("KB_SERVICE_PORT", 8766))


def _top(scores: np.ndarray, n: int) -> np.ndarray:
    """Indices of the n largest scores, best first."""
    n = min(n, len(scores))
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    idx = np.argpartition(-scores, n - 1)[:n]
    return idx[np.argsort(-scores[idx], kind="stable")]


def _join(a: str, b: str) -> str:
    """Concatenate adjacent chunks, dropping the overlap the chunker repeated at the start of b."""
    for n in range(min(len(a), len(b), CHUNK_OVERLAP + 50), 15, -1):
        if a.endswith(b[:n]):
            return a + b[n:]
    return a + "\n" + b


class KnowledgeBase:
    def __init__(self, out_dir: Path = OUT_DIR):
        self.out_dir = out_dir
        self._hubs = None
        self._bm25_memo = (None, None)
        self.manifest = read_json(out_dir / "manifest.json", None)
        if not self.manifest:
            raise SystemExit("No knowledge base found - run: python build_knowledge.py")
        with open(out_dir / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.chunk_pos = {c["id"]: i for i, c in enumerate(self.chunks)}
        doc_idx = {}
        self.chunk_doc = np.array([doc_idx.setdefault(c["doc"], len(doc_idx)) for c in self.chunks], dtype=np.int32)
        self.doc_titles = {}
        for c in self.chunks:
            self.doc_titles.setdefault(c["doc"], c["title"])
        self.doc_ids = list(doc_idx)
        self.emb = np.load(out_dir / "embeddings.npy")
        self.entities = read_json(out_dir / "entities.json", [])
        self.ent_pos = {e["key"]: i for i, e in enumerate(self.entities)}
        self.ent_emb = np.load(out_dir / "entity_embeddings.npy")
        self.topics = read_json(out_dir / "topics.json", [])
        self.index = None
        if len(self.chunks) > 20_000:  # exact numpy search is fast enough below this
            try:
                import faiss
                self.index = faiss.read_index(str(out_dir / "index.faiss"))
            except Exception:
                pass
        extras = load_extras(out_dir, self.manifest)
        if extras:
            self.g, self.rel_names, self.bm25 = extras
        else:  # no side-indexes yet: derive the entity lookup from graph.json (slow on a big KB), no BM25
            edges = graph_edges(out_dir / "graph.json", {"mentions", *EDGE_TYPES})
            self.g, self.rel_names = entity_index(edges, self.chunk_pos, self.ent_pos)
            self.bm25 = None
        self._model = None
        self._reranker = None

    def _embed(self, text: str, as_query: bool) -> np.ndarray:
        if self._model is None:
            self._model = load_embedder(self.manifest["embed_model"])
        prefix = self.manifest.get("query_prefix", "") if as_query else ""
        return self._model.encode([prefix + text], normalize_embeddings=True)[0].astype(np.float32)

    def match_entities(self, text: str, limit: int = 5):
        """Entities named in `text` (exact term match) plus the closest ones by name embedding."""
        found = [k for k in extract_terms(text) if k in self.ent_pos]
        found.sort(key=lambda k: -len(k))
        if len(self.ent_emb):
            sims = self.ent_emb @ self._embed(text, as_query=False)
            for j in _top(sims, limit):
                if sims[j] >= ENTITY_MATCH_COS and self.entities[j]["key"] not in found:
                    found.append(self.entities[j]["key"])
        return found[:limit]

    def _ent_slice(self, prefix: str, key: str) -> slice:
        e = self.ent_pos[key]
        ptr = self.g[prefix + "_ptr"]
        return slice(int(ptr[e]), int(ptr[e + 1]))

    def doc_filter(self, doc: str | None):
        """Chunk positions of documents whose id/path or title contains `doc` (None = no filter)."""
        if not doc:
            return None
        d = doc.lower()
        keep = [i for i, name in enumerate(self.doc_ids) if d in name.lower() or d in self.doc_titles[name].lower()]
        return np.flatnonzero(np.isin(self.chunk_doc, keep))

    def _dense(self, qv, q_ents, allowed, pool):
        """{chunk position: (cosine + entity boost, cosine)} for the dense pool plus entity-mentioning chunks."""
        if allowed is None and self.index is not None:
            scores, ids = self.index.search(qv[None, :], min(pool, len(self.chunks)))
            cand = {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i >= 0}
        else:
            sims = self.emb @ qv
            pos = np.arange(len(sims)) if allowed is None else allowed
            cand = {int(pos[j]): float(sims[pos[j]]) for j in _top(sims[pos], pool)}
        # graph step: pull in chunks that mention entities named in the query, and boost them
        hits = {}
        if allowed is not None:
            mask = np.zeros(len(self.chunks), dtype=bool)
            mask[allowed] = True
        for key in q_ents:
            for p in self.g["ec_pos"][self._ent_slice("ec", key)].tolist():
                if allowed is None or mask[p]:
                    hits[p] = hits.get(p, 0) + 1
        extra = [p for p in hits if p not in cand]
        if extra:
            cand.update(zip(extra, (self.emb[extra] @ qv).tolist()))
        return {p: (s + ENTITY_BOOST * min(hits.get(p, 0), 3), s) for p, s in cand.items()}

    def _bm25(self, query, allowed, pool):
        """[(chunk position, bm25 score)] best first, only chunks with a positive score."""
        if self._bm25_memo[0] != query:  # a topic search scores the same query twice
            self._bm25_memo = (query, self.bm25.scores(query))
        scores = self._bm25_memo[1]
        if scores is None:
            return []
        pos = np.arange(len(scores)) if allowed is None else allowed
        return [(int(pos[j]), float(scores[pos[j]])) for j in _top(scores[pos], pool) if scores[pos[j]] > 0]

    def _rerank(self, query, order):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANK_MODEL)
        head = order[:RERANK_POOL]
        pairs = [(query, f"{self.chunks[p]['title']} {self.chunks[p]['section']}\n{self.chunks[p]['text']}") for p in head]
        scores = self._reranker.predict(pairs, batch_size=32, show_progress_bar=False)
        ranked = sorted(zip(scores.tolist(), head), key=lambda x: -x[0])
        return [p for _, p in ranked] + order[RERANK_POOL:], {p: s for s, p in ranked}

    @property
    def hubs(self):
        """kb_hubs.TopicIndex for this build, or None when no topic assignments exist."""
        if self._hubs is None:
            from kb_hubs import TopicIndex
            try:
                self._hubs = TopicIndex(self.out_dir, [c["id"] for c in self.chunks], self.doc_ids, self.chunk_doc)
            except FileNotFoundError:
                self._hubs = False
        return self._hubs or None

    def resolve_topic(self, name: str):
        return self.hubs.resolve(name, embed=lambda t: self._embed(t, as_query=False)) if self.hubs else None

    def hub(self, name: str):
        """Hub summary, sub-topics and top documents for a topic name, or None."""
        tid = self.resolve_topic(name)
        return self.hubs.hub(tid, self.doc_titles) if tid else None

    def search(self, query: str, k: int = 5, doc: str | None = None, mode: str = DEFAULT_MODE,
               neighbors: int = 0, rerank: str = "off", topic: str | None = None, route: bool = False):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != "dense" and self.bm25 is None:
            print("  ! no BM25 index (run: python build_knowledge.py index-extras); using dense", file=sys.stderr)
            mode = "dense"
        allowed = self.doc_filter(doc)
        qv = self._embed(query, as_query=True)
        q_ents = self.match_entities(query)
        if allowed is not None and not len(allowed):
            return self._package(query, mode, q_ents, [], {}, {}, qv, neighbors)
        pool = max(POOL, 3 * k)
        order, score = self._rank(query, qv, q_ents, allowed, pool, mode)
        hub_lists, info = [], {}
        if (topic or route) and self.hubs:
            tid = self.resolve_topic(topic) if topic else None
            if topic:
                info["topic"] = tid
                if tid:
                    hub_lists.append((tid, 1.0))
            if route:
                info["routed"] = self.hubs.route(qv)
                hub_lists += [(t, ROUTE_WEIGHT) for t, _ in info["routed"] if t != tid]
        if hub_lists:
            fused = {p: 1.0 / (RRF_K + r) for r, p in enumerate(order, 1)}
            for tid, w in hub_lists:
                mem = self.hubs.members(tid)
                if allowed is not None:
                    mem = np.intersect1d(mem, allowed)
                if len(mem):
                    sub, _ = self._rank(query, qv, q_ents, mem, pool, mode)
                    for r, p in enumerate(sub, 1):
                        fused[p] = fused.get(p, 0.0) + w / (RRF_K + r)
            score = fused
            order = sorted(score, key=lambda p: -score[p])
        rr = {}
        if rerank == "on" or (rerank == "auto" and len(order) > 1
                              and self._cosine(order[0], qv) - self._cosine(order[1], qv) < RERANK_MARGIN):
            order, rr = self._rerank(query, order)
        res = self._package(query, mode, q_ents, order[:k], score, rr, qv, neighbors)
        res.update(info)
        return res

    def _rank(self, query, qv, q_ents, allowed, pool, mode):
        """(chunk positions best first, {position: score}) for one dense/bm25/hybrid search over `allowed`."""
        dense = self._dense(qv, q_ents, allowed, pool) if mode != "bm25" else {}
        lexical = self._bm25(query, allowed, pool) if mode != "dense" else []
        if mode == "dense":
            score = {p: s for p, (s, _) in dense.items()}
        elif mode == "bm25":
            score = dict(lexical)
        else:
            score = {}
            for ranking in (sorted(dense, key=lambda p: -dense[p][0]), [p for p, _ in lexical]):
                for r, p in enumerate(ranking, 1):
                    score[p] = score.get(p, 0.0) + 1.0 / (RRF_K + r)
        return sorted(score, key=lambda p: -score[p]), score

    def _cosine(self, p, qv):
        return float(self.emb[p] @ qv)

    def _package(self, query, mode, q_ents, top, score, rr, qv, neighbors):
        cos = [self._cosine(p, qv) for p in top]
        out, used = [], set()
        for p, c in zip(top, cos):
            if p in used:  # already inside a higher-ranked hit's passage
                continue
            span = [p]
            for step in (-1, 1):
                for d in range(1, neighbors + 1):
                    q = p + step * d
                    if not 0 <= q < len(self.chunks) or self.chunks[q]["doc"] != self.chunks[p]["doc"] or q in used:
                        break
                    span.append(q)
            span.sort()
            used.update(span)
            text = self.chunks[span[0]]["text"]
            for q in span[1:]:
                text = _join(text, self.chunks[q]["text"])
            ch = self.chunks[p]
            r = {"score": round(rr.get(p, score.get(p, 0.0)), 4), "cosine": round(c, 3), "doc": ch["doc"],
                 "title": ch["title"], "section": ch["section"], "chunk_id": ch["id"], "text": text,
                 "entities": [self.entities[self.ent_pos[e]]["name"] for e in ch["entities"] if e in self.ent_pos]}
            held = [n for q in span for n in self.chunks[q].get("unverified", ())]
            if held:   # table numbers the PDF's text layer doesn't confirm (pdf_extract.py): never quote them
                r["unverified"] = held
            if neighbors:
                r["chunk_ids"] = [self.chunks[q]["id"] for q in span]
            if self._hubs:
                r["topics"] = self._hubs.chunk_topics(p)
            out.append(r)
        conf = {"top_score": round(cos[0], 3) if cos else 0.0,
                "margin": round(cos[0] - cos[1], 3) if len(cos) > 1 else 0.0}
        return {"query": query, "mode": mode, "reranked": bool(rr),
                "matched_entities": [self.entities[self.ent_pos[e]]["name"] for e in q_ents],
                "results": out, "confidence": conf, "related": self.related_entities(q_ents)}

    def related_entities(self, keys, limit: int = 8):
        if not keys:
            return []
        nbr, w = [], []
        for key in keys:
            sl = self._ent_slice("ee", key)
            nbr.append(self.g["ee_nbr"][sl])
            w.append(self.g["ee_w"][sl] * np.where(self.g["ee_type"][sl] > 0, 3, 1))  # similar/relation count 3x
        acc = np.bincount(np.concatenate(nbr), np.concatenate(w), minlength=len(self.entities))
        acc[[self.ent_pos[k] for k in keys]] = 0
        return [self.entities[j]["name"] for j in _top(acc, limit) if acc[j] > 0]

    def entity(self, name: str):
        keys = self.match_entities(name, limit=1)
        if not keys:
            return None
        key = keys[0]
        ent = dict(self.entities[self.ent_pos[key]])
        groups = {}
        sl = self._ent_slice("ec", key)
        for p, w in zip(self.g["ec_pos"][sl].tolist(), self.g["ec_w"][sl].tolist()):
            c = self.chunks[p]
            groups.setdefault("sources", []).append((w, f"{c['title']}{' / ' + c['section'] if c['section'] else ''}"))
        sl = self._ent_slice("ee", key)
        for j, t, w, out, rel in zip(*(self.g[f][sl].tolist() for f in ("ee_nbr", "ee_type", "ee_w", "ee_out", "ee_rel"))):
            other = self.entities[j]["name"]
            if EDGE_TYPES[t] == "relation":
                arrow = f"{self.rel_names[rel]} -> {other}" if out else f"<- {self.rel_names[rel]} {other}"
                groups.setdefault("relations", []).append((w, arrow))
            else:
                groups.setdefault(EDGE_TYPES[t], []).append((w, other))
        for g, items in groups.items():
            ent[g] = [x for _, x in sorted(items, reverse=True)[:10]]
        return ent


def _trim(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


def search_service(payload: dict, port: int = SERVICE_PORT, path: str = "/search"):
    """POST `path` (/search, /hub, /hubs) to a running kb_service.py; None if it isn't up."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return None


def print_hub(h):
    print(f"{h['label']} [{h['id']}]  {' > '.join(h['path'])}")
    print(f"{h['n_chunks']} chunks in {h['n_member_docs']} documents")
    if h["summary"]:
        print(f"\n{h['summary']}\n  (summary: {h['summary_by']})")
    if h["children"]:
        print("\nsub-topics: " + "; ".join(f"{c['label']} [{c['id']}] {c['n_chunks']}" for c in h["children"]))
    if h["related"]:
        print(f"related: {', '.join(h['related'])}")
    print("\ntop documents:")
    for d in h["top_docs"]:
        print(f"  {d['title']} ({d['doc']}, {d['chunks']} hit chunks)")


def print_tree(items, depth=0):
    for it in items:
        print(f"{'  ' * depth}- {it['label']} [{it['id']}] {it['n_chunks']} chunks, {it['n_docs']} docs")
        print_tree(it.get("children", []), depth + 1)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Query the local knowledge graph + vector index.")
    ap.add_argument("query", nargs="?")
    ap.add_argument("-k", type=int, default=5, help="number of results to return")
    ap.add_argument("--chars", type=int, default=700, help="max characters printed per result")
    ap.add_argument("--doc", help="only search documents whose id/path or title contains this (applied before ranking)")
    ap.add_argument("--mode", choices=MODES, default=DEFAULT_MODE,
                    help=f"dense (embeddings), bm25 (keywords) or hybrid (both, fused by RRF); default {DEFAULT_MODE}")
    ap.add_argument("--neighbors", type=int, default=0, metavar="N",
                    help="merge the N chunks before and after each hit (same document) into its passage")
    ap.add_argument("--rerank", choices=("off", "auto", "on"), default="off",
                    help="cross-encoder rerank of the top 30: always (on) or only when the top-2 margin is small (auto)")
    ap.add_argument("--server", action="store_true",
                    help=f"use kb_service.py on 127.0.0.1:{SERVICE_PORT} if it is up (falls back to a local search)")
    ap.add_argument("--entity", help="show the graph neighbourhood of an entity")
    ap.add_argument("--topics", action="store_true", help="list entity clusters (Louvain over co-occurrence)")
    ap.add_argument("--topic", help="fuse the search with a search restricted to this topic hub (and its sub-topics)")
    ap.add_argument("--route", action="store_true", help="boost chunks of the hubs the query points at")
    ap.add_argument("--hub", help="show a topic hub: summary, sub-topics, top documents")
    ap.add_argument("--hubs", action="store_true", help="print the topic hub tree with sizes")
    ap.add_argument("--depth", type=int, default=2, help="levels shown by --hubs (default 2)")
    ap.add_argument("--json", action="store_true", help="print JSON (results, confidence, matched/related entities)")
    args = ap.parse_args()
    if not (args.query or args.entity or args.topics or args.hub or args.hubs):
        ap.error("give a query, --entity, --topics, --hub or --hubs")

    res = None
    if args.hub or args.hubs:
        data = search_service({"name": args.hub} if args.hub else {"depth": args.depth},
                              path="/hub" if args.hub else "/hubs") if args.server else None
        if data is None:
            kb = KnowledgeBase()
            if not kb.hubs:
                sys.exit("No topic hubs yet - run: python kb_topics.py build")
            data = kb.hub(args.hub) if args.hub else {"hubs": kb.hubs.tree(args.depth)}
        if args.json or data is None:
            print(json.dumps(data, ensure_ascii=False))
        elif args.hub:
            print_hub(data)
        else:
            print_tree(data["hubs"])
        return
    if args.server and args.query:
        res = search_service({"query": args.query, "k": args.k, "doc": args.doc, "mode": args.mode,
                              "neighbors": args.neighbors, "rerank": args.rerank, "topic": args.topic,
                              "route": args.route})
        if res is None:
            print("  ! kb_service.py is not running; searching locally", file=sys.stderr)
    if res is None:
        kb = KnowledgeBase()
        if args.topics:
            data = kb.topics
            if args.json:
                print(json.dumps(data, ensure_ascii=False))
            for t in data if not args.json else []:
                print(f"- {', '.join(t['entities'][:10])}  [docs: {', '.join(t['docs'][:3])}]")
            return
        if args.entity:
            ent = kb.entity(args.entity)
            if args.json or ent is None:
                print(json.dumps(ent, ensure_ascii=False))
                return
            print(f"{ent['name']} ({ent['type']}) - in {ent['chunks']} chunks across {len(ent['docs'])} docs")
            for g in ("relations", "similar", "co_occurs", "sources"):
                if ent.get(g):
                    print(f"  {g}: {'; '.join(ent[g])}")
            return
        res = kb.search(args.query, k=args.k, doc=args.doc, mode=args.mode, neighbors=args.neighbors,
                        rerank=args.rerank, topic=args.topic, route=args.route)

    if args.json:
        for r in res["results"]:
            r["text"] = _trim(r["text"], args.chars)
        print(json.dumps(res, ensure_ascii=False))
        return
    if res["matched_entities"]:
        print(f"entities: {', '.join(res['matched_entities'])}")
    if "topic" in res:
        print(f"topic hub: {res['topic'] or 'no hub matches ' + repr(args.topic)}")
    if res.get("routed"):
        print(f"routed to: {', '.join(f'{t} (cos {c})' for t, c in res['routed'])}")
    for n, r in enumerate(res["results"], 1):
        where = f"{r['title']}{' / ' + r['section'] if r['section'] else ''}"
        held = f"\n[unverified figures, don't quote: {', '.join(r['unverified'])}]" if r.get("unverified") else ""
        print(f"[{n}] {where} ({r['score']}, cos {r['cosine']})\n{_trim(r['text'], args.chars)}{held}\n")
    if res["related"]:
        print(f"related: {', '.join(res['related'])}")
    c = res["confidence"]
    covered = any(r["cosine"] >= cutoff(r["doc"]) for r in res["results"])
    note = "" if covered else f" (below {NOT_IN_KB_COS}, or {TRANSCRIPT_COS} for transcripts: probably not in the KB)"
    print(f"confidence: top {c['top_score']}, margin {c['margin']}{note}")


if __name__ == "__main__":
    main()

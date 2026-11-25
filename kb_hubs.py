"""Query-side access to topic hubs (TopicIndex), hub summaries (hub_reports.jsonl) and the console export.

Hub summaries: 150-400 words per hub, written by a cheap model through `claude -p` (no API key needed) from
the hub's medoid chunks (the chunks closest to each child's prototype, one per document). A summary is
rewritten only when the hub's chunk count moved by more than 10% or the taxonomy version changed.

topic_graph.json (for a graph view in a UI; small, separate from graph.json):
  {"taxonomy_version", "built_at",
   "nodes": [{"id": "topic:<id>", "label", "level", "parent": "topic:<id>"|null, "domain": "topic:<L0 id>",
              "n_chunks", "n_docs", "has_report"}],
   "edges": [{"source": "topic:<child>", "target": "topic:<parent>", "type": "broader"},
             {"source": "topic:<a>", "target": "topic:<b>", "type": "related"},
             {"source": "doc:<doc id>", "target": "topic:<id>", "type": "about_topic", "weight": <hit chunks>}]}
doc:<doc id> matches the document node ids in graph.json.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_knowledge import read_json, write_json  # noqa: E402
from kb_topics import ASSIGN_FILE, NEG, PROTO_FILE, STATS_FILE, STRONG_COS, TAX_FILE, ancestor_matrix, center, chunk_meta  # noqa: E402

REPORTS = "hub_reports.jsonl"
GRAPH_EXPORT = "topic_graph.json"
OUTLINE = "taxonomy_outline.md"
ROUTE_MIN_COS = 0.45  # a query routes to a hub when its centered cosine to the hub prototype is at least this
                      # (33 overview queries: right hub or a parent/child at rank 1 for 28; detail queries 0.28-0.76)
ROUTE_MAX = 2
REPORT_MIN_CHUNKS = 150
REPORT_MODEL = "haiku"
HUBS_PER_CALL = 6


class TopicIndex:
    """Taxonomy + chunk/doc labels aligned to a KnowledgeBase's chunk order."""

    def __init__(self, out_dir: Path, chunk_ids, doc_ids, chunk_doc=None):
        self.chunk_doc = chunk_doc
        self.tax = read_json(out_dir / TAX_FILE, None)
        stats = read_json(out_dir / STATS_FILE, None)
        if not self.tax or not stats or not (out_dir / ASSIGN_FILE).exists():
            raise FileNotFoundError("no topic assignments (run: python kb_topics.py build)")
        self.nodes = self.tax["nodes"]
        self.pos = {n["id"]: i for i, n in enumerate(self.nodes)}
        self.rows = stats["rows"]
        self.row_node = np.array([self.pos[r.removesuffix(NEG)] for r in self.rows])
        self.is_label = np.array([not r.endswith(NEG) for r in self.rows])
        self.node_row = {self.rows[i]: i for i in range(len(self.rows)) if self.is_label[i]}
        self.P = np.load(out_dir / PROTO_FILE)
        self.mu = np.asarray(stats["mu"], np.float32)
        self.m, self.sd = np.asarray(stats["mean"], np.float32), np.asarray(stats["sd"], np.float32)
        with np.load(out_dir / ASSIGN_FILE) as z:
            a = {k: z[k] for k in ("chunk_ids", "lab_ptr", "lab_t", "lab_z", "doc_ids", "dlab_ptr", "dlab_t", "dlab_hits")}
            self.built_at = str(z["built_at"])
        n = len(chunk_ids)
        ids = np.array(chunk_ids, dtype="S16")
        if len(a["chunk_ids"]) == n and np.array_equal(a["chunk_ids"], ids):
            self.lab_ptr, self.lab_t, self.lab_z = a["lab_ptr"], a["lab_t"], a["lab_z"]
        else:  # assignments from an earlier build: map by chunk id, new chunks have no labels yet
            print("  ! topic assignments are older than the index; run: python kb_topics.py assign", file=sys.stderr)
            old = {c: i for i, c in enumerate(a["chunk_ids"].tolist())}
            src = np.array([old.get(c, -1) for c in ids.tolist()], dtype=np.int64)
            cnt = np.where(src >= 0, np.diff(a["lab_ptr"])[np.maximum(src, 0)], 0)
            self.lab_ptr = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(cnt, out=self.lab_ptr[1:])
            starts = np.repeat(a["lab_ptr"][np.maximum(src, 0)], cnt)
            offs = np.arange(int(cnt.sum())) - np.repeat(self.lab_ptr[:-1], cnt)
            self.lab_t, self.lab_z = a["lab_t"][starts + offs], a["lab_z"][starts + offs]
        chunk_of = np.repeat(np.arange(n), np.diff(self.lab_ptr))
        strong = self.lab_z.astype(np.float32) >= STRONG_COS  # hub members; weaker labels only name a nearest topic
        order = np.argsort(self.lab_t[strong], kind="stable")
        self.t_chunks = chunk_of[strong][order]
        self.t_ptr = np.zeros(len(self.rows) + 1, dtype=np.int64)
        np.cumsum(np.bincount(self.lab_t[strong], minlength=len(self.rows)), out=self.t_ptr[1:])
        dpos = {d: i for i, d in enumerate(doc_ids)}
        self.doc_labels = {}
        for i, d in enumerate(a["doc_ids"].tolist()):
            if d in dpos:
                sl = slice(a["dlab_ptr"][i], a["dlab_ptr"][i + 1])
                self.doc_labels[d] = list(zip(a["dlab_t"][sl].tolist(), a["dlab_hits"][sl].tolist()))
        self.anc = ancestor_matrix(self.nodes)
        self.routable = self.is_label & np.array([self.nodes[i].get("status") == "active" for i in self.row_node])
        self.reports = {}
        if (out_dir / REPORTS).exists():
            with open(out_dir / REPORTS, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self.reports[r["id"]] = r

    # ---- lookup
    def active(self, nid):
        return self.nodes[self.pos[nid]].get("status") == "active"

    def resolve(self, name: str, embed=None):
        """Node id for a name: id, label or alias (case-insensitive), then label substring, then prototype similarity."""
        q = name.strip().lower()
        norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
        live = [n for n in self.nodes if n.get("status") == "active"]
        for test in (lambda n: n["id"].lower() == q, lambda n: norm(n["label"]) == norm(q),
                     lambda n: any(norm(a) == norm(q) for a in n.get("aliases", [])),
                     lambda n: norm(q) in norm(n["label"])):
            hits = sorted((n for n in live if test(n)), key=lambda n: (n["level"], -n.get("n_chunks", 0)))
            if hits:
                return hits[0]["id"]
        if embed is not None:
            r = self.route(embed(name), k=1, min_cos=-np.inf)
            return r[0][0] if r else None
        return None

    def descendants_rows(self, nid):
        i = self.pos[nid]
        nodes = np.flatnonzero(self.anc[:, i])
        rows = [self.node_row[self.nodes[j]["id"]] for j in [i, *nodes] if self.nodes[j]["id"] in self.node_row]
        return np.array(rows, dtype=np.int64)

    def members(self, nid):
        """Chunk positions in the hub (its own labels and every descendant's), sorted."""
        rows = self.descendants_rows(nid)
        parts = [self.t_chunks[self.t_ptr[r]:self.t_ptr[r + 1]] for r in rows]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)

    def member_docs(self, nid):
        """{doc id: hit chunks} for docs whose document-level labels fall in the hub."""
        rows = set(self.descendants_rows(nid).tolist())
        out = {}
        for d, labs in self.doc_labels.items():
            h = [hits for t, hits in labs if t in rows]
            if h:
                out[d] = max(h)
        return out

    def chunk_topics(self, p):
        return [self.nodes[self.row_node[t]]["label"] for t in self.lab_t[self.lab_ptr[p]:self.lab_ptr[p + 1]].tolist()]

    def route(self, qv, k=ROUTE_MAX, min_cos=ROUTE_MIN_COS):
        """[(node id, centered cosine)] for the hubs a query vector points at."""
        qc = center(qv[None, :], self.mu)[0]
        z = np.where(self.routable, self.P @ qc, -np.inf)
        top = np.argsort(-z)[:k]
        return [(self.rows[t], round(float(z[t]), 3)) for t in top if z[t] >= min_cos]

    def path(self, nid):
        out, n = [], self.nodes[self.pos[nid]]
        while n.get("primary_parent"):
            n = self.nodes[self.pos[n["primary_parent"]]]
            out.append(n["label"])
        return list(reversed(out))

    def children(self, nid):
        kids = [n for n in self.nodes if n.get("primary_parent") == nid and n.get("status") == "active"]
        return sorted(kids, key=lambda n: -n.get("n_chunks", 0))

    def hub(self, nid, doc_titles=None, n_docs=10):
        n = self.nodes[self.pos[nid]]
        docs = sorted(self.member_docs(nid).items(), key=lambda x: -x[1])
        rep = self.reports.get(nid)
        return {"id": nid, "label": n["label"], "path": self.path(nid), "level": n["level"], "status": n.get("status"),
                "n_chunks": n.get("n_chunks", 0), "n_docs": n.get("n_docs", 0), "aliases": n.get("aliases", []),
                "crosswalk": n.get("crosswalk", {}),
                "children": [{"id": c["id"], "label": c["label"], "n_chunks": c.get("n_chunks", 0), "n_docs": c.get("n_docs", 0)}
                             for c in self.children(nid)],
                "related": [r for r in n.get("related", []) if r in self.pos and self.active(r)],
                "top_docs": [{"doc": d, "title": (doc_titles or {}).get(d, d), "chunks": h} for d, h in docs[:n_docs]],
                "n_member_docs": len(docs),
                "summary": rep["summary"] if rep else None, "summary_by": rep.get("generated_by") if rep else None}

    def tree(self, depth=2, root=None):
        def walk(nid, d):
            n = self.nodes[self.pos[nid]]
            item = {"id": nid, "label": n["label"], "n_chunks": n.get("n_chunks", 0), "n_docs": n.get("n_docs", 0)}
            if d < depth:
                item["children"] = [walk(c["id"], d + 1) for c in self.children(nid)]
            return item
        roots = [root] if root else [n["id"] for n in sorted(self.nodes, key=lambda n: -n.get("n_chunks", 0))
                                     if n["level"] == 0 and n.get("status") == "active"]
        return [walk(r, 0) for r in roots]


# ---------------------------------------------------------------- reports

def _claude_bin():
    return os.environ.get("KB_CLAUDE_BIN") or shutil.which("claude") or os.environ.get("CLAUDE_CODE_EXECPATH")


def _ask_claude(prompt: str):
    """(text, cost in USD) from a headless `claude -p` call with no tools; None if the CLI is missing or fails."""
    exe = _claude_bin()
    if not exe:
        return None
    cmd = [exe, "-p", "--model", REPORT_MODEL, "--output-format", "json", "--tools", "", "--setting-sources", "",
           "--no-session-persistence", "--system-prompt",
           "You summarize what a personal knowledge base holds on a topic. Use only the excerpts given. Follow the output format exactly."]
    try:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=600)
        out = json.loads(r.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None
    if out.get("is_error"):
        return None
    return out.get("result", ""), float(out.get("total_cost_usd", 0.0))


def _medoids(ti, E, nid, per_child=2, leaf_n=6):
    """(chunk positions, child label) nearest to each child's prototype (or the hub's own), distinct docs."""
    kids = ti.children(nid) or [ti.nodes[ti.pos[nid]]]
    picks = []
    for c in kids[:8]:
        mem = ti.members(c["id"])
        if not len(mem):
            continue
        row = ti.node_row[c["id"]]
        s = np.concatenate([center(E[mem[i:i + 50_000]], ti.mu) @ ti.P[row] for i in range(0, len(mem), 50_000)])
        seen, n = set(), per_child if len(kids) > 1 else leaf_n
        for j in np.argsort(-s):
            d = ti.chunk_doc[mem[j]]
            if d not in seen:
                seen.add(d)
                picks.append((int(mem[j]), c["label"]))
                if len(seen) >= n:
                    break
    return picks


def write_reports(out_dir: Path, force=False, only=None, max_cost=5.0):
    ids, chunk_doc, doc_ids, _ = chunk_meta(out_dir)
    titles = {d["id"]: d["title"] for d in read_json(out_dir / "manifest.json", {}).get("documents", [])}
    ti = TopicIndex(out_dir, [c.decode() for c in ids.tolist()], doc_ids, chunk_doc)
    E = np.load(out_dir / "embeddings.npy", mmap_mode="r")
    old = ti.reports
    todo = []
    for n in ti.nodes:
        if n.get("status") != "active" or n.get("n_chunks", 0) < REPORT_MIN_CHUNKS or (only and n["id"] not in only):
            continue
        o = old.get(n["id"])
        if not force and o and o.get("taxonomy_version") == ti.tax["version"] and o.get("generated_by") != "extractive" \
                and abs(o.get("n_chunks", 0) - n["n_chunks"]) <= 0.1 * max(o.get("n_chunks", 1), 1):
            continue
        todo.append(n["id"])
    print(f"  hub reports: {len(todo)} to write ({len(old)} existing)")
    picks = {nid: _medoids(ti, E, nid) for nid in todo}
    want = {p for ps in picks.values() for p, _ in ps}
    texts = {}
    with open(out_dir / "chunks.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in want:
                c = json.loads(line)
                texts[i] = (c["doc"], c["title"], c["section"], " ".join(c["text"].split())[:450])
    spent, new = 0.0, {}
    for b in range(0, len(todo), HUBS_PER_CALL):
        batch = todo[b:b + HUBS_PER_CALL]
        blocks = []
        for nid in batch:
            h = ti.hub(nid, titles, n_docs=8)
            ex = "\n".join(f"  [{k + 1}] ({lab}) {texts[p][1]} / {texts[p][2]}: {texts[p][3]}" for k, (p, lab) in enumerate(picks[nid]))
            subs = ", ".join(f"{c['label']} ({c['n_chunks']})" for c in h["children"]) or "none"
            tops = "; ".join(f"{d['title']} ({d['chunks']})" for d in h["top_docs"])
            path = " > ".join(h["path"])
            blocks.append(f"HUB {nid}: {h['label']} (path: {path}; {h['n_chunks']} chunks, {h['n_member_docs']} docs)\n"
                          f"  sub-topics: {subs}\n  top documents: {tops}\n  excerpts:\n{ex}")
        prompt = ("For each HUB below write a 150-300 word map of what this knowledge base holds on the topic: the main "
                  "sub-topics, which sources cover them, and how they connect. Cite sources inline as [document title / section] "
                  "taken from the excerpts or top-document list. No facts beyond what is given. Plain prose, no headings.\n"
                  "Output format, nothing else: for each hub a line `=== <hub id> ===` followed by its summary.\n\n"
                  + "\n\n".join(blocks))
        res = _ask_claude(prompt) if spent < max_cost else None
        parsed, cost = {}, 0.0
        if res:
            text, cost = res
            spent += cost
            # marker lines instead of JSON: summaries quote titles, and one stray quote broke a JSON batch
            parts = re.split(r"^=== *(\S+?) *===\s*$", text, flags=re.M)
            parsed = {k: v.strip() for k, v in zip(parts[1::2], parts[2::2]) if k in batch and v.strip()}
        for nid in batch:
            h = ti.hub(nid, titles, n_docs=8)
            summary = parsed.get(nid)
            by = REPORT_MODEL if summary else "extractive"
            if not summary:  # no model available: a plain listing the agent can still use
                summary = (f"{h['label']}: {h['n_chunks']} chunks in {h['n_member_docs']} documents. Sub-topics: "
                           f"{', '.join(c['label'] for c in h['children']) or 'none'}. Main sources: "
                           f"{'; '.join(d['title'] for d in h['top_docs'])}.")
            new[nid] = {"id": nid, "label": h["label"], "summary": summary, "generated_by": by,
                        "children": [c["id"] for c in h["children"]], "top_docs": [d["doc"] for d in h["top_docs"]],
                        "sources": [ids[p].decode() for p, _ in picks[nid]], "n_chunks": h["n_chunks"],
                        "taxonomy_version": ti.tax["version"], "embed_model": ti.tax["embed_model"], "built_at": ti.built_at,
                        "cost_usd": round(cost / len(batch), 5), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _save_reports(out_dir, {**old, **new})  # after every call, so an interrupted run keeps what it paid for
        print(f"    {min(b + HUBS_PER_CALL, len(todo))}/{len(todo)} hubs, ${spent:.3f}", flush=True)
    print(f"  hub reports: wrote {len(new)}, cost ${spent:.3f}")
    return spent


def _save_reports(out_dir: Path, reports: dict):
    with open(out_dir / (REPORTS + ".tmp"), "w", encoding="utf-8") as f:
        for r in reports.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / (REPORTS + ".tmp")).replace(out_dir / REPORTS)


# ---------------------------------------------------------------- export

def export(out_dir: Path):
    tax = read_json(out_dir / TAX_FILE, None)
    nodes = [n for n in tax["nodes"] if n.get("status") == "active"]
    live = {n["id"] for n in nodes}
    by_id = {n["id"]: n for n in tax["nodes"]}
    reports = set()
    if (out_dir / REPORTS).exists():
        reports = {json.loads(line)["id"] for line in open(out_dir / REPORTS, encoding="utf-8")}

    def domain(n):
        while n.get("primary_parent"):
            n = by_id[n["primary_parent"]]
        return n["id"]
    with np.load(out_dir / ASSIGN_FILE) as z:
        rows = read_json(out_dir / STATS_FILE, {})["rows"]
        docs, ptr, dt, dh = z["doc_ids"].tolist(), z["dlab_ptr"], z["dlab_t"], z["dlab_hits"]
    edges = [{"source": f"topic:{n['id']}", "target": f"topic:{p}", "type": "broader"} for n in nodes for p in n["broader"] if p in live]
    edges += [{"source": f"topic:{n['id']}", "target": f"topic:{r}", "type": "related"} for n in nodes for r in n.get("related", []) if r in live]
    for i, d in enumerate(docs):
        for t, h in zip(dt[ptr[i]:ptr[i + 1]].tolist(), dh[ptr[i]:ptr[i + 1]].tolist()):
            if rows[t] in live:
                edges.append({"source": f"doc:{d}", "target": f"topic:{rows[t]}", "type": "about_topic", "weight": int(h)})
    out = {"taxonomy_version": tax["version"], "built_at": tax.get("assigned_at"),
           "nodes": [{"id": f"topic:{n['id']}", "label": n["label"], "level": n["level"],
                      "parent": f"topic:{n['primary_parent']}" if n.get("primary_parent") in live else None,
                      "domain": f"topic:{domain(n)}", "n_chunks": n.get("n_chunks", 0), "n_docs": n.get("n_docs", 0),
                      "has_report": n["id"] in reports} for n in nodes],
           "edges": edges}
    write_json(out_dir / GRAPH_EXPORT, out)
    kids = Counter()
    lines = [f"# Topic hubs (taxonomy v{tax['version']})", "",
             "Generated by kb_topics.py. Edit by adding entries to taxonomy_overrides.json, not this file.", ""]

    def walk(nid, depth):
        n = by_id[nid]
        lines.append(f"{'  ' * depth}- {n['label']} `{nid}` ({n.get('n_chunks', 0)} chunks, {n.get('n_docs', 0)} docs)")
        for c in sorted((c for c in nodes if c.get("primary_parent") == nid), key=lambda c: -c.get("n_chunks", 0)):
            kids[nid] += 1
            walk(c["id"], depth + 1)
    for r in sorted((n for n in nodes if not n.get("primary_parent")), key=lambda n: -n.get("n_chunks", 0)):
        walk(r["id"], 0)
    (out_dir / OUTLINE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  export: {len(out['nodes'])} hub nodes, {len(edges)} edges -> {GRAPH_EXPORT}, {OUTLINE}")

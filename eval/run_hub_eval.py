"""Topic-hub eval: coverage, hub sizes, Calculus hub recall/leakage, a precision sample, and overview queries.

  python eval/run_hub_eval.py                     # everything; writes hub_precision_sample.jsonl
  python eval/run_hub_eval.py --out hub_eval.json

Calculus: doc recall = share of Calculus/ documents whose document-level labels fall in the calculus hub
(and, looser, that have at least one member chunk). Leakage = Economics/ chunks in the hub.
Precision: 50 member chunks from other folders, sampled with a fixed seed into hub_precision_sample.jsonl;
fill each "ok" field (true/false) by hand and rerun to get the judged precision.
Overview queries (overview_queries.jsonl): does the hub name resolve to the expected hub, does routing reach
it (expected hub, an ancestor or a descendant in the top ROUTE_MAX), and recall@10 of the relevant folders
for plain, --route and --topic <expected> searches. No LLM calls.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from query_knowledge import KnowledgeBase  # noqa: E402
from run_eval import score_query  # noqa: E402
from kb_topics import STRONG_COS  # noqa: E402

CALC = "math.analysis.calculus"
SAMPLE = HERE / "hub_precision_sample.jsonl"


def folder(doc):
    return doc.split("/", 1)[0]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(HERE / "overview_queries.jsonl"))
    ap.add_argument("--out")
    args = ap.parse_args()
    kb = KnowledgeBase()
    h = kb.hubs
    if not h:
        sys.exit("no topic hubs: run python kb_topics.py build")
    import numpy as np
    out = {}

    labelled = np.diff(h.lab_ptr) > 0
    strong = np.zeros(len(kb.chunks), dtype=bool)
    strong[np.repeat(np.arange(len(kb.chunks)), np.diff(h.lab_ptr))[h.lab_z.astype(np.float32) >= STRONG_COS]] = True
    out["coverage"] = {"chunks": round(float(labelled.mean()), 4), "chunks_member_label": round(float(strong.mean()), 4),
                       "n_chunks": len(kb.chunks),
                       "docs_with_label": round(sum(d in h.doc_labels and bool(h.doc_labels[d]) for d in kb.doc_ids) / len(kb.doc_ids), 4)}
    per_folder = Counter(folder(kb.chunks[p]["doc"]) for p in np.flatnonzero(~labelled))
    tot_folder = Counter(folder(c["doc"]) for c in kb.chunks)
    out["unassigned_by_folder"] = {f: f"{n}/{tot_folder[f]}" for f, n in per_folder.most_common(12)}
    active = [n for n in h.nodes if n.get("status") == "active"]
    out["hubs"] = {"active": len(active), "by_level": dict(sorted(Counter(n["level"] for n in active).items())),
                   "empty": sum(n.get("status") == "empty" for n in h.nodes)}
    out["top_level"] = [(n["id"], n["n_chunks"], n["n_docs"]) for n in sorted(active, key=lambda n: -n["n_chunks"]) if n["level"] <= 1]

    # ---- calculus
    mem = h.members(CALC)
    calc_docs = [d for d in kb.doc_ids if folder(d) == "Calculus"]
    mdocs = h.member_docs(CALC)
    chunk_docs = {kb.chunks[p]["doc"] for p in mem.tolist()}
    fold = Counter(folder(kb.chunks[p]["doc"]) for p in mem.tolist())
    n_calc_chunks = tot_folder["Calculus"]
    out["calculus"] = {
        "hub_chunks": int(len(mem)), "member_docs": len(mdocs),
        "doc_recall_doclabels": round(sum(d in mdocs for d in calc_docs) / len(calc_docs), 4),
        "doc_recall_any_chunk": round(sum(d in chunk_docs for d in calc_docs) / len(calc_docs), 4),
        "missing_docs": [d for d in calc_docs if d not in mdocs][:20],
        "chunk_recall_of_folder": round(fold["Calculus"] / max(n_calc_chunks, 1), 4),
        "members_by_folder": dict(fold.most_common(12)),
        "economics_chunks_in_hub": fold.get("Economics", 0),
        "economics_chunks_in_derivatives": sum(folder(kb.chunks[p]["doc"]) == "Economics"
                                               for p in h.members(CALC + ".derivatives").tolist()),
        "econ_finance_derivatives_hub": int(len(h.members("econ.finance.derivatives"))) if "econ.finance.derivatives" in h.pos else None,
        "children": [(c["id"], c["n_chunks"], c["n_docs"]) for c in h.children(CALC)],
    }
    cross = [p for p in mem.tolist() if folder(kb.chunks[p]["doc"]) != "Calculus"]
    if SAMPLE.exists():
        judged = [json.loads(line) for line in open(SAMPLE, encoding="utf-8")]
    else:
        random.seed(0)
        judged = []
        for p in sorted(random.sample(cross, min(50, len(cross)))):
            c = kb.chunks[p]
            judged.append({"chunk_id": c["id"], "doc": c["doc"], "section": c["section"], "topics": h.chunk_topics(p),
                           "text": " ".join(c["text"].split())[:600], "ok": None})
        with open(SAMPLE, "w", encoding="utf-8") as f:
            for r in judged:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    done = [r for r in judged if r["ok"] is not None]
    out["calculus"]["precision_sample"] = {"n": len(judged), "judged": len(done),
                                           "precision": round(sum(r["ok"] for r in done) / len(done), 3) if done else None}

    # ---- overview queries
    with open(args.queries, encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]
    rows = []
    near = lambda a, b: a == b or (a in h.pos and b in h.pos and (h.anc[h.pos[a], h.pos[b]] or h.anc[h.pos[b], h.pos[a]]))
    for q in queries:
        subs = [s.lower() for s in q["relevant_doc_substrings"]]
        r = {"query": q["query"], "hub": q["hub"], "resolved": kb.resolve_topic(q["name"])}
        r["resolve_ok"] = r["resolved"] == q["hub"]
        plain = kb.search(q["query"], k=10)
        routed = kb.search(q["query"], k=10, route=True)
        topic = kb.search(q["query"], k=10, topic=q["hub"])
        r["routed"] = routed.get("routed", [])
        r["route_ok"] = any(near(t, q["hub"]) for t, _ in r["routed"])
        for name, res in (("plain", plain), ("route", routed), ("topic", topic)):
            r[f"recall@10_{name}"] = score_query([x["doc"] for x in res["results"]], subs, 1)["recall@10"]
        r["hub_has_summary"] = bool(h.reports.get(q["hub"]))
        rows.append(r)
    out["overview"] = {"n": len(rows), "resolve_ok": round(statistics.mean(r["resolve_ok"] for r in rows), 3),
                       "route_ok": round(statistics.mean(r["route_ok"] for r in rows), 3),
                       "hub_has_summary": round(statistics.mean(r["hub_has_summary"] for r in rows), 3),
                       **{f"recall@10_{m}": round(statistics.mean(r[f"recall@10_{m}"] for r in rows), 3)
                          for m in ("plain", "route", "topic")},
                       "misses": [(r["query"], r["resolved"], r["routed"]) for r in rows if not (r["resolve_ok"] and r["route_ok"])]}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps({**out, "per_query": rows}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

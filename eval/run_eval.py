"""Retrieval eval for query_knowledge.py: recall@5/10/20, MRR@10, nDCG@10 and median latency per mode.

  python eval/run_eval.py                                  # dense, bm25, hybrid
  python eval/run_eval.py --modes dense hybrid hybrid+rerank hybrid+auto --per-topic
  python eval/run_eval.py --queries my.jsonl --out results.json

queries.jsonl: one {"query", "relevant_doc_substrings", "topic"?, "type"?} per line. A retrieved chunk is
relevant when its document id (path inside Knowledge_Raw) contains any of the substrings (case-insensitive),
so the eval survives re-chunking. recall@k = share of a query's substrings matched in the top k, averaged
over queries; nDCG@10 uses binary chunk relevance, ideal = min(10, relevant chunks in the index).
A mode is "dense", "bm25" or "hybrid", optionally "+rerank" (always), "+auto" (only on a small margin) or
"+route" (topic-hub routing boost, query_knowledge --route).
Uses KB_OUT_DIR like the other scripts. No LLM calls.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from query_knowledge import KnowledgeBase  # noqa: E402

KS = (5, 10, 20)


def score_query(docs, subs, n_relevant):
    """Metrics for one ranked list of doc ids against the relevant substrings."""
    rel = [any(s in d.lower() for s in subs) for d in docs]
    m = {f"recall@{k}": sum(any(s in d.lower() for d in docs[:k]) for s in subs) / len(subs) for k in KS}
    first = next((i for i, r in enumerate(rel[:10]) if r), None)
    m["mrr@10"] = 0.0 if first is None else 1.0 / (first + 1)
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rel[:10]) if r)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, n_relevant)))
    m["ndcg@10"] = dcg / idcg if idcg else 0.0
    return m


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Evaluate knowledge-base retrieval modes.")
    ap.add_argument("--queries", default=str(Path(__file__).with_name("queries.jsonl")))
    ap.add_argument("--modes", nargs="+", default=["dense", "bm25", "hybrid"])
    ap.add_argument("--per-topic", action="store_true", help="also print recall@10 per topic for each mode")
    ap.add_argument("--out", help="write per-query results and summary as JSON")
    args = ap.parse_args()

    with open(args.queries, encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]
    kb = KnowledgeBase()
    doc_lower = [d.lower() for d in kb.doc_ids]
    chunks_per_doc = defaultdict(int)
    for d in kb.chunk_doc.tolist():
        chunks_per_doc[d] += 1
    for q in queries:
        q["subs"] = [s.lower() for s in q["relevant_doc_substrings"]]
        q["n_relevant"] = sum(chunks_per_doc[i] for i, d in enumerate(doc_lower) if any(s in d for s in q["subs"]))
    missing = [q["query"] for q in queries if not q["n_relevant"]]
    if missing:
        print(f"note: {len(missing)} queries have no relevant documents in this index (they score 0)")
    kb.search("warm up the model", k=5)

    summary, per_query = {}, {}
    for spec in args.modes:
        mode, _, flag = spec.partition("+")
        rerank = {"": "off", "rerank": "on", "auto": "auto", "route": "off"}[flag]
        rows, times = [], []
        for q in queries:
            t = time.perf_counter()
            res = kb.search(q["query"], k=max(KS), mode=mode, rerank=rerank, route=flag == "route")
            times.append(time.perf_counter() - t)
            m = score_query([r["doc"] for r in res["results"]], q["subs"], q["n_relevant"])
            m.update(topic=q.get("topic", ""), query=q["query"], reranked=res["reranked"])
            rows.append(m)
        names = [f"recall@{k}" for k in KS] + ["mrr@10", "ndcg@10"]
        summary[spec] = {n: round(statistics.mean(r[n] for r in rows), 3) for n in names}
        summary[spec]["median_ms"] = round(1000 * statistics.median(times), 1)
        summary[spec]["reranked"] = sum(r["reranked"] for r in rows)
        per_query[spec] = rows

    cols = [f"recall@{k}" for k in KS] + ["mrr@10", "ndcg@10", "median_ms"]
    print(f"{len(queries)} queries, {len(kb.chunks)} chunks\n")
    print(f"{'mode':<16}" + "".join(f"{c:>11}" for c in cols))
    for spec, s in summary.items():
        print(f"{spec:<16}" + "".join(f"{s[c]:>11}" for c in cols))
    if args.per_topic:
        topics = sorted({r["topic"] for r in next(iter(per_query.values()))})
        print(f"\nrecall@10 per topic\n{'topic':<42}" + "".join(f"{m:>15}" for m in per_query))
        for t in topics:
            vals = [statistics.mean(r["recall@10"] for r in rows if r["topic"] == t) for rows in per_query.values()]
            print(f"{t[:41]:<42}" + "".join(f"{v:>15.2f}" for v in vals))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "per_query": per_query}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

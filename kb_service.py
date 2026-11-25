"""Resident knowledge-base search service: loads the model, vectors, chunks, BM25 and entity lookup once,
then answers searches in milliseconds instead of paying the multi-second cold start per query.

  python kb_service.py                 # serves http://127.0.0.1:8766 (KB_SERVICE_PORT / --port)

  GET  /health   {"status": "ok", "chunks", "built_at", "bm25", "uptime_s"}
  POST /search   {"query", "k": 5, "doc": null, "mode": "hybrid", "neighbors": 1, "rerank": "off"}
                 -> {"results": [...], "confidence": {"top_score", "margin"}, "matched_entities", "related",
                     "mode", "reranked", "took_ms"}; optional "topic": "<hub name>" (fused hub-restricted search)
                 and "route": true (boost the hubs the query points at); results then carry "topics"
  POST /hub      {"name": "calculus"} -> hub summary, path, sub-topics, top documents (404 if no hub matches)
  POST /hubs     {"depth": 2} (or GET /hubs) -> {"hubs": [tree with sizes]}

Binds to 127.0.0.1 only (no auth). `query_knowledge.py "question" --server` uses it when it is up.
Restart it after a build so it picks up the new index.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from query_knowledge import DEFAULT_MODE, MODES, SERVICE_PORT, KnowledgeBase  # noqa: E402

LOCK = threading.Lock()  # one search at a time: the model and BM25 scorer are shared


def make_handler(kb: KnowledgeBase, started: float):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/hubs":
                return self._hubs({})
            if self.path != "/health":
                return self._send(404, {"error": "not found"})
            self._send(200, {"status": "ok", "chunks": len(kb.chunks), "built_at": kb.manifest.get("built_at"),
                             "bm25": kb.bm25 is not None, "uptime_s": round(time.time() - started)})

        def _hubs(self, req):
            if not kb.hubs:
                return self._send(404, {"error": "no topic hubs (run kb_topics.py build)"})
            with LOCK:
                self._send(200, {"hubs": kb.hubs.tree(int(req.get("depth", 2)))})

        def _hub(self, req):
            name = str(req.get("name", "")).strip()
            if not name:
                return self._send(400, {"error": "bad request: give a hub name"})
            with LOCK:
                h = kb.hub(name) if kb.hubs else None
            self._send(200, h) if h else self._send(404, {"error": f"no topic hub matches {name!r}"})

        def do_POST(self):
            if self.path not in ("/search", "/hub", "/hubs"):
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except (ValueError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"bad request: {e}"})
            if self.path == "/hub":
                return self._hub(req)
            if self.path == "/hubs":
                return self._hubs(req)
            try:
                query = str(req["query"]).strip()
                if not query:
                    raise ValueError("empty query")
                args = dict(k=int(req.get("k", 5)), doc=req.get("doc"), mode=req.get("mode") or DEFAULT_MODE,
                            neighbors=int(req.get("neighbors", 1)), rerank=req.get("rerank") or "off",
                            topic=req.get("topic") or None, route=bool(req.get("route", False)))
                if args["mode"] not in MODES or args["rerank"] not in ("off", "auto", "on"):
                    raise ValueError(f"mode must be one of {MODES}, rerank one of off/auto/on")
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"bad request: {e}"})
            t = time.perf_counter()
            with LOCK:
                res = kb.search(query, **args)
            res["took_ms"] = round(1000 * (time.perf_counter() - t), 1)
            self._send(200, res)

        def log_message(self, *_):  # keep the console quiet
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Serve knowledge-base search on 127.0.0.1.")
    ap.add_argument("--port", type=int, default=SERVICE_PORT)
    args = ap.parse_args()
    t0 = time.time()
    kb = KnowledgeBase()
    kb.search("warm up the model", k=1)  # loads the embedder now, not on the first real query
    if kb.hubs:  # load topic hubs now too
        print(f"kb_service: {sum(n.get('status') == 'active' for n in kb.hubs.nodes)} topic hubs", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(kb, time.time()))
    print(f"kb_service: {len(kb.chunks)} chunks, BM25 {'on' if kb.bm25 else 'off'}, loaded in "
          f"{time.time() - t0:.1f}s; listening on http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

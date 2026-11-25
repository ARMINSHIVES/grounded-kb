"""End-to-end tests on a tiny generated corpus: python -m pytest eval -q  (~1 min, CPU)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

AGENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(AGENT / "eval"))
from query_knowledge import KnowledgeBase, _join  # noqa: E402
from run_eval import score_query  # noqa: E402

WORDS = {
    "Topic_A": "eigenvalue spectrum laplacian matrix graph connectivity cheeger expander",
    "Topic_B": "bellman value iteration contraction discount policy reward markov",
    "Topic_C": "pandas dataframe groupby merge index column series pivot",
}


def para(topic, n):
    w = WORDS[topic].split()
    return " ".join(w[(n + i) % len(w)] for i in range(70)) + f" paragraph{n}."


def run_build(raw, out, *args):
    env = dict(os.environ, KB_RAW_DIR=str(raw), KB_OUT_DIR=str(out), KB_BUILD_LOCK=str(out.parent / ".build.lock"))
    subprocess.run([sys.executable, str(AGENT / "build_knowledge.py"), *args], env=env, check=True,
                   capture_output=True, timeout=900)


@pytest.fixture(scope="module")
def kb_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("kb")
    raw, out = root / "raw", root / "out"
    for topic, n_paras in (("Topic_A", 12), ("Topic_B", 40), ("Topic_C", 6)):
        (raw / topic).mkdir(parents=True)
        (raw / topic / f"{topic.lower()}.txt").write_text("\n\n".join(para(topic, i) for i in range(n_paras)))
    (raw / "Topic_A" / "rare.txt").write_text("The xylophonic resonator is described only in this note.")
    run_build(raw, out)
    return out


@pytest.fixture(scope="module")
def kb(kb_dir):
    return KnowledgeBase(kb_dir)


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_doc_filter_applies_before_ranking(kb, mode):
    n_c = sum(c["doc"].startswith("Topic_C/") for c in kb.chunks)
    # "merge" is the only Topic_C word: unfiltered, Topic_B would fill every slot
    res = kb.search("bellman value iteration contraction merge", k=10, doc="topic_c", mode=mode)
    docs = [r["doc"] for r in res["results"]]
    assert docs and all(d.startswith("Topic_C/") for d in docs)
    assert len(docs) == min(10, n_c)


def test_doc_filter_without_match_returns_nothing(kb):
    assert kb.search("bellman", doc="no_such_doc")["results"] == []


def test_bm25_finds_rare_exact_term(kb):
    res = kb.search("xylophonic", k=3, mode="bm25")
    assert res["results"][0]["doc"] == "Topic_A/rare.txt"


def test_hybrid_ranks_topic_first(kb):
    res = kb.search("bellman value iteration discount", k=3, mode="hybrid")
    assert all(r["doc"].startswith("Topic_B/") for r in res["results"])
    assert set(res["confidence"]) == {"top_score", "margin"}


def test_neighbors_merge_adjacent_chunks_without_duplicates(kb):
    plain = kb.search("bellman value iteration", k=5, mode="dense")
    wide = kb.search("bellman value iteration", k=5, mode="dense", neighbors=1)
    seen = []
    for r in wide["results"]:
        pos = [kb.chunk_pos[c] for c in r["chunk_ids"]]
        assert r["chunk_id"] in r["chunk_ids"]
        assert pos == list(range(pos[0], pos[0] + len(pos)))  # contiguous
        assert {kb.chunks[p]["doc"] for p in pos} == {r["doc"]}
        seen += r["chunk_ids"]
    assert len(seen) == len(set(seen))
    assert sum(len(r["text"]) for r in wide["results"]) > sum(len(r["text"]) for r in plain["results"])


def test_join_drops_repeated_overlap():
    a = "first part of the text and the shared overlap words"
    b = "and the shared overlap words then the rest"
    assert _join(a, b) == "first part of the text and the shared overlap words then the rest"
    assert _join("abc", "xyz") == "abc\nxyz"


def test_stale_extras_fall_back_to_graph(kb_dir, kb):
    meta_path = kb_dir / "extras.json"
    meta = json.loads(meta_path.read_text())
    try:
        meta_path.write_text(json.dumps({**meta, "built_at": "stale"}))
        old = KnowledgeBase(kb_dir)
        assert old.bm25 is None
        assert old.search("bellman", mode="hybrid")["mode"] == "dense"
        name = kb.entities[0]["name"]
        assert old.entity(name) == kb.entity(name)
        q = "bellman value iteration"
        assert old.related_entities(old.match_entities(q)) == kb.related_entities(kb.match_entities(q))
    finally:
        meta_path.write_text(json.dumps(meta))


def test_index_extras_rebuilds_from_outputs(kb_dir, tmp_path):
    (kb_dir / "extras.json").unlink()
    run_build(tmp_path, kb_dir, "index-extras")  # raw dir unused by the post-step
    assert KnowledgeBase(kb_dir).bm25 is not None


def test_score_query_metrics():
    docs = ["X/a", "Topic/b", "Y/c", "Topic/d"] + ["Z/e"] * 16
    m = score_query(docs, ["topic/"], n_relevant=2)
    assert m["recall@5"] == 1.0 and m["mrr@10"] == 0.5
    dcg, idcg = 1 / 1.584962500721156 + 1 / 2.321928094887362, 1 + 1 / 1.584962500721156
    assert m["ndcg@10"] == pytest.approx(dcg / idcg)
    assert score_query(docs, ["topic/", "none/"], 2)["recall@20"] == 0.5

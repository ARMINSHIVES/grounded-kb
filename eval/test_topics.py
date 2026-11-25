"""Topic hubs (kb_topics.py, kb_hubs.py): selection rules on hand-made arrays, then a tiny generated KB end to end.

  python -m pytest eval/test_topics.py -q      (~2 min, CPU)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

AGENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AGENT))
import kb_hubs  # noqa: E402
import kb_topics as kt  # noqa: E402
from query_knowledge import KnowledgeBase  # noqa: E402


# ---------------------------------------------------------------- pure selection rules

def tiny_tax():
    # 0 root, 1 child of 0, 2 child of 1, 3 sibling root
    nodes = [{"id": "r", "broader": []}, {"id": "r.a", "broader": ["r"]}, {"id": "r.a.b", "broader": ["r.a"]},
             {"id": "s", "broader": []}]
    return nodes, kt.ancestor_matrix(nodes)


def test_ancestor_matrix_is_transitive():
    _, A = tiny_tax()
    assert A[2].tolist() == [True, True, False, False]
    assert not A[0].any() and not A[3].any()


def run_select(ct, cz, active=None, label_ok=None, doc_codes=(), alias_codes=(), cs=None):
    """cz are z-scores; cosines default to z / 10, so DELTA = 0.05 in cosine is half a z unit here."""
    cs = np.array(cz, np.float32) / 10 if cs is None else cs
    nodes, A = tiny_tax()
    T = len(nodes)
    active = np.ones(T, bool) if active is None else np.asarray(active)
    label_ok = np.ones(T, bool) if label_ok is None else np.asarray(label_ok)
    ptr, lab, z = kt.select(np.array(ct, np.int16), np.array(cz, np.float16), np.array(cs, np.float16), np.zeros(len(ct), np.int32),
                            np.array(doc_codes, np.int64), np.array(alias_codes, np.int64), active, label_ok, A)
    return [lab[ptr[i]:ptr[i + 1]].tolist() for i in range(len(ct))]


def test_select_keeps_most_specific_topic_and_drops_its_ancestors():
    assert run_select([[1, 2, 0, 3]], [[5.0, 4.8, 4.5, 1.0]]) == [[2]]


def test_select_keeps_unrelated_topics_within_delta_only():
    assert run_select([[2, 3, 1, 0]], [[5.0, 4.6, 0.0, 0.0]]) == [[2, 3]]
    assert run_select([[2, 3, 1, 0]], [[5.0, 3.5, 0.0, 0.0]]) == [[2]]


def test_below_threshold_chunk_stays_unassigned():
    assert run_select([[2, 3, 1, 0]], [[kt.TAU - 0.6, 0.0, 0.0, 0.0]]) == [[]]


def test_negative_prototype_wins_best_but_is_never_a_label():
    # row 3 plays a negative prototype: it beats row 2 by more than DELTA, so row 2 is suppressed
    assert run_select([[3, 2, 1, 0]], [[6.0, 4.0, 0, 0]], label_ok=[True, True, True, False]) == [[]]


def test_inactive_topic_is_skipped_for_the_next_candidate():
    assert run_select([[2, 3, 1, 0]], [[5.0, 4.8, 0, 0]], active=[True, True, False, True]) == [[3]]


def test_doc_boost_lifts_a_borderline_chunk():
    s = [[kt.S_MIN - 0.01, 0, 0, 0]]
    assert run_select([[2, 3, 1, 0]], [[3.0, 0, 0, 0]], cs=s) == [[]]
    assert run_select([[2, 3, 1, 0]], [[3.0, 0, 0, 0]], cs=s, doc_codes=[0 * 4 + 2]) == [[2]]


def test_high_cosine_with_low_z_is_not_labelled():
    assert run_select([[2, 3, 1, 0]], [[kt.TAU - 0.5, 0, 0, 0]], cs=[[0.6, 0, 0, 0]]) == [[]]


def test_doc_labels_need_enough_hits():
    T = 4
    ct = np.array([[2, 0]] * 6 + [[3, 0]] * 1 + [[1, 0]] * 93, np.int16)
    cz = np.full(ct.shape, kt.DOC_TAU + 1, np.float16)
    docs = np.zeros(100, np.int32)
    out = kt.doc_labels(ct, cz, docs, 1, np.array([-1]), np.ones(T, bool), np.ones(T, bool))
    assert 0 * T + 2 in out and out[2] == 6          # 6 hits >= DOC_MIN_HITS
    assert 0 * T + 3 not in out                       # 1 hit in 100 chunks: neither rule
    assert out[0 * T + 1] == 93


def test_merge_history_keeps_ids_and_deprecates_removed_nodes():
    base = [dict(id="x", label="X", parent=None, aliases=[], seeds=["a"], negative=[], related=[], crosswalk={}, broader=[]),
            dict(id="x.y", label="Y", parent="x", aliases=[], seeds=["b"], negative=[], related=[], crosswalk={}, broader=["x"])]
    nodes, v1, ch1 = kt.merge_history(json.loads(json.dumps(base)), None, {})
    assert v1 == 1 and {c["op"] for c in ch1} == {"added"}
    old = {"version": v1, "nodes": nodes}
    same, v_same, ch = kt.merge_history(json.loads(json.dumps(base)), old, {})
    assert v_same == 1 and ch == []
    fewer, v2, ch2 = kt.merge_history(json.loads(json.dumps(base[:1])), old, {})
    assert v2 == 2 and {"op": "deprecated", "id": "x.y"} in ch2
    assert {n["id"]: n["status"] for n in fewer} == {"x": "active", "x.y": "deprecated"}


def test_check_dag_rejects_cycles():
    nodes = [{"id": "a", "parent": "b", "broader": []}, {"id": "b", "parent": "a", "broader": []}]
    with pytest.raises(ValueError, match="cycle"):
        kt.check_dag(nodes)


# ---------------------------------------------------------------- end to end on a generated corpus

TEXT = {
    "Calc": "derivative chain rule tangent slope differentiation product rule quotient rule limit continuity",
    "Graphs": "graph vertex edge spanning tree coloring planar matching adjacency path cycle",
    "RL": "bellman value iteration policy reward discount markov decision agent q-learning",
    "Finance": "option futures swap hedging derivatives market price strike portfolio trader",
}


def para(topic, n):
    w = TEXT[topic].split()
    return " ".join(w[(n + i) % len(w)] for i in range(70)) + f" paragraph{n}."


def seeds():
    node = lambda id, label, parent, s, neg=(): dict(id=id, label=label, parent=parent, aliases=[], seeds=list(s),
                                                     negative=list(neg), related=[], crosswalk={},
                                                     broader=[parent] if parent else [], source="test")
    return [node("math", "Mathematics", None, ["mathematics"]),
            node("math.calc", "Calculus", "math", ["calculus derivatives and limits"]),
            node("math.calc.deriv", "Derivatives", "math.calc", ["derivative chain rule tangent slope"],
                 neg=["financial derivatives options futures swaps hedging"]),
            node("math.graphs", "Graph theory", "math", ["graph vertices edges spanning trees coloring"]),
            node("cs", "Computer science", None, ["computer science"]),
            node("cs.rl", "Reinforcement learning", "cs", ["bellman value iteration policy reward"]),
            node("econ", "Economics", None, ["economics and finance"]),
            node("econ.fin", "Financial derivatives", "econ", ["options futures swaps hedging markets"])]


def run_build(raw, out, *args):
    env = dict(os.environ, KB_RAW_DIR=str(raw), KB_OUT_DIR=str(out), KB_BUILD_LOCK=str(out.parent / ".build.lock"))
    subprocess.run([sys.executable, str(AGENT / "build_knowledge.py"), *args], env=env, check=True,
                   capture_output=True, timeout=900)


@pytest.fixture(scope="module")
def loose():
    """Thresholds for a 4-topic corpus (a topic is a quarter of it, so member z-scores are small)."""
    mp = pytest.MonkeyPatch()
    for k, v in dict(TAU=0.3, S_MIN=0.0, DOC_TAU=0.3, MIN_CHUNKS=1, MIN_DOCS=1, SEED_TOPK=5, REFINE_TOPK=10,
                     DELTA=0.1, SEED_MIN_COS=0.0, STRONG_COS=0.0).items():
        mp.setattr(kt, k, v)
    mp.setattr(kt, "seed_nodes", seeds)
    mp.setattr(kt, "OVERRIDES", Path("does_not_exist.json"))
    mp.setattr(kb_hubs, "REPORT_MIN_CHUNKS", 1)
    mp.setattr(kb_hubs, "STRONG_COS", 0.0)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def kb_dir(tmp_path_factory, loose):
    root = tmp_path_factory.mktemp("kbt")
    raw, out = root / "raw", root / "out"
    for topic, n in (("Calc", 12), ("Graphs", 12), ("RL", 12), ("Finance", 12)):
        (raw / topic).mkdir(parents=True)
        (raw / topic / f"{topic.lower()}.txt").write_text("\n\n".join(para(topic, i) for i in range(n)))
    run_build(raw, out)
    kt.build(out)
    return out


@pytest.fixture(scope="module")
def kb(kb_dir):
    return KnowledgeBase(kb_dir)


def folder_of(kb, positions):
    return {kb.chunks[p]["doc"].split("/")[0] for p in positions}


def test_hub_gathers_its_folder_and_ancestors_inherit(kb):
    h = kb.hubs
    rl = h.members("cs.rl")
    n_rl = sum(c["doc"].startswith("RL/") for c in kb.chunks)
    assert folder_of(kb, rl) == {"RL"} and len(rl) == n_rl
    assert set(rl) <= set(h.members("cs"))
    assert folder_of(kb, h.members("math.graphs")) == {"Graphs"}


def test_polysemous_finance_chunks_stay_out_of_derivatives(kb):
    h = kb.hubs
    assert "Finance" not in folder_of(kb, h.members("math.calc.deriv"))
    assert "Finance" not in folder_of(kb, h.members("math"))
    assert folder_of(kb, h.members("econ.fin")) == {"Finance"}


def test_doc_level_labels_and_hub_view(kb):
    hub = kb.hub("calculus")
    assert hub["id"] == "math.calc" and hub["path"] == ["Mathematics"]
    assert [c["id"] for c in hub["children"]] == ["math.calc.deriv"]
    assert [d["doc"] for d in hub["top_docs"]] == ["Calc/calc.txt"]


def test_resolve_by_label_alias_and_embedding(kb):
    assert kb.resolve_topic("Graph theory") == "math.graphs"
    assert kb.resolve_topic("cs.rl") == "cs.rl"
    assert kb.resolve_topic("markov decision processes and q-learning") == "cs.rl"  # no label match: prototype


def test_topic_search_fuses_hub_results(kb):
    plain = kb.search("tangent slope of a curve", k=5)
    res = kb.search("tangent slope of a curve", k=5, topic="calculus")
    assert res["topic"] == "math.calc" and "topic" not in plain
    assert res["results"][0]["doc"] == "Calc/calc.txt"
    assert all("topics" in r for r in res["results"])
    routed = kb.search("bellman value iteration", k=3, route=True)
    assert "routed" in routed


def test_wrong_topic_cannot_hide_the_answer(kb):
    # an explicit --topic puts the hub's chunks first, but the plain best hit follows right after them
    plain = kb.search("bellman value iteration", k=3)
    n_hub = len(kb.hubs.members("math.graphs"))
    res = kb.search("bellman value iteration", k=n_hub + 1, topic="graph theory")
    assert res["topic"] == "math.graphs"
    assert plain["results"][0]["chunk_id"] in [r["chunk_id"] for r in res["results"]]


def test_reports_fall_back_to_extractive_without_a_model(kb_dir, kb, monkeypatch):
    monkeypatch.setenv("KB_CLAUDE_BIN", str(kb_dir / "no_such_claude.exe"))
    kb_hubs.write_reports(kb_dir)
    reps = [json.loads(line) for line in open(kb_dir / kb_hubs.REPORTS, encoding="utf-8")]
    calc = next(r for r in reps if r["id"] == "math.calc")
    assert calc["generated_by"] == "extractive" and calc["taxonomy_version"] == 1 and calc["sources"]
    assert "embed_model" in calc


def test_export_has_hub_nodes_and_edges(kb_dir, kb):
    kb_hubs.export(kb_dir)
    g = json.loads((kb_dir / kb_hubs.GRAPH_EXPORT).read_text(encoding="utf-8"))
    ids = {n["id"] for n in g["nodes"]}
    assert {"topic:math.calc", "topic:cs.rl"} <= ids
    assert {"source": "topic:math.calc", "target": "topic:math", "type": "broader"} in g["edges"]
    assert any(e["type"] == "about_topic" and e["source"] == "doc:RL/rl.txt" and e["target"] == "topic:cs.rl" for e in g["edges"])
    assert (kb_dir / kb_hubs.OUTLINE).exists()


def test_incremental_assignment_labels_new_docs_without_new_prototypes(kb_dir, kb, tmp_path_factory):
    raw = kb_dir.parent / "raw"
    (raw / "RL" / "rl2.txt").write_text("\n\n".join(para("RL", i + 50) for i in range(6)))
    proto = (kb_dir / kt.PROTO_FILE).read_bytes()
    run_build(raw, kb_dir)  # the build's own hook scores the new chunks
    with np.load(kb_dir / kt.ASSIGN_FILE) as z:
        assert len(z["chunk_ids"]) == len(np.load(kb_dir / "embeddings.npy", mmap_mode="r"))
    kt.assign(kb_dir)  # same, with this test's thresholds
    assert (kb_dir / kt.PROTO_FILE).read_bytes() == proto
    kb2 = KnowledgeBase(kb_dir)
    new = [i for i, c in enumerate(kb2.chunks) if c["doc"] == "RL/rl2.txt"]
    assert new and set(new) <= set(kb2.hubs.members("cs.rl"))
    assert json.loads((kb_dir / kt.TAX_FILE).read_text(encoding="utf-8"))["version"] == 1

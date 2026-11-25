"""Topic labels: noisy entity names (LaTeX, code, control-character names, ligature-broken PDF text) are skipped."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_knowledge import label_ok, topic_label  # noqa: E402

VOCAB = {"effect": 900, "confidence": 700, "finite": 800, "element": 600, "nite": 40, "low": 500, "flow": 400}


@pytest.mark.parametrize("name", ["NUL", "o o", "o o o", "oo o o", "F F", "bf C", "e ect", "con dence",
                                  "nite element", "num_samples", "displaystyle", "mathbf", "frac", "dashedName",
                                  "numpy as np", "assert np", "unittest import TestCase", "plt", "cfg", "bz2",
                                  "trl-internal-testing", "arXiv preprint arXiv", "Journal of Economics", "of the",
                                  "pip install", "theta"])
def test_noise_is_rejected(name):
    assert not label_ok(name, VOCAB)


@pytest.mark.parametrize("name", ["Markov chain", "value function", "Ramsey Numbers", "MCP", "OpenAI", "Qwen2",
                                  "causal effect", "finite element", "low rank", "zeta function", "Association for Computational",
                                  "self-attention", "Nash equilibrium"])
def test_real_terms_pass(name):
    assert label_ok(name, VOCAB)


def test_label_takes_the_top_ranked_names_that_pass():
    names = ["NUL", "o o", "o o o", "Real Analysis", "e ect", "vector field", "displaystyle", "metric space"]
    assert topic_label(names, vocab=VOCAB) == "Real Analysis, vector field, metric space"


def test_label_falls_back_to_document_title_words():
    names = ["displaystyle", "mathbf", "frac", "theta", "Riemann"]
    titles = ["wikipedia Riemann hypothesis", "Riemann_hypothesis notes", "hypothesis testing 2019"]
    assert topic_label(names, titles, VOCAB) == "Riemann, hypothesis, notes"

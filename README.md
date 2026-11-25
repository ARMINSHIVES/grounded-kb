# grounded-kb

A local search engine over your own documents, so an agent can answer with a document and section it can point to.

Part of [Manez](https://github.com/ARMINSHIVES), a set of tools for running AI agents under rules.

## What and why

Agents that answer from memory invent things. `grounded-kb` turns a folder of PDFs, slides, Word files, notebooks, text and GitHub repos into a hybrid index (dense embeddings, BM25 and an entity graph) and serves search from a warm local process, so an agent can look things up first and cite what it found. On top of the chunk index it sorts documents into topic hubs by meaning, not by folder. Everything runs on a CPU. A free Kaggle GPU can take over embedding and OCR when a corpus is large.

## Headline results

These numbers come from my private corpus and a private 66-query golden set. Neither is published, so you can't reproduce them. `eval/run_eval.py` ships with a 3-line example query file, so you can run the same harness on your own documents.

- Hybrid search reached nDCG@10 of 0.842 on a 657k-chunk build, against 0.830 for dense alone and 0.828 for BM25 alone (no rerank).
- Median latency per query on that eval: BM25 76 ms, hybrid 139 ms, dense 158 ms, hybrid with the cross-encoder reranker 1,912 ms.
- Reranking only when the top two scores are close (margin 0.005) fired on 25 of 66 queries and moved recall@5 from 0.907 to 0.912.
- Topic routing (`--route`) lowered recall@5 from 0.927 to 0.912 on the same eval, so it is off by default.
- The full corpus is 950,660 chunks across 5,108 documents, sorted into 197 topic hubs. The hub selection constants were tuned on a 950k-chunk build, and a 50-chunk sample put the weak labels under 10% precision.
- About 629k chunks were embedded on a Kaggle T4 in 10 to 40 minutes.
- Table numbers extracted from a PDF are checked against the raw text layer of the page.

## Features

- Hybrid retrieval: dense (BAAI/bge-small-en-v1.5 in FAISS), BM25, or both, with an optional cross-encoder rerank.
- Inputs: PDF, PPTX, DOCX, TXT/MD/RST/TEX/CSV, IPYNB, and text files holding GitHub links (the repo is shallow-cloned and its docs and code indexed).
- Cached, checkpointed embeddings, so a rebuild only embeds new chunks.
- Topic hubs: a taxonomy from OpenAlex and PhySH, optional MSC2020 math classes and curated nodes. Each chunk gets up to three topic labels. Hub reports are extractive, or a short summary from `claude -p`.
- Entity graph with Louvain clustering. Optional Claude-extracted entities (`--llm`, paid, cached per chunk).
- Per-page PDF extraction with a pypdf fallback, plus optional layout-aware extraction (see Licence).
- A resident HTTP service on `127.0.0.1:8766` for millisecond searches, which [mcp-hub](https://github.com/ARMINSHIVES/mcp-hub) can use as its `kb` backend.
- A Kaggle notebook and scripts for GPU embedding and OCR.

## Quick start

Python 3.11. Only Windows was tested. The first run downloads bge-small (about 130 MB). `torch` installs as the CPU build.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
```

Add documents and build. Files go into `Knowledge_Raw/<dest>/` and the index into `Knowledge_Vectorized/`:

```
python build_knowledge.py add paper.pdf https://github.com/owner/repo --dest Topic_Name
python query_knowledge.py "your question" -k 5
```

Other commands:

```
python build_knowledge.py                       # incremental rebuild
python build_knowledge.py --rebuild             # ignore the caches
python kb_service.py                            # warm service on 127.0.0.1:8766 (/search, /health)
python query_knowledge.py "question" --server   # use the running service
python query_knowledge.py --hubs                # print the topic hub tree
python scripts/fetch_msc2020.py                 # optional: download MSC2020 for the math classes
python kb_topics.py build                       # build the taxonomy (about 5 to 10 min on CPU)
python kb_topics.py reports                     # hub summaries via claude -p
```

Run the retrieval eval on your own corpus. The shipped `eval/queries.jsonl` has three examples whose `relevant_doc_substrings` name folders (`Reinforcement_Learning/`, `Deep_Learning/`) that you must replace with your own:

```
python eval/run_eval.py --queries eval/queries.jsonl
python eval/run_eval.py --modes dense hybrid hybrid+rerank hybrid+auto --per-topic
python eval/run_hub_eval.py
```

## How it works

| Path | What it is |
|---|---|
| `build_knowledge.py` | Extraction, chunking, TF-IDF entities, embeddings, FAISS, entity graph, Louvain topics. Also `add` and the GPU-offload commands |
| `pdf_extract.py` | Per-page PDF text and the table-number check |
| `kb_index.py` | BM25 index, entity index and graph-edge streaming at query time |
| `query_knowledge.py` | The `KnowledgeBase` class and CLI: dense, bm25, hybrid, rerank, entity and topic lookups |
| `kb_service.py` | The warm HTTP service |
| `kb_topics.py`, `topic_seeds.py`, `kb_hubs.py` | Taxonomy build, topic prototypes, chunk labelling, hub reports, graph export |
| `wiki_math.py` | Turns Wikipedia's MathML into `$...$` LaTeX in saved pages |
| `docling_pages.py`, `embed_on_gpu.py`, `ocr_on_gpu.py`, `gpu_offload/` | GPU helpers and the Kaggle notebook with its step list (`gpu_offload/KAGGLE_STEPS.md`) |
| `taxonomy_sources/` | OpenAlex and PhySH files and their README |
| `taxonomy_overrides.json` | Your edits to the taxonomy, kept across rebuilds |
| `eval/` | Tests on tiny generated corpora, plus `run_eval.py` and `run_hub_eval.py` |

Topic scoring happens in centred vector space. A prototype starts from a topic's label, aliases and seed phrases, and a chunk gets a label only when it passes a similarity floor and a z-score gate. A topic the corpus doesn't cover is marked unsupported instead of forced. The method is described at the top of `kb_topics.py`.

## Configuration

| Variable | Meaning |
|---|---|
| `KB_RAW_DIR` | Where documents live (default `Knowledge_Raw/` next to the scripts) |
| `KB_OUT_DIR` | Where the index is written (default `Knowledge_Vectorized/`) |
| `KB_SERVICE_PORT` | Service port (or `--port`), default 8766 |
| `KB_BUILD_LOCK` | Build lock file |
| `KB_CLAUDE_BIN` | The `claude` binary used for hub reports |

To feed [mcp-hub](https://github.com/ARMINSHIVES/mcp-hub), start `kb_service.py` and set `MCP_HUB_KB_URL` on the hub. The service binds to localhost and has no authentication.

## Limits and known gaps

- The retrieval numbers above come from a private corpus and cannot be reproduced from this repo. The example eval files are placeholders.
- Only Windows was tested. The test suite took 3 min 53 s here (86 passed, 3 skipped).
- Restart the service after a build so it picks up the new index.
- The service answers one search at a time.
- Weak topic labels were under 10% precise in a 50-chunk sample. Treat hub membership as a navigation aid, not ground truth.
- Without the MSC2020 file, the math classes are skipped and the affected hubs hang from their OpenAlex math parent.
- The Kaggle offload needs a Kaggle account with phone verification.

## Licence

Code: MIT, Armaan Francisco Shivpuri.

- PyMuPDF and PyMuPDF4LLM are AGPL-3.0. They are not in `requirements.txt`. `pip install -r requirements-agpl.txt` adds them by choice for better PDF layout (headings, tables, columns). Without them, `pdf_extract.py` falls back to pypdf. Three PDF tests skip without the extra and pass with it. If you distribute a build that bundles it, the AGPL applies to that bundle.
- MSC2020 (CC BY-NC-SA 4.0) is not bundled. `scripts/fetch_msc2020.py` downloads it, and its terms apply to your copy.
- OpenAlex and PhySH files are CC0 and bundled, with attribution in `taxonomy_sources/README.md`.
- Models are downloaded at run time: [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), and GOT-OCR 2.0 for the OCR script. Check each model card for its licence.
- Other dependencies are MIT, BSD, Apache-2.0 or MIT/MPL-2.0 (tqdm).

## Part of Manez

This is the knowledge engine of [Manez](https://github.com/ARMINSHIVES). The other parts are [mcp-hub](https://github.com/ARMINSHIVES/mcp-hub), [limit-aware-launcher](https://github.com/ARMINSHIVES/limit-aware-launcher) and [social-publisher](https://github.com/ARMINSHIVES/social-publisher).

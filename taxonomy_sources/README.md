# Taxonomy sources

Inputs for `kb_topics.py` (topic hubs). Fetched 2026-11-22.

Attribution: OpenAlex (OurResearch, https://openalex.org) and PhySH (APS Physics Subject Headings,
https://github.com/physh-org/PhySH) are CC0 public-domain dedications; they are bundled here unchanged, credited as a
courtesy.

| File | Source | Licence | Used for |
|---|---|---|---|
| `openalex_compact.json` | `https://api.openalex.org/domains`, `/fields`, `/subfields` (4 domains, 26 fields, 252 subfields, checked against the API's `meta.count`) | CC0 | L0-L2 nodes, Wikidata crosswalks |
| `openalex_domains.json`, `openalex_fields.json` | the raw API pages behind the compact file | CC0 | provenance |
| `MSC_2020.csv` (not bundled) | `https://msc2020.org/MSC_2020.csv` (tab-separated, 6,603 codes; 63 two-digit classes); fetch it with `python scripts/fetch_msc2020.py` | CC BY-NC-SA 4.0 (non-commercial, share alike), so this repository doesn't ship it | math L3 nodes and their seed phrases; optional |
| `physh.json.gz`, `physh_LICENSE.md` | `github.com/physh-org/PhySH` (3,910 concepts, 19 disciplines) | CC0 | crosswalk ids for the physics hubs |

Not used:
- ACM CCS 2012: `dl.acm.org/ccs` and the acm.org XML download return HTTP 403 to scripts, so the CS branch uses
  OpenAlex Computer Science subfields plus curated nodes, with no ACM ids.
- DDC, LCC, the Wikipedia category graph: excluded by design (licence, no free machine-readable tree, not a DAG).

The OpenAlex list fetched on 2026-11-22 has 10 Mathematics subfields; Analysis, Logic, Control and Optimization
and General Mathematics are missing, so `topic_seeds.py` adds them as curated nodes. The MSC calculus classes in
the design notes were checked against the CSV: 26A03, 26A06, 26A15, 26A24, 26A36, 26A42, 26Bxx, 40A05, 41A58.

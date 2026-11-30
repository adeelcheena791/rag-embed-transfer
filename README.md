# rag-embed-transfer

Code, design documents, prompts, raw outputs and analysis scripts for the paper

**Retrieval Gains Are Not Answer Gains: A Frozen-Passage Study of Encoders and Readers in Retrieval-Augmented Generation**
Muhammad Adeel, School of Software Engineering, Zhengzhou University.

The study is complete. All results reported in the paper are generated from the raw outputs in this repository.

## Research question
Embedding models for retrieval-augmented generation (RAG) are usually chosen by their retrieval scores, but system
builders pay for answer quality. The paper asks how much of a retrieval gain reaches the answer, and whether this
depends on the language model that reads the passages (the *reader*).

## Frozen-passage protocol
The top-5 passages each retriever returns for each question are stored once and replayed unchanged to every reader,
with the same prompt and greedy decoding. Every reader therefore sees the same retrieval gain, and differences between
readers in the answer gain reflect the readers alone. The conversion is summarized by the transfer ratio
T = ΔEM / ΔHit@5 against a baseline encoder (all-MiniLM-L6-v2). A composition test on HotpotQA gives each question
one supporting passage plus four distractors (ONE), or the same list with one distractor replaced by the second
supporting passage (BOTH), so the two inputs differ in exactly one passage.

## Setup
| | |
|---|---|
| Datasets | Natural Questions (BEIR test, joined to NQ-open answers: 2,255 questions); HotpotQA (BEIR, fullwiki answers: 2,000 questions) |
| Corpus | one 300,000-passage sub-corpus per dataset, containing all gold passages; plus a full-corpus rerun on NQ |
| Retrievers | BM25; all-MiniLM-L6-v2 (baseline), bge-small/base/large-en-v1.5, e5-base-v2, Qwen3-Embedding-0.6B |
| Main readers | Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (4-bit AWQ, vLLM) |
| Reader-size study | Qwen3 0.6B, 1.7B, 4B, 8B, 14B and Gemma 3 1B, 4B, 12B (4-bit GGUF, Ollama), plus 8-bit and 16-bit Qwen3 controls |
| Metrics | Hit@5, Both@5 (both HotpotQA supporting passages), exact match (EM), token F1, answer containment, AHit@5 |

## Study phases
The study ran in five phases between September and November 2026. Each phase began with a dated design document,
committed to `design/` before its runs. Only the Phase 5 design (`design/addendum_v0.6.md`) was also registered
publicly on OSF before its data existed:
https://osf.io/62sm9/overview?view_only=acdbdc38306343b29f0733a39121b351

| Phase | Content | Design document |
|---|---|---|
| 1 | NQ, Qwen2.5-7B reader, seven retrievers | `design/experiment_design_v0.2.md` and addenda v0.2.x |
| 2 | HotpotQA and Llama-3.1-8B reader | `design/addendum_v0.3*.md` |
| 3 | full-corpus rerun on NQ and passage-text checks | `design/addendum_v0.4*.md` |
| 4 | Qwen3 and Gemma 3 readers on the stored passages | `design/addendum_v0.5*.md` |
| 5 | precision control, composition test, abstention prompt, 12B/14B readers (OSF-registered) | `design/addendum_v0.6.md` |

## Where to find what the paper reports
| Paper item | Location |
|---|---|
| Paper sources (journal version) | `manuscript_ipm/vjcs/` (`latexmk -pdf main.tex`) |
| Preprint version | `manuscript_ipm/preprint/main.pdf` |
| Extended technical report (all tables, records, deviations) | `manuscript_ipm/preprint/supplementary_report.pdf` |
| Reader prompts (paper, Appendix D) | `src/generation/prompts.py`; Phase 4/5 run kits `experiments/v05_reader_scaling/kit/v05.py`, `experiments/v06_controls/kit/v06.py` |
| Dated design documents | `design/` |
| Retrieval, generation and evaluation code | `src/`; Kaggle notebooks for Phases 1–3 in `notebooks/` |
| Raw outputs (stored passage IDs, reader answers, run metadata, model digests) | `paper_inputs/` |
| Analysis results behind every number | `paper_outputs/` |
| Human labels (miss audit, second annotator) | `annotation/` |
| Scripts that write number macros, tables and figures | `manuscript_ipm/revision_v04/scripts/` |
| Unit tests | `tests/` (`python -m pytest -q`) |

Every number in the paper is inserted from the macro files `numbers*.tex`. The copies in `manuscript_ipm/vjcs/` are
identical to those written by the scripts below into `manuscript_ipm/revision_v07/latex/`.

## Reproducing the results (from the repository root, no GPU needed)
```
python3 -m src.v05.analysis && python3 -m src.v05.posthoc             # Phase 4 analysis and post hoc tables
python3 -m src.v06.analysis                                          # Phase 5 (registered) analysis
python3 -m src.v06.posthoc2 && python3 -m src.v06.posthoc3           # post hoc analyses (not registered)
python3 manuscript_ipm/revision_v04/scripts/audit_answers_v06.py     # two-annotator agreement
python3 manuscript_ipm/revision_v04/scripts/make_v07_scaling.py      # Phase 4 tables and figures
python3 manuscript_ipm/revision_v04/scripts/make_v08_phase5.py       # Phase 5 tables and figures
python3 manuscript_ipm/revision_v04/scripts/make_v08_review_tables.py
python3 manuscript_ipm/revision_v04/scripts/make_v07_tex.py          # number macros (\ev{...})
python3 manuscript_ipm/revision_v04/scripts/prepare_v07_latex.py     # copy tables and figures
python3 -I manuscript_ipm/revision_v04/scripts/independent_check_v08.py   # recomputes Phase 5 results from raw outputs
```
The independent check recomputes the registered Phase 5 contrasts from the raw reader outputs without using the project
code, and reports the number of mismatches. Phases 1–3 outputs are stored in `paper_inputs/` and can be re-analysed
without a GPU. Rerunning the readers needs a GPU; the run metadata record model revisions, Ollama version and model digests.

## Licences
Datasets and models are used under their own licences, listed in the paper (Appendix E). An archived copy of this
repository with a DOI will be deposited on acceptance.

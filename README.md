# rag-embed-transfer

Code, design documents, raw outputs and analysis scripts for the manuscript *How much of a retrieval gain reaches the
answer? A frozen-passage study of embedding models, reader size and multi-hop evidence*.

The study stores the retrieved passages of BM25 and six open embedding models once and replays them to ten open readers
(0.6B–14B parameters) on Natural Questions and HotpotQA. It ran in five phases between September and November 2026.
Each phase started from a dated design document in `design/`; only the Phase 5 document (`design/addendum_v0.6.md`)
was also registered on OSF before its data existed.

## Layout
| Folder | Content |
|---|---|
| `design/` | design document and addenda, one per phase (v0.2–v0.6), with the deviations recorded later in the manuscript |
| `src/` | retrieval, generation, evaluation and analysis code (`src/v05`: Phase 4, `src/v06`: Phase 5 and post hoc analyses) |
| `notebooks/` | Kaggle notebooks for Phases 1–3 |
| `experiments/` | run kits for Phases 4 (`v05_reader_scaling`) and 5 (`v06_controls`), run on one laptop GPU with Ollama |
| `paper_inputs/` | raw run outputs: retrieved passages, reader answers, run metadata (model revisions, digests, software versions) |
| `paper_outputs/` | analysis results (JSON, CSV) from which every number in the manuscript is generated |
| `annotation/` | human-label pages and labels (judge validation, miss audit, second annotator) |
| `manuscript_ipm/revision_v07/latex/` | manuscript and supplementary LaTeX sources |
| `manuscript_ipm/revision_v04/scripts/` | scripts that write the number macros, tables and figures, and the consistency checks |
| `tests/` | unit tests (`python -m pytest -q`) |

## Rebuilding the manuscript numbers, tables and figures (from the repository root)
```
python3 -m src.v05.analysis && python3 -m src.v05.posthoc             # Phase 4 analysis and its post hoc tables
python3 -m src.v06.analysis                                          # Phase 5 analysis
python3 -m src.v06.posthoc2 && python3 -m src.v06.posthoc3           # post hoc analyses (not registered)
python3 manuscript_ipm/revision_v04/scripts/audit_answers_v06.py     # two-annotator agreement
python3 manuscript_ipm/revision_v04/scripts/make_v07_scaling.py      # Phase 4 tables and figures
python3 manuscript_ipm/revision_v04/scripts/make_v08_phase5.py       # Phase 5 tables and figures
python3 manuscript_ipm/revision_v04/scripts/make_v08_review_tables.py
python3 manuscript_ipm/revision_v04/scripts/make_v07_tex.py          # number macros (\ev{...}) and prediction tables
python3 manuscript_ipm/revision_v04/scripts/prepare_v07_latex.py     # copy tables and figures, cross-document labels
cd manuscript_ipm/revision_v07/latex && latexmk -pdf supplementary.tex && latexmk -pdf manuscript.tex && cd -
python3 -I manuscript_ipm/revision_v04/scripts/independent_check_v08.py   # recomputes Phase 5 results from raw outputs
python3 manuscript_ipm/revision_v04/scripts/numeric_report.py manuscript_ipm/revision_v07/latex
```
Phases 1–3 results come from the Kaggle notebooks; their outputs are stored in `paper_inputs/` and need no GPU to
re-analyse. Rerunning the readers needs a GPU; the Phase 4 and 5 run metadata record the Ollama version and model digests.

## Licences
Datasets and models are used under their own licences (listed in the manuscript's ethics statement and the
supplementary revision table). An archived copy of this repository with a DOI will be deposited on acceptance.

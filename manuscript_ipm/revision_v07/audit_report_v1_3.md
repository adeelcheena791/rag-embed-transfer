# Final correction and submission-readiness audit — manuscript v1.3 (6 November 2026)

No experiment was added or rerun, and no number was changed. Every number in the PDFs is still inserted by script from the
committed outputs. After the edits: numeric report 76 macros, 0 mismatches; `independent_check_v08` (Phase 5) and
`independent_check_v07` (Phase 4) 0 mismatches; `check_revised` no hard failures; no undefined references in either
document; main paper 24 pages, supplement 27 pages. The only overfull box is the known one on the class's highlights page.

## Deliverable 2 — Change log

| Location | Original problem | Correction made | Reason |
|---|---|---|---|
| Introduction, end of contributions | "All code, prompts, raw outputs and design documents are released." This contradicts the Data availability statement: reviewers get an anonymised copy now, and the public archive comes only on acceptance | "…are available to reviewers in an anonymised repository and will be archived publicly on acceptance (see Data availability)." | Issue A: reviewer access and public release are now kept apart |
| Data availability | "design documents with their *registration* dates", but only Phase 5 was registered; the embargo was not mentioned; the registration was not said to become public | "with their *commit* dates"; OSF link described as view-only and under embargo; "On acceptance, the repository will be archived publicly with a DOI and the registration will be made public." | Issue A; consistent with §3 (pre-specified vs registered) |
| Ethics, Data and licences | Mistral-7B-Instruct-v0.3 was listed with the readers, so its role was unclear; "In Phase 4" left Phase 5 out, although Phase 5 used the same Qwen3 and Gemma 3 families | Mistral is named as "used only as the Phase 1 LLM judge that was excluded from the analysis". Qwen2.5 and Llama are labelled as the Phase 1–3 readers. "In Phases 4 and 5" | Issue C. Role confirmed from the Phase 1 judge code and Supplementary Table of judge rates |
| Method, §3 (judge sentence) | The judge model was not named in the main text | "An LLM judge of faithfulness (Mistral-7B-Instruct-v0.3) was validated in Phase 1…" | Issue C: the auxiliary model now appears where its use is described |
| Introduction (contribution 1) and Conclusion | "runs on one/a single consumer GPU", but Phases 1–3 ran on Kaggle Tesla T4 GPUs, which are data-centre GPUs | "a single GPU" | Accuracy (hardware records: T4 for Phases 1–3; RTX 4070 Laptop GPU for Phases 4–5) |
| Supplement, design-document list (v0.6) | "registered on OSF on 3 November 2026". The OSF page shows 2 Nov, 7:01 PM in US Eastern time | "3 November 2026, 00:01 UTC" | The OSF API gives date_registered 2026-11-03T00:01:02Z; a reviewer in the Americas sees 2 November |
| references.bib, `lin2024awq` | The title was the arXiv title; the MLSys 2024 version (DBLP) is titled "…for On-Device LLM Compression and Acceleration" | The title now matches the MLSys proceedings; authors already matched (10) | Issue D: the cited venue is MLSys, so its title is used |
| README.md (repository root) | Stale (27 September 2026): it said "main run not yet executed. This repository contains no results". This is what reviewers see first in the mirror | Rewritten: study summary, folder layout, rebuild commands for every table and figure, and which phase is registered | Issue E: reviewers need correct instructions |
| `tools/make_review_branch.sh` (reviewer snapshot) | The Kaggle user name (`muhammadadeel791`) in four restore logs is **not** masked by the anonymous mirror (checked live); the snapshot also held a script with the old cover letter and notes naming the earlier venue and its decision | Second masking layer (user names, author names, e-mail domain, city) applied to the snapshot only, so originals are unchanged; removed `make_submission_package.py`, `revision_v07/README.md`, `revision_v04/change_log.md`, `records/review-log.md` and this report; added `design/COMMIT_DATES.md` (first-commit time in UTC of every design document), because the mirror has no git history | Issue E: no identity leak; registration dates checkable by reviewers |

No change was made to the protected parts (protocol, ratio definition and decomposition, paired comparisons, composition
experiment, reader-size analysis, discussion, alternative explanations, limitations). The scientific checks in §3 of the
audit prompt found no wording that needed correction (details in Deliverable 7).

## Deliverable 3 — Supplementary-material audit

- The supplement exists and builds: 27 pages, **45 tables (S1–S45, not S1–S44)** and 12 figures. Nothing in the main text
  hard-codes a range such as "S1–S44".
- All 18 references from the main paper to the supplement resolve (checked against `supplementary.aux`):

| Main-paper reference | Supplement item | Status |
|---|---|---|
| model revisions | Table S1 (`tab:revisions`) | exists, cited |
| environment / software | Table S2 (`tab:env`) | exists, cited |
| models | Table S3 (`tab:models`) | exists, cited |
| data | Table S4 (`tab:data`) | exists, cited |
| retrieval scores | Table S5 (`tab:retrieval`) | exists, cited |
| full-corpus ratios | Fig. S7 (`fig:fulltransfer`) | exists, cited |
| sensitivity | Table S8 (`tab:sensitivity`) | exists, cited |
| GEE analysis | Section S9 (`sec:gee`) | exists, cited |
| context experiments | Section S10 (`sec:context`) | exists, cited |
| ratio by k | Table S11 (`tab:transferk`) | exists, cited |
| design documents and dates | Section S14 (`sec:designdocs`) | exists, cited; date of v0.6 clarified (UTC) |
| deviations | Section S15 (`sec:deviations`) | exists, cited |
| stack bridge | Table S16 (`tab:bridge`) | exists, cited |
| abstention | Table S20 (`tab:abstention`) | exists, cited |
| size slopes (post hoc) | Table S21 (`tab:slopes`) | exists, cited; labelled post hoc |
| ratio variants (post hoc) | Table S22 (`tab:variants`) | exists, cited; labelled post hoc |
| join selection (post hoc) | Table S23 (`tab:joinsel`) | exists, cited |
| prediction summary | Table S44 (`tab:predsum`) | exists, cited; "Phases 1–4: dated repository documents; Phase 5: registered on OSF" |

- Numbers: main paper and supplement draw from the same generated macro files, so a value cannot differ between them
  unless it is typed by hand; the lexical screen found no hand-typed result numbers. Every supplementary table and figure
  is cited at least once (checked in v1.2, unchanged since).
- Model identifiers: Mistral's role is now stated the same way in the main paper, ethics statement and supplement.
- Not verified: whether every caption in the supplement defines every abbreviation; not re-read line by line this round.

## Deliverable 4 — Reference audit (64 cited references; the bibliography file has 86 entries, uncited ones are not printed)

**Verified today, DOI resolves to the intended work (title, year, first author match):** all 38 entries with a Crossref
DOI, including the three ESWA papers (Liu et al., Shao et al., Xiong et al.). These are 2027 issues published online in
2026; that is correct, not an error.

**Verified today through DataCite (arXiv DOIs):** all 16 arXiv entries. `lu2024bm25s` differs only by an accent, which
the bib encodes.

**Verified today on DBLP or arXiv (no DOI):** `hsia2025ragged` (ICML 2025), `leto2024toward` (arXiv 2411.07396; arXiv
comment "Accepted to NeurIPS 2024 Workshop ATTRIB"), `lewis2020rag` (NeurIPS 2020), `shi2023distracted` (ICML 2023,
pp. 31210–31227), `thakur2021beir` (NeurIPS Datasets and Benchmarks 2021), `wang2020minilm` (NeurIPS 2020),
`zheng2023judge` (NeurIPS 2023), `lin2024awq` (MLSys 2024).

**Incorrect, corrected:** `lin2024awq`: title changed to the MLSys version ("…for On-Device LLM Compression and
Acceleration").

**Not verified online today:** `holm1979` (Scandinavian Journal of Statistics 6, 65–70; JSTOR, no DOI; standard
reference, low risk). `ollama2026` is software; version 0.40.13 is confirmed by all 12 Phase 4/5 run-metadata files.

**Potentially problematic / limits of this audit:**
- Volume, issue and page numbers were not compared field by field for every Crossref entry; title, year and first author were.
- Whether each citation supports its sentence was checked in earlier rounds (literature matrix; two claims were then
  removed or rewritten: the C-Pack training-data claim and the BERGEN "stored runs" claim). It was **not** re-checked for
  all 64 citations in this round.
- `leto2024toward` is a workshop paper (non-archival). It is labelled as such in the bib.

## Deliverable 5 — Reproducibility and anonymisation audit

| Item | Status |
|---|---|
| Anonymous mirror link opens | **verified** (HTTP 200; README, 920 files, "Available until Nov 1, 2027") |
| Mirror masks author identity | **partly**: author name, e-mail and GitHub user are replaced by XXXX; the **Kaggle user name in `paper_inputs/*/raw/restore*.jsonl` was not masked** (checked live) |
| Mirror is current | **no**: the snapshot is from 2 Nov 2026 and lacks the Phase 5 post hoc outputs (`paper_outputs/v06/v06_posthoc3.json` returns 404). The repaired `review` branch (965 files, all identity strings removed) has been pushed, but the mirror only updates when the author refreshes it |
| OSF view-only link opens | **verified**: title "Phase 5 design: controls for the reader-scaling result"; contributors shown as "Anonymous Contributors"; file addendum_v0.6.md attached; registered 2026-11-03 00:01 UTC; Phase 5 runs started 2026-11-04 06:34 UTC (run metadata), after registration |
| `review` branch scan | after the fix: no author names, e-mails, user names, city or local paths (`/home/…`, `/Users/…`) in text files; remaining hits are false positives (base64 image data; "Pizzulo" in an NQ answer) |
| Public GitHub repository | **identifying and public** (GitHub API: visibility public). A reviewer who searches the repository name can find the authors |
| Prior venue | design document `addendum_v0.5.md` (frozen, dated) and the folder name `manuscript_ipm` reveal an earlier submission elsewhere. This is not an anonymity breach, so it was left unchanged to keep the dated record intact |
| Code and raw outputs referenced in the paper | present in the repository (inspected: run kits, Phase 4/5 metadata, analysis scripts, outputs) |
| Numbers reproduced | **independently recomputed from raw outputs**: Phase 4 (EM, pooled ratios, Q4 contrasts) and Phase 5 (P12, P13, Q5–Q9) — 0 mismatches. Phases 1–3 numbers: regenerated by the analysis scripts from stored outputs in earlier rounds, not re-recomputed independently in this round. No reader was rerun (no GPU) |
| Hardware and software | Phases 1–3: Kaggle Tesla T4; Phases 4–5: NVIDIA GeForce RTX 4070 Laptop GPU and Ollama 0.40.13, confirmed by 12/12 metadata files; model digests recorded |

## Deliverable 6 — Remaining author actions

1. **Refresh the anonymous mirror** (anonymous.4open.science → your repository → update/refresh) so that it serves the
   new `review` branch. Until then, reviewers see the old README and miss the Phase 5 post hoc outputs, and the Kaggle user
   name is visible. **Critical before submission.**
2. **Decide on the public GitHub repository**: make it private until acceptance (the mirror can still read it with your
   token), or accept the risk that reviewers find it. Recommended: private.
3. Confirm that the OSF registration will be made public on acceptance. The Data availability statement now says so.
4. In Editorial Manager: confirm the "not under consideration elsewhere" statement; check suggested reviewers for
   conflicts (co-authorship, same institution); optional ORCIDs for both authors.
5. Optional: check the supplementary captions for undefined abbreviations at the PDF proof stage.

## Deliverable 7 — Independent final reviewer report (simulated strict ESWA reviewer; not human peer review)

1. **Research question clear?** Yes. How much of a paired retrieval gain reaches the answer, whether this depends on the
   reader, and how multi-hop evidence changes it. It is stated as an objective with three questions in prose.
2. **Differentiated from RAG evaluation work?** Moderately. The ratio itself is a simple normalisation, and reusing stored
   runs is common practice. The contribution lies in using frozen passages as a control for paired reader comparisons, the
   single-passage composition test and the precision control. The positioning against BERGEN and recent ESWA work is
   fair and verifiable.
3. **Design appropriate for the claims?** Yes for the claims made. Reader comparisons are paired on identical passages,
   and the paper states what this does not isolate (architecture, training data, tuning). The sub-corpus bias towards
   dense retrieval is disclosed. The full-corpus check is scoped to NQ, two encoders and two readers.
4. **Statistical conclusions justified?** Yes. The paper uses paired bootstrap intervals, exact McNemar tests with Holm
   correction, and the reporting rule with its selection effect. Post hoc slopes are labelled post hoc. The non-detected
   Qwen3 single-hop change and the positive Gemma 3 and pooled trends are both reported in the abstract and conclusion.
   Only Phase 5 is called registered.
5. **Limitations disclosed?** Yes. They are grouped by the conclusions they affect: confounded size, partial precision
   control, single runs, lexical EM, author annotators (κ moderate for answers), Wikipedia only, encoders ≤ 0.6B, k = 5,
   and composition does not establish cross-passage reasoning.
6. **Reproducible?** Largely, once the mirror is refreshed. Numbers are scripted from committed outputs and two
   independent recomputations agree. Rerunning the readers needs a GPU, and Phases 1–3 depend on Kaggle images
   (revisions recorded).
7. **Professionally written?** Yes. The text is restrained and terminology is consistent (evidence availability vs
   utilisation vs reasoning). The method section is dense in places.
8. **Ready for submission?** Yes on the manuscript side, **after author action 1** (mirror refresh) and the decision in
   action 2. No critical issue remains in the manuscript files.

**Recommendation (simulated): Minor Revision.** No fatal flaw. Expected requests: a third model family or larger
encoders (external validity), non-author annotators, and a clearer case that the ratio adds information beyond reporting
EM and Hit@5 side by side. The paper already argues this case with the decomposition and the miss-side analysis, but a
skeptical reviewer may still call the contribution incremental. This is the main rejection risk at an applications journal
that prefers new methods.

## ESWA compliance (official Guide for Authors, ScienceDirect, retrieved 6 November 2026)
- Double-anonymised review; title page and anonymised manuscript as separate files: **met** (`eswa_title_page.pdf`,
  `eswa_manuscript.pdf`; no author information in the manuscript; anonymity check passed).
- Abstract ≤ 250 words: **met** (248).
- Highlights 3–5 bullets, ≤ 85 characters each: **met** (5).
- Generative-AI declaration under the prescribed section title: **met** (kept unchanged).
- Full postal address of each affiliation with country: **met** on the title page.
- Data availability statement, competing interests, CRediT, funding: **present**.
- Reference style: Elsevier CAS template with `cas-model2-names` (author–year). It was not re-checked against the guide's
  example list this round.

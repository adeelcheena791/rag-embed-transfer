# Revision report — ESWA manuscript v1.1

No experiment was added or rerun. No number was changed by hand; every number in the PDFs is inserted by script from the
committed outputs (numeric report: 0 mismatches; independent Phase 5 check: 0 mismatches).

## Phase 1 — Diagnosis (before this revision)

**Strongest contributions**
- Frozen-passage design: identical retrieved passages for every reader, so reader contrasts are paired.
- Single-passage composition test (ONE vs BOTH): a direct manipulation of evidence availability.
- Phase 5 controls registered publicly before data existed (precision, all-query basis, abstention prompt, composition).
- Candid reporting of deviations, post hoc status and registration history.

**Main scientific weaknesses**
- Some wording still implied that the decomposition *predicts* or *governs* results, and that size *causes* changes.
- Positioning against BERGEN claimed it "reuses stored runs", which we could not verify from its published abstract.
- The ratio's interpretation (values near 1, small, zero, negative; the selection effect of the reporting rule) was incomplete.
- What the frozen-passage design does and does not control was not stated in one place.
- Composition test: availability, utilisation and cross-passage reasoning were not clearly separated in every section.
- Highlights contained acronyms (NQ, Hit@5); ESWA editors ask for highlights without acronyms.
- Discussion mixed scientific and practical implications; the efficiency trade-off was not discussed there.
- The limitations did not say which conclusions each limitation affects and what still holds.

**Sections needing substantial revision:** Introduction, Discussion, Limitations.
**Light editing:** Abstract, highlights, Method (additions), Results (calibration), Related work (BERGEN), Conclusion.
**Main–supplement inconsistencies found:** none in numbers. Earlier rounds fixed broken cross-references (e.g. the
full-corpus figure moved to the supplement).

## Deliverable 2 — Revision table

| Section | Problem identified | Revision implemented | Scientific benefit |
|---|---|---|---|
| Abstract | "governed by", "rose with reader size" read as causal; gap not stated | Gap sentence added; "algebraic decomposition relates…"; "was higher for larger readers"; final sentence separates ranking from benefit | Accurate, non-causal summary; 249 words |
| Highlights | Acronyms; "did not convert better" contradicted the pooled slope | Rewritten without acronyms; single-hop: "transfer varied little with reader size" | Complies with ESWA highlight guidance; consistent with results |
| Introduction | BERGEN positioning unverified; objective and questions implicit; "predicts" | Objective stated; three questions (i)–(iii) in prose; BERGEN described only by what its abstract states; decomposition presented as a diagnostic; contributions rewritten with "associated with" | Clear gap → objective → design → contributions logic; no unverifiable claim |
| Related work | Difference from benchmark libraries not stated | One sentence on what BERGEN standardises and how the frozen-passage protocol differs | Fair, verifiable novelty positioning |
| Method — protocol | Controls and non-controls not stated together | New paragraph: what replay fixes (passages, order, prompt, decoding), what it does not isolate (architecture, training data, instruction tuning, precision), what the composition test manipulates | Prevents causal over-reading of reader comparisons |
| Method — ratio | Interpretation of values and reporting rule incomplete | Ratio described as a ratio of aggregate changes; meaning of values near 1, small, ~0, negative; instability with small denominators; selection effect of the reporting rule | Addresses the "probability" and "selection" misreadings |
| Method — theory | Already labelled an identity; wording "predictions" | "Consequences" of an accounting identity, not a causal model | Positions Eq. 3 correctly |
| Method — sub-corpus | Implications for rankings and full corpus thin | Paired comparisons preserved; nDCG order preserved on full NQ for four retrievers; absolute scores and non-rerun ratios may differ | Transparent scope of the full-corpus check |
| Method — statistics | Significance vs practical importance | Explicit sentence on significance, practical importance and wide intervals | Correct statistical interpretation |
| Results | A few causal verbs; composition interpretation | "Not associated with a detectably larger rise"; composition establishes value of evidence availability, not cross-passage reasoning; misses "consistent with" both routes | Claims match evidence |
| Discussion | Mixed implications; terms used interchangeably; no efficiency trade-off | Restructured: why only part of a gain reaches the answer; reader capability and evidence use (availability / utilisation / reasoning / accuracy kept apart); relation to earlier work; implications for RAG evaluation; practical implications incl. cost vs answer gain; alternative explanations | Each finding: observation → meaning → explanation → literature → practice → limitation |
| Limitations | Listed, but not linked to conclusions | Retitled "Limitations and threats to validity"; four groups, each stating what is affected and what can still be concluded | Methodological maturity without undermining valid results |
| Conclusion | "Showed directly" for composition | States that reasoning across passages vs extraction remains open; "persisted under a control for precision" | Final message proportionate to evidence |

## Deliverable 3 — Scientific-integrity report

**Claims weakened or removed**
- "BERGEN already reuses stored retrieval runs across readers" → removed (not verifiable from its published abstract).
- "Decomposition predicts / governs" → "relates", "diagnostic", "consequences of an identity".
- "Ratio rose with reader size" → "was higher for larger readers"; "associated with" for size throughout.
- Composition test: "showed directly the mechanism" → "indicated; cross-passage reasoning not established".
- Highlight "larger readers did not convert retrieval gains better" → "transfer varied little with reader size" (the pooled
  post hoc slope is positive; Qwen3 alone shows no detected change).
- Practical guideline on context strategies softened to "deserve attention" (not tested).
- Earlier in this session: the claim that encoder training data include NQ/HotpotQA (with citation) was replaced by a hedged
  statement, because the cited C-Pack paper did not confirm it.

**Methodological limitations clarified:** confounding of size with architecture/training/tuning/precision; partial
precision control (no 12B/14B at higher precision); stack effect larger than reader differences; single runs; lexical EM;
author annotators and moderate answer agreement (κ = 0.62); label misses containing answers; composition confound for bridge
questions; post hoc analyses and within-family multiplicity; registration history.

**Citation issues found**
- BERGEN: the existing entry is correct (Findings of EMNLP 2024, DOI 10.18653/v1/2024.findings-emnlp.449; authors match
  arXiv 2407.01102). The sentence attributed to it was corrected.
- Three ESWA papers (Liu et al., Shao et al., Xiong et al.) were checked on ScienceDirect today (title, authors, volume,
  article number, DOI). They are dated 2027 issues and were published online in 2026; that is not an error.
- The other references were verified in earlier revision rounds (literature matrix in the repository); they were **not all
  re-verified today**. All 64 cited keys resolve; uncited bib entries are not printed.

**Numerical inconsistencies found:** none. One macro-ID collision (two values sharing one ID) was found and fixed earlier
in the session, and a duplicate-ID guard was added to the generator.

**Issues that cannot be resolved with existing evidence:** a third model family; 12B/14B at higher precision; splitting the
composition gain by whether the withheld passage contains the answer (possible from existing outputs but would be a new
post hoc analysis, not done at the author's request); external datasets and larger encoders; non-author annotators;
public release of the repository (author decision; an anonymised copy is provided for review).

## Deliverable 4 — Independent reviewer assessment (strict ESWA reviewer)

**Overall:** a careful, transparent empirical evaluation study with a useful protocol. The contribution is modest but
clear: it measures retrieval-to-answer transfer on identical passages and shows that its size, not the encoder ranking,
depends on the reader.

**Strengths:** paired frozen-passage design; composition intervention; precision and query-basis controls; honest
registration history; scripted numbers with independent recomputation; cost measurements relevant to practitioners.

**Remaining weaknesses**
1. Novelty is incremental: the ratio is a simple normalisation and stored-run reuse is common practice; the contribution
   rests on the design and the empirical pattern.
2. The reader evidence comes from seven 4-bit models in two recent families; the single-hop size association is small and
   family-dependent.
3. The composition test does not separate cross-passage reasoning from answer extraction.
4. External validity: two Wikipedia datasets, sub-corpora, encoders ≤ 0.6B, k = 5.
5. Human evaluation is small and author-made.

**Rejection risks:** an editor who wants a new method rather than an evaluation study; a reviewer who sees the "below 1"
result as trivial (now addressed explicitly in §3.2 and §6.1); limited generalisability.

**Recommended decision (simulated):** minor-to-major revision; no fatal flaw identified. **Ready for submission:** yes,
after the author confirmations below.

## Deliverable 5 — Submission-readiness checklist

| Item | Status |
|---|---|
| Abstract (249 words, ≤ 250) | Satisfactory |
| Highlights (5, ≤ 85 characters, no acronyms) | Satisfactory |
| Keywords (7, ≤ 7) | Satisfactory |
| Introduction | Satisfactory |
| Related work | Satisfactory |
| Research gap | Satisfactory |
| Research questions (prose, (i)–(iii)) | Satisfactory |
| Contributions | Satisfactory |
| Methodology | Satisfactory |
| Results | Satisfactory |
| Discussion | Satisfactory |
| Limitations | Satisfactory |
| Conclusion | Satisfactory |
| Figures and tables (all referenced; captions define metrics and n) | Satisfactory |
| Equations | Satisfactory |
| References | Needs minor correction — full re-verification of all 64 entries not repeated today |
| Supplementary material (builds, no broken references) | Satisfactory |
| Journal formatting (CAS template; abstract, keywords and highlights checked against the ESWA guide) | Needs minor correction — final check in Editorial Manager at upload |
| Data and code availability | Satisfactory (anonymous mirror and OSF view-only link for review; public DOI on acceptance) |
| Declarations (CRediT, competing interests, funding, AI use) | Satisfactory — confirmed by Haorui Fu on 2026-11-05 (name, roles, competing interests, approval) |

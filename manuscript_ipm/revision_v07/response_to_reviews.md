# Response to the simulated reviews (alfa, bravo, charlie) — v0.8

The three reviews and the meta-review were AI-generated pre-submission checks, not journal peer review. This file maps each
concern to the change in the manuscript (M = main paper, S = supplementary material). Numbers are those printed in the
compiled PDFs; every one is inserted from `numbers_v07.tex` by script.

| # | Concern (meta-review) | What changed | Where |
|---|---|---|---|
| 1 | T < 1 on NQ is a metric artefact (label sparsity, EM strictness) | New subsection "What the single-hop ratio measures". Answer-aware denominator (AHit@5): pooled NQ ratio 0.07–0.32 over seven readers, largest upper bound 0.47. Second annotator on the 100-item audit: κ = 0.88 [0.77, 0.96] (yes vs not-yes). Measurement is stated as one part of the gap, not the whole. | M §5.3, §6.1; S Table S-variants |
| 2 | NQ "no change with reader size" is an underpowered null | Reframed as inconclusive throughout. Upper bounds of the null contrasts (0.20–0.27) stated as admitting a doubling. Gemma 3 1B→12B rise on the common basis reported (+0.32 [0.18, 0.46]). No equivalence claimed; limitation added that no margin was fixed in advance. | Abstract, M §5.4, §6.1, §7, §8 |
| 3 | Multi-hop vs single-hop depends on Hit@5 vs Both@5 | Both@5 declared the primary multi-hop metric. Dataset difference reported both ways: significant with Hit@5, not detected with Both@5 (Q9: +0.06 and −0.09). Discussion no longer claims a larger effect for multi-hop in general. | M §5.4 "Single-hop against multi-hop", §6.1 |
| 4 | Stack and quantisation confound; no fp16 control | Phase 5 Part Q: Qwen3 1.7B at 16-bit, 4B and 8B at 8-bit. Precision changed T̄ only for 1.7B on HotpotQA; the 1.7B→8B HotpotQA rise held (Hit@5 +0.19 [0.08, 0.31]; Both@5 +0.08 [0.03, 0.13]; P12 met). Cross-stack comparison still avoided. | M §5.4 "Numeric precision", Table precision; S Fig. precision |
| 5 | 12B/14B on a different basis | Phase 5 Part L ran both on all queries; common two-encoder basis for all readers is now the main reader figure and table. Old 1,000-query figure moved to S. | M Fig. 4, Table 4; S §Phase 4 |
| 6 | "Registered predictions" weaker than claimed | Section renamed "pre-specified"; Phases 1–4 described as repository-dated, not publicly registered; consistency-check nature of P1/P7/P9/P10 and the post-hoc switch of P10 to Both@5 stated in Method, Results and Limitations. Phase 5 registered on OSF (3 Nov 2026) before any prompt was prepared; view-only link for reviewers. | M §3.7, §5.8, §7; title page |
| 7 | T not stable across k, baseline, metric | Stated in the definition, Results and Limitations: ratios describe a retriever pair at depth five, not an encoder property. | M §3.1, §5.2, §7 |
| 8 | Guidelines exceed tested range | Guideline 2 rewritten: "test whether a larger encoder pays off", with the non-equivalence, 0.6B ceiling and reader-dependence caveats; cost stated as retrieval-stage only. | M §5.7, §6.3 |
| 9 | Human audit weak (single annotator) | Second independent annotator on the passage question; κ with bootstrap CI; all disagreements are decided-vs-unsure. Answer-correctness labels still single-annotator (stated). | M §3.8, §5.3, §7; S audit section |
| 10 | Novelty overstated (RAGGED, FiD) | RAGGED and FiD findings described; "none of these studies" removed; T described as a simple normalisation whose use is comparability across readers on fixed passages. | M §1, §2.2, §6.2 |
| 11 | 0.6B exclusion; pooling families | Abstract now gives family-specific ranges; 0.6B kept in tables, excluded from interpretation with reason. | Abstract, M §5.4 |
| U-alfa | Headroom normalisation; NQ join selection; reader cost | Headroom-normalised ratio (HotpotQA Both@5 rise holds, NQ none detected); joined vs unjoined Hit@5 differ by ≤ 0.028, all CIs include 0; reader cost/end-to-end latency stated as not measured. | M §5.3, §5.4, §5.7; S Tables variants, joinsel |
| U-bravo | No ablation of evidence composition; closed-book mixing; decomposition is an identity | Phase 5 Part E: one passage changed (ONE vs BOTH). Δ = 0.111–0.222, all p < 0.001 (P13 met); Δ grows with size in both families (Q7). Ratio on closed-book failures added. Decomposition now labelled descriptive, after the intervention. | M §5.5, Table composition, Fig. 5 |
| U-bravo | Abstention prompt | Phase 5 Part D: readers abstained rarely; Q8 no change detected. | M §5.4; S Table abstention |
| U-charlie | Code/data withheld | Anonymised repository mirror and OSF view-only link given for review. | M Data availability; title page |
| U-charlie | Only two datasets; no encoder > 0.6B | Kept as limitations; not addressed experimentally. | M §7 |
| U-charlie | κ mentioned but not reported | κ reported with CI (two annotators); judge κ in S. | M §5.3; S |
| U-charlie | Regression of ΔEM on ΔHit across pairs | Not done; named in Limitations as an alternative summary. | M §7 |

Authors: Haorui Fu added as co-author (second annotator; ran Phases 4–5); affiliation address added. Language edit done in-house
(no external editor).

## v0.9 (final revision)
- Second annotator re-labelled the reader answers on a page committed before labelling: answers judged correct 50 (original
  annotator 59, EM 24); κ (correct vs not) = 0.62 [0.46, 0.76]. Passage-label κ = 0.88 unchanged.
- Post hoc size slopes over the seven readers of 1–14B (common basis): NQ +0.060 [0.032, 0.090] per doubling (Gemma 3 +0.087,
  Qwen3 +0.026 n.c.); HotpotQA Both@5 +0.056 [0.045, 0.068]. Single-hop result now reported as "modest rise", not
  "inconclusive"; the question-type difference is located in mechanism: EM on retrieval misses rises with size on NQ
  (+0.032/doubling) but not on HotpotQA (+0.009), difference +0.024 [0.009, 0.039].
- Contribution reframed as a frozen-passage evaluation protocol (Algorithm 1); RQ list replaced by prose questions; new title.
- Main paper shortened: Phase 4 five-encoder table, decomposition table, predictions summary, full-corpus figure and design
  document list moved to the supplement.
- Three verified 2026/2027 ESWA RAG papers added to the introduction, related work and discussion.

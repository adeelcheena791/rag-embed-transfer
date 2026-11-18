# Design addendum v0.6 (2026-11-02) — Phase 5: controls for the reader-scaling result

Status: written and committed **before** any Phase 5 generation. Phase 4 outputs are known (addenda v0.5, v0.5.1; results
archive `v05_results_20261101_2218.zip`), as are post hoc analyses of them (`src/v05/posthoc.py`). Phase 5 was designed in
response to three simulated reviews of the v0.7 manuscript (AI reviewers, not human peer review). Its purpose is to test
whether the Phase 4 reading survives three threats the reviews named: 4-bit quantisation, the smaller basis of the 14B and 12B
readers, and the absence of a direct test of how readers use multi-hop evidence. Every question below is stated before data
exist; directional predictions are marked as such, and two-sided questions use the Q4 reading rule.

## Machine, stack, inputs, decoding, scoring
Same laptop (RTX 4070 Laptop, 8 GB), Ollama, decoding options, prompts A1/A2, scorer, retrieved passage ids and query orders as
Phase 4. The kit (`experiments/v06_controls/kit/v06.py`) records the model digest of every run and stops if a tag does not
resolve to the digest listed here (first 12 hex characters as published on ollama.com, read 2026-11-02).

| Tag | Digest | Role |
|---|---|---|
| qwen3:1.7b-q4_K_M | 8f68893c685c | Phase 4 reader (evidence test) |
| qwen3:4b-q4_K_M | 2bfd38a7daaf | Phase 4 reader (evidence test) |
| qwen3:8b-q4_K_M | 500a1f067a9f | Phase 4 reader (evidence test, abstention) |
| gemma3:1b-it-q4_K_M | 97558784bdc9 | Phase 4 reader (evidence test) |
| gemma3:4b-it-q4_K_M | 68ceab7e468a | Phase 4 reader (evidence test) |
| qwen3:1.7b-fp16 | e9354f6174db | Part Q (same weights, 16-bit) |
| qwen3:4b-q8_0 | 6461746fd6b5 | Part Q (same weights, 8-bit) |
| qwen3:8b-q8_0 | e56358ca25dd | Part Q (same weights, 8-bit; 8.9 GB, partly on CPU) |
| qwen3:14b-q4_K_M | bdbd181c33f2 | Part L |
| gemma3:12b-it-q4_K_M | b92b218582c5 | Part L |

qwen3:8b-fp16 (16 GB) and qwen3:4b-fp16 (8.1 GB) do not fit the GPU and are not used; 8-bit is the highest precision that
runs at a usable speed for 4B and 8B on this machine.

## New conditions
- **ONE and BOTH (HotpotQA, prompt A1, k = 5).** For each query with supporting passages {g_a, g_b} (order of `gold_pids`),
  a seeded choice (numpy `default_rng(0)` over the query order) names the *kept* supporting passage g_k and the *other* g_o.
  Distractors D1..D4 are the non-supporting passages of the stored top-5 lists, taken in rank order from e5-base-v2, then
  bge-large, bge-base, bge-small, Qwen3-Embedding-0.6B, MiniLM-L6 and BM25, without repeats (every query has at least four).
  A seeded permutation of the five slots (same generator) places g_k and D1..D4. ONE = that list. BOTH = the same list with D4
  replaced by g_o in D4's slot. The two conditions differ in exactly one passage. All passage texts are among those already
  used in Phase 4.
- **A3R1, A3R4, A3R5 (NQ).** Prompt A3 (abstention; Appendix A) with the stored top-5 passages of MiniLM-L6, bge-large and
  e5-base-v2. A reply "I don't know" scores 0, as in Phase 1.

## Parts, in run order
| Part | Reader(s) | Plan | Sample | Conditions | Prompts per reader |
|---|---|---|---|---|---|
| Q | qwen3:1.7b-fp16, qwen3:8b-q8_0, qwen3:4b-q8_0 | hiprec | all (fallback: leading 1,000 if median latency over the first 200 prompts > 3 s) | NQ: R1–R6, GOLD, CB; HotpotQA: R1–R6, GOLD, CB, ONE, BOTH | 38,040 |
| E | qwen3 1.7B/4B/8B, gemma3 1B/4B (Q4_K_M) | comp | all | HotpotQA: ONE, BOTH | 4,000 |
| D | qwen3:1.7b-q4_K_M, qwen3:8b-q4_K_M | abst | all | NQ: A3R1, A3R4, A3R5 | 6,765 |
| L | qwen3:14b-q4_K_M, gemma3:12b-it-q4_K_M | largefull | all (fallback: leading 1,000 if median > 4 s) | NQ: R1, R4, R5, GOLD, CB; HotpotQA: the same plus ONE, BOTH | 25,275 |

Parts run in this order; if time runs out, the paper reports what finished and says what did not. Part L re-runs the 10,000
items that the 14B and 12B readers answered in Phase 4; the overlap is used as a determinism check at scale (share of
identical outputs), not to replace earlier outputs.

## Pre-specified questions and predictions (bootstrap B = 10,000, seed 0, one index per dataset shared by all readers)
**Part Q — quantisation.** Pooled ratio T̄ as in Eq. 2 (five dense encoders; Hit@5, and Both@5 for HotpotQA).
- **Q5 (two-sided, primary of Part Q).** T̄(qwen3:8b-q8_0) − T̄(qwen3:1.7b-fp16) on NQ (Hit@5), HotpotQA (Hit@5) and
  HotpotQA (Both@5): does the Q4 reading hold at higher precision? Reading: rises / falls / no change detected.
- **P12 (directional).** On HotpotQA with Both@5, the Q5 contrast has a lower 95% bound above 0.
- **Q6 (two-sided).** Precision effect per size, T̄(high) − T̄(Q4_K_M) for 1.7B, 4B and 8B, and whether it differs between
  8B and 1.7B (difference of the two precision effects), per dataset and metric.
- Descriptive: EM per condition at each precision; share of identical normalised answers between precisions.

**Part E — evidence composition.**
- **P13 (directional).** For each of qwen3 1.7B/4B/8B and gemma3 1B/4B, EM(BOTH) > EM(ONE) on HotpotQA (exact McNemar,
  α = 0.05, Holm over the five readers).
- **Q7 (two-sided, primary of Part E).** Composition gain Δ = EM(BOTH) − EM(ONE): does Δ change from qwen3 1.7B to 8B, and from
  gemma3 1B to 4B? Paired bootstrap of the difference of Δ; reading as Q4.
- Secondary: Δ by question type (bridge, comparison); Δ for the Part Q and Part L readers.

**Part D — abstention prompt.**
- **Q8 (two-sided).** Pooled ratio over bge-large and e5-base-v2 against MiniLM-L6 under A3, qwen3 8B − 1.7B, NQ.
- Descriptive: the same ratio under A1 on the same queries and encoders; abstention rates; EM on Hit@5 misses under A3.

**Part L — large readers on the full basis.**
- **Q9 (two-sided).** T̄ over bge-large and e5-base-v2 (the encoders run for these readers), all queries: qwen3 14B − 1.7B and
  gemma3 12B − 1B, on NQ (Hit@5), HotpotQA (Hit@5, Both@5); the smaller readers' values on the same two-encoder basis come
  from their Phase 4 outputs.
- Descriptive: determinism on the 10,000 re-run items; Δ (Part E) for the large readers.

**Dataset difference (all parts, two-sided).** For Q5 and Q9: (HotpotQA contrast) − (NQ contrast), with the two datasets
resampled independently (NQ seed 0, HotpotQA seed 1), for HotpotQA Hit@5 and HotpotQA Both@5.

Multiplicity: Holm within P13; all other questions are reported with their intervals and labelled as the confirmatory set of
Phase 5. Analyses not listed here are labelled post hoc.

## Integrity
`KIT_SHA256.txt` holds the sha256 of `v06.py` at this commit. Inputs are built by `src/v06/make_inputs.py` from committed files
only and listed with their sha256 in `inputs/MANIFEST.json`. The kit can reuse the Phase 4 passage files only if their sha256
equals the value recorded in the Phase 4 archive (`prepare_meta.json`). The person running the kit may not change `v06.py`,
`inputs/` or any run parameter.

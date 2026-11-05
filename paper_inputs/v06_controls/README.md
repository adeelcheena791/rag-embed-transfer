# Phase 5 results archive (design/addendum_v0.6.md; OSF registration 62sm9, 3 Nov 2026)

`v06_results_20261104_2158.zip` (sha256 in `.sha256`) was produced on the Phase 4 laptop (RTX 4070 Laptop, 8 GB; Ollama
0.40.13) with kit v0.6.0-kit-1 (`experiments/v06_controls/kit`). Checks done on receipt (2026-11-05):
- every run's `kit_sha256` equals `KIT_SHA256.txt`; every model digest equals the one fixed in the addendum;
- every planned item answered exactly once (hiprec 38,040; comp 4,000; abst 6,765; largefull 25,275); no duplicates;
- no fallback: every latency decision chose the full sample;
- prompts were prepared on 2026-11-03 04:35 UTC, after the OSF registration (2026-11-03 00:01 UTC), from the Phase 4
  passage files (sha256 verified); the prompt files equal a local rebuild byte for byte (CRLF line endings on Windows);
- `MANIFEST_results.json` lists itself and therefore does not match its own hash (known kit packing quirk); all other files match.

Analysis: `python3 -m src.v06.analysis` → `paper_outputs/v06/`; tables and figures:
`python3 manuscript_ipm/revision_v04/scripts/make_v08_phase5.py`; independent check:
`python3 -I manuscript_ipm/revision_v04/scripts/independent_check_v08.py` (0 mismatches on 2026-11-05).

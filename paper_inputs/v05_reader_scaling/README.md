# Phase 4 raw results (reader scaling)

`v05_results_20261101_2218.zip` — produced on the run laptop (RTX 4070 Laptop GPU 8 GB, Ollama 0.40.13) by
`experiments/v05_reader_scaling/kit/v05.py` at commit bcb077a (sha256 52336a5c…, recorded in every meta file), after
addenda v0.5 (9dab619) and v0.5.1 (e075fe3) were committed. Runs: 2026-10-31 12:13Z to 2026-11-01 14:18Z.

Checks done on receipt (2026-11-02): every data file matches the results manifest (the manifest also lists a stale copy of
itself from an earlier `pack`, a harmless kit bug); the prompts rebuilt from the frozen inputs and the returned passages
reproduce the sha256 recorded on the laptop (file written with Windows line endings); every run is complete with unique
items; no thinking text in any output; both large-model fallback checks chose first1000 (median 1.69 s and 1.47 s).
Analysis: `python3 -m src.v05.analysis` → `paper_outputs/v05/`.

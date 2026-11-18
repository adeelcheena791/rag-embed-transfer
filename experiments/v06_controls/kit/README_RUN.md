# Phase 5 experiment: how to run it on the laptop

**What this does.** Like Phase 4, the kit gives language models (the "readers") fixed questions with fixed Wikipedia
passages and records their short answers. Phase 5 adds three checks that reviewers asked for:
- **Part Q:** the same Qwen3 models at higher precision (16-bit and 8-bit instead of 4-bit);
- **Part E:** HotpotQA questions with one versus both supporting passages;
- **Part D:** a prompt that allows the answer "I don't know";
- **Part L:** the 14B and 12B models on all questions instead of 1,000.

**Machine.** The same laptop as Phase 4 (RTX 4070 Laptop, 8 GB, 16 GB RAM, Windows). Free disk: **at least 40 GB** for the
new models (about 17 GB) plus any Phase 4 models that were deleted. If the Phase 4 models are still installed, they are used
again and not downloaded.

**The one rule.** Do not edit `v06.py` or anything in `inputs/`, and do not change any command or setting below. The script
checks itself, checks every model's exact version, and refuses models or plans that are not in the design.

**Time.** About 40 hours of computing in total (Part Q about 17 h, E about 2 h, D about 2 h, L about 20 h). The parts run one
after another; you can send results after each part.

---

## Step 1. Tools
Python, Ollama, `pyarrow` and `huggingface_hub` from Phase 4 are enough. Extract this zip to a short folder, for example
`C:\v06_kit`, open it in PowerShell ("Open in Terminal") and run:
```
python v06.py check
```
It must end with **`RESULT: ready`** and show **`Kit file: unmodified`**.

## Step 2. Keep the laptop awake
Charger connected; Settings → System → Power → sleep when plugged in → **Never**; hard surface, free airflow.

## Step 3. Run everything (one command)
You need the folder of the **old Phase 4 kit** (for example `C:\v05_kit`); it contains a `prompts` folder. In its own
PowerShell window, in the new kit folder:
```
powershell -NoExit -ExecutionPolicy Bypass -File .\run_all.ps1 -OldKit "C:\v05_kit"
```
- It reuses the Phase 4 passages (checked against the study's records, no download), downloads only missing models, runs
  Parts Q, E, D and L in order, and makes a results zip after each part.
- If the old kit folder no longer exists, run it without `-OldKit "..."`; the corpus is then downloaded again (20–40 min).
- If it stops for any reason (power cut, restart, Ctrl+C), **run the same command again**; finished work is skipped.
- `qwen3:8b-q8_0` is larger than the GPU memory and runs partly on the CPU; it is slow. The 14B and 12B models too. If a
  model is too slow, the script switches by itself to the smaller sample fixed in the design. This is expected.
- To see progress from a second window in the same folder: `python v06.py status`

The same steps one by one (only if you do not use `run_all.ps1`):
```
python v06.py prepare --from-v05 "C:\v05_kit"
python v06.py run qwen3:1.7b-fp16 --plan hiprec
python v06.py run qwen3:8b-q8_0 --plan hiprec
python v06.py run qwen3:4b-q8_0 --plan hiprec
python v06.py run qwen3:1.7b-q4_K_M --plan comp
python v06.py run qwen3:4b-q4_K_M --plan comp
python v06.py run qwen3:8b-q4_K_M --plan comp
python v06.py run gemma3:1b-it-q4_K_M --plan comp
python v06.py run gemma3:4b-it-q4_K_M --plan comp
python v06.py run qwen3:1.7b-q4_K_M --plan abst
python v06.py run qwen3:8b-q4_K_M --plan abst
python v06.py run qwen3:14b-q4_K_M --plan largefull
python v06.py run gemma3:12b-it-q4_K_M --plan largefull
python v06.py pack
```

## Step 4. Send the results
`run_all.ps1` creates `v06_results_<date>.zip` after each part (or run `python v06.py pack`). Send the newest one to the
author (Google Drive or WeTransfer link). Sending after Part Q and again at the end is ideal.

## If something goes wrong
| Message | What to do |
|---|---|
| `Ollama: NOT REACHABLE` | Start Ollama from the Start menu, then rerun the same command. |
| `STOP: ... has digest ..., expected ...` | The model version differs from the design. Do not continue; send a screenshot. |
| `STOP: ... passages ... differs from the Phase 4 record` | Run without `-OldKit` (download instead). |
| `STOP: ... thinking text` | Stop. Send `results\log.txt` and the results file to the author. |
| `WARNING: v06.py has been modified` | Extract the original zip again; do not edit the script. |
| Disk full | Free space (for example delete the `work` folder of the old kit); do not delete any `results` folder. |
| Anything else | Screenshot of the terminal plus `results\log.txt` to the author. |

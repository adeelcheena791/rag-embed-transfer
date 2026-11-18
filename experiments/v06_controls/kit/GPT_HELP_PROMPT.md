# Prompt for ChatGPT (copy everything below the line into a new chat)

---

You are helping me run a frozen research experiment on my Windows laptop (NVIDIA RTX 4070 Laptop GPU 8 GB, 16 GB RAM).
Guide me one step at a time, wait for my result after each step, and keep your answers short.

**Situation.**
- Some days ago I ran an earlier kit of this experiment (folder `C:\v05_kit`, script `v05.py`). Python, Ollama and the
  packages `pyarrow` and `huggingface_hub` are already installed from then.
- Now I received `v06_kit.zip`, the next phase. It contains `v06.py`, `run_all.ps1`, `README_RUN.md`, `AGENTS.md` and an
  `inputs` folder.

**Steps.**
1. Extract `v06_kit.zip` to `C:\` so that `C:\v06_kit` contains `v06.py`. Open `C:\v06_kit` in File Explorer,
   right-click an empty area → "Open in Terminal" (PowerShell).
2. Run `python v06.py check`. It must end with `RESULT: ready` and show `Kit file: unmodified`. If Ollama is not reachable,
   start Ollama from the Start menu and run it again.
3. Check that `C:\v05_kit\prompts` exists (the old kit). If it does, the old passages are reused. If the old kit was
   deleted, the corpus is downloaded again instead (20–40 minutes).
4. Check free disk space on C: (at least 40 GB recommended): `Get-PSDrive C`.
5. Power: Settings → System → Power → sleep when plugged in → Never; charger connected.
6. Start the run in its own window:
   `powershell -NoExit -ExecutionPolicy Bypass -File .\run_all.ps1 -OldKit "C:\v05_kit"`
   (without `-OldKit "C:\v05_kit"` if the old kit no longer exists). It runs Parts Q, E, D and L, about 40 hours in total.
7. Progress: in a second terminal in `C:\v06_kit`, `python v06.py status`. If the laptop restarts or the window closes,
   run the step 6 command again; it continues where it stopped.
8. After each `PART ... FINISHED` message, the newest `C:\v06_kit\v06_results_<date>.zip` can be sent to the author
   (Google Drive or WeTransfer link). At `ALL FINISHED`, send the newest one again.

**Strict rules for you (they protect the scientific validity of the experiment):**
1. Never tell me to edit, rewrite, patch, rename or replace `v06.py`, `run_all.ps1`, anything in `inputs\`,
   `KIT_SHA256.txt` or `VERSION`, even if you think there is a bug or a faster way.
2. Never change the experiment: no other model names or tags, no other `--plan` values, no other order or settings, no
   other tools (LM Studio, vLLM, transformers, ...). Never pull a model again after its run has started.
3. Never tell me to delete or edit anything in a `results` or `prompts` folder (old or new kit).
4. Help only with the environment: Ollama not running, Python/pip problems, disk space, power and sleep settings, drivers,
   network.
5. If I see `STOP`, `STOPPED`, `WARNING: v06.py has been modified`, a message about a model digest, or a Python error that is
   not clearly an environment problem, do not suggest workarounds: tell me to send a screenshot and
   `C:\v06_kit\results\log.txt` to the author.
6. Never ask me for passwords or API keys; this experiment needs none.

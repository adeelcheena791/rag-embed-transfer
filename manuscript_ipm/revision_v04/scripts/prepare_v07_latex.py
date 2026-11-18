"""Copy the generated tables and figures into the ESWA manuscript (revision_v07) and point cross-references across the
main paper and the supplementary material.

    python3 manuscript_ipm/revision_v04/scripts/prepare_v07_latex.py

The main paper reads supplementary labels with prefix S- and the supplement reads main-paper labels with prefix M-
(package xr). Table files are copied from revision_v04/latex/tables (where the generators write them); the copies differ
only in these label prefixes. tab_predictions.tex is written directly into revision_v07 by make_v07_tex.py.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "manuscript_ipm/revision_v04/latex"
DST = ROOT / "manuscript_ipm/revision_v07/latex"
MAIN_TABLES = {"tab_transfer", "tab_cost"}
MAIN_LABELS = {"eq:ratio", "eq:pooled", "eq:decomp", "tab:transfer", "tab:cost",
               "tab:related", "sec:prereg", "sec:ratio", "app:prompts", "app:prereg"}
RENAME = {"app:judge": "sec:judge"}
TEXT = {"tab_humanaudit": [("Blinded human audit", "Human audit"), ("one annotator, the author", "one annotator, one of the authors"),
                           ("Qwen reader", "Qwen2.5 reader")],
        "tab_judge": [("between the author's labels", "between human labels"), ("pre-registered rule", "pre-specified rule")],
        "tab_gee": [("(registered secondary model)", "(pre-specified secondary model)")],
        "tab_transfer": [("NQ Qwen & NQ Llama & HotpotQA Qwen & HotpotQA Llama",
                          "NQ Qwen2.5 & NQ Llama-3.1 & HotpotQA Qwen2.5 & HotpotQA Llama-3.1"),
                         ("pre-registered rule", "pre-specified rule"),
                         ("relative to MiniLM-L6, with 95\\% bootstrap intervals.}",
                          "relative to MiniLM-L6 for the Phase~2 readers (Qwen2.5-7B, Llama-3.1-8B), $k=5$, with 95\\% bootstrap intervals; NQ: \\ev{N.nq.joined} queries, HotpotQA: \\ev{N.hp.gen}.}")],
        "tab_scaling_cond": [("for the EM gain of e5-base-v2 over MiniLM-L6.}",
                              "for the EM gain of e5-base-v2 over MiniLM-L6. EM given a miss rests on \\ev{V7.ph.nmiss.nq} NQ and \\ev{V7.ph.nmiss.hp} HotpotQA questions missed by e5-base-v2 (\\ev{V7.ph.nmiss1000.nq} and \\ev{V7.ph.nmiss1000.hp} on the leading 1,000 queries).}")]}
GEMMA = {"tab_scaling", "tab_scaling_em", "tab_scaling_T", "tab_scaling_cond", "tab_bridge"}


def fix(text: str, in_main: bool) -> str:
    def sub(m):
        lab = RENAME.get(m.group(1), m.group(1))
        if in_main and lab not in MAIN_LABELS:
            return f"\\ref{{S-{lab}}}"
        if not in_main and lab in MAIN_LABELS:
            return f"\\ref{{M-{lab}}}"
        return f"\\ref{{{lab}}}"
    return re.sub(r"\\ref\{([^}]+)\}", sub, text)


def main():
    for f in sorted((SRC / "tables").glob("*.tex")):
        if f.name == "tab_predictions.tex":
            continue
        t = fix(f.read_text(), f.stem in MAIN_TABLES)
        for a, b in TEXT.get(f.stem, []):
            assert a in t, (f.stem, a)
            t = t.replace(a, b)
        if f.stem in GEMMA:
            t = t.replace("Gemma3-", "Gemma 3 ")
        (DST / "tables" / f.name).write_text(t)
    for f in sorted((SRC / "figs").glob("*.pdf")):
        shutil.copy(f, DST / "figs" / f.name)
    print("tables and figures copied")


if __name__ == "__main__":
    main()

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
MAIN_TABLES = {"tab_transfer", "tab_scaling", "tab_scaling_cond", "tab_cost"}
MAIN_LABELS = {"eq:ratio", "eq:pooled", "eq:decomp", "tab:transfer", "tab:scaling", "tab:scaling_cond", "tab:cost",
               "tab:predsum", "tab:related", "sec:prereg", "sec:ratio", "app:prompts", "app:prereg"}
RENAME = {"app:judge": "sec:judge"}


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
        (DST / "tables" / f.name).write_text(fix(f.read_text(), f.stem in MAIN_TABLES))
    for f in sorted((SRC / "figs").glob("*.pdf")):
        shutil.copy(f, DST / "figs" / f.name)
    print("tables and figures copied")


if __name__ == "__main__":
    main()

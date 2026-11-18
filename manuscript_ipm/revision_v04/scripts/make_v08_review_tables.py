"""Supplementary tables for the post hoc analyses requested in review (paper_outputs/v06/v06_posthoc2.json).

    python3 manuscript_ipm/revision_v04/scripts/make_v08_review_tables.py

Writes tab_variants.tex (answer-aware, headroom-normalised and closed-book-failure pooled ratios) and tab_joinsel.tex (Hit@5
of joined vs unjoined NQ queries) into revision_v07/latex/tables, with CSV copies in paper_outputs/v06/tables.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
W = json.load(open(ROOT / "paper_outputs/v06/v06_posthoc2.json"))
TEX = ROOT / "manuscript_ipm/revision_v07/latex/tables"
CSV = ROOT / "paper_outputs/v06/tables"
READERS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Gemma3-1B", "Gemma3-4B"]
NAME = {"Gemma3-1B": "Gemma 3 1B", "Gemma3-4B": "Gemma 3 4B", "Qwen2.5-7B": "Qwen2.5-7B", "Llama-3.1-8B": "Llama-3.1-8B"}
RET = {"R0": "BM25", "R1": "MiniLM-L6", "R2": "bge-small", "R3": "bge-base", "R4": "bge-large", "R5": "e5-base-v2",
       "R6": "Qwen3-Emb-0.6B"}


def f(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", r"\ensuremath{-}")


def vci(o, d=2):
    return f"{f(o['value'], d)} [{f(o['ci_lo'], d)}, {f(o['ci_hi'], d)}]"


def cci(o, d=2):
    return f"{f(o['diff'], d, True)} [{f(o['ci_lo'], d)}, {f(o['ci_hi'], d)}]"


def variants():
    A, H, C = W["answer_aware"], W["headroom"], W["cb_fail"]
    rows, out = [], []
    for lb in READERS + ["Qwen2.5-7B", "Llama-3.1-8B"]:
        nm = NAME.get(lb, lb)
        if lb in READERS:
            cells = [vci(A[lb]), vci(H["nq|hit@5"][lb]), vci(H["hp|both@5"][lb]), vci(C["nq|hit@5"][lb]), vci(C["hp|both@5"][lb])]
        else:
            cells = [vci(A[lb]), "--", "--", "--", "--"]
        rows.append(f"{nm} & " + " & ".join(cells) + r" \\")
        out.append([lb] + cells)
    rows.append(r"\midrule")
    for key, nm in (("Q4_contrast", "Qwen3 8B $-$ 1.7B"), ("Q4G_contrast", "Gemma~3 4B $-$ 1B")):
        cells = [cci(A[key]), cci(H["nq|hit@5"][key]), cci(H["hp|both@5"][key]), "--", "--"]
        rows.append(f"{nm} & " + " & ".join(cells) + r" \\")
        out.append([nm] + cells)
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{Post hoc variants of the pooled ratio $\bar T$ (five dense encoders against MiniLM-L6, all queries), with 95\% bootstrap intervals. Answer-aware: AHit@5 (a reference answer string in the top five passages) in the denominator, NQ. Headroom-normalised: $\bar T$ divided by the reader's EM with gold passages. Closed-book failures: $\bar T$ on the questions the reader answered wrongly without passages. Phase~2 readers (Qwen2.5, Llama-3.1) have no closed-book run on the Phase~4 stack.}
\label{tab:variants}
\begin{tabular}{lccccc}
\toprule
 & Answer-aware & \multicolumn{2}{c}{Headroom-normalised} & \multicolumn{2}{c}{Closed-book failures} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Reader & NQ & NQ & HotpotQA, Both@5 & NQ & HotpotQA, Both@5 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize Number of closed-book failures, NQ / HotpotQA: """ + "; ".join(
        f"{NAME.get(lb, lb)} {C['nq|hit@5'][lb]['n']:,} / {C['hp|both@5'][lb]['n']:,}" for lb in READERS) + r""". Summed Hit@5 gain of the five dense encoders on NQ: """ + f"{W['answer_aware']['sum_dHit']:.2f}; AHit@5: {W['answer_aware']['sum_dAHit']:.2f}" + r""". Not pre-specified.}
\end{table*}
"""
    (TEX / "tab_variants.tex").write_text(body)
    with open(CSV / "tab_variants.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["reader", "answer_aware_nq", "headroom_nq", "headroom_hp_both", "cbfail_nq", "cbfail_hp_both"]] + out)


def joinsel():
    J = W["join"]
    rows, out = [], []
    for r in ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]:
        o = J[r]
        cells = [f(o["joined"], 3), f(o["unjoined"], 3), f"{f(o['diff'], 3, True)} [{f(o['ci_lo'], 3)}, {f(o['ci_hi'], 3)}]"]
        rows.append(f"{RET[r]} & " + " & ".join(cells) + r" \\")
        out.append([RET[r]] + cells)
    n1, n2 = J["R1"]["n_joined"], J["R1"]["n_unjoined"]
    body = r"""\begin{table}[t]
\centering
\footnotesize
\caption{NQ query selection: Hit@5 of the """ + f"{n1:,}" + r""" judged queries joined to NQ-open (the generation set) and of the """ + f"{n2:,}" + r""" unjoined judged queries, per retriever, with the difference and its 95\% bootstrap interval (independent resamples). Post hoc.}
\label{tab:joinsel}
\begin{tabular}{lccc}
\toprule
Retriever & Joined & Unjoined & Difference \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (TEX / "tab_joinsel.tex").write_text(body)
    with open(CSV / "tab_joinsel.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["retriever", "joined", "unjoined", "difference"]] + out)


def slopes():
    X = json.load(open(ROOT / "paper_outputs/v06/v06_posthoc3.json"))
    sl = lambda o: f"{f(o['value'], 3, True)} [{f(o['ci_lo'], 3)}, {f(o['ci_hi'], 3)}]"
    rows, out = [], []
    for k, nm in (("nq|hit@5", r"$\bar T$, NQ, Hit@5"), ("hp|hit@5", r"$\bar T$, HotpotQA, Hit@5"), ("hp|both@5", r"$\bar T$, HotpotQA, Both@5")):
        o = X["slope_tbar"][k]
        cells = [sl(o["pooled"]), sl(o["Qwen3"]), sl(o["Gemma3"])]
        rows.append(nm + " & " + " & ".join(cells) + r" \\")
        out.append([k] + cells)
    rows.append(r"\midrule")
    for kind, nm in (("miss", "EM on misses"), ("hit", "EM on hits")):
        for ds, dn in (("nq", "NQ"), ("hp", "HotpotQA")):
            o = X[kind][ds]["slope"]
            cells = [sl(o["pooled"]), sl(o["Qwen3"]), sl(o["Gemma3"])]
            rows.append(f"{nm}, {dn} (n = {X[kind][ds]['n']:,}) & " + " & ".join(cells) + r" \\")
            out.append([f"{kind} {ds}"] + cells)
        o = X[kind]
        rows.append(rf"\quad NQ $-$ HotpotQA & {sl(o['slope NQ - HotpotQA'])} & {sl(o['NQ - HotpotQA: Qwen3-14B - Qwen3-1.7B'])}$^a$ & {sl(o['NQ - HotpotQA: Gemma3-12B - Gemma3-1B'])}$^a$ \\")
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Change with reader size (post hoc). Slope per doubling of parameters, from a regression on $\log_2$(parameters) over the seven readers of 1--14B (Qwen3 1.7, 4, 8, 14B; Gemma~3 1, 4, 12B) on all queries; pooled with one intercept per family, and per family. $\bar T$: two-encoder pooled ratio (bge-large, e5-base-v2 against MiniLM-L6). EM on misses and hits: EM of e5-base-v2 on its Hit@5 misses and hits. 95\% bootstrap intervals over questions (the regression is refitted in each replicate; models are treated as fixed).}
\label{tab:slopes}
\begin{tabular}{lccc}
\toprule
Quantity & Pooled & Qwen3 & Gemma~3 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize $^a$Per-family rows of the dataset difference give the difference-in-difference of the largest minus the smallest reader (Qwen3 14B $-$ 1.7B; Gemma~3 12B $-$ 1B), not a slope. Datasets resampled independently (NQ seed 0, HotpotQA seed 1).}
\end{table*}
"""
    (TEX / "tab_slopes.tex").write_text(body)
    with open(CSV / "tab_slopes.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["quantity", "pooled", "qwen3", "gemma3"]] + out)


if __name__ == "__main__":
    CSV.mkdir(parents=True, exist_ok=True)
    variants()
    joinsel()
    slopes()
    print("tab_variants.tex, tab_joinsel.tex written")

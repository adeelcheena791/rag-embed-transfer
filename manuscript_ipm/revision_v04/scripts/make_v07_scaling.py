"""Phase 4 (reader scaling) tables and figures, generated from paper_outputs/v05/v05_analysis.json.

    python3 -m src.v05.analysis                                     # first: the pre-specified analysis
    python3 manuscript_ipm/revision_v04/scripts/make_v07_scaling.py

Writes LaTeX tables to manuscript_ipm/revision_v04/latex/tables/, CSV copies to paper_outputs/v05/tables/, and figures
(PDF + PNG) to paper_figures/out/ with the PDF also in manuscript_ipm/revision_v04/latex/figs/. No number is typed by hand.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper_figures"))
import make_figures_v03 as M  # noqa: E402

A = json.load(open(ROOT / "paper_outputs/v05/v05_analysis.json"))
S = json.load(open(ROOT / "paper_outputs/v03/statistics/v03_analysis.json"))
TEX = ROOT / "manuscript_ipm/revision_v04/latex/tables"
FIGS = ROOT / "manuscript_ipm/revision_v04/latex/figs"
CSV = ROOT / "paper_outputs/v05/tables"
RD = A["readers"]
ORDER = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Gemma3-1B", "Gemma3-4B", "Gemma3-12B"]
DENSE = ["R2", "R3", "R4", "R5", "R6"]
COND = ["CB", "R0", "R1", "R2", "R3", "R4", "R5", "R6", "GOLD"]
FAM_COL = {"qwen3": M.BLUE, "gemma3": M.SEVEN[2]}
FAM_NAME = {"qwen3": "Qwen3", "gemma3": "Gemma 3"}
DSN = {"nq": "NQ", "hp": "HotpotQA"}


def f(x, d=3):
    if round(x, d) == 0:
        x = 0.0                                   # no "-0.000"
    s = f"{x:.{d}f}"
    return s.replace("-", r"\ensuremath{-}") if s.startswith("-") else s


def fc(x, d=3):
    return x if x is None else f"{x:.{d}f}"


def ci(o, d=2, key="tbar"):
    v = o[key] if key in o else o["ratio"]
    return f"{f(v, d)} [{f(o['ci_lo'], d)}, {f(o['ci_hi'], d)}]"


def sample_lab(lb):
    return "1,000" if RD[lb]["sample"] == "first1000" else ""


def write(name, body, rows_csv=None, header=None):
    TEX.mkdir(parents=True, exist_ok=True)
    (TEX / f"{name}.tex").write_text(body)
    if rows_csv:
        CSV.mkdir(parents=True, exist_ok=True)
        with open(CSV / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows_csv)
    print("wrote", TEX / f"{name}.tex")


# ------------------------------------------------------------------ tables
def tab_scaling():
    lines, rows = [], []
    for fam in ("qwen3", "gemma3"):
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{FAM_NAME[fam]}}}}} \\")
        for lb in ORDER:
            r = RD[lb]
            if r["family"] != fam:
                continue
            nq, hp = r["datasets"]["nq"], r["datasets"]["hp"]
            n = "1,000" if r["sample"] == "first1000" else "all"
            lines.append(" & ".join([lb.split("-")[1], n, f(nq["em"]["R5"]["mean"]), ci(nq["pooled"]["hit@5"]),
                                     f(hp["em"]["R5"]["mean"]), ci(hp["pooled"]["hit@5"]), ci(hp["pooled"]["both@5"]),
                                     f(hp["em"]["GOLD"]["mean"])]) + r" \\")
            rows.append([lb, n, fc(nq["em"]["R5"]["mean"]), fc(nq["pooled"]["hit@5"]["tbar"]),
                         fc(nq["pooled"]["hit@5"]["ci_lo"]), fc(nq["pooled"]["hit@5"]["ci_hi"]), fc(hp["em"]["R5"]["mean"]),
                         fc(hp["pooled"]["hit@5"]["tbar"]), fc(hp["pooled"]["hit@5"]["ci_lo"]), fc(hp["pooled"]["hit@5"]["ci_hi"]),
                         fc(hp["pooled"]["both@5"]["tbar"]), fc(hp["pooled"]["both@5"]["ci_lo"]), fc(hp["pooled"]["both@5"]["ci_hi"])])
        lines.append(r"\midrule")
    lines = lines[:-1]
    P = A["predictions"]
    q4, g4 = P["Q4"], P["Q4-G"]
    contr = (rf"Paired differences of $\bar T$ (pre-specified, two-sided): Qwen3 8B $-$ 1.7B: NQ {ci(q4['nq'], 2, 'diff')}, "
             rf"HotpotQA {ci(q4['hp'], 2, 'diff')} (Both@5: {ci(q4['hp_both@5'], 2, 'diff')}); Gemma~3 4B $-$ 1B: "
             rf"NQ {ci(g4['nq'], 2, 'diff')}, HotpotQA {ci(g4['hp'], 2, 'diff')} (Both@5: {ci(g4['hp_both@5'], 2, 'diff')}).")
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Reader scaling (Phase 4). Pooled transfer ratio $\bar T$ of the five dense encoders against MiniLM-L6 for two recent reader families, with the retrieved passages held fixed ($k=5$, prompt A1, Ollama, 4-bit). EM is that of e5-base-v2. Intervals are 95\% bootstrap intervals.}
\label{tab:scaling}
\begin{tabular}{llcccccc}
\toprule
& & \multicolumn{2}{c}{NQ} & \multicolumn{4}{c}{HotpotQA} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-8}
Size & Queries & EM (e5) & $\bar T$ (Hit@5) & EM (e5) & $\bar T$ (Hit@5) & $\bar T$ (Both@5) & EM (gold) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize $\bar T=\sum_R\Delta\mathrm{EM}(R)/\sum_R\Delta\mathrm{Hit@5}(R)$ over bge-small, bge-base, bge-large, e5-base-v2 and Qwen3-Embedding-0.6B. Queries: all = 2,255 NQ and 2,000 HotpotQA; 1,000 = the first 1,000 of each in the seeded order, five conditions only (MiniLM-L6, bge-large, e5-base-v2, gold, closed book), so $\bar T$ there pools bge-large and e5-base-v2. Qwen3-0.6B mostly answered in full sentences, which EM scores as wrong (Table~\ref{tab:scaling_em}). """ + contr + r"""}
\end{table*}
"""
    write("tab_scaling", body, rows, ["reader", "queries", "nq_em_e5", "nq_tbar", "nq_lo", "nq_hi", "hp_em_e5", "hp_tbar_hit5",
                                      "hp_lo", "hp_hi", "hp_tbar_both5", "hp_both_lo", "hp_both_hi"])


def tab_scaling_em():
    lines, rows = [], []
    for ds in ("nq", "hp"):
        lines.append(rf"\multicolumn{{12}}{{l}}{{\textit{{{DSN[ds]}}}}} \\")
        for lb in ORDER:
            d = RD[lb]["datasets"][ds]
            vals = [f(d["em"][c]["mean"]) if c in d["em"] else "--" for c in COND]
            un = max(d["rate_unparsed"].values())
            lines.append(" & ".join([lb, sample_lab(lb) or "all"] + vals + [f(un)]) + r" \\")
            rows.append([ds, lb, RD[lb]["sample"]] + [fc(d["em"][c]["mean"]) if c in d["em"] else "" for c in COND] + [fc(un)])
        lines.append(r"\midrule")
    lines = lines[:-1]
    body = r"""\begin{table*}[t]
\centering
\scriptsize
\caption{Phase 4 exact match by condition (closed book, seven retrievers at $k=5$, gold passages) for each reader.}
\label{tab:scaling_em}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llcccccccccc}
\toprule
Reader & Queries & Closed book & BM25 & MiniLM-L6 & bge-small & bge-base & bge-large & e5-base-v2 & Qwen3-Emb & Gold & Max unparsed \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize Unparsed: outputs cut at the 32-token limit, scored as wrong; the column gives the largest rate over the conditions of the row. Readers marked 1,000 ran on the first 1,000 queries and five conditions.}
\end{table*}
"""
    write("tab_scaling_em", body, rows, ["dataset", "reader", "sample"] + COND + ["max_unparsed"])


def tab_scaling_T():
    lines, rows = [], []
    for ds, key in (("nq", "em|hit@5"), ("hp", "em|hit@5"), ("hp", "em|both@5")):
        lab = f"{DSN[ds]}, " + ("Both@5" if "both" in key else "Hit@5")
        lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{lab}}}}} \\")
        for lb in ORDER:
            tr = {t["retriever"]: t for t in RD[lb]["datasets"][ds]["transfer"][key]}
            cells = [ci(tr[r], 2) if r in tr and tr[r]["estimable"] else ("n.e." if r in tr else "--") for r in DENSE]
            lines.append(" & ".join([lb] + cells) + r" \\")
            rows.append([ds, key, lb] + [fc(tr[r]["ratio"]) if r in tr and tr[r]["estimable"] else "" for r in DENSE])
        lines.append(r"\midrule")
    lines = lines[:-1]
    body = r"""\begin{table*}[t]
\centering
\scriptsize
\caption{Phase 4 transfer ratios $T(R)$ of each dense encoder against MiniLM-L6 (EM), per reader [95\% bootstrap interval].}
\label{tab:scaling_T}
\begin{tabular}{llllll}
\toprule
Reader & bge-small & bge-base & bge-large & e5-base-v2 & Qwen3-Emb-0.6B \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize --: condition not run for that reader (Qwen3-14B and Gemma3-12B: first 1,000 queries, bge-large and e5-base-v2 only). The retrieval values, and therefore the reporting rule, do not depend on the reader.}
\end{table*}
"""
    write("tab_scaling_T", body, rows, ["dataset", "metric", "reader"] + DENSE)


def tab_scaling_cond():
    lines, rows = [], []
    for ds in ("nq", "hp"):
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{DSN[ds]}, e5-base-v2 against MiniLM-L6}}}} \\")
        for lb in ORDER:
            d = RD[lb]["datasets"][ds]
            dc = d["decomposition"]["R5"]
            vals = [f(d["em"]["CB"]["mean"]), f(dc["em_given_hit_sys"]), f(dc["em_given_miss_sys"]), f(dc["d_em"]),
                    f(dc["prevalence"]), f(dc["em_among_hits"]), f(dc["em_among_misses"])]
            lines.append(" & ".join([lb, sample_lab(lb) or "all"] + vals) + r" \\")
            rows.append([ds, lb, RD[lb]["sample"], d["em"]["CB"]["mean"], dc["em_given_hit_sys"], dc["em_given_miss_sys"], dc["d_em"],
                         dc["prevalence"], dc["em_among_hits"], dc["em_among_misses"]])
        lines.append(r"\midrule")
    lines = lines[:-1]
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Where the reader's capacity acts (Phase 4). Closed-book EM, EM of e5-base-v2 on queries with and without a Hit@5 hit, and the three terms of Eq.~\ref{eq:decomp} for the EM gain of e5-base-v2 over MiniLM-L6.}
\label{tab:scaling_cond}
\begin{tabular}{llccccccc}
\toprule
& & & \multicolumn{2}{c}{EM of e5-base-v2} & & \multicolumn{3}{c}{Terms of $\Delta$EM} \\ \cmidrule(lr){4-5}\cmidrule(lr){7-9}
Reader & Queries & Closed book & given hit & given miss & $\Delta$EM & Hit prevalence & EM among hits & EM among misses \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize The three terms sum to $\Delta$EM exactly. Descriptive accounting, not a causal decomposition.}
\end{table*}
"""
    write("tab_scaling_cond", body, rows, ["dataset", "reader", "sample", "em_cb", "em_given_hit_e5", "em_given_miss_e5", "d_em",
                                           "prevalence", "em_among_hits", "em_among_misses"])


def tab_bridge():
    b = A["bridge"]
    rows = []
    for c, nm in (("R1", "MiniLM-L6"), ("R5", "e5-base-v2")):
        x = b[c]
        rows.append(" & ".join([nm, f(x["em_vllm"]), f(x["em_ollama"]), ci(x["diff"], 3, "diff"), f(x["diff"]["p"]),
                                f(x["share_identical_normalised"])]) + r" \\")
    tv, to = b["T_R5_vllm"], b["T_R5_ollama"]
    det = A["determinism"]
    body = r"""\begin{table}[t]
\centering
\footnotesize
\caption{Software-stack bridge: Qwen2.5-7B-Instruct on the Phase 1 stack (vLLM, AWQ) and on the Phase 4 stack (Ollama, Q4\_K\_M), first 500 NQ generation queries.}
\label{tab:bridge}
\begin{tabular}{lccccc}
\toprule
Retriever & EM vLLM & EM Ollama & Difference [95\% CI] & $p$ & Same answer \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize Exact McNemar test. Same answer: share of identical normalised answers. $T$(e5-base-v2) on these 500 queries: vLLM """ + \
        f"{ci(tv, 2)}, Ollama {ci(to, 2)}. Determinism: rerunning 100 Qwen3-8B prompts gave {det['identical']} of {det['n']} identical outputs." + r"""}
\end{table}
"""
    write("tab_bridge", body)


# ------------------------------------------------------------------ figures
def save(fig, name):
    M.save(fig, name)
    FIGS.mkdir(parents=True, exist_ok=True)
    shutil.copy(M.OUT / f"{name}.pdf", FIGS / f"{name}.pdf")


def old_tbar(cell):
    rows = [t for t in S["cells"][cell]["transfer_vs_R1"]["em"] if t["retriever"] in DENSE]
    return sum(t["d_em"] for t in rows) / sum(t["d_hit"] for t in rows)


def fig_scaling():
    fig, axes = plt.subplots(1, 3, figsize=(M.DOUBLE, 2.45), sharey=True)
    panels = (("nq", "hit@5", "(a) NQ, Hit@5"), ("hp", "hit@5", "(b) HotpotQA, Hit@5"), ("hp", "both@5", "(c) HotpotQA, Both@5"))
    for ax, (ds, hm, title) in zip(axes, panels):
        for fam, off in (("qwen3", 0.97), ("gemma3", 1.03)):
            labs = [lb for lb in ORDER if RD[lb]["family"] == fam]
            xs = [RD[lb]["size_b"] * off for lb in labs]
            ps = [RD[lb]["datasets"][ds]["pooled"][hm] for lb in labs]
            col = FAM_COL[fam]
            full = [i for i, lb in enumerate(labs) if RD[lb]["sample"] == "all"]
            ax.plot([xs[i] for i in full], [ps[i]["tbar"] for i in full], "-", color=col, lw=1.2)
            for i, lb in enumerate(labs):
                p = ps[i]
                hollow = RD[lb]["sample"] != "all" or lb == "Qwen3-0.6B"
                ax.plot([xs[i], xs[i]], [p["ci_lo"], p["ci_hi"]], color=col, lw=1.0, alpha=0.8)
                ax.plot(xs[i], p["tbar"], "o", color=col, mfc="white" if hollow else col, mec=col, mew=1.0, ms=4.5)
        if hm == "hit@5":
            for cell, mk, nm in ((f"qwen_{ds}", "s", "Qwen2.5-7B"), (f"llama_{ds}", "D", "Llama-3.1-8B")):
                x = 7.0 if nm.startswith("Qwen") else 8.0
                ax.plot(x * (0.9 if nm.startswith("Qwen") else 1.1), old_tbar(cell), mk, color=M.INK3, ms=3.8, mfc="none", mew=0.9)
        ax.axhline(1.0, color=M.INK2, lw=0.8, ls=(0, (3, 2)))
        ax.axhline(0.0, color=M.INK3, lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks([0.6, 1, 2, 4, 8, 14])
        ax.set_xticklabels(["0.6", "1", "2", "4", "8", "14"])
        ax.minorticks_off()
        ax.set_xlim(0.45, 19)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Reader parameters (B, log scale)")
        M.ygrid(ax)
    axes[0].set_ylabel(r"Pooled transfer ratio $\bar T$")
    axes[0].set_ylim(-0.15, 1.25)
    handles = [Line2D([], [], color=FAM_COL["qwen3"], marker="o", lw=1.2, ms=4.5, label="Qwen3"),
               Line2D([], [], color=FAM_COL["gemma3"], marker="o", lw=1.2, ms=4.5, label="Gemma 3"),
               Line2D([], [], color=M.INK2, marker="o", mfc="white", lw=0, ms=4.5,
                      label="1,000 queries, or mostly sentence answers (0.6B)"),
               Line2D([], [], color=M.INK3, marker="s", mfc="none", lw=0, ms=3.8, label="Qwen2.5-7B (vLLM)"),
               Line2D([], [], color=M.INK3, marker="D", mfc="none", lw=0, ms=3.4, label="Llama-3.1-8B (vLLM)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.0)
    save(fig, "fig14_reader_scaling")


def fig_conditional():
    fig, axes = plt.subplots(1, 2, figsize=(M.DOUBLE, 2.35), sharey=True)
    for ax, ds in zip(axes, ("nq", "hp")):
        for fam, off in (("qwen3", 0.97), ("gemma3", 1.03)):
            labs = [lb for lb in ORDER if RD[lb]["family"] == fam]
            xs = [RD[lb]["size_b"] * off for lb in labs]
            dc = [RD[lb]["datasets"][ds]["decomposition"]["R5"] for lb in labs]
            cb = [RD[lb]["datasets"][ds]["em"]["CB"]["mean"] for lb in labs]
            col = FAM_COL[fam]
            ax.plot(xs, [d["em_given_hit_sys"] for d in dc], "-o", color=col, ms=3.8, lw=1.2)
            ax.plot(xs, [d["em_given_miss_sys"] for d in dc], "--o", color=col, ms=3.8, lw=1.2, mfc="white")
            ax.plot(xs, cb, ":", color=col, lw=1.0)
        ax.set_xscale("log")
        ax.set_xticks([0.6, 1, 2, 4, 8, 14])
        ax.set_xticklabels(["0.6", "1", "2", "4", "8", "14"])
        ax.minorticks_off()
        ax.set_xlim(0.45, 19)
        ax.set_title(f"({'a' if ds == 'nq' else 'b'}) {DSN[ds]}", loc="left")
        ax.set_xlabel("Reader parameters (B, log scale)")
        M.ygrid(ax)
    axes[0].set_ylabel("Exact match")
    axes[0].set_ylim(0, 0.65)
    handles = [Line2D([], [], color=FAM_COL["qwen3"], lw=4, label="Qwen3"),
               Line2D([], [], color=FAM_COL["gemma3"], lw=4, label="Gemma 3"),
               Line2D([], [], color=M.INK2, marker="o", lw=1.2, ms=3.8, label="EM given a hit (e5-base-v2)"),
               Line2D([], [], color=M.INK2, marker="o", mfc="white", ls="--", lw=1.2, ms=3.8, label="EM given a miss"),
               Line2D([], [], color=M.INK2, ls=":", lw=1.0, label="closed book")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.0)
    save(fig, "fig15_hit_miss_scaling")


def fig_phases():
    fig, ax = plt.subplots(figsize=(M.DOUBLE, 4.15))
    ax.set_xlim(-0.15, 12.45), ax.set_ylim(0, 7.95), ax.axis("off")
    p1 = [("Design v0.2\n(registered)", "#ffffff"), ("Retrieval\n7 methods, NQ\n+ cost", "#e9f1fb"),
          ("Reader Qwen2.5\nNQ, 9\nconditions", "#fdeee5"), ("Ablations\ntop-k,\nabstention", "#fdeee5"),
          ("LLM judge\n(excluded)", "#f2f2f2")]
    p2 = [("Addendum v0.3\nP1–P6\n(registered)", "#ffffff"), ("HotpotQA\nretrieval", "#e9f1fb"),
          ("Both readers\non HotpotQA", "#fdeee5"), ("Llama on NQ,\ntop-k", "#fdeee5"),
          ("Reranker, HNSW,\nfull-corpus\nretrieval, cost,\ncontext", "#e9f1fb")]
    p3 = [("Addendum v0.4\nP7–P8\n(registered)", "#ffffff"), ("Full NQ corpus\n3 encoders", "#e9f1fb"),
          ("Both readers,\nfull-corpus\nretrieval", "#fdeee5"), ("Answer strings,\nhuman audit\nof 100 misses", "#f2f2f2")]
    p4 = [("Addendum v0.5,\nv0.5.1, P9–P11,\nQ4 (registered)", "#ffffff"), ("Frozen inputs:\nstored top-5\npassage ids", "#e9f1fb"),
          ("Qwen3 0.6–14B,\nGemma 3 1–12B\n(Ollama)", "#fdeee5"), ("Stack bridge,\ndeterminism", "#f2f2f2")]
    w = 1.85
    rows = ((p1, 6.2, "Phase 1 (Kaggle T4)"), (p2, 4.15, "Phase 2 (Kaggle T4)"), (p3, 2.1, "Phase 3 (Kaggle T4)"),
            (p4, 0.05, "Phase 4 (laptop GPU)"))
    for items, y, lab in rows:
        ax.text(0.0, y + 1.5, lab, fontsize=7.5, weight="bold", color=M.INK)
        for i, (tx, c) in enumerate(items):
            x = 0.0 + i * (w + 0.22)
            M._box(ax, x, y, w, 1.3, tx, fc=c, fs=6.4)
            if i:
                M._arrow(ax, x - 0.22, y + 0.65, x, y + 0.65)
    for i, (c, t) in enumerate((("#ffffff", "design document"), ("#e9f1fb", "retrieval runs"),
                                ("#fdeee5", "reader runs"), ("#f2f2f2", "checks and audits"))):
        y0 = 3.05 - i * 0.42
        ax.add_patch(plt.Rectangle((10.2, y0), 0.32, 0.26, fc=c, ec=M.INK3, lw=0.7))
        ax.text(10.62, y0 + 0.13, t, va="center", fontsize=6.4, color=M.INK2)
    save(fig, "fig16_phases")


def fig_system():
    """System under test for all four phases (query counts read from the analysis files)."""
    nq = S["cells"]["qwen_nq"]["n_queries"]
    hp = S["cells"]["qwen_hp"]["n_queries"]
    fig, ax = plt.subplots(figsize=(M.DOUBLE, 2.85))
    ax.set_xlim(-0.15, 13.3), ax.set_ylim(-0.2, 4.95), ax.axis("off")
    fs = 6.3
    M._box(ax, 0.0, 1.7, 1.9, 1.3, f"Question\nNQ ({nq:,})\nHotpotQA\n({hp:,})", fs=fs)
    M._box(ax, 2.25, 2.75, 2.85, 1.25, "Retriever (1 of 7)\nBM25 or dense\nencoder, exact search", fc="#e9f1fb", fs=fs)
    M._box(ax, 2.25, 0.0, 2.85, 1.45, "Corpus per dataset\n300,000-passage\nsub-corpus\n(full NQ in Phase 3)", fs=fs)
    M._box(ax, 5.45, 1.7, 1.85, 1.3, "Top-$k$ passages\n$k$ = 5\n(stored ids)", fs=fs)
    M._box(ax, 5.45, 0.0, 1.85, 1.2, "Reference\ninputs: closed\nbook, gold only", fc="#f2f2f2", fs=fs)
    M._box(ax, 7.65, 2.5, 3.1, 1.35, "Phases 1–3 readers\nQwen2.5-7B,\nLlama-3.1-8B (vLLM)", fc="#fdeee5", fs=fs)
    M._box(ax, 7.65, 0.95, 3.1, 1.35, "Phase 4 readers\nQwen3 0.6–14B,\nGemma 3 1–12B (Ollama)", fc="#fdeee5", fs=fs)
    ax.text(9.2, 0.7, "greedy decoding,\nshort-answer prompt", ha="center", va="top", fontsize=6.0, color=M.INK2)
    M._box(ax, 11.1, 1.7, 2.1, 1.3, "EM, F1, AC\nagainst\nreference answers", fc="#eaf6ef", fs=fs)
    M._arrow(ax, 1.9, 2.6, 2.25, 3.2)
    M._arrow(ax, 3.67, 1.45, 3.67, 2.75)
    M._arrow(ax, 5.1, 3.2, 5.7, 3.0)
    M._arrow(ax, 7.3, 2.65, 7.65, 3.0)
    M._arrow(ax, 7.3, 2.05, 7.65, 1.7)
    M._arrow(ax, 7.3, 0.6, 7.62, 2.4)
    M._arrow(ax, 10.75, 3.1, 11.1, 2.65)
    M._arrow(ax, 10.75, 1.6, 11.1, 2.05)
    ax.text(3.67, 4.25, "Phases 1–3: retriever varies, reader fixed\ncost measured here (throughput, latency, index, memory)",
            ha="center", fontsize=6.2, color=M.INK2, style="italic")
    ax.text(9.2, 4.25, "Phase 4: passages fixed, reader varies", ha="center", fontsize=6.2, color=M.INK2, style="italic")
    save(fig, "fig17_system")


def main():
    tab_scaling()
    tab_scaling_em()
    tab_scaling_T()
    tab_scaling_cond()
    tab_bridge()
    fig_scaling()
    fig_conditional()
    fig_phases()
    fig_system()


if __name__ == "__main__":
    main()

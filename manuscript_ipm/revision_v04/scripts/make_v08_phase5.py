"""Phase 5 (controls) tables and figures, generated from paper_outputs/v06/v06_analysis.json.

    python3 -m src.v06.analysis
    python3 manuscript_ipm/revision_v04/scripts/make_v08_phase5.py

Writes LaTeX tables to manuscript_ipm/revision_v07/latex/tables/, CSV copies to paper_outputs/v06/tables/, and figures
(PDF + PNG) to paper_figures/out/, with the PDF also copied to manuscript_ipm/revision_v07/latex/figs/.
No number is typed by hand.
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

R = json.load(open(ROOT / "paper_outputs/v06/v06_analysis.json"))
TEX = ROOT / "manuscript_ipm/revision_v07/latex/tables"
FIGS = ROOT / "manuscript_ipm/revision_v07/latex/figs"
CSV = ROOT / "paper_outputs/v06/tables"
FAM_COL = {"qwen3": M.BLUE, "gemma3": M.SEVEN[2]}
KEYS = (("nq|hit@5", "NQ, Hit@5"), ("hp|hit@5", "HotpotQA, Hit@5"), ("hp|both@5", "HotpotQA, Both@5"))
SIZE = {"Qwen3-1.7B": 1.7, "Qwen3-4B": 4.0, "Qwen3-8B": 8.0, "Qwen3-14B": 14.0, "Gemma3-1B": 1.0, "Gemma3-4B": 4.0,
        "Gemma3-12B": 12.0, "Qwen3-1.7B-fp16": 1.7, "Qwen3-4B-q8": 4.0, "Qwen3-8B-q8": 8.0}
NAME = {"Qwen3-1.7B": "Qwen3-1.7B", "Qwen3-4B": "Qwen3-4B", "Qwen3-8B": "Qwen3-8B", "Qwen3-14B": "Qwen3-14B",
        "Gemma3-1B": "Gemma 3 1B", "Gemma3-4B": "Gemma 3 4B", "Gemma3-12B": "Gemma 3 12B",
        "Qwen3-1.7B-fp16": "Qwen3-1.7B (16-bit)", "Qwen3-4B-q8": "Qwen3-4B (8-bit)", "Qwen3-8B-q8": "Qwen3-8B (8-bit)"}


def f(x, d=2, sign=False):
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", r"\ensuremath{-}")


def ci(o, d=2, key=None, sign=False):
    v = o[key] if key else o.get("value", o.get("diff"))
    return f"{f(v, d, sign)} [{f(o['ci_lo'], d)}, {f(o['ci_hi'], d)}]"


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name, body, header, rows):
    TEX.mkdir(parents=True, exist_ok=True)
    CSV.mkdir(parents=True, exist_ok=True)
    (TEX / f"{name}.tex").write_text(body)
    with open(CSV / f"{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def save(fig, name):
    M.save(fig, name)
    FIGS.mkdir(parents=True, exist_ok=True)
    shutil.copy(M.OUT / f"{name}.pdf", FIGS / f"{name}.pdf")


# ------------------------------------------------------------------ tables
def tab_precision():
    Q = R["partQ"]
    lines, rows = [], []
    for lo, hi in (("Qwen3-1.7B", "Qwen3-1.7B-fp16"), ("Qwen3-4B", "Qwen3-4B-q8"), ("Qwen3-8B", "Qwen3-8B-q8")):
        prec = "16-bit" if "fp16" in hi else "8-bit"
        cells_lo = [ci(Q["tbar"][lo][k]) for k, _ in KEYS]
        cells_hi = [ci(Q["tbar"][hi][k]) for k, _ in KEYS]
        eff = [ci(Q["Q6"][hi][k], sign=True) for k, _ in KEYS]
        lines.append(f"{NAME[lo]} & 4-bit & " + " & ".join(cells_lo) + r" \\")
        lines.append(f" & {prec} & " + " & ".join(cells_hi) + r" \\")
        lines.append(r" & \textit{difference} & " + " & ".join(eff) + r" \\[2pt]")
        rows += [[lo, "4-bit"] + [Q["tbar"][lo][k]["value"] for k, _ in KEYS],
                 [hi, prec] + [Q["tbar"][hi][k]["value"] for k, _ in KEYS],
                 [hi, "difference"] + [Q["Q6"][hi][k]["diff"] for k, _ in KEYS]]
    q5 = [ci(Q["Q5"][k], sign=True) for k, _ in KEYS]
    q5_read = "; ".join(f"{lab}: {Q['Q5'][k]['reading']}" for k, lab in KEYS)
    q4 = [ci(Q["Q4_same_queries_Q4KM"][k], sign=True) for k, _ in KEYS]
    ident = Q["identical_answers"]
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Quantisation control (Phase~5, Part~Q). Pooled transfer ratio $\bar T$ (Eq.~\ref{eq:pooled}; five dense encoders, all queries) of the same Qwen3 weights at 4-bit (Phase~4) and at higher precision, with 95\% bootstrap intervals; ``difference'' is the paired difference higher $-$ 4-bit.}
\label{tab:precision}
\begin{tabular}{llccc}
\toprule
Reader & Precision & NQ, Hit@5 & HotpotQA, Hit@5 & HotpotQA, Both@5 \\
\midrule
""" + "\n".join(lines) + r"""
\midrule
\multicolumn{2}{l}{8B $-$ 1.7B, 4-bit (Q4)} & """ + " & ".join(q4) + r""" \\
\multicolumn{2}{l}{8B $-$ 1.7B, higher precision (Q5)} & """ + " & ".join(q5) + r""" \\
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize Higher precision: Qwen3-1.7B in 16 bits, Qwen3-4B and Qwen3-8B in 8 bits (Q8\_0). Share of identical normalised answers between precisions: """ + \
        f"1.7B {f(ident['Qwen3-1.7B-fp16']['share'], 2)}, 4B {f(ident['Qwen3-4B-q8']['share'], 2)}, 8B {f(ident['Qwen3-8B-q8']['share'], 2)}" + r""" (34,040 items each). Q5 reading (pre-specified in the Phase~5 design, OSF registration): """ + q5_read + r""".}
\end{table*}
"""
    write("tab_precision", body, ["reader", "row", "nq_hit5", "hp_hit5", "hp_both5"], rows)


def tab_composition():
    E = R["partE"]
    order = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Gemma3-1B", "Gemma3-4B", "Gemma3-12B",
             "Qwen3-1.7B-fp16", "Qwen3-4B-q8", "Qwen3-8B-q8"]
    lines, rows = [], []
    for i, lb in enumerate(order):
        d = E["readers"][lb]
        star = r"$^{\dagger}$" if lb in E["P13"]["per_reader"] else ""
        bt = d["by_type"]
        lines.append(f"{NAME[lb]}{star} & {f(d['em_one']['mean'], 3)} & {f(d['em_both']['mean'], 3)} & "
                     f"{ci(d['delta'], 3, sign=True)} & {pv(d['delta']['p'])} & {f(bt['bridge']['delta'], 3, True)} & "
                     f"{f(bt['comparison']['delta'], 3, True)} \\\\")
        if lb in ("Qwen3-14B", "Gemma3-12B"):
            lines.append(r"\midrule")
        rows.append([lb, d["em_one"]["mean"], d["em_both"]["mean"], d["delta"]["diff"], d["delta"]["ci_lo"], d["delta"]["ci_hi"],
                     d["delta"]["p"], bt["bridge"]["delta"], bt["comparison"]["delta"]])
    q7 = E["Q7"]
    sec = E["secondary_contrasts"]
    nb = E["readers"]["Qwen3-8B"]["by_type"]
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Evidence composition on HotpotQA (Phase~5, Part~E). Each question received five passages with one supporting passage (ONE) or with the same list in which one distractor is replaced by the second supporting passage (BOTH). $\Delta$ = EM(BOTH) $-$ EM(ONE), with 95\% bootstrap interval and exact McNemar $p$; 2,000 questions.}
\label{tab:composition}
\begin{tabular}{lcccccc}
\toprule
Reader & EM (ONE) & EM (BOTH) & $\Delta$ & $p$ & $\Delta$ bridge & $\Delta$ comparison \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize $^{\dagger}$Readers of prediction P13 (4-bit; Holm over five tests): """ + \
        ("met" if E["P13"]["met"] else "not met") + r""" for all five. Q7, change of $\Delta$ with reader size: Qwen3 8B $-$ 1.7B """ + \
        f"{ci(q7['Qwen3-8B - Qwen3-1.7B'], 3, sign=True)} ({q7['Qwen3-8B - Qwen3-1.7B']['reading']}); Gemma~3 4B $-$ 1B " + \
        f"{ci(q7['Gemma3-4B - Gemma3-1B'], 3, sign=True)} ({q7['Gemma3-4B - Gemma3-1B']['reading']}). Secondary: Qwen3 14B $-$ 1.7B " + \
        f"{ci(sec['Qwen3-14B - Qwen3-1.7B'], 3, sign=True)}; Gemma~3 12B $-$ 1B {ci(sec['Gemma3-12B - Gemma3-1B'], 3, sign=True)}; " + \
        f"Qwen3 8B (8-bit) $-$ 1.7B (16-bit) {ci(sec['Qwen3-8B-q8 - Qwen3-1.7B-fp16'], 3, sign=True)}. Bridge: {nb['bridge']['n']:,} questions; comparison: {nb['comparison']['n']:,}." + r"""}
\end{table*}
"""
    write("tab_composition", body, ["reader", "em_one", "em_both", "delta", "ci_lo", "ci_hi", "p", "delta_bridge", "delta_comparison"], rows)


def tab_largefull():
    L = R["partL"]
    order = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Gemma3-1B", "Gemma3-4B", "Gemma3-12B"]
    lines, rows = [], []
    for lb in order:
        d = L["tbar_two_encoder"][lb]
        lines.append(f"{NAME[lb]} & " + " & ".join(ci(d[k]) for k, _ in KEYS) + r" \\")
        if lb == "Qwen3-14B":
            lines.append(r"\midrule")
        rows.append([lb] + [d[k]["value"] for k, _ in KEYS] + [d[k]["ci_lo"] for k, _ in KEYS] + [d[k]["ci_hi"] for k, _ in KEYS])
    q9 = []
    for c in ("Qwen3-14B - Qwen3-1.7B", "Gemma3-12B - Gemma3-1B"):
        lab = c.replace("Gemma3-", "Gemma~3 ").replace(" - ", r" $-$ ")
        q9.append(lab + " (Q9) & " + " & ".join(ci(L["Q9"][c][k], sign=True) for k, _ in KEYS) + r" \\")
        dd = L["dataset_difference_Q9"]
        q9.append(r"\quad HotpotQA $-$ NQ & -- & " + ci(dd[f"{c}: hp|hit@5 - nq|hit@5"], sign=True) + " & " +
                  ci(dd[f"{c}: hp|both@5 - nq|hit@5"], sign=True) + r" \\")
    det = L["determinism_overlap"]
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{All readers on a common basis (Phase~5, Part~L): pooled ratio $\bar T$ over bge-large and e5-base-v2 against MiniLM-L6, all queries (NQ 2,255; HotpotQA 2,000), with 95\% bootstrap intervals. The 14B and 12B readers ran on all queries in Phase~5; the smaller readers' values come from their Phase~4 outputs on the same queries and encoders.}
\label{tab:largefull}
\begin{tabular}{lccc}
\toprule
Reader & NQ, Hit@5 & HotpotQA, Hit@5 & HotpotQA, Both@5 \\
\midrule
""" + "\n".join(lines) + r"""
\midrule
""" + "\n".join(q9) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize HotpotQA $-$ NQ: difference of the two contrasts, datasets resampled independently; for the Both@5 column, HotpotQA Both@5 against NQ Hit@5. Determinism: the 10,000 items the 14B and 12B readers had answered in Phase~4 gave identical outputs for """ + \
        f"{f(det['Qwen3-14B']['identical_raw'], 3)} (Qwen3-14B) and {f(det['Gemma3-12B']['identical_raw'], 3)} (Gemma~3 12B), and the same EM for {f(det['Qwen3-14B']['same_em'], 3)} and {f(det['Gemma3-12B']['same_em'], 3)}." + r"""}
\end{table*}
"""
    write("tab_largefull", body, ["reader", "nq_hit5", "hp_hit5", "hp_both5", "lo_nq", "lo_hp", "lo_hpb", "hi_nq", "hi_hp", "hi_hpb"], rows)


def tab_abstention():
    D = R["partD"]
    lines, rows = [], []
    for lb in ("Qwen3-1.7B", "Qwen3-8B"):
        d = D[lb]
        lines.append(f"{NAME[lb]} & {ci(d['tbar_A1'])} & {ci(d['tbar_A3'])} & {f(d['idk_rate']['A3R5'], 3)} & "
                     f"{f(d['idk_on_miss_R5'], 3)} & {f(d['em_on_miss_R5']['A1'], 3)} & {f(d['em_on_miss_R5']['A3'], 3)} \\\\")
        rows.append([lb, d["tbar_A1"]["value"], d["tbar_A3"]["value"], d["idk_rate"]["A3R5"], d["idk_on_miss_R5"],
                     d["em_on_miss_R5"]["A1"], d["em_on_miss_R5"]["A3"]])
    body = r"""\begin{table}[t]
\centering
\footnotesize
\caption{Abstention prompt (Phase~5, Part~D), NQ, 2,255 queries, 4-bit readers. $\bar T$ over bge-large and e5-base-v2 against MiniLM-L6 under the main prompt A1 and the abstention prompt A3, with 95\% bootstrap intervals; abstention (``I don't know'') rate and EM on Hit@5 misses for e5-base-v2.}
\label{tab:abstention}
\begin{tabular}{lcccccc}
\toprule
 & & & \multicolumn{2}{c}{Abstention rate (A3)} & \multicolumn{2}{c}{EM on misses} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Reader & $\bar T$ (A1) & $\bar T$ (A3) & all & misses & A1 & A3 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize Q8, Qwen3 8B $-$ 1.7B under A3: """ + f"{ci(D['Q8'], sign=True)} ({D['Q8']['reading']}); under A1 on the same basis: {ci(D['Q8_under_A1_same_basis'], sign=True)}." + r"""}
\end{table}
"""
    write("tab_abstention", body, ["reader", "tbar_A1", "tbar_A3", "idk_rate_R5", "idk_on_miss_R5", "em_miss_A1", "em_miss_A3"], rows)


def tab_phase5_predictions():
    Q, E, D, L = R["partQ"], R["partE"], R["partD"], R["partL"]
    rows = [
        ("P12", r"Q5 contrast on HotpotQA (Both@5) has a lower bound above 0", "met" if Q["P12"]["met"] else r"\textbf{not met}",
         f"{ci(Q['Q5']['hp|both@5'], sign=True)}"),
        ("Q5", r"$\bar T$, Qwen3 8B $-$ 1.7B at higher precision", "; ".join(f"{lab.split(',')[0] if 'Both' not in lab else 'Both@5'}: {Q['Q5'][k]['reading']}" for k, lab in KEYS), ""),
        ("Q6", r"Precision effect per size; 8B vs 1.7B", "; ".join(f"{NAME[h].split(' ')[0]}: " + "/".join(Q["Q6"][h][k]["reading"].replace("no change detected", "n.c.") for k, _ in KEYS)
                                                           for h in ("Qwen3-1.7B-fp16", "Qwen3-4B-q8", "Qwen3-8B-q8")),
         "difference 8B vs 1.7B: " + "/".join(Q["Q6_diff_8B_vs_1.7B"][k]["reading"].replace("no change detected", "n.c.") for k, _ in KEYS)),
        ("P13", r"EM(BOTH) $>$ EM(ONE) for five 4-bit readers", "met" if E["P13"]["met"] else r"\textbf{not met}",
         "all Holm $p$ " + pv(max(v["p_holm"] for v in E["P13"]["per_reader"].values()))),
        ("Q7", r"$\Delta$ changes with reader size", "Qwen3: " + E["Q7"]["Qwen3-8B - Qwen3-1.7B"]["reading"] + "; Gemma~3: " + E["Q7"]["Gemma3-4B - Gemma3-1B"]["reading"], ""),
        ("Q8", r"$\bar T$ under A3, Qwen3 8B $-$ 1.7B, NQ", D["Q8"]["reading"], ci(D["Q8"], sign=True)),
        ("Q9", r"Two-encoder $\bar T$, largest $-$ smallest reader, all queries",
         "Qwen3: " + "/".join(L["Q9"]["Qwen3-14B - Qwen3-1.7B"][k]["reading"].replace("no change detected", "n.c.") for k, _ in KEYS) + "; Gemma~3: " +
         "/".join(L["Q9"]["Gemma3-12B - Gemma3-1B"][k]["reading"].replace("no change detected", "n.c.") for k, _ in KEYS), "NQ/HotpotQA Hit@5/HotpotQA Both@5"),
    ]
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Phase~5 pre-specified questions and predictions (registered on OSF before any Phase~5 data were generated).}
\label{tab:phase5pred}
\begin{tabular}{lL{0.33\linewidth}L{0.30\linewidth}L{0.22\linewidth}}
\toprule
ID & Question or prediction & Outcome & Note \\
\midrule
""" + "\n".join(f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize n.c.: no change detected. Two-sided questions read ``rises'' or ``falls'' when the 95\% interval of the paired difference excludes 0.}
\end{table*}
"""
    write("tab_phase5pred", body, ["id", "question", "outcome", "note"], rows)


# ------------------------------------------------------------------ figures
def fig_precision():
    Q = R["partQ"]["tbar"]
    fig, axes = plt.subplots(1, 3, figsize=(M.DOUBLE, 2.3))
    for ax, (k, title) in zip(axes, KEYS):
        for lo, hi in (("Qwen3-1.7B", "Qwen3-1.7B-fp16"), ("Qwen3-4B", "Qwen3-4B-q8"), ("Qwen3-8B", "Qwen3-8B-q8")):
            x = SIZE[lo]
            for lb, off, mfc in ((lo, 0.93, "white"), (hi, 1.07, M.BLUE)):
                o = Q[lb][k]
                ax.plot([x * off] * 2, [o["ci_lo"], o["ci_hi"]], color=M.BLUE, lw=1.0)
                ax.plot(x * off, o["value"], "o", color=M.BLUE, mfc=mfc, ms=4.5)
        for lbs, ls, mfc in ((("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"), "--", "white"), (("Qwen3-1.7B-fp16", "Qwen3-4B-q8", "Qwen3-8B-q8"), "-", M.BLUE)):
            off = 0.93 if ls == "--" else 1.07
            ax.plot([SIZE[l] * off for l in lbs], [Q[l][k]["value"] for l in lbs], ls, color=M.BLUE, lw=1.0)
        ax.set_xscale("log")
        ax.set_xticks([1.7, 4, 8])
        ax.set_xticklabels(["1.7", "4", "8"])
        ax.minorticks_off()
        ax.set_xlim(1.3, 10.5)
        ax.set_title(f"({'abc'[KEYS.index((k, title))]}) {title}", loc="left")
        ax.set_xlabel("Qwen3 parameters (B, log scale)")
        M.ygrid(ax)
    axes[0].set_ylabel(r"Pooled transfer ratio $\bar T$")
    handles = [Line2D([], [], color=M.BLUE, marker="o", mfc="white", ls="--", lw=1.0, ms=4.5, label="4-bit (Q4_K_M)"),
               Line2D([], [], color=M.BLUE, marker="o", ls="-", lw=1.0, ms=4.5, label="16-bit (1.7B) / 8-bit (4B, 8B)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.0)
    save(fig, "fig18_precision")


def fig_composition():
    E = R["partE"]["readers"]
    fig, axes = plt.subplots(1, 2, figsize=(M.DOUBLE, 2.4))
    fams = {"qwen3": ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"], "gemma3": ["Gemma3-1B", "Gemma3-4B", "Gemma3-12B"]}
    for fam, labs in fams.items():
        col = FAM_COL[fam]
        off = 0.97 if fam == "qwen3" else 1.03
        xs = [SIZE[l] * off for l in labs]
        axes[0].plot(xs, [E[l]["em_one"]["mean"] for l in labs], "--o", color=col, mfc="white", ms=4, lw=1.1)
        axes[0].plot(xs, [E[l]["em_both"]["mean"] for l in labs], "-o", color=col, ms=4, lw=1.1)
        for l in labs:
            d = E[l]["delta"]
            axes[1].plot([SIZE[l] * off] * 2, [d["ci_lo"], d["ci_hi"]], color=col, lw=1.0)
        axes[1].plot(xs, [E[l]["delta"]["diff"] for l in labs], "-o", color=col, ms=4.5, lw=1.2)
    for ax, t, yl in ((axes[0], "(a) EM with one or both supporting passages", "Exact match"),
                      (axes[1], r"(b) Gain from the second passage, $\Delta$", r"$\Delta$ = EM(BOTH) $-$ EM(ONE)")):
        ax.set_xscale("log")
        ax.set_xticks([1, 1.7, 4, 8, 14])
        ax.set_xticklabels(["1", "1.7", "4", "8", "14"])
        ax.minorticks_off()
        ax.set_xlim(0.8, 18)
        ax.set_title(t, loc="left")
        ax.set_xlabel("Reader parameters (B, log scale)")
        ax.set_ylabel(yl)
        M.ygrid(ax)
    axes[1].set_ylim(0, None)
    handles = [Line2D([], [], color=FAM_COL["qwen3"], lw=4, label="Qwen3"), Line2D([], [], color=FAM_COL["gemma3"], lw=4, label="Gemma 3"),
               Line2D([], [], color=M.INK2, marker="o", lw=1.1, ms=4, label="BOTH"),
               Line2D([], [], color=M.INK2, marker="o", mfc="white", ls="--", lw=1.1, ms=4, label="ONE")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    save(fig, "fig19_composition")


def fig_largefull():
    L = R["partL"]["tbar_two_encoder"]
    fams = {"qwen3": ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"], "gemma3": ["Gemma3-1B", "Gemma3-4B", "Gemma3-12B"]}
    fig, axes = plt.subplots(1, 3, figsize=(M.DOUBLE, 2.4), sharey=True)
    for ax, (k, title) in zip(axes, KEYS):
        for fam, labs in fams.items():
            col = FAM_COL[fam]
            off = 0.97 if fam == "qwen3" else 1.03
            xs = [SIZE[l] * off for l in labs]
            for x, l in zip(xs, labs):
                o = L[l][k]
                ax.plot([x, x], [o["ci_lo"], o["ci_hi"]], color=col, lw=1.0)
            ax.plot(xs, [L[l][k]["value"] for l in labs], "-o", color=col, ms=4.5, lw=1.2)
        ax.axhline(1.0, color=M.INK2, lw=0.8, ls=(0, (3, 2)))
        ax.axhline(0.0, color=M.INK3, lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks([1, 1.7, 4, 8, 14])
        ax.set_xticklabels(["1", "1.7", "4", "8", "14"])
        ax.minorticks_off()
        ax.set_xlim(0.8, 18)
        ax.set_title(f"({'abc'[KEYS.index((k, title))]}) {title}", loc="left")
        ax.set_xlabel("Reader parameters (B, log scale)")
        M.ygrid(ax)
    axes[0].set_ylabel(r"$\bar T$ (bge-large, e5-base-v2)")
    axes[0].set_ylim(-0.15, 1.15)
    handles = [Line2D([], [], color=FAM_COL["qwen3"], marker="o", lw=1.2, ms=4.5, label="Qwen3"),
               Line2D([], [], color=FAM_COL["gemma3"], marker="o", lw=1.2, ms=4.5, label="Gemma 3")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.0)
    save(fig, "fig20_largefull")


def main():
    tab_precision()
    tab_composition()
    tab_largefull()
    tab_abstention()
    tab_phase5_predictions()
    fig_precision()
    fig_composition()
    fig_largefull()
    print("tables:", sorted(p.name for p in CSV.glob("*.csv")))


if __name__ == "__main__":
    main()

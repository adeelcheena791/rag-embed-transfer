"""v0.7 (ESWA version): number macros for the Phase 4 reader-scaling results.

    python3 -m src.v05.analysis
    python3 manuscript_ipm/revision_v04/scripts/make_v07_tex.py

Reads paper_outputs/v05/v05_analysis.json and the committed Phase 4 archive; writes
manuscript_ipm/revision_v07/latex/numbers_v07.tex and manuscript_ipm/revision_v04/outputs/evidence_ledger_v07_additions.csv.
Every macro is computed here; nothing is typed by hand.
"""
from __future__ import annotations

import csv
import io
import json
import statistics
import zipfile
from pathlib import Path

from make_v05_tex import ROOT, OUT, fx, rng  # noqa: F401

A = json.load(open(ROOT / "paper_outputs/v05/v05_analysis.json"))
R = A["readers"]
P = A["predictions"]
TEX7 = ROOT / "manuscript_ipm/revision_v07/latex"
ZIP = ROOT / "paper_inputs/v05_reader_scaling/v05_results_20261101_2218.zip"
MAC, LED = [], []
KEY = {"Qwen3-0.6B": "q06", "Qwen3-1.7B": "q17", "Qwen3-4B": "q4", "Qwen3-8B": "q8", "Qwen3-14B": "q14",
       "Gemma3-1B": "g1", "Gemma3-4B": "g4", "Gemma3-12B": "g12"}
CORE_Q = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]
CORE_G = ["Gemma3-1B", "Gemma3-4B"]
DENSE = ["R2", "R3", "R4", "R5", "R6"]


def add(cid, value, desc, source="v05_analysis.json"):
    MAC.append(f"\\expandafter\\def\\csname ev@{cid}\\endcsname{{{value}}}")
    LED.append([cid, desc, value, source, "make_v07_tex.py", "computed from committed outputs"])


def ci(lo, hi, d=2):
    return f"[{fx(lo, d)}, {fx(hi, d)}]"


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


NAMES = {"R2": "bge-small", "R3": "bge-base", "R4": "bge-large", "R5": "e5-base-v2", "R6": "Qwen3-Emb-0.6B"}


def predictions_table():
    src = (ROOT / "manuscript_ipm/revision_v04/latex/tables/tab_predictions.tex").read_text()
    rows = []
    for key, ds, lab in (("P9", "nq", "NQ"), ("P9-G", "nq", "NQ"), ("P10", "hp", "HotpotQA, Both@5")):
        for rd, v in P[key]["per_reader"].items():
            ub = v["upper_bounds"]
            r = max(ub, key=ub.get)
            verdict = "met" if v["met"] else r"\textbf{not met}"
            rows.append(f"{key} & {lab}, {rd} & {verdict} & {len(ub)} dense-encoder ratios; largest upper bound {ub[r]:.3f} ({NAMES[r]}) \\\\")
    p11 = P["P11"]["per_dataset"]
    for ds, lab in (("nq", "NQ"), ("hp", "HotpotQA")):
        v = p11[ds]
        verdict = "met" if v["met"] else r"\textbf{not met}"
        pp = "$<$0.001" if v["p"] < 0.001 else f"{v['p']:.3f}"
        rows.append(f"P11 & {lab}, Qwen3 & {verdict} & closed-book EM 8B {v['cb_em_8b']:.3f} vs 1.7B {v['cb_em_1_7b']:.3f}; exact McNemar $p$ {pp} \\\\")
    for key, fam in (("Q4", "Qwen3 8B $-$ 1.7B"), ("Q4-G", "Gemma~3 4B $-$ 1B")):
        for ds, lab in (("nq", "NQ"), ("hp", "HotpotQA"), ("hp_both@5", "HotpotQA, Both@5")):
            c = P[key][ds]
            rows.append(f"{key}\\textsuperscript{{\\S}} & {lab}, {fam} & {c['reading']} & $\\Delta\\bar T$ {fx(c['diff'], 2, True)} {ci(c['ci_lo'], c['ci_hi'])} \\\\")
    body = src.replace("\\bottomrule", "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule")
    body = body.replace("P8: the full-corpus ratio of e5-base-v2 lies inside its sub-corpus 95\\% interval.",
                        "P8: the full-corpus ratio of e5-base-v2 lies inside its sub-corpus 95\\% interval. P9 and P9-G (registered before Phase~4): every reportable NQ ratio of a dense encoder has an upper bound below 1, per reader. P10: the same for HotpotQA with Both@5. P11: closed-book EM of Qwen3-8B exceeds that of Qwen3-1.7B. \\textsuperscript{\\S}Two-sided pre-specified question, not a directional prediction; reading: rises or falls if the interval of the paired difference of $\\bar T$ excludes 0, otherwise no change detected.")
    body = body.replace("\\caption{Registered predictions: whether each stated criterion was met.}",
                        "\\caption{Registered predictions and the pre-specified scaling question: whether each stated criterion was met.}")
    body = body.replace("\\begin{tabular}{lllp{0.55\\linewidth}}", "\\begin{tabular}{lp{0.26\\linewidth}lp{0.44\\linewidth}}")
    body = body.replace("\\centering\n\\small", "\\centering\n\\footnotesize")
    body = body.replace("\\begin{table*}[t]", "\\begin{table*}[htbp]")
    (TEX7 / "tables/tab_predictions.tex").write_text(body)
    predictions_summary(body)


STATEMENT = {
    "P1": ("2", r"Every reportable dense-encoder $T(R)$ has an upper bound below 1"),
    "P2": ("2", r"bge-large and Qwen3-Emb-0.6B give no Holm-significant EM gain over e5-base-v2"),
    "P3": ("2", r"The nDCG@10 order of four retrievers holds on the full NQ corpus"),
    "P4": ("2", r"EM at $k=1$ is lower than at $k=5$"),
    "P5": ("2", r"Gold plus four hard negatives gives lower EM than gold plus four random passages"),
    "P6": ("2", r"The position of the gold passage changes EM"),
    "P7": ("3", r"On full-corpus retrieval, every dense-encoder $T(R)$ has an upper bound below 1"),
    "P8": ("3", r"The full-corpus $T$ of e5-base-v2 lies inside its sub-corpus interval"),
    "P9": ("4", r"Every NQ dense-encoder $T(R)$ has an upper bound below 1 (Qwen3 1.7--8B)"),
    "P9-G": ("4", r"As P9, for Gemma~3 1B and 4B"),
    "P10": ("4", r"Every HotpotQA $T(R)$ with Both@5 has an upper bound below 1 (Qwen3 1.7--8B)"),
    "P11": ("4", r"Closed-book EM of Qwen3-8B exceeds that of Qwen3-1.7B"),
    "Q4": ("4", r"Does $\bar T$ change from Qwen3-1.7B to Qwen3-8B? (two-sided)"),
    "Q4-G": ("4", r"Does $\bar T$ change from Gemma~3 1B to 4B? (two-sided)"),
}


def predictions_summary(full):
    """One row per prediction, verdicts counted from the rows of the full table (Supplementary)."""
    import re as _re
    groups = {}
    for line in full.splitlines():
        m = _re.match(r"^(P\d+(?:-G)?|Q4(?:-G)?)(?:\\textsuperscript\{\\S\})? & (.+?) & (.+?) & ", line)
        if m:
            groups.setdefault(m.group(1), []).append((m.group(2), m.group(3)))
    rows = []
    for key, (phase, stmt) in STATEMENT.items():
        g = groups[key]
        if key.startswith("Q4"):
            out = "; ".join(f"{sc.split(',')[0] if 'Both' not in sc else 'Both@5'}: {v}" for sc, v in g)
        else:
            bad = [sc for sc, v in g if "not met" in v]
            n = len(g)
            if not bad:
                out = "met" if n == 1 else ("met in both scopes" if n == 2 else f"met in all {n} scopes")
            elif len(bad) == n:
                out = r"\textbf{not met}" if n == 1 else rf"\textbf{{not met}} in all {n} scopes"
            else:
                clean = [_re.sub(r"\$\^\\dagger\$", "", b) for b in bad]
                out = rf"met in {n - len(bad)} of {n}; \textbf{{not met}}: {'; '.join(clean)}"
        rows.append(f"{key} & {phase} & {stmt} & {out} \\\\")
        if key in ("P6", "P8"):
            rows.append(r"\midrule")
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Registered predictions and the pre-specified scaling question, one row per prediction. Phase: the phase whose design document registered it. Supplementary Table~\ref{S-tab:predictions} gives every scope with its evidence.}
\label{tab:predsum}
\begin{tabular}{lcL{0.47\linewidth}L{0.33\linewidth}}
\toprule
ID & Phase & Prediction & Outcome \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize Q4 and Q4-G are two-sided questions without a predicted direction; ``rises'' means that the 95\% interval of the paired difference of $\bar T$ excludes 0 with a positive estimate. P1, P2 and P4 in the Phase~1 Qwen2.5--NQ cell are not confirmatory (Section~\ref{sec:prereg}).}
\end{table*}
"""
    (TEX7 / "tables/tab_pred_summary.tex").write_text(body)


def main():
    # ---- pooled ratios per reader and dataset
    for lb, k in KEY.items():
        for ds in ("nq", "hp"):
            for hm, suf in (("hit@5", ""), ("both@5", ".both")):
                p = R[lb]["datasets"][ds]["pooled"].get(hm)
                if not p:
                    continue
                add(f"V7.tb.{k}.{ds}{suf}", fx(p["tbar"]), f"pooled T-bar ({hm}) {lb} {ds}")
                add(f"V7.tb.{k}.{ds}{suf}.ci", ci(p["ci_lo"], p["ci_hi"]), f"95% CI pooled T-bar ({hm}) {lb} {ds}")
            d = R[lb]["datasets"][ds]
            add(f"V7.em.{k}.{ds}.R5", fx(d["em"]["R5"]["mean"], 3), f"EM e5-base-v2 {lb} {ds}")
            add(f"V7.em.{k}.{ds}.CB", fx(d["em"]["CB"]["mean"], 3), f"closed-book EM {lb} {ds}")
            add(f"V7.em.{k}.{ds}.GOLD", fx(d["em"]["GOLD"]["mean"], 3), f"gold-passage EM {lb} {ds}")
            dc = d["decomposition"]["R5"]
            add(f"V7.hit.{k}.{ds}", fx(dc["em_given_hit_sys"]), f"EM given hit, e5, {lb} {ds}")
            add(f"V7.miss.{k}.{ds}", fx(dc["em_given_miss_sys"]), f"EM given miss, e5, {lb} {ds}")
    # ---- ranges over the core sizes
    for fam, labs in (("q", CORE_Q), ("g", CORE_G)):
        for ds in ("nq", "hp"):
            for hm, suf in (("hit@5", ""), ("both@5", ".both")):
                v = [R[lb]["datasets"][ds]["pooled"][hm]["tbar"] for lb in labs if hm in R[lb]["datasets"][ds]["pooled"]]
                if v:
                    add(f"V7.tbr.{fam}.{ds}{suf}", rng(v), f"range of pooled T-bar ({hm}), {fam} core sizes, {ds}")
            mi = [R[lb]["datasets"][ds]["decomposition"]["R5"]["em_given_miss_sys"] for lb in labs]
            add(f"V7.missr.{fam}.{ds}", rng(mi), f"range EM given miss (e5), {fam} core sizes, {ds}")
            cb = [R[lb]["datasets"][ds]["em"]["CB"]["mean"] for lb in labs]
            add(f"V7.cbr.{fam}.{ds}", rng(cb), f"range closed-book EM, {fam} core sizes, {ds}")
    v = [R[lb]["datasets"]["nq"]["pooled"]["hit@5"]["tbar"] for lb in CORE_Q + CORE_G]
    add("V7.tbr.all.nq", rng(v), "range of pooled T-bar on NQ over Qwen3 1.7-8B and Gemma 3 1-4B")
    # all-reader extremes for EM given miss on HotpotQA (sizes >= 1B)
    hpm = [R[lb]["datasets"]["hp"]["decomposition"]["R5"]["em_given_miss_sys"] for lb in KEY if lb != "Qwen3-0.6B"]
    add("V7.miss.hp.max", fx(max(hpm)), "largest EM given miss (e5) on HotpotQA over readers >= 1B")
    nqm = [R[lb]["datasets"]["nq"]["decomposition"]["R5"]["em_given_miss_sys"] for lb in KEY if lb != "Qwen3-0.6B"]
    add("V7.miss.nq.max", fx(max(nqm)), "largest EM given miss (e5) on NQ over readers >= 1B")
    # ---- pre-specified contrasts
    for key, nm in (("Q4", "q"), ("Q4-G", "g")):
        for ds, suf in (("nq", "nq"), ("hp", "hp"), ("hp_both@5", "hp.both")):
            c = P[key][ds]
            add(f"V7.{nm}contr.{suf}", fx(c["diff"], 2, True), f"{key} paired difference of pooled T-bar, {ds}")
            add(f"V7.{nm}contr.{suf}.ci", ci(c["ci_lo"], c["ci_hi"]), f"{key} 95% CI, {ds}")
            add(f"V7.{nm}contr.{suf}.read", c["reading"], f"{key} reading fixed in the design, {ds}")
    for key in ("P9", "P10", "P9-G"):
        pr = P[key]
        add(f"V7.{key}", "met" if pr["met"] else "not met", f"{key} verdict")
        ubs = [u for v in pr["per_reader"].values() for u in v["upper_bounds"].values()]
        add(f"V7.{key}.ubmax", f"{max(ubs):.3f}", f"{key} largest upper bound")
    p11 = P["P11"]["per_dataset"]
    add("V7.P11", "met" if P["P11"]["met"] else "not met", "P11 verdict")
    for ds in ("nq", "hp"):
        add(f"V7.P11.{ds}.p", "$<$0.001" if p11[ds]["p"] < 0.001 else f"{p11[ds]['p']:.3f}", f"P11 McNemar p {ds}")
    # per-encoder T ranges for Qwen3 core sizes (NQ, EM, Hit@5)
    t = [x["ratio"] for lb in CORE_Q for x in R[lb]["datasets"]["nq"]["transfer"]["em|hit@5"] if x["retriever"] in DENSE and x["estimable"]]
    add("V7.T.q.nq.range", rng(t), "range of per-encoder T, Qwen3 1.7-8B, NQ")
    # 0.6B format: containment vs EM
    d06 = R["Qwen3-0.6B"]["datasets"]["nq"]
    add("V7.q06.nq.ac.R5", fx(d06["contain"]["R5"], 3), "answer containment e5, Qwen3-0.6B, NQ")
    # ---- bridge and determinism
    b = A["bridge"]
    for c in ("R1", "R5"):
        add(f"V7.br.{c}.diff", fx(b[c]["diff"]["diff"], 3, True), f"bridge EM difference Ollama - vLLM, {c}")
        add(f"V7.br.{c}.ci", ci(b[c]["diff"]["ci_lo"], b[c]["diff"]["ci_hi"], 3), f"bridge CI {c}")
        add(f"V7.br.{c}.p", f"{b[c]['diff']['p']:.3f}", f"bridge McNemar p {c}")
        add(f"V7.br.{c}.same", fx(b[c]["share_identical_normalised"], 3), f"bridge identical normalised answers {c}")
    add("V7.br.T.vllm", fx(b["T_R5_vllm"]["ratio"]), "T(e5) vLLM, NQ first 500")
    add("V7.br.T.ollama", fx(b["T_R5_ollama"]["ratio"]), "T(e5) Ollama, NQ first 500")
    add("V7.det", f"{A['determinism']['identical']} of {A['determinism']['n']}", "determinism rerun qwen3:8b")
    # ---- run facts from the archive
    z = zipfile.ZipFile(ZIP)
    n_out, lat = 0, {}
    for nme in z.namelist():
        if nme.startswith("results/gen__") and nme.endswith(".jsonl"):
            rows = [json.loads(x) for x in io.TextIOWrapper(z.open(nme), encoding="utf-8") if x.strip()]
            n_out += len(rows)
            lat[nme] = statistics.median(r["latency_s"] for r in rows)
            if "qwen3_0.6b" in nme:
                long_share = sum(len(r["output"].split()) > 10 for r in rows) / len(rows)
    add("V7.n.out", f"{n_out:,}", "Phase 4 generations (all reader runs)", "v05_results_20261101_2218.zip")
    add("V7.q06.long", f"{long_share:.2f}", "share of Qwen3-0.6B answers longer than ten words", "v05_results_20261101_2218.zip")
    add("V7.lat.max", fx(max(lat.values())), "largest per-run median latency (s/prompt)", "v05_results_20261101_2218.zip")
    add("V7.lat.min", fx(min(lat.values())), "smallest per-run median latency (s/prompt)", "v05_results_20261101_2218.zip")
    dec = A["fallback_decisions"]
    add("V7.dec.q14", fx(dec["gen__qwen3_14b-q4_K_M__14b.decision.json"]["median_latency_first_prompts"]), "14B median latency first 200")
    add("V7.dec.g12", fx(dec["gen__gemma3_12b-it-q4_K_M__large.decision.json"]["median_latency_first_prompts"]), "12B median latency first 200")
    meta = A["run_metadata"]["gen__qwen3_8b-q4_K_M__core.meta.json"]
    add("V7.ollama", meta["ollama_version"], "Ollama version")
    TEX7.mkdir(parents=True, exist_ok=True)
    (TEX7 / "numbers_v07.tex").write_text("% Generated by revision_v04/scripts/make_v07_tex.py. Do not edit.\n" + "\n".join(MAC) + "\n")
    with open(OUT / "evidence_ledger_v07_additions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "description", "value", "source", "script", "status"])
        w.writerows(LED)
    predictions_table()
    print(len(MAC), "macros")


if __name__ == "__main__":
    main()

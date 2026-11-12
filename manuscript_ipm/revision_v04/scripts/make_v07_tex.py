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


SEEN = set()


def add(cid, value, desc, source="v05_analysis.json"):
    assert cid not in SEEN, f"duplicate macro id {cid}"
    SEEN.add(cid)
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
                        "P8: the full-corpus ratio of e5-base-v2 lies inside its sub-corpus 95\\% interval. P9 and P9-G (written before Phase~4): every reportable NQ ratio of a dense encoder has an upper bound below 1, per reader. P10: the same for HotpotQA with Both@5. P11: closed-book EM of Qwen3-8B exceeds that of Qwen3-1.7B. \\textsuperscript{\\S}Two-sided pre-specified question, not a directional prediction; reading: rises or falls if the interval of the paired difference of $\\bar T$ excludes 0, otherwise no change detected.")
    body = body.replace("\\caption{Registered predictions: whether each stated criterion was met.}",
                        "\\caption{Pre-specified predictions and the scaling question: whether each stated criterion was met.}")
    body = body.replace("P7 (registered before Phase 3)", "P7 (written before Phase 3)")
    body = body.replace("observed in Phase 1, before registration.", "observed in Phase 1, before the prediction was written.")
    body = body.replace("the registered criterion covers", "the pre-specified criterion covers")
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


def phase5_rows():
    """Phase 5 rows of the summary table, read from paper_outputs/v06/v06_analysis.json."""
    V = json.load(open(ROOT / "paper_outputs/v06/v06_analysis.json"))
    ab = lambda r: "n.c." if r == "no change detected" else r
    tri = lambda d: "\\,/\\,".join(ab(d[k]["reading"]) for k in ("nq|hit@5", "hp|hit@5", "hp|both@5"))
    Q, E, D, L = V["partQ"], V["partE"], V["partD"], V["partL"]
    q6 = "; ".join(f"{h.split('-')[1]}: {tri(Q['Q6'][h])}" for h in ("Qwen3-1.7B-fp16", "Qwen3-4B-q8", "Qwen3-8B-q8"))
    met = lambda b: "met" if b else r"\textbf{not met}"
    return [
        rf"Q5 & 5 & Does $\bar T$ change from Qwen3-1.7B to 8B at higher precision? & {tri(Q['Q5'])} \\",
        rf"P12 & 5 & The Q5 contrast on HotpotQA (Both@5) has a lower bound above 0 & {met(Q['P12']['met'])} \\",
        rf"Q6 & 5 & Does precision change $\bar T$ at each Qwen3 size? & {q6} \\",
        rf"P13 & 5 & EM with both supporting passages exceeds EM with one (five 4-bit readers) & {met(E['P13']['met'])} for all five \\",
        rf"Q7 & 5 & Does that gain change with reader size? & Qwen3: {E['Q7']['Qwen3-8B - Qwen3-1.7B']['reading']}; Gemma~3: {E['Q7']['Gemma3-4B - Gemma3-1B']['reading']} \\",
        rf"Q8 & 5 & Does $\bar T$ change from Qwen3-1.7B to 8B under an abstention prompt (NQ)? & {D['Q8']['reading']} \\",
        rf"Q9 & 5 & Does two-encoder $\bar T$ change from the smallest to the largest reader (all queries)? & Qwen3: {tri(L['Q9']['Qwen3-14B - Qwen3-1.7B'])}; Gemma~3: {tri(L['Q9']['Gemma3-12B - Gemma3-1B'])} \\",
    ]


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
    rows += [r"\midrule"] + phase5_rows()
    body = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Pre-specified predictions and two-sided questions, one row per prediction or question. Phase: the phase whose design document stated it (Phases~1--4: dated repository documents; Phase~5: registered on OSF before its data existed). Table~\ref{tab:predictions} gives every scope with its evidence, and Table~\ref{tab:phase5pred} the Phase~5 outcomes in detail.}
\label{tab:predsum}
\begin{tabular}{lcL{0.47\linewidth}L{0.33\linewidth}}
\toprule
ID & Phase & Prediction & Outcome \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize Q4--Q9 are two-sided questions without a predicted direction; ``rises'' means that the 95\% interval of the paired difference excludes 0 with a positive estimate; n.c.: no change detected. Readings are given as NQ\,/\,HotpotQA Hit@5\,/\,HotpotQA Both@5 where three are listed. P1, P2 and P4 in the Phase~1 Qwen2.5--NQ cell are not confirmatory (main-paper Section~\ref{M-sec:prereg}).}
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
    V6 = json.load(open(ROOT / "paper_outputs/v06/v06_analysis.json"))
    ubs = [P["Q4"]["nq"]["ci_hi"], P["Q4-G"]["nq"]["ci_hi"], V6["partQ"]["Q5"]["nq|hit@5"]["ci_hi"],
           V6["partL"]["Q9"]["Qwen3-14B - Qwen3-1.7B"]["nq|hit@5"]["ci_hi"]]
    add("V8.nqub.min", fx(min(ubs)), "smallest upper bound of the NQ reader-size contrasts that read no change (Q4, Q4-G, Q5, Q9 Qwen3)", "v05/v06 analysis")
    add("V8.nqub.max", fx(max(ubs)), "largest upper bound of the NQ reader-size contrasts that read no change (Q4, Q4-G, Q5, Q9 Qwen3)", "v05/v06 analysis")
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
    posthoc()
    phase5()
    TEX7.mkdir(parents=True, exist_ok=True)
    (TEX7 / "numbers_v07.tex").write_text("% Generated by revision_v04/scripts/make_v07_tex.py. Do not edit.\n" + "\n".join(MAC) + "\n")
    with open(OUT / "evidence_ledger_v07_additions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "description", "value", "source", "script", "status"])
        w.writerows(LED)
    predictions_table()
    print(len(MAC), "macros")


PH_LABEL = {"Q4": r"Qwen3 8B $-$ 1.7B", "Q4-G": r"Gemma~3 4B $-$ 1B", "L-Q": r"Qwen3 14B $-$ 1.7B", "L-G": r"Gemma~3 12B $-$ 1B"}


def posthoc():
    """Macros and tables from paper_outputs/v05/v05_posthoc.json (post hoc analyses, src/v05/posthoc.py)."""
    H = json.load(open(ROOT / "paper_outputs/v05/v05_posthoc.json"))
    src = "v05_posthoc.json"
    C, DD, TR = H["contrasts"], H["dataset_difference"], H["trend"]
    tag = {"Q4": "q", "Q4-G": "g", "L-Q": "lq", "L-G": "lg"}
    cell = lambda o, k="diff": f"{fx(o[k], 2, True)} {ci(o['ci_lo'], o['ci_hi'])}"
    for key, t in tag.items():
        for m in ("em", "f1", "contain"):
            for dk, suf in (("nq|hit@5", "nq"), ("hp|hit@5", "hp"), ("hp|both@5", "hpb")):
                o = C[key][m][dk]
                add(f"V7.ph.c.{t}.{m}.{suf}", cell(o), f"post hoc contrast {key} {m} {dk}", src)
                add(f"V7.ph.c.{t}.{m}.{suf}.read", o["reading"], f"reading {key} {m} {dk}", src)
            for dk, suf in (("hp|hit@5 - nq|hit@5", "dd"), ("hp|both@5 - nq|hit@5", "ddb")):
                add(f"V7.ph.{suf}.{t}.{m}", cell(DD[key][m][dk]), f"dataset difference {key} {m} {dk}", src)
    for fam, t in (("qwen3_all", "q"), ("gemma3_all", "g"), ("qwen3_1000", "q1000"), ("gemma3_1000", "g1000")):
        for dk, suf in (("nq|hit@5", "nq"), ("hp|hit@5", "hp"), ("hp|both@5", "hpb")):
            add(f"V7.ph.sl.{t}.{suf}", cell(TR[fam]["em"][dk], "slope_per_doubling"), f"trend slope per doubling {fam} EM {dk}", src)
        add(f"V7.ph.sld.{t}", cell(TR[fam]["em"]["hp|hit@5 - nq|hit@5"], "slope_diff"), f"slope difference {fam} EM", src)
        add(f"V7.ph.sldb.{t}", cell(TR[fam]["em"]["hp|both@5 - nq|hit@5"], "slope_diff"), f"slope difference Both@5 {fam} EM", src)
    b = H["bridge_T_diff"]
    add("V7.ph.br.T", cell(b), "bridge paired difference of T(e5) Ollama - vLLM", src)
    cc = H["conditional_counts"]
    for ds in ("nq", "hp"):
        add(f"V7.ph.nmiss.{ds}", f"{cc[ds]['Qwen3-8B']['n_miss']:,}", f"e5 Hit@5 misses, all queries, {ds}", src)
        add(f"V7.ph.nmiss1000.{ds}", f"{cc[ds]['Qwen3-14B']['n_miss']:,}", f"e5 Hit@5 misses, leading 1000, {ds}", src)
        for lb, k in KEY.items():
            w = cc[ds][lb]["em_given_miss_wilson"]
            add(f"V7.ph.missci.{k}.{ds}", ci(w[0], w[1]), f"Wilson CI EM given miss e5 {lb} {ds}", src)
    # like-for-like pooled ratio range (leading 1000, bge-large + e5-base-v2), readers >= 1B
    L = H["pooled"]["first1000"]["em"]
    big = [lb for lb in KEY if lb != "Qwen3-0.6B"]
    for dk, suf in (("nq|hit@5", "nq"), ("hp|hit@5", "hp"), ("hp|both@5", "hpb")):
        add(f"V7.ph.like.{suf}", rng([L[dk][lb]["tbar"] for lb in big]), f"like-for-like pooled ratio range {dk}", src)
        for lb, k in KEY.items():
            add(f"V7.ph.like.{k}.{suf}", fx(L[dk][lb]["tbar"]), f"like-for-like pooled ratio {lb} {dk}", src)
    # main table: post hoc reader-size tests
    rows = [("NQ, EM / Hit@5", "c", "em", "nq"), ("NQ, F1 / Hit@5", "c", "f1", "nq"), ("NQ, AC / Hit@5", "c", "contain", "nq"),
            ("HotpotQA, EM / Hit@5", "c", "em", "hp|hit@5"), ("HotpotQA, EM / Both@5", "c", "em", "hp|both@5"),
            ("HotpotQA $-$ NQ (Hit@5)", "d", "em", "hp|hit@5 - nq|hit@5"), ("HotpotQA (Both@5) $-$ NQ", "d", "em", "hp|both@5 - nq|hit@5")]
    body = []
    for lab, kind, m, dk in rows:
        cells = []
        for key in tag:
            o = C[key][m][dk if dk != "nq" else "nq|hit@5"] if kind == "c" else DD[key][m][dk]
            star = r"$^{*}$" if (o["ci_lo"] > 0 or o["ci_hi"] < 0) else ""
            cells.append(f"{fx(o['diff'], 2, True)} {ci(o['ci_lo'], o['ci_hi'])}{star}")
        body.append(lab + " & " + " & ".join(cells) + r" \\")
        if lab.startswith("NQ, AC") or lab.startswith("HotpotQA, EM / Both"):
            body.append(r"\midrule")
    tex = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Post hoc tests of reader size. Paired difference of the pooled ratio $\bar T$ between a larger and a smaller reader of one family, with 95\% bootstrap intervals; the last two rows test whether the change differs between the datasets. Columns 1--2: all queries, five dense encoders (the pre-specified Q4 and Q4-G contrasts are the EM rows). Columns 3--4: leading 1,000 queries, bge-large and e5-base-v2 pooled, the basis of the 14B and 12B readers. $^{*}$Interval excludes 0.}
\label{tab:posthoc}
\begin{tabular}{lcccc}
\toprule
Ratio & """ + " & ".join(PH_LABEL[k] for k in tag) + r""" \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\par\smallskip\parbox{\linewidth}{\footnotesize AC: answer containment. Dataset rows: (HotpotQA contrast) $-$ (NQ contrast), EM in the numerator, with the two datasets resampled independently. Not registered; added after an internal review.}
\end{table*}
"""
    (TEX7 / "tables/tab_posthoc.tex").write_text(tex)
    # supplementary table: like-for-like pooled ratios and F1/AC ratios per reader
    A_ = H["pooled"]["all"]
    lines = []
    for lb in KEY:
        l1 = [L[dk][lb] for dk in ("nq|hit@5", "hp|hit@5", "hp|both@5")]
        cl = " & ".join(f"{fx(o['tbar'], 2)} {ci(o['ci_lo'], o['ci_hi'])}" for o in l1)
        if lb in A_["f1"]["nq|hit@5"]:
            m2 = [A_[m][dk][lb] for m in ("f1", "contain") for dk in ("nq|hit@5", "hp|hit@5")]
            c2 = " & ".join(f"{fx(o['tbar'], 2)} {ci(o['ci_lo'], o['ci_hi'])}" for o in m2)
        else:
            c2 = " & ".join(["--"] * 4)
        lines.append(f"{lb.replace('Gemma3', 'Gemma 3')} & {cl} & {c2} \\\\")
    tex = r"""\begin{table*}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Post hoc pooled ratios $\bar T$ of the Phase~4 readers. Left: leading 1,000 queries, bge-large and e5-base-v2 pooled, EM in the numerator, for every reader (like-for-like with the 14B and 12B readers). Right: all queries, five dense encoders, Hit@5 in the denominator, with token F1 or answer containment (AC) in the numerator. 95\% bootstrap intervals.}
\label{tab:posthoc_like}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{3}{c}{Leading 1,000 queries, EM} & \multicolumn{4}{c}{All queries} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}
Reader & NQ, Hit@5 & HotpotQA, Hit@5 & HotpotQA, Both@5 & NQ, F1 & HotpotQA, F1 & NQ, AC & HotpotQA, AC \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    (TEX7 / "tables/tab_posthoc_like.tex").write_text(tex)


RS = {"Qwen3-1.7B": "q17", "Qwen3-4B": "q4", "Qwen3-8B": "q8", "Qwen3-14B": "q14", "Gemma3-1B": "g1", "Gemma3-4B": "g4",
      "Gemma3-12B": "g12", "Qwen3-1.7B-fp16": "q17h", "Qwen3-4B-q8": "q4h", "Qwen3-8B-q8": "q8h",
      "Qwen2.5-7B": "q25", "Llama-3.1-8B": "l31"}
KS = {"nq|hit@5": "nq", "hp|hit@5": "hp", "hp|both@5": "hpb"}


def phase5():
    """Macros for Phase 5 (paper_outputs/v06/v06_analysis.json), the reviewer-requested post hoc analyses
    (v06_posthoc2.json) and the inter-annotator agreement (audit_agreement_v06.json)."""
    V = json.load(open(ROOT / "paper_outputs/v06/v06_analysis.json"))
    W = json.load(open(ROOT / "paper_outputs/v06/v06_posthoc2.json"))
    K = json.load(open(ROOT / "manuscript_ipm/revision_v04/outputs/audit_agreement_v06.json"))
    s5, s2, sk = "v06_analysis.json", "v06_posthoc2.json", "audit_agreement_v06.json"
    cv = lambda o, d=2: f"{fx(o.get('value', o.get('diff')), d)} {ci(o['ci_lo'], o['ci_hi'], d)}"
    cs = lambda o, d=2: f"{fx(o['diff'], d, True)} {ci(o['ci_lo'], o['ci_hi'], d)}"
    Q, E, D, L = V["partQ"], V["partE"], V["partD"], V["partL"]
    for lb, d in Q["tbar"].items():
        for k, t in KS.items():
            add(f"V8.qt.{RS[lb]}.{t}", fx(d[k]["value"]), f"Part Q pooled T-bar {lb} {k}", s5)
            add(f"V8.qt.{RS[lb]}.{t}.ci", ci(d[k]["ci_lo"], d[k]["ci_hi"]), f"CI Part Q T-bar {lb} {k}", s5)
    for k, t in KS.items():
        add(f"V8.q5.{t}", cs(Q["Q5"][k]), f"Q5 contrast {k}", s5)
        add(f"V8.q5.{t}.read", Q["Q5"][k]["reading"], f"Q5 reading {k}", s5)
        for h in ("Qwen3-1.7B-fp16", "Qwen3-4B-q8", "Qwen3-8B-q8"):
            add(f"V8.q6.{RS[h]}.{t}", cs(Q["Q6"][h][k]), f"Q6 precision effect {h} {k}", s5)
        add(f"V8.q6d.{t}", cs(Q["Q6_diff_8B_vs_1.7B"][k]), f"Q6 difference of precision effects 8B vs 1.7B {k}", s5)
    for k, t in (("hp|hit@5 - nq|hit@5", "dd"), ("hp|both@5 - nq|hit@5", "ddb")):
        add(f"V8.q5{t}", cs(Q["dataset_difference_Q5"][k]), f"Q5 dataset difference {k}", s5)
    add("V8.P12", "met" if Q["P12"]["met"] else "not met", "P12 verdict", s5)
    for h, v in Q["identical_answers"].items():
        add(f"V8.ident.{RS[h]}", fx(v["share"]), f"identical normalised answers {h} vs 4-bit", s5)
    rng_lbs = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Gemma3-1B", "Gemma3-4B"]
    for lb, d in E["readers"].items():
        t = RS[lb]
        add(f"V8.e.{t}.one", fx(d["em_one"]["mean"], 3), f"EM ONE {lb}", s5)
        add(f"V8.e.{t}.both", fx(d["em_both"]["mean"], 3), f"EM BOTH {lb}", s5)
        add(f"V8.e.{t}.d", cs(d["delta"], 3), f"composition gain {lb}", s5)
        for ty in ("bridge", "comparison"):
            add(f"V8.e.{t}.d.{ty}", fx(d["by_type"][ty]["delta"], 3, True), f"composition gain {lb} {ty}", s5)
    add("V8.e.range", rng([E["readers"][lb]["delta"]["diff"] for lb in rng_lbs], 3), "range of composition gain, five 4-bit readers", s5)
    add("V8.e.nbridge", f"{E['readers']['Qwen3-8B']['by_type']['bridge']['n']:,}", "bridge questions", s5)
    add("V8.e.ncomp", f"{E['readers']['Qwen3-8B']['by_type']['comparison']['n']:,}", "comparison questions", s5)
    add("V8.P13", "met" if E["P13"]["met"] else "not met", "P13 verdict", s5)
    add("V8.P13.pmax", pv(max(v["p_holm"] for v in E["P13"]["per_reader"].values())), "largest Holm p in P13", s5)
    add("V8.q7.q", cs(E["Q7"]["Qwen3-8B - Qwen3-1.7B"], 3), "Q7 Qwen3", s5)
    add("V8.q7.q.read", E["Q7"]["Qwen3-8B - Qwen3-1.7B"]["reading"], "Q7 reading Qwen3", s5)
    add("V8.q7.g", cs(E["Q7"]["Gemma3-4B - Gemma3-1B"], 3), "Q7 Gemma", s5)
    add("V8.q7.g.read", E["Q7"]["Gemma3-4B - Gemma3-1B"]["reading"], "Q7 reading Gemma", s5)
    sec = E["secondary_contrasts"]
    add("V8.e7.q14", cs(sec["Qwen3-14B - Qwen3-1.7B"], 3), "composition gain 14B - 1.7B", s5)
    add("V8.e7.g12", cs(sec["Gemma3-12B - Gemma3-1B"], 3), "composition gain 12B - 1B", s5)
    add("V8.e7.hi", cs(sec["Qwen3-8B-q8 - Qwen3-1.7B-fp16"], 3), "composition gain 8B q8 - 1.7B fp16", s5)
    for lb in ("Qwen3-1.7B", "Qwen3-8B"):
        t = RS[lb]
        add(f"V8.d.{t}.a1", cv(D[lb]["tbar_A1"]), f"two-encoder T-bar A1 {lb}", s5)
        add(f"V8.d.{t}.a3", cv(D[lb]["tbar_A3"]), f"two-encoder T-bar A3 {lb}", s5)
        add(f"V8.d.{t}.idk", fx(D[lb]["idk_rate"]["A3R5"], 3), f"IDK rate A3 e5 {lb}", s5)
        add(f"V8.d.{t}.idkmiss", fx(D[lb]["idk_on_miss_R5"], 3), f"IDK rate on misses A3 {lb}", s5)
        add(f"V8.d.{t}.missA1", fx(D[lb]["em_on_miss_R5"]["A1"], 3), f"EM on misses A1 {lb}", s5)
        add(f"V8.d.{t}.missA3", fx(D[lb]["em_on_miss_R5"]["A3"], 3), f"EM on misses A3 {lb}", s5)
    add("V8.q8", cs(D["Q8"]), "Q8 contrast", s5)
    add("V8.q8.read", D["Q8"]["reading"], "Q8 reading", s5)
    for lb, d in L["tbar_two_encoder"].items():
        for k, t in KS.items():
            add(f"V8.lt.{RS[lb]}.{t}", cv(d[k]), f"two-encoder T-bar all queries {lb} {k}", s5)
    add("V8.lt.nq.ubmax", fx(max(d["nq|hit@5"]["ci_hi"] for d in L["tbar_two_encoder"].values())), "largest upper bound of NQ two-encoder T-bar over readers 1-14B", s5)
    for c, t in (("Qwen3-14B - Qwen3-1.7B", "q"), ("Gemma3-12B - Gemma3-1B", "g")):
        for k, kk in KS.items():
            add(f"V8.q9.{t}.{kk}", cs(L["Q9"][c][k]), f"Q9 {c} {k}", s5)
            add(f"V8.q9.{t}.{kk}.read", L["Q9"][c][k]["reading"], f"Q9 reading {c} {k}", s5)
        dd = L["dataset_difference_Q9"]
        add(f"V8.q9dd.{t}", cs(dd[f"{c}: hp|hit@5 - nq|hit@5"]), f"Q9 dataset difference Hit@5 {c}", s5)
        add(f"V8.q9ddb.{t}", cs(dd[f"{c}: hp|both@5 - nq|hit@5"]), f"Q9 dataset difference Both@5 {c}", s5)
    for lb, v in L["determinism_overlap"].items():
        add(f"V8.det.{RS[lb]}", fx(v["identical_raw"], 3), f"identical outputs on rerun {lb}", s5)
        add(f"V8.det.{RS[lb]}.em", fx(v["same_em"], 3), f"same EM on rerun {lb}", s5)
    # reviewer-requested post hoc
    A = W["answer_aware"]
    for lb in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Gemma3-1B", "Gemma3-4B", "Qwen2.5-7B", "Llama-3.1-8B"):
        add(f"V8.aa.{RS[lb]}", cv(A[lb]), f"answer-aware NQ T-bar {lb}", s2)
    add("V8.aa.range", rng([A[lb]["value"] for lb in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Gemma3-1B", "Gemma3-4B", "Qwen2.5-7B", "Llama-3.1-8B")]), "range answer-aware NQ T-bar", s2)
    add("V8.aa.ubmax", fx(max(A[lb]["ci_hi"] for lb in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Gemma3-1B", "Gemma3-4B", "Qwen2.5-7B", "Llama-3.1-8B"))), "largest upper bound answer-aware", s2)
    add("V8.aa.c4", cs(A["Q4_contrast"]), "answer-aware Q4 contrast", s2)
    add("V8.aa.c4g", cs(A["Q4G_contrast"]), "answer-aware Q4-G contrast", s2)
    add("V8.aa.dah", fx(A["sum_dAHit"]), "summed answer-aware retrieval gain", s2)
    add("V8.aa.dh", fx(A["sum_dHit"]), "summed Hit@5 gain", s2)
    for k, t in KS.items():
        h = W["headroom"][k]
        add(f"V8.hn.{t}.c4", cs(h["Q4_contrast"]), f"headroom-normalised Q4 contrast {k}", s2)
        add(f"V8.hn.{t}.c4g", cs(h["Q4G_contrast"]), f"headroom-normalised Q4-G contrast {k}", s2)
        add(f"V8.hn.{t}.range", rng([h[lb]["value"] for lb in rng_lbs]), f"headroom-normalised T-bar range {k}", s2)
        cb = W["cb_fail"][k]
        add(f"V8.cbf.{t}.q", rng([cb[lb]["value"] for lb in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B")]), f"T-bar on closed-book failures, Qwen3 range {k}", s2)
        add(f"V8.cbf.{t}.g", rng([cb[lb]["value"] for lb in ("Gemma3-1B", "Gemma3-4B")]), f"T-bar on closed-book failures, Gemma range {k}", s2)
        for lb in rng_lbs:
            add(f"V8.cbf.{t}.{RS[lb]}", fx(cb[lb]["value"]), f"T-bar on closed-book failures {lb} {k}", s2)
            add(f"V8.cbf.{t}.{RS[lb]}.n", f"{cb[lb]['n']:,}", f"closed-book failures {lb} {k}", s2)
            add(f"V8.hn.{t}.{RS[lb]}", fx(h[lb]["value"]), f"headroom-normalised T-bar {lb} {k}", s2)
    J = W["join"]
    add("V8.join.maxabs", fx(max(abs(v["diff"]) for v in J.values()), 3), "largest |Hit@5 joined - unjoined|", s2)
    add("V8.join.nun", f"{J['R1']['n_unjoined']:,}", "unjoined judged NQ queries", s2)
    # final revision post hoc (v06_posthoc3.json) and answer-label agreement (audit_answers_v06.json)
    X = json.load(open(ROOT / "paper_outputs/v06/v06_posthoc3.json"))
    G = json.load(open(ROOT / "manuscript_ipm/revision_v04/outputs/audit_answers_v06.json"))
    s3, sg = "v06_posthoc3.json", "audit_answers_v06.json"
    for k, t in KS.items():
        for f, ff in (("pooled", "all"), ("Qwen3", "q"), ("Gemma3", "g")):
            o = X["slope_tbar"][k][f]
            add(f"V8.sl.{t}.{ff}", f"{fx(o['value'], 3, True)} {ci(o['ci_lo'], o['ci_hi'], 3)}", f"slope of two-encoder T-bar per doubling, {f}, {k}", s3)
            add(f"V8.sl.{t}.{ff}.read", o["reading"], f"reading of the slope, {f}, {k}", s3)
    for kind in ("miss", "hit"):
        for ds in ("nq", "hp"):
            D_ = X[kind][ds]
            add(f"V8.{kind}.{ds}.n", f"{D_['n']:,}", f"number of e5 {kind}es, {ds}", s3)
            for f, ff in (("pooled", "all"), ("Qwen3", "q"), ("Gemma3", "g")):
                o = D_["slope"][f]
                add(f"V8.{kind}.{ds}.sl.{ff}", f"{fx(o['value'], 3, True)} {ci(o['ci_lo'], o['ci_hi'], 3)}", f"slope of EM on {kind}es per doubling, {f}, {ds}", s3)
            for lb in ("Qwen3-1.7B", "Qwen3-14B", "Gemma3-1B", "Gemma3-12B"):
                add(f"V8.{kind}.{ds}.{RS[lb]}", fx(D_["em"][lb], 3), f"EM on e5 {kind}es {lb} {ds}", s3)
        o = X[kind]["slope NQ - HotpotQA"]
        add(f"V8.{kind}.dsl", f"{fx(o['value'], 3, True)} {ci(o['ci_lo'], o['ci_hi'], 3)}", f"difference of {kind} slopes NQ - HotpotQA", s3)
        add(f"V8.{kind}.dsl.read", o["reading"], f"reading, difference of {kind} slopes", s3)
        for c, cc in (("Qwen3-14B - Qwen3-1.7B", "q"), ("Gemma3-12B - Gemma3-1B", "g")):
            o = X[kind][f"NQ - HotpotQA: {c}"]
            add(f"V8.{kind}.did.{cc}", f"{fx(o['value'], 3, True)} {ci(o['ci_lo'], o['ci_hi'], 3)}", f"difference-in-difference {kind} {c}", s3)
    add("V8.ans.yes2", str(G["counts_second"]["yes"]), "second annotator: answers judged correct", sg)
    add("V8.ans.yes2.ci", ci(*G["second_yes_wilson"]), "Wilson CI second annotator correct", sg)
    add("V8.ans.bothyes", str(G["both_yes"]), "answers both annotators judged correct", sg)
    add("V8.ans.k", fx(G["C_yes_vs_not"]["kappa"]), "kappa answer correct yes vs not", sg)
    add("V8.ans.k.ci", ci(*G["C_yes_vs_not"]["kappa_ci95"]), "CI kappa answer correct", sg)
    add("V8.ans.agree", fx(G["C_yes_vs_not"]["agreement"]), "agreement answer correct yes vs not", sg)
    add("V8.ans.k3", fx(G["C_three_category"]["kappa"]), "kappa answer three categories", sg)
    add("V8.ans.k3.ci", ci(*G["C_three_category"]["kappa_ci95"]), "CI kappa three categories", sg)
    add("V8.ans.dn", str(G["D_both_labelled"]["n"]), "items with D from both", sg)
    add("V8.ans.dagree", fx(G["D_both_labelled"]["agreement"]), "agreement on D", sg)
    # inter-annotator agreement
    add("V8.k.bin", fx(K["A_yes_vs_not"]["kappa"]), "kappa yes vs not (A)", sk)
    add("V8.k.bin.ci", ci(*K["A_yes_vs_not"]["kappa_ci95"]), "kappa CI yes vs not", sk)
    add("V8.k.bin.agree", fx(K["A_yes_vs_not"]["agreement"]), "agreement yes vs not", sk)
    add("V8.k.3", fx(K["A_three_category"]["kappa"]), "kappa three categories", sk)
    add("V8.k.3.ci", ci(*K["A_three_category"]["kappa_ci95"]), "kappa CI three categories", sk)
    add("V8.k.dec.n", str(K["A_both_decided"]["n"]), "items both annotators decided", sk)
    add("V8.k.dec.agree", fx(K["A_both_decided"]["agreement"]), "agreement on decided items", sk)
    add("V8.k.yes2", str(K["counts_second"]["yes"]), "second annotator yes count", sk)
    add("V8.k.unsure2", str(K["counts_second"]["unsure"]), "second annotator unsure count", sk)
    add("V8.k.bothyes", str(K["both_yes"]["n"]), "both yes", sk)
    add("V8.k.samep", str(K["both_yes"]["same_passage"]), "same passage among both yes", sk)


if __name__ == "__main__":
    main()

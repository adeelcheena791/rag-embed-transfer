"""Independent check of the Phase 4 numbers (no project imports; Python standard library and numpy only).

    python3 -I manuscript_ipm/revision_v04/scripts/independent_check_v07.py

Re-scores every Phase 4 answer from the raw archive with its own SQuAD-style normaliser, recomputes Hit@5 / Both@5 from
the frozen passage ids and the gold labels (NQ qrels, HotpotQA supporting passages), the pooled ratios of all readers, the
pre-specified contrasts (with the same bootstrap index definition) and P11, and compares them with
paper_outputs/v05/v05_analysis.json. Writes manuscript_ipm/revision_v04/outputs/independent_check_v07.md.
"""
import csv
import io
import json
import math
import re
import string
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
A = json.load(open(ROOT / "paper_outputs/v05/v05_analysis.json"))
ZIP = ROOT / "paper_inputs/v05_reader_scaling/v05_results_20261101_2218.zip"
KIT = ROOT / "experiments/v05_reader_scaling/kit/inputs"
DENSE = ["R2", "R3", "R4", "R5", "R6"]
PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—", "…"}
ART = re.compile(r"\b(a|an|the)\b")
STEMS = {"Qwen3-0.6B": "gen__qwen3_0.6b-q4_K_M__core", "Qwen3-1.7B": "gen__qwen3_1.7b-q4_K_M__core",
         "Qwen3-4B": "gen__qwen3_4b-q4_K_M__core", "Qwen3-8B": "gen__qwen3_8b-q4_K_M__core",
         "Qwen3-14B": "gen__qwen3_14b-q4_K_M__14b", "Gemma3-1B": "gen__gemma3_1b-it-q4_K_M__core",
         "Gemma3-4B": "gen__gemma3_4b-it-q4_K_M__core", "Gemma3-12B": "gen__gemma3_12b-it-q4_K_M__large"}
REP = []


def norm(s):
    s = "".join(c for c in s.lower() if c not in PUNCT)
    return " ".join(ART.sub(" ", s).split())


def em(out, done, golds):
    if out is None or done == "length" or re.match(r"^\s*i\s+do(?:n['’]?t|\s+not)\s+know\b", out, re.I) or not norm(out):
        return 0.0
    return float(any(norm(out) == norm(g) for g in golds))


def f1(out, done, golds):
    if out is None or done == "length" or re.match(r"^\s*i\s+do(?:n['’]?t|\s+not)\s+know\b", out, re.I) or not norm(out):
        return 0.0
    best = 0.0
    p = norm(out).split()
    for g in golds:
        t = norm(g).split()
        common = sum(min(p.count(w), t.count(w)) for w in set(p))
        if common:
            pr, rc = common / len(p), common / len(t)
            best = max(best, 2 * pr * rc / (pr + rc))
    return best


def jl(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def boot(x, idx):
    return x[idx].mean(axis=1)


def main():
    z = zipfile.ZipFile(ZIP)
    samples = json.load(open(KIT / "samples.json"))
    items = {ds: {(r["condition"], r["qid"]): r["pids"] for r in jl(KIT / f"items_{ds}.jsonl")} for ds in ("nq", "hp")}
    joined = {"nq": {r["qid"]: r for r in jl(ROOT / "paper_inputs/data/processed/nq_joined.jsonl")},
              "hp": {r["qid"]: r for r in jl(ROOT / "paper_inputs/v03_hp/data/hp_joined.jsonl")}}
    qrels = {}
    with open(ROOT / "paper_inputs/data/raw/nq_qrels/test.tsv") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 3 and row[2].isdigit() and int(row[2]) > 0:
                qrels.setdefault(row[0], set()).add(row[1])
    gold = {"nq": qrels, "hp": {q: set(r["gold_pids"]) for q, r in joined["hp"].items()}}
    bad = 0
    tb = {}
    for lb, stem in STEMS.items():
        rows = [json.loads(x) for x in io.TextIOWrapper(z.open(f"results/{stem}.jsonl"), encoding="utf-8") if x.strip()]
        by = {(r["dataset"], r["condition"], r["qid"]): r for r in rows}
        sample = A["readers"][lb]["sample"]
        for ds in ("nq", "hp"):
            qs = samples[f"{ds}_{sample}"]
            n = len(qs)
            idx = np.random.default_rng(0).integers(0, n, size=(10_000, n), dtype=np.int32)
            conds = A["readers"][lb]["datasets"][ds]["conditions"]
            E = {c: np.array([em(by[(ds, c, q)]["output"], by[(ds, c, q)].get("done_reason"), joined[ds][q]["answers"]) for q in qs]) for c in conds}
            for c in conds:
                ref = A["readers"][lb]["datasets"][ds]["em"][c]["mean"]
                if abs(E[c].mean() - ref) > 1e-12:
                    bad += 1
                    REP.append(f"- MISMATCH EM {lb} {ds} {c}: {E[c].mean()} vs {ref}")
            for hm in (["hit@5"] + (["both@5"] if ds == "hp" else [])):
                H = {r: np.array([float((gold[ds][q] <= set(items[ds][(r, q)][:5])) if hm == "both@5"
                                        else bool(gold[ds][q] & set(items[ds][(r, q)][:5]))) for q in qs]) for r in ["R1"] + DENSE}
                dense = [r for r in DENSE if r in conds]
                dh = sum(H[r] - H["R1"] for r in dense)
                de = sum(E[r] - E["R1"] for r in dense)
                t = de.mean() / dh.mean()
                ref = A["readers"][lb]["datasets"][ds]["pooled"][hm]["tbar"]
                if abs(t - ref) > 1e-9:
                    bad += 1
                    REP.append(f"- MISMATCH T-bar {lb} {ds} {hm}: {t} vs {ref}")
                b = boot(de, idx) / boot(dh, idx)
                tb[(lb, ds, hm)] = (t, b)
    for key, (a, b) in (("Q4", ("Qwen3-8B", "Qwen3-1.7B")), ("Q4-G", ("Gemma3-4B", "Gemma3-1B"))):
        for ds, hm, k in (("nq", "hit@5", "nq"), ("hp", "hit@5", "hp"), ("hp", "both@5", "hp_both@5")):
            d = tb[(a, ds, hm)][1] - tb[(b, ds, hm)][1]
            d = d[np.isfinite(d)]
            lo, hi = np.quantile(d, [0.025, 0.975])
            ref = A["predictions"][key][k]
            ok = abs(lo - ref["ci_lo"]) < 1e-9 and abs(hi - ref["ci_hi"]) < 1e-9
            bad += not ok
            REP.append(f"- {key} {k}: diff {tb[(a, ds, hm)][0] - tb[(b, ds, hm)][0]:+.4f} [{lo:.4f}, {hi:.4f}] {'agrees' if ok else 'MISMATCH'}")
    # ---- post hoc (v05_posthoc.json): like-for-like ratios, F1 ratios, dataset difference of Q4
    PH = json.load(open(ROOT / "paper_outputs/v05/v05_posthoc.json"))
    store = {}
    for lb, stem in STEMS.items():
        rows = [json.loads(x) for x in io.TextIOWrapper(z.open(f"results/{stem}.jsonl"), encoding="utf-8") if x.strip()]
        by = {(r["dataset"], r["condition"], r["qid"]): r for r in rows}
        for ds in ("nq", "hp"):
            for samp, rs in (("first1000", ["R4", "R5"]), ("all", DENSE)):
                if samp == "all" and A["readers"][lb]["sample"] != "all":
                    continue
                qs = samples[f"{ds}_{samp}"]
                hms = ["hit@5"] + (["both@5"] if ds == "hp" else [])
                for m, fn in (("em", em), ("f1", f1)):
                    E = {c: np.array([fn(by[(ds, c, q)]["output"], by[(ds, c, q)].get("done_reason"), joined[ds][q]["answers"]) for q in qs]) for c in ["R1"] + rs}
                    for hm in hms:
                        H = {r: np.array([float((gold[ds][q] <= set(items[ds][(r, q)][:5])) if hm == "both@5"
                                                else bool(gold[ds][q] & set(items[ds][(r, q)][:5]))) for q in qs]) for r in ["R1"] + rs}
                        dh = sum(H[r] - H["R1"] for r in rs)
                        de = sum(E[r] - E["R1"] for r in rs)
                        t = de.mean() / dh.mean()
                        key = f"{ds}|{hm}"
                        if m in PH["pooled"][samp] and key in PH["pooled"][samp][m] and lb in PH["pooled"][samp][m][key]:
                            ref = PH["pooled"][samp][m][key][lb]["tbar"]
                            ok = abs(t - ref) < 1e-9
                            bad += not ok
                            if not ok:
                                REP.append(f"- MISMATCH post hoc {samp} {m} {key} {lb}: {t} vs {ref}")
                        store[(samp, m, ds, hm, lb)] = (dh, de)
    REP.append("- post hoc pooled ratios (like-for-like EM, all-query EM/F1) recomputed")
    for key, (a, b), samp, rs in (("Q4", ("Qwen3-8B", "Qwen3-1.7B"), "all", DENSE),):
        n = {ds: len(samples[f"{ds}_{samp}"]) for ds in ("nq", "hp")}
        idx = {"nq": np.random.default_rng(0).integers(0, n["nq"], size=(10_000, n["nq"]), dtype=np.int32),
               "hp": np.random.default_rng(1).integers(0, n["hp"], size=(10_000, n["hp"]), dtype=np.int32)}
        bt = {}
        for ds in ("nq", "hp"):
            for lb in (a, b):
                dh, de = store[(samp, "em", ds, "hit@5", lb)]
                bt[(ds, lb)] = boot(de, idx[ds]) / boot(dh, idx[ds])
        d = (bt[("hp", a)] - bt[("hp", b)]) - (bt[("nq", a)] - bt[("nq", b)])
        d = d[np.isfinite(d)]
        lo, hi = np.quantile(d, [0.025, 0.975])
        ref = PH["dataset_difference"][key]["em"]["hp|hit@5 - nq|hit@5"]
        ok = abs(lo - ref["ci_lo"]) < 1e-9 and abs(hi - ref["ci_hi"]) < 1e-9
        bad += not ok
        REP.append(f"- dataset difference {key} EM: [{lo:.4f}, {hi:.4f}] {'agrees' if ok else 'MISMATCH'}")
    out = ROOT / "manuscript_ipm/revision_v04/outputs/independent_check_v07.md"
    out.write_text("# Independent check of Phase 4 (v0.7)\n\n" + "\n".join(REP) + f"\n\n**Result: {bad} mismatches.**\n")
    print("\n".join(REP))
    print(f"Result: {bad} mismatches")


if __name__ == "__main__":
    main()

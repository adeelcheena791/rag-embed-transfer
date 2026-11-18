"""Independent check of the Phase 5 numbers (no project imports; Python standard library and numpy only).

    python3 -I manuscript_ipm/revision_v04/scripts/independent_check_v08.py

Re-scores Phase 5 and the needed Phase 4 answers from the raw archives with its own SQuAD-style normaliser, recomputes Hit@5
and Both@5 from the frozen passage ids and gold labels, and compares with paper_outputs/v06/v06_analysis.json:
Part Q pooled ratios and the Q5 contrasts (with intervals), Part E EM(ONE), EM(BOTH) and Q7 intervals, Part D pooled ratios
under A3, and Part L two-encoder ratios with the Q9 intervals. Writes manuscript_ipm/revision_v04/outputs/independent_check_v08.md.
"""
import csv
import io
import json
import re
import string
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
A = json.load(open(ROOT / "paper_outputs/v06/v06_analysis.json"))
Z5 = zipfile.ZipFile(ROOT / "paper_inputs/v05_reader_scaling/v05_results_20261101_2218.zip")
Z6 = zipfile.ZipFile(ROOT / "paper_inputs/v06_controls/v06_results_20261104_2158.zip")
KIT = ROOT / "experiments/v06_controls/kit/inputs"
DENSE = ["R2", "R3", "R4", "R5", "R6"]
PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—", "…"}
ART = re.compile(r"\b(a|an|the)\b")
REP, BAD = [], [0]


def norm(s):
    s = "".join(c for c in s.lower() if c not in PUNCT)
    return " ".join(ART.sub(" ", s).split())


def em(out, done, golds):
    if out is None or done == "length" or re.match(r"^\s*i\s+do(?:n['’]?t|\s+not)\s+know\b", out, re.I) or not norm(out):
        return 0.0
    return float(any(norm(out) == norm(g) for g in golds))


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def load(z, stem):
    rows = [json.loads(x) for x in io.TextIOWrapper(z.open(f"results/{stem}.jsonl"), encoding="utf-8") if x.strip()]
    return {(r["dataset"], r["condition"], r["qid"]): r for r in rows}


def check(label, got, ref, tol=1e-9):
    ok = abs(got - ref) < tol
    BAD[0] += not ok
    if not ok:
        REP.append(f"- MISMATCH {label}: {got} vs {ref}")
    return ok


def main():
    samples = json.load(open(KIT / "samples.json"))
    items = {}
    for f in ("items_nq.jsonl", "items_hp.jsonl", "items_x.jsonl"):
        for r in jl(KIT / f):
            items[(r["dataset"], r["condition"], r["qid"])] = r["pids"]
    joined = {"nq": {r["qid"]: r for r in jl(ROOT / "paper_inputs/data/processed/nq_joined.jsonl")},
              "hp": {r["qid"]: r for r in jl(ROOT / "paper_inputs/v03_hp/data/hp_joined.jsonl")}}
    qrels = {}
    with open(ROOT / "paper_inputs/data/raw/nq_qrels/test.tsv") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 3 and row[2].isdigit() and int(row[2]) > 0:
                qrels.setdefault(row[0], set()).add(row[1])
    gold = {"nq": qrels, "hp": {q: set(r["gold_pids"]) for q, r in joined["hp"].items()}}
    Q = {ds: samples[f"{ds}_all"] for ds in ("nq", "hp")}
    idx = {ds: np.random.default_rng(0).integers(0, len(Q[ds]), size=(10_000, len(Q[ds])), dtype=np.int32) for ds in Q}

    def H(ds, r, hm):
        return np.array([float((gold[ds][q] <= set(items[(ds, r, q)][:5])) if hm == "both@5"
                               else bool(gold[ds][q] & set(items[(ds, r, q)][:5]))) for q in Q[ds]])

    def E(by, ds, c):
        return np.array([em(by[(ds, c, q)]["output"], by[(ds, c, q)].get("done_reason"), joined[ds][q]["answers"]) for q in Q[ds]])

    def pooled(by, ds, hm, rs, cmap=None):
        cmap = cmap or {}
        dh = sum(H(ds, r, hm) - H(ds, "R1", hm) for r in rs)
        de = sum(E(by, ds, cmap.get(r, r)) - E(by, ds, cmap.get("R1", "R1")) for r in rs)
        b = (de[idx[ds]].mean(1)) / (dh[idx[ds]].mean(1))
        return de.mean() / dh.mean(), b

    def cdiff(a, b):
        d = a[1] - b[1]
        d = d[np.isfinite(d)]
        lo, hi = np.quantile(d, [0.025, 0.975])
        return a[0] - b[0], lo, hi

    by = {"Qwen3-1.7B-fp16": load(Z6, "gen__qwen3_1.7b-fp16__hiprec"), "Qwen3-8B-q8": load(Z6, "gen__qwen3_8b-q8_0__hiprec"),
          "Qwen3-1.7B": load(Z5, "gen__qwen3_1.7b-q4_K_M__core"), "Qwen3-8B": load(Z5, "gen__qwen3_8b-q4_K_M__core"),
          "Gemma3-1B": load(Z5, "gen__gemma3_1b-it-q4_K_M__core"), "Qwen3-14B": load(Z6, "gen__qwen3_14b-q4_K_M__largefull"),
          "Gemma3-12B": load(Z6, "gen__gemma3_12b-it-q4_K_M__largefull")}
    # Part Q
    T = {}
    for lb in ("Qwen3-1.7B-fp16", "Qwen3-8B-q8"):
        for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5")):
            T[(lb, ds, hm)] = pooled(by[lb], ds, hm, DENSE)
            check(f"T-bar {lb} {ds} {hm}", T[(lb, ds, hm)][0], A["partQ"]["tbar"][lb][f"{ds}|{hm}"]["value"])
    for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5")):
        d, lo, hi = cdiff(T[("Qwen3-8B-q8", ds, hm)], T[("Qwen3-1.7B-fp16", ds, hm)])
        ref = A["partQ"]["Q5"][f"{ds}|{hm}"]
        ok = check(f"Q5 lo {ds} {hm}", lo, ref["ci_lo"]) & check(f"Q5 hi {ds} {hm}", hi, ref["ci_hi"])
        REP.append(f"- Q5 {ds} {hm}: {d:+.4f} [{lo:.4f}, {hi:.4f}] {'agrees' if ok else 'MISMATCH'}")
    # Part E
    comp = {"Qwen3-1.7B": "gen__qwen3_1.7b-q4_K_M__comp", "Qwen3-8B": "gen__qwen3_8b-q4_K_M__comp",
            "Gemma3-1B": "gen__gemma3_1b-it-q4_K_M__comp", "Gemma3-4B": "gen__gemma3_4b-it-q4_K_M__comp"}
    Dl = {}
    for lb, stem in comp.items():
        b = load(Z6, stem)
        one, both = E(b, "hp", "ONE"), E(b, "hp", "BOTH")
        check(f"EM ONE {lb}", one.mean(), A["partE"]["readers"][lb]["em_one"]["mean"])
        check(f"EM BOTH {lb}", both.mean(), A["partE"]["readers"][lb]["em_both"]["mean"])
        Dl[lb] = both - one
    for a, b in (("Qwen3-8B", "Qwen3-1.7B"), ("Gemma3-4B", "Gemma3-1B")):
        d = Dl[a] - Dl[b]
        lo, hi = np.quantile(d[idx["hp"]].mean(1), [0.025, 0.975])
        ref = A["partE"]["Q7"][f"{a} - {b}"]
        ok = check(f"Q7 {a}", lo, ref["ci_lo"]) & check(f"Q7 hi {a}", hi, ref["ci_hi"])
        REP.append(f"- Q7 {a} - {b}: {d.mean():+.4f} [{lo:.4f}, {hi:.4f}] {'agrees' if ok else 'MISMATCH'}")
    # Part D
    for lb, stem in (("Qwen3-1.7B", "gen__qwen3_1.7b-q4_K_M__abst"), ("Qwen3-8B", "gen__qwen3_8b-q4_K_M__abst")):
        b = load(Z6, stem)
        t = pooled(b, "nq", "hit@5", ["R4", "R5"], {"R1": "A3R1", "R4": "A3R4", "R5": "A3R5"})
        check(f"T-bar A3 {lb}", t[0], A["partD"][lb]["tbar_A3"]["value"])
    REP.append("- Part D pooled ratios under A3 recomputed")
    # Part L
    TL = {}
    for lb in ("Qwen3-1.7B", "Qwen3-14B", "Gemma3-1B", "Gemma3-12B"):
        for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5")):
            TL[(lb, ds, hm)] = pooled(by[lb], ds, hm, ["R4", "R5"])
            check(f"T-bar two-encoder {lb} {ds} {hm}", TL[(lb, ds, hm)][0], A["partL"]["tbar_two_encoder"][lb][f"{ds}|{hm}"]["value"])
    for a, b in (("Qwen3-14B", "Qwen3-1.7B"), ("Gemma3-12B", "Gemma3-1B")):
        for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5")):
            d, lo, hi = cdiff(TL[(a, ds, hm)], TL[(b, ds, hm)])
            ref = A["partL"]["Q9"][f"{a} - {b}"][f"{ds}|{hm}"]
            ok = check(f"Q9 lo {a} {ds} {hm}", lo, ref["ci_lo"]) & check(f"Q9 hi {a} {ds} {hm}", hi, ref["ci_hi"])
            REP.append(f"- Q9 {a} - {b} {ds} {hm}: {d:+.4f} [{lo:.4f}, {hi:.4f}] {'agrees' if ok else 'MISMATCH'}")
    out = ROOT / "manuscript_ipm/revision_v04/outputs/independent_check_v08.md"
    out.write_text("# Independent check of Phase 5 (v0.8)\n\n" + "\n".join(REP) + f"\n\n**Result: {BAD[0]} mismatches.**\n")
    print("\n".join(REP))
    print(f"Result: {BAD[0]} mismatches")


if __name__ == "__main__":
    main()

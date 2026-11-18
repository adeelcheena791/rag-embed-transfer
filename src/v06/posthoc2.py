"""Post hoc analyses requested by simulated reviews of the v0.7.2 manuscript (not registered).

    python3 -m src.v06.posthoc2

1. Answer-aware denominator (NQ): pooled ratio with AHit@5 (a reference answer string occurs in the top five passages,
   committed in paper_inputs/v04_s5nq/v04/passage_answers.jsonl) instead of label-based Hit@5, for the Phase 2 and
   Phase 4 readers.
2. Headroom-normalised ratio: pooled ratio divided by the reader's EM with gold passages, with paired bootstrap contrasts.
3. Ratio on questions the reader cannot answer closed-book (EM(CB) = 0), per reader and dataset.
4. NQ join selection: Hit@5 of the 2,255 joined vs the 1,197 unjoined judged queries, per retriever.
Writes paper_outputs/v06/v06_posthoc2.json. Bootstrap B = 10,000, seed 0, shared index per dataset as in Phases 2 and 4.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.analysis import stats
from src.analysis.v03_analysis import Data, hit_at_k
from src.v05.analysis import Run, hits, vec

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_outputs/v06"
DENSE = ["R2", "R3", "R4", "R5", "R6"]
P4 = {"Qwen3-1.7B": "gen__qwen3_1.7b-q4_K_M__core", "Qwen3-4B": "gen__qwen3_4b-q4_K_M__core",
      "Qwen3-8B": "gen__qwen3_8b-q4_K_M__core", "Gemma3-1B": "gen__gemma3_1b-it-q4_K_M__core",
      "Gemma3-4B": "gen__gemma3_4b-it-q4_K_M__core"}


def ratio_boot(dh, de, idx):
    with np.errstate(divide="ignore", invalid="ignore"):
        b = stats.boot_means(de, idx) / stats.boot_means(dh, idx)
    return float(de.mean() / dh.mean()), b


def s(t, b):
    lo, hi = stats.ci(b[np.isfinite(b)])
    return {"value": t, "ci_lo": lo, "ci_hi": hi}


def c(a, b):
    m = np.isfinite(a[1]) & np.isfinite(b[1])
    lo, hi = stats.ci(a[1][m] - b[1][m])
    return {"diff": a[0] - b[0], "ci_lo": lo, "ci_hi": hi, "reading": "rises" if lo > 0 else "falls" if hi < 0 else "no change detected"}


def main():
    run = Run()
    D = Data(ROOT)
    q = {ds: run.samples[f"{ds}_all"] for ds in ("nq", "hp")}
    idx = {ds: stats.resample_index(len(q[ds])) for ds in q}
    pa = {}
    for line in open(ROOT / "paper_inputs/v04_s5nq/v04/passage_answers.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["corpus"] == "main":
            pa[(r["retriever"], r["qid"])] = float(r["ans_in_topk"])
    ah = {r: np.array([pa[(r, x)] for x in q["nq"]]) for r in ["R1"] + DENSE}
    sc = {lb: run.scores(stem) for lb, stem in P4.items()}
    res = {"note": "post hoc; not registered", "answer_aware": {}, "headroom": {}, "cb_fail": {}, "join": {}}
    # ---- 1. answer-aware denominator (NQ)
    dh_a = sum(ah[r] - ah["R1"] for r in DENSE)
    dh_h = sum(hits(run, "nq", q["nq"], r, "hit@5") - hits(run, "nq", q["nq"], "R1", "hit@5") for r in DENSE)
    res["answer_aware"]["mean_ahit"] = {r: float(ah[r].mean()) for r in ah}
    res["answer_aware"]["sum_dHit"] = float(dh_h.mean())
    res["answer_aware"]["sum_dAHit"] = float(dh_a.mean())
    T = {}
    for lb in P4:
        de = sum(vec(sc[lb]["nq"][r], q["nq"], "em") - vec(sc[lb]["nq"]["R1"], q["nq"], "em") for r in DENSE)
        T[lb] = ratio_boot(dh_a, de, idx["nq"])
        res["answer_aware"][lb] = s(*T[lb])
    nq_cell = {"Qwen2.5-7B": "qwen_nq", "Llama-3.1-8B": "llama_nq"}
    for lb, cell in nq_cell.items():
        assert D.qids(cell) == q["nq"]
        em = {r: D.answers(cell, f"{r}_k5_A1")["em"] for r in ["R1"] + DENSE}
        de = sum(em[r] - em["R1"] for r in DENSE)
        res["answer_aware"][lb] = s(*ratio_boot(dh_a, de, idx["nq"]))
    res["answer_aware"]["Q4_contrast"] = c(T["Qwen3-8B"], T["Qwen3-1.7B"])
    res["answer_aware"]["Q4G_contrast"] = c(T["Gemma3-4B"], T["Gemma3-1B"])
    # ---- 2. headroom-normalised and 3. closed-book failures
    for ds in ("nq", "hp"):
        for hm in (["hit@5", "both@5"] if ds == "hp" else ["hit@5"]):
            H = {r: hits(run, ds, q[ds], r, hm) for r in ["R1"] + DENSE}
            dh = sum(H[r] - H["R1"] for r in DENSE)
            HN, CBF = {}, {}
            for lb in P4:
                E = {r: vec(sc[lb][ds][r], q[ds], "em") for r in ["R1"] + DENSE + ["GOLD", "CB"]}
                de = sum(E[r] - E["R1"] for r in DENSE)
                with np.errstate(divide="ignore", invalid="ignore"):
                    b = (stats.boot_means(de, idx[ds]) / stats.boot_means(dh, idx[ds])) / stats.boot_means(E["GOLD"], idx[ds])
                HN[lb] = (float(de.mean() / dh.mean() / E["GOLD"].mean()), b)
                res["headroom"].setdefault(f"{ds}|{hm}", {})[lb] = s(*HN[lb]) | {"em_gold": float(E["GOLD"].mean())}
                m = E["CB"] == 0
                sub = np.flatnonzero(m)
                ii = stats.resample_index(len(sub))
                dh_s, de_s = dh[sub], de[sub]
                CBF[lb] = ratio_boot(dh_s, de_s, ii)
                res["cb_fail"].setdefault(f"{ds}|{hm}", {})[lb] = s(*CBF[lb]) | {"n": int(m.sum())}
            res["headroom"][f"{ds}|{hm}"]["Q4_contrast"] = c(HN["Qwen3-8B"], HN["Qwen3-1.7B"])
            res["headroom"][f"{ds}|{hm}"]["Q4G_contrast"] = c(HN["Gemma3-4B"], HN["Gemma3-1B"])
    # ---- 4. NQ join selection (Hit@5 over all judged queries)
    joined = set(q["nq"])
    allq = [x for x in D.nq_top10["R1"] if D.nq_qrels.get(x)]
    un = [x for x in allq if x not in joined]
    rng = np.random.default_rng(0)
    for r in ["R0", "R1"] + DENSE:
        top = D.nq_top10[r]
        hj = np.array([hit_at_k(top[x], D.nq_qrels[x], 5) for x in q["nq"]], float)
        hu = np.array([hit_at_k(top[x], D.nq_qrels[x], 5) for x in un], float)
        bj = hj[rng.integers(0, len(hj), (10_000, len(hj)))].mean(1)
        bu = hu[rng.integers(0, len(hu), (10_000, len(hu)))].mean(1)
        lo, hi = stats.ci(bj - bu)
        res["join"][r] = {"joined": float(hj.mean()), "unjoined": float(hu.mean()), "diff": float(hj.mean() - hu.mean()),
                          "ci_lo": lo, "ci_hi": hi, "n_joined": len(hj), "n_unjoined": len(hu)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "v06_posthoc2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()

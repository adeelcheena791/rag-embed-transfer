"""Phase 4 post hoc analyses (not registered), added after an internal review of the v0.7 manuscript.

    python3 -m src.v05.posthoc          # after python3 -m src.v05.analysis

Reads the same verified results archive as src.v05.analysis and writes paper_outputs/v05/v05_posthoc.json:

1. pooled ratios under token F1 and answer containment (all queries, five dense encoders);
2. like-for-like pooled ratios for every reader on the leading 1,000 queries, pooling bge-large and e5-base-v2 only
   (the basis of the 14B and 12B readers);
3. a direct test of the dataset difference: (HotpotQA contrast) - (NQ contrast) of the pooled ratio between a larger and
   a smaller reader, with independent bootstrap resamples for the two datasets;
4. a log-size trend (least-squares slope of the pooled ratio on log2 size) within each family, with its bootstrap interval,
   and its dataset difference;
5. counts of hits and misses behind the conditional EM values of e5-base-v2, with Wilson intervals for EM given a miss.
All intervals: 95% percentile bootstrap, B = 10,000. NQ resamples use seed 0 (as the registered analysis); HotpotQA
resamples in the dataset-difference tests use seed 1 so that the two datasets are resampled independently.
"""
from __future__ import annotations

import json
import math

import numpy as np

from src.analysis import stats
from src.v05.analysis import DENSE, OUT, READERS, Run, hits, vec

LIKE = ["R4", "R5"]
CONTRASTS = {"Q4": ("Qwen3-8B", "Qwen3-1.7B"), "Q4-G": ("Gemma3-4B", "Gemma3-1B"),
             "L-Q": ("Qwen3-14B", "Qwen3-1.7B"), "L-G": ("Gemma3-12B", "Gemma3-1B")}
TREND = {"qwen3_all": ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"], "gemma3_all": ["Gemma3-1B", "Gemma3-4B"],
         "qwen3_1000": ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"],
         "gemma3_1000": ["Gemma3-1B", "Gemma3-4B", "Gemma3-12B"]}
SIZE = {lb: size for lb, _, _, _, size in READERS}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def pooled_boot(H, E, rs, idx):
    dh = sum(H[r] - H["R1"] for r in rs)
    de = sum(E[r] - E["R1"] for r in rs)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = stats.boot_means(de, idx) / stats.boot_means(dh, idx)
    return float(de.mean() / dh.mean()), b


def summ(t, b):
    lo, hi = stats.ci(b[np.isfinite(b)])
    return {"tbar": t, "ci_lo": lo, "ci_hi": hi}


def diff(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    lo, hi = stats.ci(a[m] - b[m])
    return lo, hi


def slope_boot(labels, T, B):
    x = np.log2([SIZE[lb] for lb in labels])
    x = x - x.mean()
    pt = sum(xi * T[lb] for xi, lb in zip(x, labels)) / (x @ x)
    bb = sum(xi * B[lb] for xi, lb in zip(x, labels)) / (x @ x)
    return float(pt), bb


def main():
    run = Run()
    out = {"note": "post hoc; not registered", "pooled": {}, "contrasts": {}, "dataset_difference": {}, "trend": {},
           "conditional_counts": {}}
    boots = {}                      # (sample, metric, ds, hm, seedtag, reader) -> (t, boot)
    for lb, stem, sample, fam, size in READERS:
        sc = run.scores(stem)
        for ds in ("nq", "hp"):
            for samp in (["all", "first1000"] if sample == "all" else ["first1000"]):
                qids = run.samples[f"{ds}_{samp}"]
                n = len(qids)
                rs = DENSE if samp == "all" else LIKE
                conds = ["R1"] + rs
                hms = ["hit@5"] + (["both@5"] if ds == "hp" else [])
                seeds = [0] + ([1] if ds == "hp" else [])
                for m in ("em", "f1", "contain"):
                    E = {c: vec(sc[ds][c], qids, m) for c in conds}
                    for hm in hms:
                        H = {c: hits(run, ds, qids, c, hm) for c in conds}
                        for sd in seeds:
                            idx = stats.resample_index(n, seed=sd)
                            t, b = pooled_boot(H, E, rs, idx)
                            boots[(samp, m, ds, hm, sd, lb)] = (t, b)
                            if sd == 0:
                                out["pooled"].setdefault(samp, {}).setdefault(m, {}).setdefault(f"{ds}|{hm}", {})[lb] = summ(t, b)
                if samp == "all" or sample != "all":
                    h = hits(run, ds, qids, "R5", "hit@5").astype(bool)
                    e = vec(sc[ds]["R5"], qids, "em")
                    k, nm = int(e[~h].sum()), int((~h).sum())
                    out["conditional_counts"].setdefault(ds, {})[lb] = {
                        "sample": samp, "n_hit": int(h.sum()), "n_miss": nm, "em_given_hit": float(e[h].mean()),
                        "em_given_miss": k / nm, "em_given_miss_wilson": wilson(k, nm)}
        print("done", lb)

    for key, (a, b) in CONTRASTS.items():
        samp = "all" if key in ("Q4", "Q4-G") else "first1000"
        for m in ("em", "f1", "contain"):
            for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5")):
                ta, ba = boots[(samp, m, ds, hm, 0, a)]
                tb, bb = boots[(samp, m, ds, hm, 0, b)]
                lo, hi = diff(ba, bb)
                out["contrasts"].setdefault(key, {}).setdefault(m, {})[f"{ds}|{hm}"] = {
                    "sample": samp, "diff": ta - tb, "ci_lo": lo, "ci_hi": hi,
                    "reading": "rises" if lo > 0 else "falls" if hi < 0 else "no change detected"}
            # dataset difference: (HP contrast) - (NQ contrast); HP uses seed 1 so the datasets are resampled independently
            for hm in ("hit@5", "both@5"):
                ta_h, ba_h = boots[(samp, m, "hp", hm, 1, a)]
                tb_h, bb_h = boots[(samp, m, "hp", hm, 1, b)]
                ta_n, ba_n = boots[(samp, m, "nq", "hit@5", 0, a)]
                tb_n, bb_n = boots[(samp, m, "nq", "hit@5", 0, b)]
                d = (ba_h - bb_h) - (ba_n - bb_n)
                d = d[np.isfinite(d)]
                lo, hi = stats.ci(d)
                out["dataset_difference"].setdefault(key, {}).setdefault(m, {})[f"hp|{hm} - nq|hit@5"] = {
                    "sample": samp, "diff": (ta_h - tb_h) - (ta_n - tb_n), "ci_lo": lo, "ci_hi": hi}

    for key, labels in TREND.items():
        samp = "all" if key.endswith("_all") else "first1000"
        for m in ("em", "f1", "contain"):
            res = {}
            sl = {}
            for ds, hm, sd in (("nq", "hit@5", 0), ("hp", "hit@5", 1), ("hp", "both@5", 1)):
                T = {lb: boots[(samp, m, ds, hm, sd, lb)][0] for lb in labels}
                Bs = {lb: boots[(samp, m, ds, hm, sd, lb)][1] for lb in labels}
                s, bs = slope_boot(labels, T, Bs)
                sl[(ds, hm)] = (s, bs)
                lo, hi = stats.ci(bs[np.isfinite(bs)])
                res[f"{ds}|{hm}"] = {"slope_per_doubling": s, "ci_lo": lo, "ci_hi": hi}
            for hm in ("hit@5", "both@5"):
                s = sl[("hp", hm)][0] - sl[("nq", "hit@5")][0]
                d = sl[("hp", hm)][1] - sl[("nq", "hit@5")][1]
                lo, hi = stats.ci(d[np.isfinite(d)])
                res[f"hp|{hm} - nq|hit@5"] = {"slope_diff": s, "ci_lo": lo, "ci_hi": hi}
            out["trend"].setdefault(key, {})[m] = res

    # 6. bridge: paired difference of T(e5-base-v2) between the two serving stacks, Qwen2.5-7B, NQ leading 500 queries
    from src.v05.analysis import ROOT
    from src.evaluation.answer import score_record
    q500 = run.samples["nq_first500"]
    ol = run.scores("gen__qwen2.5_7b-instruct-q4_K_M__bridge")["nq"]
    E = {}
    for c in ("R1", "R5"):
        recs = {r["qid"]: r for r in (json.loads(x) for x in open(ROOT / f"paper_inputs/results/raw/generations/main__{c}_k5_A1__main.jsonl", encoding="utf-8"))}
        E[("vllm", c)] = np.array([score_record({"qid": q, "condition": c, "output": recs[q]["output"],
                                                 "finish_reason": recs[q].get("finish_reason")}, run.answers["nq"][q])["em"] for q in q500], float)
        E[("ollama", c)] = vec(ol[c], q500, "em")
    H = {c: hits(run, "nq", q500, c, "hit@5") for c in ("R1", "R5")}
    idx = stats.resample_index(500)
    bh = stats.boot_means(H["R5"] - H["R1"], idx)
    tb = {k: stats.boot_means(E[(k, "R5")] - E[(k, "R1")], idx) / bh for k in ("ollama", "vllm")}
    t = {k: float((E[(k, "R5")] - E[(k, "R1")]).mean() / (H["R5"] - H["R1"]).mean()) for k in ("ollama", "vllm")}
    lo, hi = stats.ci(tb["ollama"] - tb["vllm"])
    out["bridge_T_diff"] = {"T_ollama": t["ollama"], "T_vllm": t["vllm"], "diff": t["ollama"] - t["vllm"], "ci_lo": lo, "ci_hi": hi}

    (OUT / "v05_posthoc.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "v05_posthoc.json")


if __name__ == "__main__":
    main()

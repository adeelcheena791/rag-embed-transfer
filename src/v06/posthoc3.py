"""Post hoc analyses for the final revision (not registered).

    python3 -m src.v06.posthoc3

1. Reader-size slope: the two-encoder pooled ratio (bge-large, e5-base-v2 against MiniLM-L6; all queries) of the seven
   readers of 1-14B (Qwen3 1.7/4/8/14B, Gemma 3 1/4/12B) regressed on log2(parameters), per family and pooled with a
   family intercept. The slope is the change of the ratio per doubling of parameters. Bootstrap: the shared Phase 4/5
   index per dataset (B = 10,000, seed 0); the regression is refitted in every replicate.
2. EM on retrieval misses: EM of e5-base-v2 on its Hit@5 misses, larger minus smaller reader per family on all queries
   (Qwen3 14B - 1.7B; Gemma 3 12B - 1B), per dataset, and the difference NQ minus HotpotQA (datasets resampled
   independently: NQ seed 0, HotpotQA seed 1). The same for EM on hits, and the pooled slope of each on log2(parameters).
Writes paper_outputs/v06/v06_posthoc3.json.
"""
from __future__ import annotations

import json
import zipfile

import numpy as np

from src.analysis import stats
from src.v05.analysis import Run, hits
from src.v06.analysis import LIKE, OUT, P4, P5, SIZE, ZIP6, Arch, pooled

READERS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Gemma3-1B", "Gemma3-4B", "Gemma3-12B"]
FAM = {lb: lb.split("-")[0] for lb in READERS}


def design(rs):
    x = np.log2([SIZE[r] for r in rs])
    fams = sorted(set(FAM[r] for r in rs))
    cols = [x] + [np.array([float(FAM[r] == f) for r in rs]) for f in fams]
    return np.column_stack(cols)


def slopes(Y, rs):
    """Y: (n_readers,) or (n_readers, B). Returns pooled slope (family intercepts) and per-family slopes."""
    Y = np.atleast_2d(np.asarray(Y, float).T).T if np.ndim(Y) == 1 else np.asarray(Y, float)
    X = design(rs)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    out = {"pooled": beta[0]}
    for f in sorted(set(FAM.values())):
        sub = [i for i, r in enumerate(rs) if FAM[r] == f]
        Xf = np.column_stack([np.log2([SIZE[rs[i]] for i in sub]), np.ones(len(sub))])
        bf, *_ = np.linalg.lstsq(Xf, Y[sub], rcond=None)
        out[f] = bf[0]
    return out


def summ(point, boot):
    b = boot[np.isfinite(boot)]
    lo, hi = stats.ci(b)
    return {"value": float(np.ravel(point)[0]), "ci_lo": lo, "ci_hi": hi,
            "reading": "rises" if lo > 0 else "falls" if hi < 0 else "no change detected"}


def cond_boot(em, mask, idx):
    """Mean of em over mask, per bootstrap replicate."""
    num = (em * mask)[idx].sum(1)
    den = mask[idx].sum(1)
    return num / den


def main():
    run = Run()
    z6 = zipfile.ZipFile(ZIP6)
    A = {lb: Arch(run, run.z, P4[lb]) for lb in READERS if lb in P4}
    A.update({lb: Arch(run, z6, P5[lb]) for lb in READERS if lb in P5})
    q = {ds: run.samples[f"{ds}_all"] for ds in ("nq", "hp")}
    idx = {"nq": stats.resample_index(len(q["nq"])), "hp": stats.resample_index(len(q["hp"]))}
    idx_hp1 = stats.resample_index(len(q["hp"]), seed=1)
    res = {"note": "post hoc; not registered", "readers": READERS, "slope_tbar": {}, "miss": {}, "hit": {}}
    # ---- 1. slope of the two-encoder ratio per doubling
    for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5")):
        T = [pooled(run, A[lb], ds, q[ds], hm, LIKE, idx[ds]) for lb in READERS]
        pt = slopes(np.array([t[0] for t in T]), READERS)
        bt = slopes(np.vstack([t[1] for t in T]), READERS)
        res["slope_tbar"][f"{ds}|{hm}"] = {k: summ(pt[k], bt[k]) for k in pt}
    # ---- 2. EM on misses / hits of e5-base-v2
    for kind, key in (("miss", 0.0), ("hit", 1.0)):
        per = {}
        for ds in ("nq", "hp"):
            h = hits(run, ds, q[ds], "R5", "hit@5")
            m = (h == key).astype(float)
            ix = idx["nq"] if ds == "nq" else idx_hp1
            E = {lb: A[lb].v(ds, "R5", q[ds]) for lb in READERS}
            pt = {lb: float((E[lb] * m).sum() / m.sum()) for lb in READERS}
            bt = {lb: cond_boot(E[lb], m, ix) for lb in READERS}
            per[ds] = (pt, bt, int(m.sum()))
            res[kind][ds] = {"n": int(m.sum()), "em": pt}
            sp = slopes(np.array([pt[lb] for lb in READERS]), READERS)
            sb = slopes(np.vstack([bt[lb] for lb in READERS]), READERS)
            res[kind][ds]["slope"] = {k: summ(sp[k], sb[k]) for k in sp}
        for a, b in (("Qwen3-14B", "Qwen3-1.7B"), ("Gemma3-12B", "Gemma3-1B")):
            d = {}
            for ds in ("nq", "hp"):
                pt, bt, _ = per[ds]
                d[ds] = (pt[a] - pt[b], bt[a] - bt[b])
                res[kind][ds][f"{a} - {b}"] = summ(d[ds][0], d[ds][1])
            res[kind][f"NQ - HotpotQA: {a} - {b}"] = summ(d["nq"][0] - d["hp"][0], d["nq"][1] - d["hp"][1])
        # pooled-slope difference between datasets
        spn = slopes(np.array([per["nq"][0][lb] for lb in READERS]), READERS)["pooled"]
        sph = slopes(np.array([per["hp"][0][lb] for lb in READERS]), READERS)["pooled"]
        sbn = slopes(np.vstack([per["nq"][1][lb] for lb in READERS]), READERS)["pooled"]
        sbh = slopes(np.vstack([per["hp"][1][lb] for lb in READERS]), READERS)["pooled"]
        res[kind]["slope NQ - HotpotQA"] = summ(spn - sph, sbn - sbh)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "v06_posthoc3.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:7000])


if __name__ == "__main__":
    main()

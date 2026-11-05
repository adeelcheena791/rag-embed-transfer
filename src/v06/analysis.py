"""Phase 5 analysis, as pre-specified in design/addendum_v0.6.md (OSF registration 62sm9, 3 Nov 2026).

    python3 -m src.v06.analysis

Reads the verified Phase 5 archive (paper_inputs/v06_controls/v06_results_20261104_2158.zip) and, for the Phase 4
comparison readers, the Phase 4 archive. Scores every answer with the registered scorer (src.evaluation.answer).
Writes paper_outputs/v06/v06_analysis.json and paper_outputs/v06/v06_summary.csv.

Bootstrap: B = 10,000; seed 0; one resampling index per dataset shared by all readers (NQ n = 2,255; HotpotQA n = 2,000),
the same indices as Phase 4. Dataset differences resample HotpotQA with seed 1 (independent of NQ), as the addendum states.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from src.analysis import stats
from src.evaluation.answer import normalize_answer, score_record
from src.v05.analysis import Run, hits, vec

ROOT = Path(__file__).resolve().parents[2]
ZIP6 = ROOT / "paper_inputs/v06_controls/v06_results_20261104_2158.zip"
ZIP6_SHA = "546a6e3173d46307cc782a94e0c0df7d6469d581bcbdc9efdaf22063370e8a0d"
OUT = ROOT / "paper_outputs/v06"
DENSE = ["R2", "R3", "R4", "R5", "R6"]
LIKE = ["R4", "R5"]
KIT_SHA = (ROOT / "experiments/v06_controls/kit/KIT_SHA256.txt").read_text().split()[0]
DIGEST = {"qwen3:1.7b-fp16": "e9354f6174db", "qwen3:8b-q8_0": "e56358ca25dd", "qwen3:4b-q8_0": "6461746fd6b5",
          "qwen3:1.7b-q4_K_M": "8f68893c685c", "qwen3:4b-q4_K_M": "2bfd38a7daaf", "qwen3:8b-q4_K_M": "500a1f067a9f",
          "gemma3:1b-it-q4_K_M": "97558784bdc9", "gemma3:4b-it-q4_K_M": "68ceab7e468a",
          "qwen3:14b-q4_K_M": "bdbd181c33f2", "gemma3:12b-it-q4_K_M": "b92b218582c5"}
# label -> (archive, file stem)
P4 = {"Qwen3-1.7B": "gen__qwen3_1.7b-q4_K_M__core", "Qwen3-4B": "gen__qwen3_4b-q4_K_M__core",
      "Qwen3-8B": "gen__qwen3_8b-q4_K_M__core", "Gemma3-1B": "gen__gemma3_1b-it-q4_K_M__core",
      "Gemma3-4B": "gen__gemma3_4b-it-q4_K_M__core", "Qwen3-14B(P4)": "gen__qwen3_14b-q4_K_M__14b",
      "Gemma3-12B(P4)": "gen__gemma3_12b-it-q4_K_M__large"}
P5 = {"Qwen3-1.7B-fp16": "gen__qwen3_1.7b-fp16__hiprec", "Qwen3-4B-q8": "gen__qwen3_4b-q8_0__hiprec",
      "Qwen3-8B-q8": "gen__qwen3_8b-q8_0__hiprec",
      "Qwen3-1.7B:comp": "gen__qwen3_1.7b-q4_K_M__comp", "Qwen3-4B:comp": "gen__qwen3_4b-q4_K_M__comp",
      "Qwen3-8B:comp": "gen__qwen3_8b-q4_K_M__comp", "Gemma3-1B:comp": "gen__gemma3_1b-it-q4_K_M__comp",
      "Gemma3-4B:comp": "gen__gemma3_4b-it-q4_K_M__comp",
      "Qwen3-1.7B:abst": "gen__qwen3_1.7b-q4_K_M__abst", "Qwen3-8B:abst": "gen__qwen3_8b-q4_K_M__abst",
      "Qwen3-14B": "gen__qwen3_14b-q4_K_M__largefull", "Gemma3-12B": "gen__gemma3_12b-it-q4_K_M__largefull"}
SIZE = {"Qwen3-1.7B": 1.7, "Qwen3-4B": 4.0, "Qwen3-8B": 8.0, "Qwen3-14B": 14.0, "Gemma3-1B": 1.0, "Gemma3-4B": 4.0,
        "Gemma3-12B": 12.0}


def reading(lo, hi):
    return "rises" if lo > 0 else "falls" if hi < 0 else "no change detected"


def summ_ci(t, b):
    b = b[np.isfinite(b)]
    lo, hi = stats.ci(b)
    return {"value": float(t), "ci_lo": lo, "ci_hi": hi}


class Arch:
    """Scores per (dataset, condition, qid) for one results file inside a zip."""

    def __init__(self, run: Run, zf: zipfile.ZipFile, stem: str):
        self.rows = [json.loads(x) for x in io.TextIOWrapper(zf.open(f"results/{stem}.jsonl"), encoding="utf-8") if x.strip()]
        self.meta = json.loads(zf.read(f"results/{stem}.meta.json"))
        self.sc = {}
        self.out = {}
        for r in self.rows:
            ds = r["dataset"]
            s = score_record({"qid": r["qid"], "condition": r["condition"], "output": r["output"],
                              "finish_reason": r.get("done_reason")}, run.answers[ds][r["qid"]])
            self.sc.setdefault(ds, {}).setdefault(r["condition"], {})[r["qid"]] = s
            self.out[(ds, r["condition"], r["qid"])] = r["output"]

    def v(self, ds, cond, qids, m="em"):
        return vec(self.sc[ds][cond], qids, m)

    def cat(self, ds, cond, qids, c):
        return np.array([float(self.sc[ds][cond][q]["category"] == c) for q in qids])


def pooled(run, A: Arch, ds, qids, hm, rs, idx, m="em", base="R1", cmap=None):
    cmap = cmap or {}
    H = {r: hits(run, ds, qids, r, hm) for r in [base] + rs}
    E = {r: A.v(ds, cmap.get(r, r), qids, m) for r in [base] + rs}
    dh = sum(H[r] - H[base] for r in rs)
    de = sum(E[r] - E[base] for r in rs)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = stats.boot_means(de, idx) / stats.boot_means(dh, idx)
    return float(de.mean() / dh.mean()), b


def contrast(ta, ba, tb, bb):
    m = np.isfinite(ba) & np.isfinite(bb)
    lo, hi = stats.ci(ba[m] - bb[m])
    return {"diff": ta - tb, "ci_lo": lo, "ci_hi": hi, "reading": reading(lo, hi)}


def main():
    assert hashlib.sha256(ZIP6.read_bytes()).hexdigest() == ZIP6_SHA, "Phase 5 archive changed"
    run = Run()
    z6 = zipfile.ZipFile(ZIP6)
    q = {ds: run.samples[f"{ds}_all"] for ds in ("nq", "hp")}
    idx = {"nq": stats.resample_index(len(q["nq"])), "hp": stats.resample_index(len(q["hp"]))}
    idx_hp1 = stats.resample_index(len(q["hp"]), seed=1)
    A = {lb: Arch(run, run.z, stem) for lb, stem in P4.items()}
    A.update({lb: Arch(run, z6, stem) for lb, stem in P5.items()})
    res = {"archive": {"file": str(ZIP6.relative_to(ROOT)), "sha256": ZIP6_SHA}, "integrity": {}, "em": {},
           "partQ": {}, "partE": {}, "partD": {}, "partL": {}}
    # ---- integrity
    for lb, stem in P5.items():
        m = A[lb].meta
        ids = [r["item_id"] for r in A[lb].rows]
        res["integrity"][lb] = {"model": m["model"], "digest_ok": m["digest"].startswith(DIGEST[m["model"]]),
                                "kit_ok": m["kit_sha256"] == KIT_SHA, "n_items": len(ids),
                                "duplicates": len(ids) - len(set(ids)), "ollama": m["ollama_version"]}
        assert res["integrity"][lb]["digest_ok"] and res["integrity"][lb]["kit_ok"] and not res["integrity"][lb]["duplicates"]
    # ---- EM per condition (all queries) for every reader with all queries
    for lb, a in A.items():
        if lb.endswith("(P4)"):
            continue
        res["em"][lb] = {ds: {c: stats.mean_ci(a.v(ds, c, q[ds]), idx[ds]) for c in sorted(a.sc.get(ds, {}))}
                         for ds in ("nq", "hp") if ds in a.sc}

    # ================= Part Q: quantisation
    T = {}
    for lb in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-1.7B-fp16", "Qwen3-4B-q8", "Qwen3-8B-q8"):
        for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5")):
            T[(lb, ds, hm, 0)] = pooled(run, A[lb], ds, q[ds], hm, DENSE, idx[ds])
            if ds == "hp":
                T[(lb, ds, hm, 1)] = pooled(run, A[lb], ds, q[ds], hm, DENSE, idx_hp1)
    Q = res["partQ"]
    Q["tbar"] = {lb: {f"{ds}|{hm}": summ_ci(*T[(lb, ds, hm, 0)]) for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5"))}
                 for lb in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-1.7B-fp16", "Qwen3-4B-q8", "Qwen3-8B-q8")}
    Q["Q5"] = {f"{ds}|{hm}": contrast(*T[("Qwen3-8B-q8", ds, hm, 0)], *T[("Qwen3-1.7B-fp16", ds, hm, 0)])
               for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5"))}
    Q["P12"] = {"lower_bound": Q["Q5"]["hp|both@5"]["ci_lo"], "met": Q["Q5"]["hp|both@5"]["ci_lo"] > 0}
    Q["Q4_same_queries_Q4KM"] = {f"{ds}|{hm}": contrast(*T[("Qwen3-8B", ds, hm, 0)], *T[("Qwen3-1.7B", ds, hm, 0)])
                                 for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5"))}
    Q["Q6"] = {}
    for hi_lb, lo_lb in (("Qwen3-1.7B-fp16", "Qwen3-1.7B"), ("Qwen3-4B-q8", "Qwen3-4B"), ("Qwen3-8B-q8", "Qwen3-8B")):
        Q["Q6"][hi_lb] = {f"{ds}|{hm}": contrast(*T[(hi_lb, ds, hm, 0)], *T[(lo_lb, ds, hm, 0)])
                          for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5"))}
    Q["Q6_diff_8B_vs_1.7B"] = {}
    for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5")):
        e8 = (T[("Qwen3-8B-q8", ds, hm, 0)][0] - T[("Qwen3-8B", ds, hm, 0)][0], T[("Qwen3-8B-q8", ds, hm, 0)][1] - T[("Qwen3-8B", ds, hm, 0)][1])
        e1 = (T[("Qwen3-1.7B-fp16", ds, hm, 0)][0] - T[("Qwen3-1.7B", ds, hm, 0)][0], T[("Qwen3-1.7B-fp16", ds, hm, 0)][1] - T[("Qwen3-1.7B", ds, hm, 0)][1])
        Q["Q6_diff_8B_vs_1.7B"][f"{ds}|{hm}"] = contrast(e8[0], e8[1], e1[0], e1[1])
    Q["dataset_difference_Q5"] = {}
    for hm in ("hit@5", "both@5"):
        a_h, b_h = T[("Qwen3-8B-q8", "hp", hm, 1)], T[("Qwen3-1.7B-fp16", "hp", hm, 1)]
        a_n, b_n = T[("Qwen3-8B-q8", "nq", "hit@5", 0)], T[("Qwen3-1.7B-fp16", "nq", "hit@5", 0)]
        d = (a_h[1] - b_h[1]) - (a_n[1] - b_n[1])
        d = d[np.isfinite(d)]
        lo, hi = stats.ci(d)
        Q["dataset_difference_Q5"][f"hp|{hm} - nq|hit@5"] = {"diff": (a_h[0] - b_h[0]) - (a_n[0] - b_n[0]), "ci_lo": lo, "ci_hi": hi}
    Q["identical_answers"] = {}
    for hi_lb, lo_lb in (("Qwen3-1.7B-fp16", "Qwen3-1.7B"), ("Qwen3-4B-q8", "Qwen3-4B"), ("Qwen3-8B-q8", "Qwen3-8B")):
        same = [normalize_answer(A[hi_lb].out[k] or "") == normalize_answer(A[lo_lb].out[k] or "")
                for k in A[hi_lb].out if k in A[lo_lb].out]
        Q["identical_answers"][hi_lb] = {"n": len(same), "share": float(np.mean(same))}

    # ================= Part E: evidence composition
    E = res["partE"]
    hpq = q["hp"]
    types = {r["qid"]: r.get("type") for r in (json.loads(x) for x in open(ROOT / "paper_inputs/v03_hp/data/hp_joined.jsonl", encoding="utf-8"))}
    comp = {"Qwen3-1.7B": "Qwen3-1.7B:comp", "Qwen3-4B": "Qwen3-4B:comp", "Qwen3-8B": "Qwen3-8B:comp",
            "Gemma3-1B": "Gemma3-1B:comp", "Gemma3-4B": "Gemma3-4B:comp", "Qwen3-1.7B-fp16": "Qwen3-1.7B-fp16",
            "Qwen3-4B-q8": "Qwen3-4B-q8", "Qwen3-8B-q8": "Qwen3-8B-q8", "Qwen3-14B": "Qwen3-14B", "Gemma3-12B": "Gemma3-12B"}
    D = {}
    E["readers"] = {}
    for lb, src in comp.items():
        one, both = A[src].v("hp", "ONE", hpq), A[src].v("hp", "BOTH", hpq)
        D[lb] = both - one
        pdiff = stats.paired_diff(both, one, idx["hp"], True)
        bytype = {}
        for t in ("bridge", "comparison"):
            sel = np.array([types[x] == t for x in hpq])
            bytype[t] = {"n": int(sel.sum()), "em_one": float(one[sel].mean()), "em_both": float(both[sel].mean()),
                         "delta": float((both - one)[sel].mean())}
        E["readers"][lb] = {"em_one": stats.mean_ci(one, idx["hp"]), "em_both": stats.mean_ci(both, idx["hp"]),
                            "delta": pdiff, "by_type": bytype,
                            "em_gold": float(A[src].v("hp", "GOLD", hpq).mean()) if "GOLD" in A[src].sc["hp"] else None}
    core5 = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Gemma3-1B", "Gemma3-4B"]
    ps = [E["readers"][lb]["delta"]["p"] for lb in core5]
    adj = stats.holm(ps)
    E["P13"] = {"per_reader": {lb: {"delta": E["readers"][lb]["delta"]["diff"], "p": p, "p_holm": float(a),
                                    "met": bool(E["readers"][lb]["delta"]["diff"] > 0 and a < 0.05)}
                               for lb, p, a in zip(core5, ps, adj)}}
    E["P13"]["met"] = all(v["met"] for v in E["P13"]["per_reader"].values())
    E["Q7"] = {}
    for a, b in (("Qwen3-8B", "Qwen3-1.7B"), ("Gemma3-4B", "Gemma3-1B")):
        d = D[a] - D[b]
        lo, hi = stats.ci(stats.boot_means(d, idx["hp"]))
        E["Q7"][f"{a} - {b}"] = {"diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "reading": reading(lo, hi)}
    for a, b in (("Qwen3-14B", "Qwen3-1.7B"), ("Gemma3-12B", "Gemma3-1B"), ("Qwen3-8B-q8", "Qwen3-1.7B-fp16")):
        d = D[a] - D[b]
        lo, hi = stats.ci(stats.boot_means(d, idx["hp"]))
        E.setdefault("secondary_contrasts", {})[f"{a} - {b}"] = {"diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi,
                                                                 "reading": reading(lo, hi)}

    # ================= Part D: abstention prompt
    Dp = res["partD"]
    nqq = q["nq"]
    TA = {}
    for lb in ("Qwen3-1.7B", "Qwen3-8B"):
        ab = A[f"{lb}:abst"]
        TA[(lb, "A3")] = pooled(run, ab, "nq", nqq, "hit@5", LIKE, idx["nq"], cmap={"R1": "A3R1", "R4": "A3R4", "R5": "A3R5"})
        TA[(lb, "A1")] = pooled(run, A[lb], "nq", nqq, "hit@5", LIKE, idx["nq"])
        h5 = hits(run, "nq", nqq, "R5", "hit@5").astype(bool)
        Dp[lb] = {"tbar_A3": summ_ci(*TA[(lb, "A3")]), "tbar_A1": summ_ci(*TA[(lb, "A1")]),
                  "idk_rate": {c: float(ab.cat("nq", c, nqq, "idk").mean()) for c in ("A3R1", "A3R4", "A3R5")},
                  "em": {c: float(ab.v("nq", c, nqq).mean()) for c in ("A3R1", "A3R4", "A3R5")},
                  "em_on_miss_R5": {"A3": float(ab.v("nq", "A3R5", nqq)[~h5].mean()),
                                    "A1": float(A[lb].v("nq", "R5", nqq)[~h5].mean())},
                  "idk_on_miss_R5": float(ab.cat("nq", "A3R5", nqq, "idk")[~h5].mean()),
                  "idk_on_hit_R5": float(ab.cat("nq", "A3R5", nqq, "idk")[h5].mean())}
    Dp["Q8"] = contrast(*TA[("Qwen3-8B", "A3")], *TA[("Qwen3-1.7B", "A3")])
    Dp["Q8_under_A1_same_basis"] = contrast(*TA[("Qwen3-8B", "A1")], *TA[("Qwen3-1.7B", "A1")])

    # ================= Part L: large readers on all queries (two-encoder basis)
    L = res["partL"]
    TL = {}
    for lb in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Gemma3-1B", "Gemma3-4B", "Gemma3-12B"):
        for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5")):
            TL[(lb, ds, hm, 0)] = pooled(run, A[lb], ds, q[ds], hm, LIKE, idx[ds])
            if ds == "hp":
                TL[(lb, ds, hm, 1)] = pooled(run, A[lb], ds, q[ds], hm, LIKE, idx_hp1)
    L["tbar_two_encoder"] = {lb: {f"{ds}|{hm}": summ_ci(*TL[(lb, ds, hm, 0)]) for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5"))}
                             for lb in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Gemma3-1B", "Gemma3-4B", "Gemma3-12B")}
    L["Q9"] = {}
    L["dataset_difference_Q9"] = {}
    for a, b in (("Qwen3-14B", "Qwen3-1.7B"), ("Gemma3-12B", "Gemma3-1B")):
        L["Q9"][f"{a} - {b}"] = {f"{ds}|{hm}": contrast(*TL[(a, ds, hm, 0)], *TL[(b, ds, hm, 0)])
                                 for ds, hm in (("nq", "hit@5"), ("hp", "hit@5"), ("hp", "both@5"))}
        for hm in ("hit@5", "both@5"):
            dh = TL[(a, "hp", hm, 1)][1] - TL[(b, "hp", hm, 1)][1]
            dn = TL[(a, "nq", "hit@5", 0)][1] - TL[(b, "nq", "hit@5", 0)][1]
            d = dh - dn
            d = d[np.isfinite(d)]
            lo, hi = stats.ci(d)
            L["dataset_difference_Q9"][f"{a} - {b}: hp|{hm} - nq|hit@5"] = {
                "diff": (TL[(a, "hp", hm, 1)][0] - TL[(b, "hp", hm, 1)][0]) - (TL[(a, "nq", "hit@5", 0)][0] - TL[(b, "nq", "hit@5", 0)][0]),
                "ci_lo": lo, "ci_hi": hi}
    L["determinism_overlap"] = {}
    for new, old in (("Qwen3-14B", "Qwen3-14B(P4)"), ("Gemma3-12B", "Gemma3-12B(P4)")):
        keys = [k for k in A[old].out if k in A[new].out]
        raw = [A[old].out[k] == A[new].out[k] for k in keys]
        nrm = [normalize_answer(A[old].out[k] or "") == normalize_answer(A[new].out[k] or "") for k in keys]
        em_same = [A[old].sc[k[0]][k[1]][k[2]]["em"] == A[new].sc[k[0]][k[1]][k[2]]["em"] for k in keys]
        L["determinism_overlap"][new] = {"n": len(keys), "identical_raw": float(np.mean(raw)), "identical_normalised": float(np.mean(nrm)),
                                         "same_em": float(np.mean(em_same))}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "v06_analysis.json").write_text(json.dumps(res, indent=1))
    with open(OUT / "v06_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reader", "dataset", "condition", "n", "EM", "EM_ci_lo", "EM_ci_hi"])
        for lb, d in res["em"].items():
            for ds, cs in d.items():
                for c, v in cs.items():
                    w.writerow([lb, ds, c, v["n"], f"{v['mean']:.4f}", f"{v['ci_lo']:.4f}", f"{v['ci_hi']:.4f}"])
    print(json.dumps({k: res[k] for k in ("partQ", "partE", "partD", "partL")}, indent=1)[:12000])


if __name__ == "__main__":
    main()

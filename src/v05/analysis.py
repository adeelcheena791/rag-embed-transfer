"""Phase 4 analysis: reader scaling of the transfer ratio (design/addendum_v0.5.md and v0.5.1).

    python3 -m src.v05.analysis

Reads the committed results archive paper_inputs/v05_reader_scaling/v05_results_20261101_2218.zip (sha256 checked),
the frozen inputs of the run kit, and the Phase 1-2 files used by src.analysis.v03_analysis (retrieval hits, query order,
answers of the earlier readers). Writes paper_outputs/v05/v05_analysis.json and CSV tables.

Everything follows the addenda: scoring by src.evaluation.answer (Ollama's done_reason "length" is the token-limit case
and counts as unparsed), bootstrap B = 10,000 with numpy default_rng(0) over the query order (the same index as Phases 1-3
for the full samples), transfer ratios against MiniLM-L6 with the registered reporting rule.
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
from src.analysis.v03_analysis import CELLS, R, Data
from src.evaluation.answer import score_record

ROOT = Path(__file__).resolve().parents[2]
ZIP = ROOT / "paper_inputs/v05_reader_scaling/v05_results_20261101_2218.zip"
ZIP_SHA = "6f17ea217787289efd13c24b12d3a56be34d250bc2a722e2ac328a3033b0df9a"
KIT = ROOT / "experiments/v05_reader_scaling/kit"
OUT = ROOT / "paper_outputs/v05"
DENSE = ["R2", "R3", "R4", "R5", "R6"]
CONDS = R + ["GOLD", "CB"]
DS = {"nq": "qwen_nq", "hp": "qwen_hp"}                 # v03 cell whose retrieval/qid order the dataset uses
READERS = [  # (label, file stem, plan sample, family, size in B)
    ("Qwen3-0.6B", "gen__qwen3_0.6b-q4_K_M__core", "all", "qwen3", 0.6),
    ("Qwen3-1.7B", "gen__qwen3_1.7b-q4_K_M__core", "all", "qwen3", 1.7),
    ("Qwen3-4B", "gen__qwen3_4b-q4_K_M__core", "all", "qwen3", 4.0),
    ("Qwen3-8B", "gen__qwen3_8b-q4_K_M__core", "all", "qwen3", 8.0),
    ("Qwen3-14B", "gen__qwen3_14b-q4_K_M__14b", "first1000", "qwen3", 14.0),
    ("Gemma3-1B", "gen__gemma3_1b-it-q4_K_M__core", "all", "gemma3", 1.0),
    ("Gemma3-4B", "gen__gemma3_4b-it-q4_K_M__core", "all", "gemma3", 4.0),
    ("Gemma3-12B", "gen__gemma3_12b-it-q4_K_M__large", "first1000", "gemma3", 12.0),
]
METRICS = ("em", "f1", "contain")


def jl_bytes(b: bytes) -> list[dict]:
    return [json.loads(x) for x in io.TextIOWrapper(io.BytesIO(b), encoding="utf-8") if x.strip()]


class Run:
    def __init__(self):
        assert hashlib.sha256(ZIP.read_bytes()).hexdigest() == ZIP_SHA, "results archive changed"
        self.z = zipfile.ZipFile(ZIP)
        self.D = Data(ROOT)
        self.samples = json.loads((KIT / "inputs/samples.json").read_text())
        for ds, cell in DS.items():                      # the kit order is the v03 order
            assert self.samples[f"{ds}_all"] == self.D.qids(cell), ds
        self.answers = {ds: {} for ds in DS}
        for r in self.D_joined("nq"):
            self.answers["nq"][r["qid"]] = r["answers"]
        for r in self.D_joined("hp"):
            self.answers["hp"][r["qid"]] = r["answers"]
        self.ret = {ds: {r: self.D.retrieval(cell, r) for r in R} for ds, cell in DS.items()}

    def D_joined(self, ds):
        p = ROOT / ("paper_inputs/data/processed/nq_joined.jsonl" if ds == "nq" else "paper_inputs/v03_hp/data/hp_joined.jsonl")
        return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]

    def read(self, name: str) -> list[dict]:
        return jl_bytes(self.z.read(f"results/{name}"))

    def scores(self, stem: str) -> dict:
        """{ds: {cond: {qid: {em, f1, contain, category}}}} using the registered scorer."""
        out = {ds: {} for ds in DS}
        seen = set()
        for rec in self.read(f"{stem}.jsonl"):
            assert rec["item_id"] not in seen
            seen.add(rec["item_id"])
            ds = rec["dataset"]
            s = score_record({"qid": rec["qid"], "condition": rec["condition"], "output": rec["output"],
                              "finish_reason": rec.get("done_reason")}, self.answers[ds][rec["qid"]])
            out[ds].setdefault(rec["condition"], {})[rec["qid"]] = s
        return out


def vec(sc: dict, qids: list[str], m: str) -> np.ndarray:
    return np.array([sc[q][m] for q in qids], dtype=float)


def hits(run: Run, ds: str, qids: list[str], r: str, metric: str) -> np.ndarray:
    full = run.samples[f"{ds}_all"]
    pos = {q: i for i, q in enumerate(full)}
    v = run.ret[ds][r][metric]
    return np.array([v[pos[q]] for q in qids], dtype=float)


def hit_pholm(run: Run, ds: str, qids: list[str], metric: str) -> dict:
    """Holm over the 21 pairwise McNemar tests of the retrieval metric on this sample (reader independent)."""
    vals = {r: hits(run, ds, qids, r, metric) for r in R}
    ps = []
    for i, a in enumerate(R):
        for b in R[i + 1:]:
            ps.append(((a, b), stats.mcnemar_exact(vals[a], vals[b])["p"]))
    adj = stats.holm([p for _, p in ps])
    return {k: a for (k, _), a in zip(ps, adj)}


def pooled(hm: dict, hr: np.ndarray, em: dict, er: np.ndarray, rs: list[str], idx: np.ndarray) -> dict:
    """T-bar = sum_R dEM(R) / sum_R dHit(R), with bootstrap samples (returned for paired contrasts)."""
    dh = sum(hm[r] - hr for r in rs)
    de = sum(em[r] - er for r in rs)
    bh, be = stats.boot_means(dh, idx), stats.boot_means(de, idx)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = be / bh
    lo, hi = stats.ci(b[np.isfinite(b)])
    return {"tbar": float(de.mean() / dh.mean()), "ci_lo": lo, "ci_hi": hi, "sum_dEM": float(de.mean()),
            "sum_dHit": float(dh.mean()), "_boot": b}


def decomp3(hit_b, em_b, hit_s, em_s) -> dict:
    """Baseline-conditioned three-term decomposition of dEM (Method, Eq. decomp)."""
    hb, hs = hit_b.astype(bool), hit_s.astype(bool)
    p0, p1 = hb.mean(), hs.mean()
    a0, b0 = em_b[hb].mean(), em_b[~hb].mean()
    a1, b1 = em_s[hs].mean(), em_s[~hs].mean()
    t1, t2, t3 = (p1 - p0) * (a0 - b0), p1 * (a1 - a0), (1 - p1) * (b1 - b0)
    d = em_s.mean() - em_b.mean()
    assert abs(t1 + t2 + t3 - d) < 1e-12
    return {"d_em": float(d), "prevalence": float(t1), "em_among_hits": float(t2), "em_among_misses": float(t3),
            "em_given_hit_base": float(a0), "em_given_miss_base": float(b0), "em_given_hit_sys": float(a1),
            "em_given_miss_sys": float(b1)}


def analyse_reader(run: Run, label: str, stem: str, sample: str, idx_cache: dict, run_sample: str | None = None) -> dict:
    run_sample = run_sample or sample
    sc = run.scores(stem)
    res = {"reader": label, "sample": sample, "datasets": {}}
    for ds in DS:
        qids = run.samples[f"{ds}_{sample}"]
        n = len(qids)
        idx = idx_cache.setdefault(n, stats.resample_index(n))
        conds = [c for c in CONDS if c in sc[ds]]
        for c in conds:
            got = set(sc[ds][c])
            assert (got == set(qids)) if sample == run_sample else set(qids) <= got, (label, ds, c, len(got))
        A = {c: {m: vec(sc[ds][c], qids, m) for m in METRICS} for c in conds}
        cat = {c: {k: sum(1 for q in qids if sc[ds][c][q]["category"] == k) / n for k in ("unparsed", "idk")} for c in conds}
        rets = [r for r in R if r in conds]
        d = {"n": n, "conditions": conds,
             "em": {c: stats.mean_ci(A[c]["em"], idx) for c in conds},
             "f1": {c: float(A[c]["f1"].mean()) for c in conds},
             "contain": {c: float(A[c]["contain"].mean()) for c in conds},
             "rate_unparsed": {c: cat[c]["unparsed"] for c in conds}}
        metrics = ["hit@5"] + (["both@5"] if ds == "hp" else [])
        d["transfer"] = {}
        d["pooled"] = {}
        for hm in metrics:
            ph = hit_pholm(run, ds, qids, hm)
            H = {r: hits(run, ds, qids, r, hm) for r in R}
            for m in METRICS:
                rows = []
                for r in rets:
                    if r == "R1":
                        continue
                    p = ph.get(("R1", r), ph.get((r, "R1")))
                    rows.append(stats.transfer_ratio(H[r], H["R1"], A[r][m], A["R1"][m], idx, p, r).__dict__)
                d["transfer"][f"{m}|{hm}"] = rows
            dense = [r for r in DENSE if r in rets]
            pl = pooled({r: H[r] for r in dense}, H["R1"], {r: A[r]["em"] for r in dense}, A["R1"]["em"], dense, idx)
            d["pooled"][hm] = pl
        hit5 = {r: hits(run, ds, qids, r, "hit@5") for r in R}
        d["decomposition"] = {r: decomp3(hit5["R1"], A["R1"]["em"], hit5[r], A[r]["em"]) for r in ("R4", "R5") if r in rets}
        d["gold_gap"] = {r: float(A["GOLD"]["em"].mean() - A[r]["em"].mean()) for r in ("R1", "R5") if r in rets}
        d["_em_vec"] = {c: A[c]["em"] for c in conds}
        res["datasets"][ds] = d
    return res


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def main():
    run = Run()
    OUT.mkdir(parents=True, exist_ok=True)
    idx_cache: dict = {}
    res = {"archive": {"file": str(ZIP.relative_to(ROOT)), "sha256": ZIP_SHA}, "readers": {}}
    for label, stem, sample, fam, size in READERS:
        r = analyse_reader(run, label, stem, sample, idx_cache)
        r.update(family=fam, size_b=size)
        res["readers"][label] = r
        # same-sample values for the large readers' comparison
    for label, stem, sample, fam, size in READERS:
        if sample == "all":
            res["readers"][label]["first1000"] = strip(analyse_reader(run, label, stem, "first1000", idx_cache, run_sample="all"))["datasets"]
    R_ = res["readers"]

    def contrast(a, b, ds, hm="hit@5"):
        x, y = R_[a]["datasets"][ds]["pooled"][hm]["_boot"], R_[b]["datasets"][ds]["pooled"][hm]["_boot"]
        # same index -> paired; drop resamples where either is undefined
        m = np.isfinite(x) & np.isfinite(y)
        lo, hi = stats.ci(x[m] - y[m])
        d = R_[a]["datasets"][ds]["pooled"][hm]["tbar"] - R_[b]["datasets"][ds]["pooled"][hm]["tbar"]
        reading = "rises" if lo > 0 else "falls" if hi < 0 else "no change detected"
        return {"diff": d, "ci_lo": lo, "ci_hi": hi, "reading": reading}

    pre = {}
    pre["Q4"] = {ds: contrast("Qwen3-8B", "Qwen3-1.7B", ds) for ds in DS}
    pre["Q4"]["hp_both@5"] = contrast("Qwen3-8B", "Qwen3-1.7B", "hp", "both@5")
    pre["Q4-G"] = {ds: contrast("Gemma3-4B", "Gemma3-1B", ds) for ds in DS}
    pre["Q4-G"]["hp_both@5"] = contrast("Gemma3-4B", "Gemma3-1B", "hp", "both@5")

    def p9(labels, ds="nq", key="em|hit@5"):
        out = {}
        for lb in labels:
            rows = [t for t in R_[lb]["datasets"][ds]["transfer"][key] if t["retriever"] in DENSE and t["estimable"]]
            out[lb] = {"upper_bounds": {t["retriever"]: t["ci_hi"] for t in rows}, "met": bool(rows) and all(t["ci_hi"] < 1 for t in rows)}
        return {"per_reader": out, "met": all(v["met"] for v in out.values())}

    pre["P9"] = p9(["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"])
    pre["P10"] = p9(["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"], "hp", "em|both@5")
    pre["P9-G"] = p9(["Gemma3-1B", "Gemma3-4B"])
    p11 = {}
    for ds in DS:
        a, b = R_["Qwen3-8B"]["datasets"][ds]["_em_vec"]["CB"], R_["Qwen3-1.7B"]["datasets"][ds]["_em_vec"]["CB"]
        m = stats.mcnemar_exact(a, b)
        p11[ds] = {"cb_em_8b": float(a.mean()), "cb_em_1_7b": float(b.mean()), "p": m["p"], "met": bool(a.mean() > b.mean() and m["p"] < 0.05)}
    pre["P11"] = {"per_dataset": p11, "met": all(v["met"] for v in p11.values())}
    res["predictions"] = pre

    # bridge: Qwen2.5-7B on Ollama vs Phase 1 vLLM outputs, NQ first500, R1 and R5
    q500 = run.samples["nq_first500"]
    ol = run.scores("gen__qwen2.5_7b-instruct-q4_K_M__bridge")["nq"]
    old = {}
    for c in ("R1", "R5"):
        recs = {r["qid"]: r for r in (json.loads(x) for x in open(ROOT / f"paper_inputs/results/raw/generations/main__{c}_k5_A1__main.jsonl", encoding="utf-8"))}
        old[c] = {q: score_record({"qid": q, "condition": c, "output": recs[q]["output"], "finish_reason": recs[q].get("finish_reason")},
                                  run.answers["nq"][q]) for q in q500}
        old[c]["_out"] = {q: recs[q]["output"] for q in q500}
    idx500 = idx_cache.setdefault(500, stats.resample_index(500))
    from src.evaluation.answer import normalize_answer
    olraw = {r["item_id"]: r["output"] for r in run.read("gen__qwen2.5_7b-instruct-q4_K_M__bridge.jsonl")}
    br = {}
    for c in ("R1", "R5"):
        a, b = vec(ol[c], q500, "em"), vec(old[c], q500, "em")
        same = np.mean([normalize_answer(olraw[f"nq|{c}|{q}"]) == normalize_answer(old[c]["_out"][q]) for q in q500])
        br[c] = {"em_ollama": float(a.mean()), "em_vllm": float(b.mean()), "diff": stats.paired_diff(a, b, idx500, True),
                 "share_identical_normalised": float(same)}
    H = {r: hits(run, "nq", q500, r, "hit@5") for r in ("R1", "R5")}
    for nm, src in (("ollama", ol), ("vllm", old)):
        br[f"T_R5_{nm}"] = stats.transfer_ratio(H["R5"], H["R1"], vec(src["R5"], q500, "em"), vec(src["R1"], q500, "em"),
                                                idx500, 0.0, "R5").__dict__
    res["bridge"] = br
    det = run.read("det__qwen3_8b-q4_K_M.jsonl")
    first = {r["item_id"]: r["output"] for r in run.read("gen__qwen3_8b-q4_K_M__core.jsonl")}
    res["determinism"] = {"n": len(det), "identical": sum(first[r["item_id"][4:]] == r["output"] for r in det)}
    metas = {}
    for n in run.z.namelist():
        if n.endswith(".meta.json"):
            m = json.loads(run.z.read(n))
            metas[n.split("/")[-1]] = {k: m.get(k) for k in ("model", "digest", "ollama_version", "kit_sha256", "gpu", "started_utc", "finished_utc", "think_sent")}
    res["run_metadata"] = metas
    for n in run.z.namelist():
        if n.endswith(".decision.json"):
            res.setdefault("fallback_decisions", {})[n.split("/")[-1]] = json.loads(run.z.read(n))
    (OUT / "v05_analysis.json").write_text(json.dumps(strip(res), indent=1))
    # summary table
    with open(OUT / "v05_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reader", "dataset", "sample", "n", "EM_R1", "EM_R5", "EM_GOLD", "EM_CB", "T_R5", "T_R5_lo", "T_R5_hi",
                    "Tbar_hit5", "Tbar_lo", "Tbar_hi", "Tbar_both5", "unparsed_R5"])
        for lb, r in R_.items():
            for ds, d in r["datasets"].items():
                t5 = [t for t in d["transfer"]["em|hit@5"] if t["retriever"] == "R5"][0]
                w.writerow([lb, ds, r["sample"], d["n"], f"{d['em']['R1']['mean']:.3f}", f"{d['em']['R5']['mean']:.3f}",
                            f"{d['em']['GOLD']['mean']:.3f}", f"{d['em']['CB']['mean']:.3f}", f"{t5['ratio']:.3f}",
                            f"{t5['ci_lo']:.3f}", f"{t5['ci_hi']:.3f}", f"{d['pooled']['hit@5']['tbar']:.3f}",
                            f"{d['pooled']['hit@5']['ci_lo']:.3f}", f"{d['pooled']['hit@5']['ci_hi']:.3f}",
                            f"{d['pooled']['both@5']['tbar']:.3f}" if "both@5" in d["pooled"] else "",
                            f"{d['rate_unparsed']['R5']:.3f}"])
    print((OUT / "v05_summary.csv").read_text())
    print(json.dumps(strip(pre), indent=1))
    print(json.dumps(strip(res["bridge"]), indent=1)[:1500])
    print(res["determinism"])


if __name__ == "__main__":
    main()

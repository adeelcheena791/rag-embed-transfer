"""Build the input pack for Phase 5 (design/addendum_v0.6.md).

    python3 -m src.v05.make_inputs      # Phase 4 inputs (unchanged)
    python3 -m src.v06.make_inputs

Copies the Phase 4 inputs unchanged and adds items_x.jsonl with the new conditions:
  ONE, BOTH (HotpotQA, prompt A1): one or both supporting passages among five, built as the addendum specifies;
  A3R1, A3R4, A3R5 (NQ, prompt A3): the stored top-5 passages of MiniLM-L6, bge-large, e5-base-v2 with the abstention prompt.
Also writes phase4_passages.json (sha256 of the Phase 4 passage files, read from the Phase 4 archive) and MANIFEST.json.
Every passage id used by a new item is asserted to be among the Phase 4 needed passages.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V05 = ROOT / "experiments/v05_reader_scaling/kit/inputs"
OUT = ROOT / "experiments/v06_controls/kit/inputs"
ZIP = ROOT / "paper_inputs/v05_reader_scaling/v05_results_20261101_2218.zip"
HP_GEN = ROOT / "paper_inputs/v03_hp/raw/generations"
DISTRACTOR_ORDER = ["R5", "R4", "R3", "R2", "R6", "R1", "R0"]


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("items_nq.jsonl", "items_hp.jsonl", "samples.json", "corpus_spec.json", "spotcheck_nq.json"):
        shutil.copy(V05 / name, OUT / name)
    samples = json.loads((OUT / "samples.json").read_text())
    spec = json.loads((OUT / "corpus_spec.json").read_text())
    need = {ds: set(spec[ds]["needed_pids"]) for ds in spec}
    joined = {r["qid"]: r for r in jl(ROOT / "paper_inputs/v03_hp/data/hp_joined.jsonl")}
    top = {c: {r["qid"]: r["pids"] for r in jl(HP_GEN / f"v03_hp_llama__{c}_k5_A1__main.jsonl")} for c in DISTRACTOR_ORDER}
    items_nq = {(r["condition"], r["qid"]): r for r in jl(OUT / "items_nq.jsonl")}
    rng = np.random.default_rng(0)
    rows = []
    for q in samples["hp_all"]:
        gold = joined[q]["gold_pids"]
        assert len(gold) == 2 and len(set(gold)) == 2, q
        k = int(rng.integers(2))
        perm = [int(x) for x in rng.permutation(5)]
        g_keep, g_other = gold[k], gold[1 - k]
        dis = []
        for c in DISTRACTOR_ORDER:
            for p in top[c][q]:
                if p not in gold and p not in dis:
                    dis.append(p)
        assert len(dis) >= 4, q
        one_slots = [g_keep] + dis[:4]                    # logical order: kept gold, D1..D4
        both_slots = [g_keep] + dis[:3] + [g_other]       # D4 replaced by the other supporting passage
        one = [None] * 5
        both = [None] * 5
        for logical, slot in enumerate(perm):
            one[slot] = one_slots[logical]
            both[slot] = both_slots[logical]
        assert len(set(one)) == 5 and len(set(both)) == 5 and len(set(one) ^ set(both)) == 2
        for c, pids in (("ONE", one), ("BOTH", both)):
            assert set(pids) <= need["hp"], (q, c)
            rows.append({"dataset": "hp", "condition": c, "qid": q, "question": joined[q]["question"], "pids": pids,
                         "prompt": "A1", "kept_gold": g_keep, "other_gold": g_other, "type": joined[q].get("type")})
    for q in samples["nq_all"]:
        for r in ("R1", "R4", "R5"):
            base = items_nq[(r, q)]
            assert set(base["pids"]) <= need["nq"]
            rows.append({"dataset": "nq", "condition": f"A3{r}", "qid": q, "question": base["question"],
                         "pids": base["pids"], "prompt": "A3"})
    with open(OUT / "items_x.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    z = zipfile.ZipFile(ZIP)
    meta = json.loads(z.read([n for n in z.namelist() if n.endswith("prepare_meta.json")][0]))
    (OUT / "phase4_passages.json").write_text(json.dumps(
        {ds: {"passages_sha256": r["passages_sha256"], "n_passages": r["n_passages"]} for ds, r in meta["datasets"].items()},
        indent=1))
    man = {p.name: sha(p) for p in sorted(OUT.glob("*")) if p.name != "MANIFEST.json"}
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print("items_x:", len(rows), {c: sum(1 for r in rows if r["condition"] == c) for c in sorted({r["condition"] for r in rows})})


if __name__ == "__main__":
    main()

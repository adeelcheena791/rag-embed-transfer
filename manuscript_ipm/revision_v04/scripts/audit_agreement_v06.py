"""Agreement between the two annotators of the Phase 3 audit (100 seeded Hit@5 misses of e5-base-v2, NQ).

    python3 manuscript_ipm/revision_v04/scripts/audit_agreement_v06.py

Inputs: annotation/v04_miss_audit/labels_author.csv (first annotator) and
annotation/v06_second_annotator/second_annotator_labels.json (second annotator, independent, blind to the first).
Only Screen 1 labels (A: a retrieved passage contains a correct answer; the passage; B: the passage is about the
question's subject) are compared. The second annotator's page showed the Screen 2 panel (C, D) on Screen 1 without the reader's
answer (a CSS rule overrode the `hidden` attribute), and Screen 2 was never opened (revealed_at = null); his C and D labels
were therefore made without seeing the answer and are not used.
Writes manuscript_ipm/revision_v04/outputs/audit_agreement_v06.json.
"""
import collections
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def kappa(x, y):
    n = len(x)
    cats = sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return po, (po - pe) / (1 - pe)


def boot_kappa(x, y, b=10_000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.array(x), np.array(y)
    ks = []
    for _ in range(b):
        i = rng.integers(0, len(x), len(x))
        ks.append(kappa(list(x[i]), list(y[i]))[1])
    return [float(v) for v in np.quantile(ks, [0.025, 0.975])]


def main():
    first = {int(r["item"]): r for r in csv.DictReader(open(ROOT / "annotation/v04_miss_audit/labels_author.csv"))}
    sec = json.load(open(ROOT / "annotation/v06_second_annotator/second_annotator_labels.json"))
    lab = sec["labels"]
    items = list(range(1, 101))
    a1 = [first[i]["A"] for i in items]
    a2 = [lab[f"item_{i:03d}"]["a"] for i in items]
    y1 = ["yes" if v == "yes" else "not yes" for v in a1]
    y2 = ["yes" if v == "yes" else "not yes" for v in a2]
    dec = [i for i in items if a1[i - 1] != "unsure" and a2[i - 1] != "unsure"]
    both_yes = [i for i in items if a1[i - 1] == "yes" and a2[i - 1] == "yes"]
    po3, k3 = kappa(a1, a2)
    pob, kb = kappa(y1, y2)
    pod, kd = kappa([a1[i - 1] for i in dec], [a2[i - 1] for i in dec])
    res = {
        "n_items": 100, "second_annotator_revealed_at": sec["meta"]["revealed_at"],
        "counts_first": dict(collections.Counter(a1)), "counts_second": dict(collections.Counter(a2)),
        "A_three_category": {"agreement": po3, "kappa": k3, "kappa_ci95": boot_kappa(a1, a2)},
        "A_yes_vs_not": {"agreement": pob, "kappa": kb, "kappa_ci95": boot_kappa(y1, y2)},
        "A_both_decided": {"n": len(dec), "agreement": pod, "kappa": kd},
        "crosstab": {f"{p}|{q}": c for (p, q), c in collections.Counter(zip(a1, a2)).items()},
        "both_yes": {"n": len(both_yes),
                     "same_passage": sum(str(first[i]["A_passage"]) == str(lab[f"item_{i:03d}"].get("ap")) for i in both_yes),
                     "B_agree": sum(first[i]["B"] == lab[f"item_{i:03d}"].get("b") for i in both_yes)},
        "screen2_labels_second": "not used (Screen 2 never opened; answer not shown)",
    }
    out = ROOT / "manuscript_ipm/revision_v04/outputs/audit_agreement_v06.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

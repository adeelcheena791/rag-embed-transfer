"""Agreement on the reader-answer labels of the Phase 3 audit (C: answer correct; D: alias or formatting only).

    python3 manuscript_ipm/revision_v04/scripts/audit_answers_v06.py

Inputs: annotation/v04_miss_audit/labels_author.csv (original annotator) and
annotation/v06_second_annotator/answer_labels.json (second annotator, page answer_labels_page.html committed before labelling;
no labels of the original annotator shown). Post hoc. Writes manuscript_ipm/revision_v04/outputs/audit_answers_v06.json.
"""
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
from audit_agreement_v06 import boot_kappa, kappa  # noqa: E402


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [c - h, c + h]


def main():
    first = {int(r["item"]): r for r in csv.DictReader(open(ROOT / "annotation/v04_miss_audit/labels_author.csv"))}
    sec = json.load(open(ROOT / "annotation/v06_second_annotator/answer_labels.json"))
    assert sec["page"] == "answer_labels_v06C" and sec["n_complete"] == 100
    lab = {int(k): v for k, v in sec["labels"].items()}
    items = list(range(1, 101))
    c1 = [first[i]["C"] for i in items]
    c2 = [lab[i]["c"] for i in items]
    y1 = ["yes" if v == "yes" else "not yes" for v in c1]
    y2 = ["yes" if v == "yes" else "not yes" for v in c2]
    dec = [i for i in items if c1[i - 1] != "unsure" and c2[i - 1] != "unsure"]
    po3, k3 = kappa(c1, c2)
    pob, kb = kappa(y1, y2)
    pod, kd = kappa([c1[i - 1] for i in dec], [c2[i - 1] for i in dec])
    dd = [i for i in items if first[i]["D"] and lab[i].get("d")]
    pdd = sum(first[i]["D"] == lab[i]["d"] for i in dd) / len(dd) if dd else None
    n2 = sum(v == "yes" for v in c2)
    both = sum(a == "yes" and b == "yes" for a, b in zip(c1, c2))
    res = {"note": "post hoc", "n_items": 100,
           "counts_first": dict(collections.Counter(c1)), "counts_second": dict(collections.Counter(c2)),
           "second_yes_wilson": wilson(n2, 100),
           "C_three_category": {"agreement": po3, "kappa": k3, "kappa_ci95": boot_kappa(c1, c2)},
           "C_yes_vs_not": {"agreement": pob, "kappa": kb, "kappa_ci95": boot_kappa(y1, y2)},
           "C_both_decided": {"n": len(dec), "agreement": pod, "kappa": kd},
           "both_yes": both,
           "crosstab": dict(collections.Counter(f"{a}|{b}" for a, b in zip(c1, c2))),
           "D_both_labelled": {"n": len(dd), "agreement": pdd},
           "D_second": dict(collections.Counter(lab[i].get("d") for i in items if lab[i].get("d")))}
    out = ROOT / "manuscript_ipm/revision_v04/outputs/audit_answers_v06.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

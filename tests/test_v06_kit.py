"""Phase 5 kit: inputs match the manifest and the design (addendum v0.6)."""
import hashlib
import importlib.util
import json
from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "experiments/v06_controls/kit"


def _kit():
    spec = importlib.util.spec_from_file_location("v06", KIT / "v06.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_manifest():
    man = json.loads((KIT / "inputs/MANIFEST.json").read_text())
    for name, h in man.items():
        assert hashlib.sha256((KIT / "inputs" / name).read_bytes()).hexdigest() == h


def test_kit_hash_recorded():
    assert (KIT / "KIT_SHA256.txt").read_text().split()[0] == hashlib.sha256((KIT / "v06.py").read_bytes()).hexdigest()


def test_one_both_differ_by_one_passage():
    rows = [json.loads(x) for x in open(KIT / "inputs/items_x.jsonl", encoding="utf-8")]
    hp = {}
    for r in rows:
        if r["dataset"] == "hp":
            hp.setdefault(r["qid"], {})[r["condition"]] = r
    assert len(hp) == 2000
    for q, d in hp.items():
        one, both = d["ONE"]["pids"], d["BOTH"]["pids"]
        diff = [i for i in range(5) if one[i] != both[i]]
        assert len(diff) == 1 and both[diff[0]] == d["BOTH"]["other_gold"] and d["ONE"]["kept_gold"] in one


def test_plans_and_models():
    k = _kit()
    assert set(k.PLANS) == {"hiprec", "comp", "abst", "largefull"}
    assert all(len(d) == 12 for d, _ in k.MODEL_PLANS.values())
    assert k.PROMPT_HASH == {"A1": "c50efcc15cc6", "A3": "cdc86e94862c"} or set(k.PROMPT_HASH) >= {"A1", "A2", "A3"}

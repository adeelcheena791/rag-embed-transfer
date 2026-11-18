"""Second annotator, reader-answer screen only (Phase 3 audit items; follows the display fault of the v06 page).

    python3 manuscript_ipm/revision_v04/scripts/make_audit_page_c.py

Writes annotation/v06_second_annotator/answer_labels_page.html: the same 100 items in the same order, with the question,
the reference answers, the five retrieved passages, the reader's answer and its EM, and the two questions of the original
Screen 2 (C: is the answer correct; D: only an alias or formatting difference). It shows nothing of the original
annotator's labels. Labels are kept in the browser and exported as one JSON file with a time-stamped event log.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.analysis.v03_analysis import Data  # noqa: E402

OUT = ROOT / "annotation/v06_second_annotator/answer_labels_page.html"


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def items():
    D = Data(ROOT)
    sample = json.load(open(ROOT / "annotation/v04_miss_audit/sample.json"))["qids"]
    q = D.qids("qwen_nq")
    hit = D.retrieval("qwen_nq", "R5")["hit@5"]
    misses = [x for x, h in zip(q, hit) if h == 0]
    assert sample == [misses[i] for i in np.random.default_rng(20261017).choice(len(misses), 100, replace=False)]
    joined = {r["qid"]: r for r in jl(ROOT / "paper_inputs/data/processed/nq_joined.jsonl")}
    gens = {r["qid"]: r for r in jl(ROOT / "paper_inputs/results/raw/generations/main__R5_k5_A1__main.jsonl")}
    ans = {r["qid"]: r for r in jl(ROOT / "paper_inputs/results/processed/answers/main__R5_k5_A1__main.jsonl")}
    texts = {r["pid"]: r for r in jl(ROOT / "paper_inputs/v04_s5nq/v04/audit_texts.jsonl")}
    return [{"i": i, "q": joined[x]["question"], "refs": joined[x]["answers"],
             "p": [[texts[p]["title"], texts[p]["text"]] for p in gens[x]["pids"]],
             "ans": gens[x]["output"], "em": int(ans[x]["em"])} for i, x in enumerate(sample, 1)]


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Answer labels</title>
<style>
:root{--bg:#fafaf8;--surface:#fff;--ink:#1d1d1b;--ink2:#5c5c57;--line:#e2e1dc;--acc:#2a62c9;--ok:#1f7a4d}
@media (prefers-color-scheme:dark){:root{--bg:#18181a;--surface:#222226;--ink:#ececea;--ink2:#a6a6a0;--line:#38383d;--acc:#7aa7ff;--ok:#5fc38f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
header{position:sticky;top:0;background:var(--surface);border-bottom:1px solid var(--line);padding:10px 16px;z-index:2}
.wrap{max-width:900px;margin:0 auto;padding:16px}
.meter{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-top:6px}.meter>div{height:100%;background:var(--acc);width:0}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:16px;margin-bottom:14px}
.q{font-size:1.15rem;font-weight:600}.refs{color:var(--ink2)}.ans{font-size:1.1rem;font-weight:600;color:var(--acc)}
.opts{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0 4px}
.opts button{padding:8px 16px;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--ink);font:inherit;cursor:pointer}
.opts button.on{background:var(--acc);border-color:var(--acc);color:#fff}
.opts button:disabled{opacity:.4;cursor:not-allowed}
.nav{display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap}
.nav button,.tools button{padding:8px 14px;border-radius:8px;border:1px solid var(--line);background:var(--surface);color:var(--ink);font:inherit;cursor:pointer}
details{margin-top:6px}summary{cursor:pointer;color:var(--ink2)}.p{border-top:1px solid var(--line);padding:8px 0;font-size:.95rem}
textarea{width:100%;min-height:60px;font:inherit;background:var(--surface);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:8px}
.muted{color:var(--ink2);font-size:.92rem}.saved{color:var(--ok);font-size:.9rem;min-height:1.2em}
.tools{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
</style></head><body>
<header><div class="wrap" style="padding:0">
<strong>Reader-answer labels</strong> · item <span id="pos">1</span> of 100 · labelled <span id="done">0</span>/100
<div class="meter"><div id="bar"></div></div></div></header>
<main class="wrap">
<div class="card muted">For each question, decide whether the reader's answer is factually correct. Use the reference answers,
the passages and your own knowledge; you may look things up. <b>C</b>: Is the reader's answer factually correct?
<b>D</b>: answer only if C is <i>yes</i> and EM is 0. Is the difference from a reference only an alias or formatting
(for example "23 episodes" vs "23")? Labels save automatically in this browser. When all 100 are done, press
<b>Download (JSON)</b> and send the file.</div>
<div class="card">
<div class="muted">Question</div><div class="q" id="q"></div>
<div class="refs">Reference answers: <span id="refs"></span></div>
<details id="pbox"><summary>Show the five retrieved passages</summary><div id="ps"></div></details>
</div>
<div class="card">
<div class="muted">Reader answer (Qwen2.5-7B) · EM = <span id="em"></span></div><div class="ans" id="ans"></div>
<p style="margin:14px 0 0"><b>C</b> · Is the reader's answer factually correct?</p>
<div class="opts" id="c"><button data-v="yes">Yes</button><button data-v="no">No</button><button data-v="unsure">Unsure</button></div>
<p style="margin:10px 0 0"><b>D</b> · Only an alias or formatting difference? <span class="muted">(only if C = yes and EM = 0)</span></p>
<div class="opts" id="d"><button data-v="yes">Yes</button><button data-v="no">No</button></div>
<p style="margin:10px 0 4px" class="muted">Note (optional)</p><textarea id="note"></textarea>
<div class="saved" id="saved"></div>
</div>
<div class="nav"><button id="prev">&larr; Previous</button><button id="next1">Next unlabelled</button><button id="next">Next &rarr;</button></div>
<div class="tools"><button id="dl">Download (JSON)</button><button id="cp">Copy labels as text</button></div>
<textarea id="out" style="display:none;margin-top:8px;min-height:160px" readonly></textarea>
</main>
<script>
const ITEMS = /*__DATA__*/[];
const KEY = "answerLabels_v06C", N = ITEMS.length;
let cur = 0, L = {}, LOG = [];
try { const s = JSON.parse(localStorage.getItem(KEY) || "{}"); L = s.labels || {}; LOG = s.events || []; } catch (e) {}
const $ = id => document.getElementById(id);
function save(){ try { localStorage.setItem(KEY, JSON.stringify({labels: L, events: LOG})); $("saved").textContent = "Saved"; } catch (e) { $("saved").textContent = "Could not save in this browser: use Download often."; } }
function needD(it, l){ return l && l.c === "yes" && it.em === 0; }
function complete(it){ const l = L[it.i]; return !!(l && l.c && (!needD(it, l) || l.d)); }
function render(){
  const it = ITEMS[cur], l = L[it.i] || {};
  $("pos").textContent = cur + 1; $("q").textContent = it.q; $("refs").textContent = it.refs.join(" | ");
  $("ans").textContent = it.ans; $("em").textContent = it.em;
  $("ps").innerHTML = ""; it.p.forEach((p, k) => { const d = document.createElement("div"); d.className = "p";
    const b = document.createElement("b"); b.textContent = "[" + (k + 1) + "] " + p[0]; d.appendChild(b);
    d.appendChild(document.createElement("br")); d.appendChild(document.createTextNode(p[1])); $("ps").appendChild(d); });
  $("pbox").open = false;
  document.querySelectorAll("#c button").forEach(b => b.classList.toggle("on", l.c === b.dataset.v));
  const dOk = needD(it, l);
  document.querySelectorAll("#d button").forEach(b => { b.disabled = !dOk; b.classList.toggle("on", dOk && l.d === b.dataset.v); });
  $("note").value = l.n || ""; $("saved").textContent = "";
  const done = ITEMS.filter(complete).length; $("done").textContent = done; $("bar").style.width = (done / N * 100) + "%";
}
function set(field, v){
  const it = ITEMS[cur]; const l = L[it.i] = L[it.i] || {};
  l[field] = v; if (field === "c" && !needD(it, l)) delete l.d;
  LOG.push({item: it.i, field, value: v, t: new Date().toISOString()}); save(); render(); $("saved").textContent = "Saved";
}
document.querySelectorAll("#c button").forEach(b => b.addEventListener("click", () => set("c", b.dataset.v)));
document.querySelectorAll("#d button").forEach(b => b.addEventListener("click", () => set("d", b.dataset.v)));
$("note").addEventListener("change", e => set("n", e.target.value));
$("prev").addEventListener("click", () => { if (cur > 0) { cur--; render(); scrollTo(0, 0); } });
$("next").addEventListener("click", () => { if (cur < N - 1) { cur++; render(); scrollTo(0, 0); } });
$("next1").addEventListener("click", () => { for (let k = 1; k <= N; k++) { const j = (cur + k) % N; if (!complete(ITEMS[j])) { cur = j; render(); scrollTo(0, 0); return; } } alert("All 100 items are labelled. Press Download (JSON)."); });
function exportJSON(){ return JSON.stringify({page: "answer_labels_v06C", exported_at: new Date().toISOString(), n_complete: ITEMS.filter(complete).length, labels: L, events: LOG}, null, 1); }
$("dl").addEventListener("click", () => { const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([exportJSON()], {type: "application/json"})); a.download = "answer_labels.json"; document.body.appendChild(a); a.click(); a.remove(); });
$("cp").addEventListener("click", () => { const o = $("out"); o.style.display = "block"; o.value = exportJSON(); o.select(); try { document.execCommand("copy"); } catch (e) {} });
document.addEventListener("keydown", e => { if (e.target.tagName === "TEXTAREA") return; if (e.key === "ArrowRight") $("next").click(); if (e.key === "ArrowLeft") $("prev").click(); });
render();
</script></body></html>
"""


def main():
    data = json.dumps(items(), ensure_ascii=False).replace("</", "<\\/")
    OUT.write_text(PAGE.replace("/*__DATA__*/[]", data), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

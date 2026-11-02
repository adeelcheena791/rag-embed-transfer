"""Second-annotator page for the Phase 3 audit (design/addendum_v0.6.md, Part C).

    python3 manuscript_ipm/revision_v04/scripts/make_audit_page_b.py

Writes annotation/v06_second_annotator/second_annotator_page.html: the same 100 items, order and instructions as the
first annotator's page, opened as a plain file in any browser (no account, no server). Differences, fixed before any
second-annotator label exists:
  * Screen 1 labels (A, passage, B, note) are locked once Screen 2 is opened; the opening time is recorded.
  * Every choice is appended to an event log with its time and screen; the export contains the log.
  * Labels are kept in the browser (separate storage key from the first page) and exported as one JSON file.
The page shows no gold passage, no automatic flag and nothing of the first annotator's labels.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import make_audit_page as M  # noqa: E402

OUT = M.ROOT / "annotation/v06_second_annotator"


def main():
    M.OUT.mkdir(exist_ok=True)
    tmp_out = M.OUT / "miss_audit_page.html"
    before = tmp_out.read_bytes() if tmp_out.exists() else None
    M.main()                                         # rebuild the first page from committed data (identical items)
    html = tmp_out.read_text()
    if before is not None:
        assert tmp_out.read_bytes() == before, "first annotator page changed on rebuild"
    rep = [
        ('localStorage.getItem("missAuditLabels")', 'localStorage.getItem("missAuditLabels_B")'),
        ('localStorage.setItem("missAuditLabels", JSON.stringify(labels))',
         'localStorage.setItem("missAuditLabels_B", JSON.stringify(labels)); localStorage.setItem("missAuditMeta_B", JSON.stringify(META))'),
        ('let cur = 0, screen = 1, labels = {}, db = null, coll = null;',
         'let cur = 0, screen = 1, labels = {}, db = null, coll = null;\n'
         'let META = {revealed_at: null, events: [], annotator: ""};\n'
         'try { const m = localStorage.getItem("missAuditMeta_B"); if (m) META = Object.assign(META, JSON.parse(m)); } catch(e){}'),
        ('function choose(field, v){\n  const k = key(ITEMS[cur].i);',
         'function choose(field, v){\n  if (META.revealed_at && ["a","ap","b"].includes(field)) { $("saved1").textContent = "Screen 1 is locked: the reader answers have been shown."; return; }\n  const k = key(ITEMS[cur].i);\n  META.events.push({item: ITEMS[cur].i, field, value: v, screen, t: new Date().toISOString()});'),
        ('function noteChanged(field, el){\n  const k = key(ITEMS[cur].i);',
         'function noteChanged(field, el){\n  if (META.revealed_at && field === "n1") { el.value = (labels[key(ITEMS[cur].i)] || {}).n1 || ""; return; }\n  const k = key(ITEMS[cur].i);\n  META.events.push({item: ITEMS[cur].i, field, value: el.value, screen, t: new Date().toISOString()});'),
        ('$("tab2").addEventListener("click", () => { if (count1() === N) { screen = 2; go(0); } });',
         '$("tab2").addEventListener("click", () => {\n  if (count1() !== N) return;\n'
         '  if (!META.revealed_at) {\n    if (!confirm("Opening Screen 2 shows the reader answers and LOCKS all Screen 1 labels for good. Continue?")) return;\n'
         '    META.revealed_at = new Date().toISOString(); saveLocal();\n  }\n  screen = 2; go(0);\n});'),
    ]
    for a, b in rep:
        assert a in html, a[:60]
        html = html.replace(a, b, 1)
    # export: one JSON file (labels + meta + event log), plain browser download; no artifact runtime needed
    a = html.index('$("dl").addEventListener("click", async () => {')
    b = html.index('loadLocal();\nrender();')
    html = html[:a] + '''function exportJSON(){
  return JSON.stringify({page: "second_annotator_v06", exported_at: new Date().toISOString(), labels, meta: META}, null, 1);
}
$("dl").addEventListener("click", () => {
  const blob = new Blob([exportJSON()], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "second_annotator_labels.json"; document.body.appendChild(a); a.click(); a.remove();
  $("footMsg").textContent = "Saved second_annotator_labels.json in your Downloads folder. Send that file to the author.";
});
''' + html[b:]
    # no database: drop the artifact-database block at the end
    a = html.index('(async () => {\n  try {\n    db = window.claude')
    b = html.index('</script>', a)
    html = html[:a] + '$("status").textContent = "Labels are kept in this browser. When finished, press Download (JSON) and send the file.";\n' + html[b:]
    html = html.replace('>Download labels (CSV)<', '>Download (JSON)<')
    html = html.replace('Copy everything in the box below and paste it into the chat with Claude.',
                        'Backup only: if the download does not work, copy everything below and send it to the author.')
    html = re.sub(r"<title>.*?</title>", "<title>Passage audit (second annotator)</title>", html, count=1, flags=re.S)
    assert "claude.use" not in html
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "second_annotator_page.html").write_text(html)
    print("wrote", OUT / "second_annotator_page.html")


if __name__ == "__main__":
    main()

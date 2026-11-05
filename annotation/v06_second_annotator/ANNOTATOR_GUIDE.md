# Second annotator: passage audit (about 2–3 hours)

Thank you for helping. You will label 100 questions from a question-answering study. Your labels are compared with a first
annotator's labels to measure agreement, so **work on your own**.

## Rules
- Do not discuss the items with the first annotator or anyone on the project until you have sent your file.
- Do not look at the paper, its tables or any earlier labels before you finish.
- Use the instructions on the page; when unsure, choose "unsure" rather than guessing.
- You may look facts up on the web for question C (Screen 2), not for Screen 1.

## Steps
1. Save `second_annotator_page.html` on your computer and open it in Chrome, Edge or Firefox (double-click). Use the same
   browser on the same computer until you finish; your labels are stored in that browser.
2. **Screen 1 (all 100 items).** For each question, read the reference answers and the five passages.
   - A: Does any passage contain a correct answer? (another correct wording counts)
   - If yes: which passage (the first one), and B: is that passage about the question's subject (not a coincidence)?
   The search box only highlights words you type.
3. **Screen 2** unlocks when all 100 items have Screen 1 labels. When you open it, the page asks for confirmation and then
   **locks Screen 1 for good**. Check Screen 1 before you continue.
   - C: Is the reader's answer factually correct? D (only if C is yes and EM is 0): is the difference only an alias or format?
4. Press **Download (JSON)**. Send the file `second_annotator_labels.json` (from your Downloads folder) to the author.
   If the download does not work, press "Get my labels", copy the text and send it instead.

## Record (2026-11-05)
The second annotator's file (`second_annotator_labels.json`) has all 100 Screen 1 labels. Screen 2 was never opened
(`revealed_at` = null). A CSS rule on the page (`.panel{display:grid}`) overrode the `hidden` attribute, so the Screen 2
questions were visible on Screen 1 without the reader's answer; the C and D labels in the file were made without the answer
and are not used. Agreement on Screen 1: `manuscript_ipm/revision_v04/scripts/audit_agreement_v06.py`.

## Reader-answer labels (2026-11-05)
Because the Screen 2 labels could not be used, the second annotator labels the reader answers again on a separate page,
`answer_labels_page.html` (built by `manuscript_ipm/revision_v04/scripts/make_audit_page_c.py`, committed before any label).
Same 100 items, same order, same C and D questions as the original Screen 2; no labels of the original annotator are shown.
The second annotator has already seen the study's aims (co-author), which the paper states. Output: `answer_labels.json`.

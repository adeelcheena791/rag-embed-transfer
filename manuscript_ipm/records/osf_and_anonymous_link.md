# What the author does by hand (free; no API keys)

## 1. Public time-stamped registration of Phase 5 (OSF) — before the laptop runs start
1. Create a free account at https://osf.io (university or personal email).
2. Create a project, e.g. "Retrieval-to-answer transfer: design documents".
3. Upload `design/addendum_v0.6.md` (and, for completeness, all earlier addenda in `design/`). Earlier addenda receive
   today's date on OSF; only v0.6 is registered before its data exist, and the paper will say so.
4. Registrations → New registration → "OSF Preregistration" or "Open-Ended Registration"; attach the uploaded files; choose an
   **embargo** (e.g. 12 months) so it stays private until publication.
5. In the project: Settings → View-only links → create a link with **"Anonymize"** ticked. Send that link to the author
   (Claude) for the anonymised manuscript; the named DOI goes on the title page later.

## 2. Anonymous code link for reviewers (anonymous.4open.science)
1. Open https://anonymous.4open.science and sign in with GitHub.
2. Anonymize a repository: `adeelcheena791/rag-embed-transfer`, branch `v03`.
3. Terms to remove: `adeelcheena791`, `Muhammad Adeel`, `Adeel`, `adeelcheena791@gmail.com`, `muhammadadeel167`, `zzu`,
   `Zhengzhou`.
4. Set an expiry after the expected review period. Send the generated link; it goes into the Data availability statement.

## Status (2026-11-02)
- Anonymous mirror: https://anonymous.4open.science/r/rag-embed-transfer-78F8/ (branch `review`, rebuilt from v03 by `tools/make_review_branch.sh`; checked: title page, cover letters and submission files absent; names redacted in text).
- OSF registration of addendum v0.6: registered 3 November 2026 (OSF id 62sm9, embargo until 2 December 2027); addendum_v0.6.md attached (author confirmed). Committed to git on 2 November 2026 (a981608). Phase 5 runs had not started at registration. Anonymous view-only link: https://osf.io/62sm9/overview?view_only=acdbdc38306343b29f0733a39121b351 (checked via the OSF API: meta.anonymous = true, no contributor names; date_registered 2026-11-03T00:01:02Z UTC; attached addendum_v0.6.md sha256 f74cd001b904e2de7c971c3b83372ace0cd4d339e3c22f167fbe926ebd754369, identical to the file committed in a981608).

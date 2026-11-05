#!/usr/bin/env bash
# Rebuild branch `review`: a snapshot of v03 for the anonymous reviewer mirror, without title pages, submission
# packages, cover letters, binary documents that the mirror cannot anonymise, and notes about earlier venues.
#   bash tools/make_review_branch.sh && git push -f origin review
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
TMP=$(mktemp -d)
git worktree add --detach "$TMP" v03 >/dev/null
cd "$TMP"
git rm -r -q --ignore-unmatch \
  manuscript_ipm/submission_ipm handoff_for_fresh_chat.md \
  manuscript_ipm/records/venue.md manuscript_ipm/records/venue_eswa.md manuscript_ipm/records/open-issues.md \
  manuscript_ipm/records/osf_and_anonymous_link.md manuscript_ipm/revision_v04/ipm_presubmission_audit_v07.md \
  experiments/v05_reader_scaling/kit/FRIEND_SETUP.md tools/make_review_branch.sh
git ls-files | grep -E '(^|/)(title_page|revised_title_page|eswa_title_page|response_to_reviews|revision_report_v1_1)\.' | xargs -r git rm -q
git ls-files | grep -E '\.(docx|xlsx|zip|pdf|png|jpg)$' | grep -vE '^(paper_figures|manuscript_ipm/revision_v0[47]/latex/figs)/' | xargs -r git rm -q
TREE=$(git write-tree)
C=$(git -c user.name="anonymous" -c user.email="anonymous@example.org" commit-tree "$TREE" -m "Reviewer snapshot of v03")
cd - >/dev/null
git branch -f review "$C"
git worktree remove --force "$TMP"
echo "review -> $C (snapshot of $(git rev-parse --short v03))"

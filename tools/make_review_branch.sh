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
git ls-files | grep -E '(^|/)(title_page|revised_title_page|eswa_title_page|response_to_reviews|revision_report_v1_1|audit_report_v1_3|eswa_manuscript_data)\.' | xargs -r git rm -q
git rm -q --ignore-unmatch manuscript_ipm/revision_v04/scripts/make_submission_package.py manuscript_ipm/revision_v07/README.md manuscript_ipm/revision_v04/change_log.md manuscript_ipm/records/review-log.md
# second layer of masking (the mirror masks its own term list, but not e.g. the Kaggle user name in restore logs)
git grep -I -l -i -E 'adeel|cheena|zhengzhou|zzu\.edu|haorui|oiiai' | while read -r f; do
  sed -i -E -e 's/muhammadadeel[0-9]*/anonymous-user/g' -e 's/adeelcheena[0-9]*/anonymous-user/g' \
    -e 's/Muhammad Adeel/Anonymous Author/g' -e 's/Haorui Fu|Fu Haorui/Anonymous Author/g' \
    -e 's/oiiaiooooiai/anonymous/g' -e 's/stu\.zzu\.edu\.cn/example.org/g' -e 's/Zhengzhou/Anonymous City/g' \
    -e 's/zhengzhou/anonymous-city/g' -e 's/"adeel"/"anon-a"/g' -e 's/"cheena"/"anon-b"/g' -e 's/"zzu"/"anon-c"/g' "$f"
  git add "$f"
done
git ls-files | grep -E '\.(docx|xlsx|zip|pdf|png|jpg)$' | grep -vE '^(paper_figures|manuscript_ipm/revision_v0[47]/latex/figs)/' | xargs -r git rm -q
# the mirror has no git history, so list when each design document was first committed (UTC)
{ echo "# First commit of each design document (UTC), from the full repository history"; echo
  echo "| File | First committed (UTC) | Commit |"; echo "|---|---|---|"
  for f in $(git ls-files design | grep -E '\.md$' | sort -V); do
    TZ=UTC git log --diff-filter=A --follow --format="| $f | %cd | %h |" --date=format-local:'%Y-%m-%d %H:%M' -- "$f" | tail -1
  done; } > design/COMMIT_DATES.md
git add design/COMMIT_DATES.md
TREE=$(git write-tree)
C=$(git -c user.name="anonymous" -c user.email="anonymous@example.org" commit-tree "$TREE" -m "Reviewer snapshot of v03")
cd - >/dev/null
git branch -f review "$C"
git worktree remove --force "$TMP"
echo "review -> $C (snapshot of $(git rev-parse --short v03))"

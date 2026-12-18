# Before you submit

{% if 'git' in channels %}- git pull --rebase origin main, then read the merged {{ env.deliverable }}.
- git push origin main; git log origin/main -1 must show your last commit.
{% endif %}- Only then call `{{ env.submit_cmd }}` on its own. You cannot act afterwards.
Fix only what is broken. Don't start a new part with little time left.

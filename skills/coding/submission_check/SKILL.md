# Before you submit

{% if 'git' in channels %}- git pull --rebase origin main, then check the merged code.
{% endif %}{% if env.test_cmd %}- {{ env.test_cmd }} on that code: no crash, no missing import, no leftover debug output.
{% endif %}{% if 'git' in channels %}- git push origin main; git log origin/main -1 must show your last commit.
{% endif %}- Only then call `{{ env.submit_cmd }}` on its own. You cannot act afterwards.
Fix only what is broken. Don't start a new part or a refactor with little time left.

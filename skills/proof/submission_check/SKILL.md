# Before you submit

{% if 'git' in channels %}- git pull --rebase origin main, then check the merged files.
{% endif %}- `lake build` on that code: every module must build. A file with an error makes every file importing it fail;
  put `sorry` back in any proof that does not compile.
{% if 'git' in channels %}- git push origin main; git log origin/main -1 must show your last commit.
{% endif %}- Only then call `{{ env.submit_cmd }}` on its own. You cannot act afterwards.
Fix only what is broken. Don't start a new theorem with little time left.

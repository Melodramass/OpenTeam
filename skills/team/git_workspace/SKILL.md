# Git: your clone and origin/main

You work in your own clone{% if team_size > 1 %}{% if env.get('peer_status') %}; the environment mirrors it, uncommitted edits included, to origin/wip/{{ agent_id }} after every command (never push there yourself); only main is merged and graded{% else %}; teammates cannot see your files until you push{% endif %}{% endif %}.
{% if env.deliverable %}Only origin/main counts at the end, so push early and often.
{% elif team_size > 1 %}Only what is on origin/main reaches teammates, so push what they can use.
{% else %}Commit notes worth keeping: they outlast your context.
{% endif %}  git pull --rebase origin main                       before starting a piece of work and before every push
  git add -A && git commit -m "short subject"         small commits, one topic each
  git push origin main                                 as soon as a piece is confirmed to work
{% if team_size > 1 %}You work as a team and teammates see only origin/main: push each piece once you have checked that it
works{% if env.reference_cmd %} (against {{ env.reference_cmd }}{% if env.test_cmd %}, and {{ env.test_cmd }} passes everything it passed before{% endif %}){% endif %}.
Teammates can build on it only once it is there: do not keep finished pieces in your clone until the end.
{% elif env.test_cmd %}Run {{ env.test_cmd }} before pushing; push when it passes everything it passed before.
{% endif %}If the push is rejected, someone pushed first: git pull --rebase origin main, then push again. If you are told your push did
not reach origin/main, it was rejected even if the output looked fine.
On a rebase conflict: open the file, keep both sides' intended changes, remove the <<<<<<< ======= >>>>>>>
markers, then git add <file> && git rebase --continue. Never force-push (the server refuses it).
{% if team_size > 1 %}Edit teammates' files only for a small fix; for anything bigger, tell the holder first.
{% endif %}{% if team_size > 1 and env.get('peer_status') %}Teammates' unpushed work (the environment mirrors every clone, uncommitted edits too):
  git fetch -q origin && git log --oneline origin/main..origin/wip/agent_2      their commits not on main
  git diff --stat origin/main...origin/wip/agent_2                              the files they change
Never resolve a conflict by copying your whole files over a teammate's: keep both sides' changes.
{% endif %}{% if env.layout_hint %}Layout that keeps edits apart: {{ env.layout_hint }}.
{% endif %}

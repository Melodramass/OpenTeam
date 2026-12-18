{%- set q = "'" if env.kind == "document" else '"' -%}
# Board: who does what

  board list                       open keys: who holds what
  board claim KEY {{ q }}PLAN{{ q }}           before you start; refused if a teammate holds KEY
  board claim KEY {{ q }}PLAN{{ q }} --files A,B   also name the files you will change; teammates on them are told
{% if env.get('queue') %}  board add KEY {{ q }}WHAT{{ q }}             add a piece of work anyone can claim (it stays open)
{% endif %}  board done KEY {{ q }}NOTE{{ q }}            when the work is pushed (say where)
  board release KEY                when you stop or hand it over
A claim tells teammates what you will deliver, so they build something else.
- Claim the part you will deliver next, not the whole task: "everything" is not a claim{% if team_size > 1 %} in a team of {{ team_size }}{% endif %}.
- Hold one claim at a time{% if env.get('queue') %} (the board refuses a second){% endif %}. Claim the next piece when you start it, not in advance.
- Read `board list` first. If a teammate's claim already covers what you meant to do, do not claim it
  again under another name: take an uncovered part{% if 'message' in channels %}, or message them to split it{% endif %}.
- When a claim is reported to overlap a teammate's, decide now: release yours, or agree a split{% if 'message' in channels %} by message{% endif %}.
- Close what you finish (`board done`) and release what you drop, so the board shows what is still open.
KEY names one piece of work, lowercase (for example a component, a question, a step). A refused claim
means a teammate holds that key: choose other open work instead of waiting. The board is also readable
as /workspace/.team/board.md.{% if env.kind == "document" %}
Text in single quotes keeps $ amounts intact (in double quotes bash turns $425M into 25M). An apostrophe
(Kestrel's) ends single quotes: write it as '\'' or pass the text through a quoted heredoc:
  board done KEY "$(cat <<'EOF'
  Kestrel's $425M milestone: section 3 is on main
  EOF
  )"
{%- endif %}

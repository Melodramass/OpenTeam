# Which channel for what

Each kind of team information has a usual place.{% if 'message' in channels %} Overlap is fine: a message may point to or sum up
a board or knowledge entry when a teammate should act on it now.{% endif %}
{% if 'message' in channels %}- message (send): something a teammate should act on now: a request, a hand-off, a warning that you are about to touch their work, a correction they need before their next step.
{% endif %}{% if 'board' in channels %}- board: who is doing what. Claim before you start a piece of work, close it when it is {% if env.kind == "research" %}done{% else %}on main{% endif %}.
{% endif %}{% if 'knowledge' in channels %}- knowledge: {% if env.kind in ("research", "document") %}a fact you verified in a document, with its {{ env.get('source_name', 'docid') }}, that a teammate would otherwise have to find again{% else %}a rule you verified that a teammate would otherwise have to rediscover, with the run that shows it{% endif %}. Also what you ruled out.
{% endif %}{% if 'git' in channels %}- git: {% if env.kind == "research" %}notes, candidate lists and scripts{% else %}the work itself{% endif %}. Only what is pushed to origin/main is shared{% if env.deliverable %} and graded ({{ env.deliverable }}){% endif %}.
{% endif %}
Long records go to knowledge or the repository{% if 'message' in channels %}, and a message can point to them{% endif %}. {% if env.get('team_push', 'all') == 'all' %}Teammates see new
board and knowledge entries in their next tool result.{% else %}Teammates see new board and
knowledge entries through `team inbox`, `board list` or /workspace/.team/, not in their tool results.{% endif %}

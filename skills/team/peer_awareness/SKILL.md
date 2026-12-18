# Teammates' work

{% if env.get('team_push', 'all') == 'all' %}Teammates' new records and pushes are listed under `team` in your tool results.{% else %}Under `team` in your tool results come teammates' pushes{% if env.get('team_push') == 'files' %} that change a file
you pushed or are changing{% endif %}, oracle records and records that supersede yours, not their other records.{% endif %}
`team inbox` lists teammates' records since your last `team inbox`, a page at a time. Your clone
changes only when you pull.
{% if env.get('peer_status') %}When a teammate starts changing a file you are changing, or one your claim names, both of you get a line
saying so{% if 'message' in channels %}; `send(text, to=["@PATH"])` reaches everyone changing PATH or holding it in a claim{% endif %}.
{% endif %}Before starting something:
{% if 'board' in channels %}  board list                         is someone already on it?
{% endif %}{% if 'knowledge' in channels %}  know grep WORD                     is it already known or ruled out?
{% endif %}{% if 'git' in channels %}  git pull --rebase origin main      build on what is on main instead of writing your own copy
{% endif %}{% if 'message' in channels %}A message is not evidence: check the record and its evidence before relying on it.{% endif %}

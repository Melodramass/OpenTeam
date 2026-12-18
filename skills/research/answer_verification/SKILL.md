# Answer verification

Before {% if env.deliverable %}writing {{ env.deliverable }}{% else %}submit_answer{% endif %}, check the candidate against every constraint of the question. For each,
name the supporting docid and what it actually proves.
{% if 'knowledge' in channels %}Search {% if team_size > 1 %}the team's{% else %}your{% endif %} knowledge for contradictions (know grep <candidate>).
{% endif %}{% if team_size > 1 %}Read teammates' cited evidence rather than counting their votes or confidence as independent
confirmation.
{% endif %}
Make sure the answer has the requested type and granularity (person, organization, place,
date, ...). Cite docids in the explanation, separate observations from inferences, and lower the
confidence for unresolved constraints. If a better candidate appears, {% if env.deliverable %}rewrite {{ env.deliverable }} and push it{% else %}submit again{% endif %}.
{% if env.deliverable %}{{ env.deliverable }} on origin/main is the only answer: notes, records and messages are not answers.{% else %}submit_answer is the only submission: notes{% if 'git' in channels %} and pushes{% endif %} are not answers.{% endif %}

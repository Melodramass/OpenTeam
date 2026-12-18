# Diverse exploration

Split the question into constraints C1, C2, ... in order of appearance. Start with a
discriminative constraint, then check candidates against the others. A search approach is an
entry constraint AND a method: rare-detail search, enumerating a category and filtering it, or
working backwards from the answer type.
{% if team_size > 1 %}
You are slot {{ slot }} of {{ team_size }}. Initially use C{{ slot }}, wrapping around when there
are fewer constraints. If slots share a constraint, choose different methods.
{%- if 'board' in channels %} Claim your approach (board claim c{{ slot }} "method ...") and look at
teammates' claims (board list); a refused claim means a teammate has it, so take another.{% endif %}
Do useful independent research instead of waiting for everyone to agree on a plan.

Do not converge merely because a teammate is confident. Adopt a candidate only after reading
stronger cited evidence, and keep a distinct job: check an uncovered constraint or try to
disconfirm the candidate.
{% endif %}
After three searches without a new candidate or checked constraint, switch entry constraint or
method. A failed search is a dead end for that query, not proof that a candidate is false.

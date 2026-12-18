{%- set q = "'" if env.kind == "document" else '"' -%}
{% if env.kind in ("research", "document") %}# Knowledge: verified facts

  know fact KEY {{ q }}FACT{{ q }} --evidence {{ q }}[{{ env.get('source_id', 'DOCID') }}] SUPPORTING WORDS{{ q }}   a fact a document you retrieved states
  know fail KEY {{ q }}WHAT IS RULED OUT{{ q }} --evidence {{ q }}...{{ q }}          a candidate or reading a document contradicts
{% else %}# Knowledge: verified rules

  know fact KEY "RULE" --evidence "COMMAND -> OUTPUT"     a rule a run of yours showed
  know fail KEY "WHAT IS RULED OUT" --evidence "..."      a hypothesis a run disproved
{% endif %}  know grep WORD / know list / know show ID
{% if not env.get('private_records') %}  grep -ri WORD /workspace/.team/                          the same records as files
{% endif %}{% if env.kind in ("research", "document") %}A FACT needs a document you retrieved; put its {{ env.get('source_name', 'docid') }} and the words that state the fact in
{% else %}A FACT needs a run you saw; put the command and the part of its output that proves the rule in
{% endif %}--evidence. {% if env.kind == "document" %}Quote the text in single quotes so $ amounts survive (in double quotes bash turns $425M
into 25M). An apostrophe (Kestrel's) ends single quotes: write it as '\'' or pass the text through a
quoted heredoc, as in know fact KEY "$(cat <<'EOF' ... EOF)" with the text and EOF on their own lines.
{% endif %}A guess is not knowledge: {% if env.kind in ("research", "document") %}find a source first{% else %}test it first{% endif %}.
Before investigating a question, grep for it: a recorded FACT is already paid for.
{% if team_size > 1 and not env.get('private_records') %}Writing under a KEY a teammate already used shows you their records instead of recording yours.
If theirs already says what you found, it is recorded. Otherwise use --supersedes ID when theirs is wrong
(its author is told), or another KEY when it is a different fact.
After a write, read the related records listed with it: if one disagrees with yours, settle it now.
{% else %}To correct one of your records, write the new one with --supersedes ID.
{% endif %}Record a FACT right after you confirm it, especially {% if env.kind == "research" %}facts that settle more than one constraint{% elif env.kind == "document" %}facts that several parts of the work need{% else %}rules that many parts share{% endif %}.

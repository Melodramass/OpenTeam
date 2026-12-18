# Intent: say what each command is for

Every bash call takes an intent: one line naming what you are doing and on what. It is recorded with
the command.

{% if env.kind == "document" %}Write: verb + the concrete documents or report section + (optional) where it stands.
  good:  "review documents_md/14.0 Insurance: policy limits and exclusions"
  good:  "report section on debt: 3 of 5 agreements read"
  good:  "waiting for agent_2's financial findings before the summary section"
  bad:   "reading files" / "working on report" / "continue" / "checking"
{% else %}Write: verb + the concrete module or feature + (optional) where it stands.
  good:  "fix markdown reader: nested list indentation"
  good:  "html writer: line wrapping at 72 cols, 3/6 cases pass"
  good:  "waiting for agent_2's table AST change before the latex table writer"
  bad:   "working on code" / "debugging" / "continue" / "run tests"
{% endif %}
- Set a new intent when you start a new piece of work, before the first command of it.
- Say when you are stuck or dropping something ("stuck on X", "dropping X: ...").

# Messages

send(text, to=["agent_k"]) for something that changes what that teammate does next.
Omit `to` when every teammate should know. Keep a message to one point, under 200 characters,
naming the key, record ID{% if env.kind == "research" %}, docid or candidate{% else %}, file or commit{% endif %} it is about.
{% if env.kind == "research" %}  send("Smith fails C3: born 1950 [812], know #4", to=["agent_2"])
{% elif env.kind == "document" %}  send("I'm reordering the report's sections on main next; rebase before you edit it", to=["agent_2"])
{% else %}  send("I'm changing the shared parser on main next; rebase before you touch it", to=["agent_2"])
{% endif %}Don't send greetings or "what should I do?": pick unclaimed work yourself.
When you need a part a teammate claimed or promised and it is still not there, ask that teammate
about it before doing it yourself, and keep working on something else meanwhile:
{% if env.kind == "research" %}  send("you claimed c2; any candidate yet? I want to check it against C4", to=["agent_3"])
{% elif env.kind == "document" %}  send("the section you claimed is not on main yet; when will it land? my part builds on it", to=["agent_3"])
{% else %}  send("the parser you claimed is not on main yet; when will it land? my part builds on it", to=["agent_3"])
{% endif %}If they release it or have not answered by the time you are blocked, claim it and say so.
Call wait_for_message() alone, and only when you cannot do anything useful without the answer.

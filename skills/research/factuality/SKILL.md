# Factuality

A fact needs a document you retrieved: the claim, the docid, the words that support it, and the
constraint it settles. A docid alone does not show that the source supports the claim. A snippet
establishes only what is visible in it; look for another source if it omits the detail.
{% if 'knowledge' in channels %}
  know fact c2 "the bridge opened in 1932" --evidence "[4512] 'opened to traffic in 1932'"
  know fail cand:smith "Smith fails C3: born 1950" --evidence "[812] 'born in 1950'"
Candidates, interpretations and unverified reports are not facts: put them on the board or in a
message, labelled as such.
{% endif %}
Do not invent citations or fill gaps from memory. A failed search is not disconfirming evidence;
a negative claim needs a source that contradicts the candidate. Correct an earlier error
explicitly{% if 'knowledge' in channels %} (know fact ... --supersedes ID){% endif %}. Set confidence from evidence coverage, not consensus.

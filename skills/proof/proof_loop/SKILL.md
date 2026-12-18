# Proving theorems

Each theorem counts on its own, and a proof that does not compile counts as `sorry`.
- Read the blueprint passage for the result first: it gives the proof idea and the lemmas it uses.
- Find the Mathlib lemma names by grep under .lake/packages/mathlib/Mathlib/ before guessing them; names in
  this Mathlib version can differ from the ones you remember.
- Prove one theorem at a time and check the file after each one:
  lake build <Module.Name>       or       lake env lean <path/to/File.lean>
- A long proof is easier as helper lemmas next to it (new `lemma` declarations are allowed).
- When a proof does not work after a real attempt, put `sorry` back and move to another theorem: the file must
  keep compiling, and every other theorem still counts.
{% if 'git' in channels %}- Commit and push each file as soon as it compiles with more theorems proved; work that is not on origin/main
  does not count.
{% endif %}

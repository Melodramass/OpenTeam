"""Tests for leanproj.source: chunking, stripping proofs and rebuilding a submission onto its skeleton."""
from leanproj.source import chunks, option_violation, rebuild, strip, text_violation

SRC = '''/-
Copyright (c) 2024. All rights reserved.
-/
import Mathlib.Data.Nat.Basic

/-! # Module doc
with a line at column 0 -/

namespace Foo

/-- The double. -/
def double (n : ℕ) : ℕ := 2 * n

@[simp]
lemma double_zero : double 0 = 0 := by
  simp [double]

theorem double_add (a b : ℕ) :
    double (a + b) = double a + double b := by
  unfold double
  ring

-- a comment before a lemma whose proof sits at column 0
lemma double_one : double 1 = 2 := by
rfl

end Foo
'''


def test_chunks_concatenate_back():
    assert "".join(c.text for c in chunks(src=SRC)) == SRC


def test_strip_finds_every_lemma_and_keeps_definitions():
    skeleton, decls = strip(src=SRC)
    assert [d.name for d in decls] == ["double_zero", "double_add", "double_one"]
    assert [d.qualified_name for d in decls] == ["Foo.double_zero", "Foo.double_add", "Foo.double_one"]
    assert "def double (n : ℕ) : ℕ := 2 * n" in skeleton
    assert skeleton.count("sorry") == 3
    assert "ring" not in skeleton and "rfl" not in skeleton
    assert "@[simp]\nlemma double_zero : double 0 = 0 := by\n  sorry\n" in skeleton


def test_rebuild_of_the_original_is_the_original():
    skeleton, decls = strip(src=SRC)
    r = rebuild(skeleton_src=skeleton, submitted_src=SRC)
    assert r.text == SRC
    assert r.taken == len(decls)
    assert not r.dropped and not r.rejected


def test_changed_statement_and_definition_come_from_the_skeleton():
    skeleton, _ = strip(src=SRC)
    cheat = SRC.replace("def double (n : ℕ) : ℕ := 2 * n", "def double (n : ℕ) : ℕ := 0")
    cheat = cheat.replace("double (a + b) = double a + double b", "True")
    r = rebuild(skeleton_src=skeleton, submitted_src=cheat)
    assert "def double (n : ℕ) : ℕ := 2 * n" in r.text
    assert "double (a + b) = double a + double b := by\n  sorry" in r.text
    assert "True" not in r.text
    assert any(reason.startswith("changed statement") for _line, reason in r.dropped)


def test_new_lemmas_are_kept_other_new_commands_dropped():
    skeleton, _ = strip(src=SRC)
    extra = SRC.replace("end Foo", "lemma helper : double 2 = 4 := rfl\n\n"
                        "instance : Inhabited ℕ := ⟨3⟩\n\n"
                        "axiom cheat : False\n\n"
                        "@[instance] lemma bad_attr : True := trivial\n\n"
                        "end Foo")
    r = rebuild(skeleton_src=skeleton, submitted_src=extra)
    assert "lemma helper" in r.text
    assert "instance : Inhabited" not in r.text
    assert "axiom cheat" not in r.text
    assert "bad_attr" not in r.text
    assert r.inserted == 1


def test_forbidden_proofs_are_rejected():
    skeleton, _ = strip(src=SRC)
    bad = SRC.replace("  simp [double]", "  native_decide")
    r = rebuild(skeleton_src=skeleton, submitted_src=bad)
    assert r.rejected == [("double_zero", "forbidden `native_decide`")]
    assert "native_decide" not in r.text


def test_option_limits():
    assert option_violation(text="set_option maxHeartbeats 400000 in") is None
    assert option_violation(text="set_option maxHeartbeats 0 in") is not None
    assert option_violation(text="set_option maxHeartbeats 2000000 in") is not None
    assert option_violation(text="set_option push_neg.use_distrib true in") is None
    assert text_violation(text="set_option debug.skipKernelTC true in") is not None


def test_sorry_part_replaces_one_failing_proof():
    skeleton, _ = strip(src=SRC)
    r = rebuild(skeleton_src=skeleton, submitted_src=SRC)
    line = r.text.splitlines().index("  ring") + 1
    k = r.part_at(line=line)
    assert r.parts[k].role == "target"
    assert r.sorry_part(k=k)
    assert "ring" not in r.text
    assert "rfl" in r.text
    assert not r.sorry_part(k=k)


def test_open_in_before_a_lemma_is_kept_a_file_level_open_is_not():
    skeleton, _ = strip(src=SRC)
    sub = SRC.replace("theorem double_add", "open Nat in\ntheorem double_add")
    sub = sub.replace("namespace Foo\n", "namespace Foo\n\nopen Nat\n")
    r = rebuild(skeleton_src=skeleton, submitted_src=sub)
    assert "open Nat in\ntheorem double_add" in r.text
    assert "\nopen Nat\n" not in r.text
    assert r.taken == 3

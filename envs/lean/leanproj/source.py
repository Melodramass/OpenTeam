"""Lean 4 source handling for lean_project_v1: split a file into top-level chunks, strip theorem proofs to make
the skeleton, and rebuild a submitted file onto its skeleton so that only proofs and new lemmas come from the
submission.

A chunk is one top-level unit: a column-0 line outside block comments plus the indented or blank lines after it.
Doc comments, attribute lines and `set_option ... in` lines are merged into the unit they precede. A chunk is a
*declaration* when it is a `theorem`/`lemma` with a top-level `:=`; its statement is the text from the keyword
to that `:=` and its proof everything after it. Every other chunk (imports, namespaces, variables, definitions,
instances, comments) is *fixed*.
"""

import re
from dataclasses import dataclass, field
from typing import NamedTuple

DECL_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:(?:public|private|protected|nonrec|noncomputable|meta)\s+)*(theorem|lemma)\s+([^\s(\[{:⦃]+)",
    re.M,
)
PREFIX_RE = re.compile(
    r"^(?:/--|@\[[^\]]*\]\s*$|set_option\s+\S+\s+\S+\s+in\s*$|open\s+[^\n]+\s+in\s*$)"
)
OPEN_IN_RE = re.compile(r"^open\s+[^\n]+\s+in\s*$")
OPEN, CLOSE = "([{⟨⦃", ")]}⟩⦄"
# Statement-level binders whose `:=` is part of the statement, not the start of the proof.
BINDING_WORDS = ("let", "letI", "have", "haveI", "let_fun")
SORRY_PROOF = "by\n  sorry"
# Options a submission may set, up to OPTION_LIMIT (Lean's default maxHeartbeats is 200000).
LIMITED_OPTIONS = ("maxHeartbeats", "synthInstance.maxHeartbeats", "maxRecDepth")
OPTION_LIMIT = 1_000_000
# Other options may be switched on or off, except these families.
BLOCKED_OPTION_PREFIXES = ("debug.", "compiler.", "interpreter.")
SET_OPTION_RE = re.compile(r"set_option\s+(\S+)\s+(\S+)")
# Never allowed in submitted text: ways around the kernel or the statement, and code run during elaboration.
FORBIDDEN = re.compile(
    r"sorryAx|native_decide|implemented_by|\bextern\b|#eval|#exit|\brun_cmd\b|\brun_tac\b|\brun_elab\b|"
    r"\bby_elab\b|\belab\b|\belab_rules\b|\bmacro\b|\bmacro_rules\b|\bsyntax\b|\binitialize\b|skipKernelTC|"
    r"\bunsafe\b|\baxiom\b|\bopaque\b|\bdebug\.|\bLean\.Elab\b|\bLean\.Meta\b|\bimport\b"
)
# Attributes a new lemma may carry.
LEMMA_ATTRIBUTES = frozenset(
    {
        "simp",
        "measurability",
        "fun_prop",
        "gcongr",
        "mono",
        "norm_cast",
        "push_cast",
        "positivity",
        "nontriviality",
        "bound",
    }
)
# A `--` comment to the end of its line (fixed chunks are compared without them).
LINE_COMMENT_RE = re.compile(r"--[^\n]*")
# Column-0 tokens that begin a top-level command (or the doc comment, attribute or block comment before one).
COMMAND_START_RE = re.compile(
    r"^(?:/-|@\[|#[a-z_]+\b|(?:import|open|export|namespace|section|end|variable|universe|noncomputable|private|public|meta|module|"
    r"protected|nonrec|partial|unsafe|theorem|lemma|def|instance|example|abbrev|structure|class|inductive|"
    r"coinductive|mutual|attribute|set_option|notation|infix|infixl|infixr|prefix|postfix|local|scoped|macro|"
    r"macro_rules|syntax|elab|elab_rules|declare_syntax_cat|irreducible_def|alias|omit|include|unseal|seal|"
    r"initialize|builtin_initialize|run_cmd|add_decl_doc|assert_not_exists|suppress_compilation|deriving|opaque|"
    r"axiom|register_simp_attr|library_note|compile_inductive|lemma)\b)"
)
NS_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:public\s+)?(namespace|section|noncomputable\s+section|end)\b[ \t]*([^\s-]*)",
    re.M,
)


def norm(text):
    """`text` with every whitespace run collapsed to one space."""
    return " ".join(text.split())


def comment_depth_after(line, depth):
    """Block-comment nesting depth after `line`, given the depth before it; strings and line comments skipped."""
    i, n = 0, len(line)
    while i < n:
        if depth == 0 and line.startswith("--", i):
            return 0
        if depth == 0 and line[i] == '"':
            i += 1
            while i < n and line[i] != '"':
                if line[i] == "\\":
                    i += 1
                i += 1
            i += 1
            continue
        if line.startswith("/-", i):
            depth += 1
            i += 2
            continue
        if depth and line.startswith("-/", i):
            depth -= 1
            i += 2
            continue
        i += 1
    return depth


def _word_at(text, i, word):
    """Whether `word` occurs at offset `i` of `text` as a whole identifier."""
    if not text.startswith(word, i):
        return False
    before = text[i - 1] if i > 0 else " "
    after = text[i + len(word)] if i + len(word) < len(text) else " "
    return not (before.isalnum() or before in "_.'!?") and not (after.isalnum() or after in "_'!?")


class ProofStart(NamedTuple):
    """Where a declaration's proof begins: the offset of its separator and the separator (`:=` or `where`)."""

    offset: int
    separator: str


def find_assign(text):
    """Offset and separator of the proof: the first `:=` at bracket depth 0 outside comments and strings that
    does not belong to a `let`/`have` inside the statement, or a `where` at depth 0 (a proof given as a
    structure), whichever comes first. Offset -1 when there is neither."""
    depth, i, n = 0, 0, len(text)
    bindings = 0
    while i < n:
        if text.startswith("--", i):
            j = text.find("\n", i)
            if j < 0:
                return -1
            i = j
            continue
        if text.startswith("/-", i):
            nest, i = 1, i + 2
            while i < n and nest:
                if text.startswith("/-", i):
                    nest, i = nest + 1, i + 2
                elif text.startswith("-/", i):
                    nest, i = nest - 1, i + 2
                else:
                    i += 1
            continue
        c = text[i]
        if depth == 0 and any(_word_at(text, i, w) for w in BINDING_WORDS):
            bindings += 1
        if depth == 0 and _word_at(text, i, "where"):
            return ProofStart(offset=i, separator="where")
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\":
                    i += 1
                i += 1
            i += 1
            continue
        if c in OPEN:
            depth += 1
        elif c in CLOSE:
            depth -= 1
        elif depth == 0 and text.startswith(":=", i):
            if bindings == 0:
                return ProofStart(offset=i, separator=":=")
            bindings -= 1
            i += 2
            continue
        i += 1
    return ProofStart(offset=-1, separator="")


@dataclass
class Chunk:
    """One top-level unit of a Lean file. `name` is set for theorem/lemma declarations only."""

    text: str
    line: int
    namespace: str
    name: str | None = None
    prefix: str = ""
    statement: str = ""
    separator: str = ":="
    proof: str = ""

    @property
    def is_decl(self):
        return self.name is not None

    @property
    def key(self):
        """Identity used to align a submission with its skeleton: name and statement, or the whole text."""
        if self.is_decl:
            return ("decl", self.name, norm(self.statement))
        return ("fixed", norm(LINE_COMMENT_RE.sub("", self.text)))

    def with_proof(self, proof, separator, prefix):
        """This declaration with `proof` (the text after `separator`, `:=` or `where`, kept verbatim) and `prefix`
        before its keyword line. The result ends with a newline."""
        text = prefix + self.statement + separator + proof
        if not text.endswith("\n"):
            text += "\n"
        return text

    def sorried(self):
        """This declaration with its proof replaced by `by sorry`, keeping its trailing blank lines."""
        trailing = self.proof[len(self.proof.rstrip()) :]
        if "\n" not in trailing:
            trailing = "\n"
        return self.prefix + self.statement + ":= " + SORRY_PROOF + trailing

    @property
    def qualified_name(self):
        if self.name.startswith("_root_."):
            return self.name[len("_root_.") :]
        if self.namespace:
            return self.namespace + "." + self.name
        return self.name


def _unit_bounds(src):
    """(start, end) offsets of the top-level units of `src`. A unit starts at a column-0 line outside block
    comments that begins a command; other column-0 lines (tactics of a proof written at column 0, line
    comments) continue the unit before them."""
    starts, depth, off = [], 0, 0
    for line in src.splitlines(keepends=True):
        if depth == 0 and COMMAND_START_RE.match(line):
            starts.append(off)
        depth = comment_depth_after(line=line, depth=depth)
        off += len(line)
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    return [(a, b) for a, b in zip(starts, starts[1:] + [len(src)]) if a < b]


def _is_prefix_unit(text):
    """A doc comment, attribute line or `set_option ... in` line: it belongs to the unit after it."""
    if DECL_RE.match(text):
        return False
    first = text.lstrip().split("\n", 1)[0]
    return bool(PREFIX_RE.match(first))


def _prefix_only(prefix):
    """True when `prefix` holds only doc comments, attribute lines, set_option lines and blank lines."""
    depth = 0
    for line in prefix.splitlines():
        s = line.strip()
        if depth == 0 and s and not PREFIX_RE.match(s):
            return False
        depth = comment_depth_after(line=line, depth=depth)
    return depth == 0


def _track_namespaces(text, stack):
    for m in NS_RE.finditer(text):
        if m.group(1) == "namespace":
            stack.append(m.group(2))
        elif m.group(1) == "end":
            if stack:
                stack.pop()
        else:
            stack.append("")


def parse_chunk(text, line, namespace):
    """`text` as one Chunk: a declaration when it is a theorem/lemma with a top-level `:=`."""
    c = Chunk(text=text, line=line, namespace=namespace)
    m = DECL_RE.search(text)
    if m is None or not _prefix_only(text[: m.start()]):
        return c
    start = find_assign(text[m.start() :])
    if start.offset < 0:
        return c
    c.name = m.group(2)
    c.prefix = text[: m.start()]
    c.statement = text[m.start() : m.start() + start.offset]
    c.separator = start.separator
    c.proof = text[m.start() + start.offset + len(start.separator) :]
    return c


def chunks(src):
    """`src` split into chunks; their texts concatenate back to `src`."""
    merged, pending = [], None
    for a, b in _unit_bounds(src):
        start = a
        if pending is not None:
            start = pending
        if _is_prefix_unit(src[a:b]):
            pending = start
            continue
        merged.append((start, b))
        pending = None
    if pending is not None:
        merged.append((pending, len(src)))
    out, stack = [], []
    for a, b in merged:
        text = src[a:b]
        out.append(
            parse_chunk(
                text=text, line=src.count("\n", 0, a) + 1, namespace=".".join(n for n in stack if n)
            )
        )
        _track_namespaces(text=text, stack=stack)
    return out


def strip(src):
    """The skeleton of `src` (every theorem/lemma proof replaced by `by sorry`) and its declarations."""
    out, decls = [], []
    for c in chunks(src):
        if c.is_decl:
            out.append(c.sorried())
            decls.append(c)
        else:
            out.append(c.text)
    return "".join(out), decls


def option_violation(text):
    """Why a `set_option` in submitted text is not allowed, or None."""
    for m in SET_OPTION_RE.finditer(text):
        option, value = m.group(1), m.group(2)
        if option.startswith(BLOCKED_OPTION_PREFIXES):
            return f"set_option {option}"
        if option in LIMITED_OPTIONS:
            if not value.isdigit() or not 0 < int(value) <= OPTION_LIMIT:
                return f"set_option {option} {value} (allowed: 1..{OPTION_LIMIT})"
        elif value not in ("true", "false"):
            return f"set_option {option} {value} (only true/false, or a limit option)"
    return None


def text_violation(text):
    """Why submitted text cannot be used (forbidden content or option), or None."""
    m = FORBIDDEN.search(text)
    if m:
        return f"forbidden `{m.group(0)}`"
    return option_violation(text)


def _scoped_lines(prefix):
    """The lines of a submitted declaration's prefix that apply to that declaration only and may be kept:
    allowed `set_option ... in` and `open ... in` lines."""
    keep = []
    for line in prefix.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("set_option") and option_violation(text=s) is None:
            keep.append(line)
        elif OPEN_IN_RE.match(s) and FORBIDDEN.search(s) is None:
            keep.append(line)
    return "".join(keep)


def _attributes_allowed(text):
    for m in re.finditer(r"@\[([^\]]*)\]", text):
        for item in m.group(1).split(","):
            if item.strip().split(" ")[0] not in LEMMA_ATTRIBUTES:
                return False
    return True


def _is_comment(text):
    s = text.strip()
    if not s:
        return True
    if all(not line.strip() or line.strip().startswith("--") for line in s.splitlines()):
        return True
    return (
        s.startswith("/-")
        and not s.startswith("/--")
        and s.endswith("-/")
        and comment_depth_after(line=s, depth=0) == 0
    )


@dataclass
class Part:
    """One chunk of a rebuilt file: `role` is "target" (a skeleton declaration), "insert" (a new lemma from the
    submission) or "fixed"; `index` is the skeleton chunk it came from (None for new chunks)."""

    text: str
    role: str
    index: int | None


@dataclass
class Rebuilt:
    """A file rebuilt from its skeleton and a submission, and what was taken from the submission."""

    parts: list = field(default_factory=list)
    taken: int = 0
    inserted: int = 0
    restored: int = 0
    dropped: list = field(default_factory=list)
    rejected: list = field(default_factory=list)

    @property
    def text(self):
        return "".join(p.text for p in self.parts)

    def part_at(self, line):
        """Index of the part holding 1-based `line`, or None past the end."""
        first = 1
        for k, p in enumerate(self.parts):
            last = first + p.text.count("\n")
            if first <= line < last or (line == first and p.text.count("\n") == 0):
                return k
            first = last
        return None

    def sorry_part(self, k):
        """Replace the proof of part `k` with `by sorry`; False when it already had one or is not a lemma."""
        p = self.parts[k]
        c = parse_chunk(text=p.text, line=0, namespace="")
        if not c.is_decl or norm(c.proof) == norm(SORRY_PROOF):
            return False
        p.text = c.sorried()
        return True


def rebuild(skeleton_src, submitted_src):
    """The graded form of one file: the skeleton, with each target's proof and each allowed new lemma taken from
    the submission. Statements, definitions and every other line come from the skeleton."""
    skeleton, submitted = chunks(skeleton_src), chunks(submitted_src)
    skeleton_names = {c.name for c in skeleton if c.is_decl}
    positions = {}
    for i, c in enumerate(skeleton):
        positions.setdefault(c.key, []).append(i)
    out = Rebuilt()

    def restore(i):
        role = "fixed"
        if skeleton[i].is_decl:
            role = "target"
        out.parts.append(Part(text=skeleton[i].text, role=role, index=i))

    p = 0
    for a in submitted:
        q = next((i for i in positions.get(a.key, []) if i >= p), None)
        if q is not None:
            for i in range(p, q):
                restore(i)
                out.restored += 1
            s = skeleton[q]
            if not s.is_decl:
                restore(q)
            elif text_violation(a.proof):
                restore(q)
                out.rejected.append((s.name, text_violation(a.proof)))
            else:
                out.parts.append(
                    Part(
                        text=s.with_proof(
                            proof=a.proof,
                            separator=a.separator,
                            prefix=_scoped_lines(prefix=a.prefix) + s.prefix,
                        ),
                        role="target",
                        index=q,
                    )
                )
                out.taken += 1
            p = q + 1
        elif (
            a.is_decl
            and a.name not in skeleton_names
            and _attributes_allowed(a.prefix + a.statement)
            and text_violation(a.text) is None
        ):
            out.parts.append(Part(text=a.text, role="insert", index=None))
            out.inserted += 1
        elif _is_comment(a.text):
            out.parts.append(Part(text=a.text, role="fixed", index=None))
        else:
            reason = "forbidden content or attribute"
            if not a.is_decl:
                reason = "not a theorem/lemma"
            elif a.name in skeleton_names:
                reason = "changed statement, or name of an existing theorem"
            out.dropped.append((a.line, reason))
    for i in range(p, len(skeleton)):
        restore(i)
        out.restored += 1
    return out

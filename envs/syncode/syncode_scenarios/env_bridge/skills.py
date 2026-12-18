"""Optional injected procedural guidance, not hidden environment capabilities.

Coordination adapts the BrowseComp skill's claim/evidence/switch protocol to code.
Investigation and review are new treatments; none of them contains task answers.
"""


def render_skill(name, has_dir, has_chat):
    parts = []
    if name in ("coordination", "all"):
        transport = (
            "Use create_file('/claims/<area>.md', ...) to claim work atomically; if it already exists, read it and choose complementary work. "
            "Append findings to /evidence/<area>.md with probe IDs, inputs, outputs and remaining uncertainty. "
            "Use /integration.md for interfaces and unfinished integration work."
            if has_dir
            else "Use messages tagged CLAIM, EVIDENCE, BLOCKER or SWITCH. Name the area, probe IDs and concrete next step."
        )
        if not has_dir and not has_chat:
            transport = "Use the shared workspace for concise claims and evidence with probe IDs; read others' notes before duplicating work."
        parts.append(
            "COORDINATION SKILL\n"
            + transport
            + "\nChoose complementary work rather than asking everyone to solve everything. Claims are conventions, not access locks. "
            "Agree on interfaces before concurrent edits; avoid overwriting teammates. Read the evidence before adopting a conclusion. "
            "If three actions add no useful evidence or implementation progress, inspect team progress and switch to an uncovered issue. "
            "Before finishing, check that your contribution is integrated into the shared main.py entry point."
        )
        if has_dir and has_chat:
            parts.append(
                "Keep detailed evidence in the shared directory; send short alerts pointing to the file and the important finding."
            )
    if name in ("investigation", "all"):
        parts.append(
            "INVESTIGATION SKILL\nList plausible behavior hypotheses. Construct small inputs whose outputs distinguish them. "
            "Change one factor at a time when diagnosing a mismatch, then test combinations that could invalidate the inferred rule. "
            "Keep exact input/output evidence and its probe ID. Distinguish observations from guesses. "
            "Check scope before reusing a finding across sources or modes. Alternate investigation and implementation as useful; "
            "do not spend the entire budget discovering every corner before building a working program."
        )
    if name in ("review", "all"):
        parts.append(
            "REVIEW SKILL\nTurn discoveries into executable regression cases. Compare your program with the reference on "
            "boundary inputs and interactions, not just isolated happy paths. On mismatch, minimize the input and identify "
            "which assumption failed. Recheck previously passing examples after a fix. Validate the final shared main.py "
            "including stdout, stderr and exit status. A teammate's confidence is not a test result."
        )
    return "\n\n".join(parts)


# Harness skills: one per collaboration part (chat, board, file). Coding itself needs no skill.
HARNESS_SKILLS = {
    "chat": """CHAT SKILL (send / wait_for_message)
When: only for things that change what a teammate does next: you are about to edit the same file,
an interface between two parts (e.g. the output format join reads from sort), a request for help,
or a correction to something they posted. Everything else goes on the board.
How: send(text, to=["agent_3"]) for one person; omit `to` only when every teammate must know.
One message = one point, with the evidence (the command and its output). Example:
  send("I'm editing solution/sort.py; can you take join? sort output is key-sorted rows, same separator.", to=["agent_3"])
Don't: chat to say hello, restate the board, or ask "what should I do" (pick work yourself).
Call wait_for_message() alone, and only when you truly cannot continue without an answer.""",
    "board": """BOARD SKILL (board write / read / grep / unfold, from Bash)
The board is the team's shared memory. Teammates' new entries appear after your next command.
  board write FACT "cut --fields 0 is rejected: nothing on stdout, non-zero exit" --detail "<command and output>"
  board write FAIL "fmt pads columns with tabs -> disproved, it uses spaces" --detail "<command and output>"
  board write CLAIM "doing sort + top in solution/sort.py"
  board write PATCH_SUMMARY "files=solution/rows.py | idea=one parser for stdin rows, used by all commands | evidence=public tests pass"
  board write OBSERVED "<something you saw once and have not confirmed>"
Types: FACT = confirmed behaviour (run it twice), FAIL = a hypothesis you disproved (the most useful
entry: it saves others time), CLAIM = what you are working on now, PATCH_SUMMARY = finished work,
OBSERVED = seen but not confirmed. Each entry is at most 100 characters (300 for PATCH_SUMMARY);
put long evidence in --detail.
Before probing a behaviour: board grep KEYWORD (e.g. board grep error, board grep sort&tie).
Never re-derive a teammate's FACT or retry something marked FAIL; build on it.
Write a FACT the moment you confirm a behaviour that other commands may share, such as how errors are
reported or how the input is read.""",
    "file": """FILE SKILL (ws status / claim / release / put, from Bash)
Everyone edits the same workspace, so writes can overwrite each other.
  ws status                         who last wrote each file, its hash, who claimed it
  ws claim solution/sort.py         announce you are responsible for a file (before creating or rewriting it)
  ws put solution/sort.py --base 3f9a12cd < /tmp/sort.py    write only if nobody changed it since hash 3f9a12cd
  ws put solution/new.py --base new < /tmp/new.py           create a file that must not exist yet
  ws release solution/sort.py
Rules: keep one file per command (solution/sort.py, solution/join.py, ...) and let solution/tabkit only
dispatch, so people rarely touch the same file. Claim before you start a file. To change a file someone
else claimed, message them first. If `ws put` says the file changed, read the new version, merge your
change into it, and put again with the new hash. You are told when someone changes a file you claimed.""",
}


def render_harness_skills(team):
    """System-prompt text of the harness skills; solo agents get the board and file skills only."""
    names = ("chat", "board", "file") if team else ("board", "file")
    return "\n\n".join(HARNESS_SKILLS[n] for n in names)

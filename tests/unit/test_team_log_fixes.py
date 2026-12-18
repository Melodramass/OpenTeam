"""TeamLog: checkpoint replay, --files paths, options, supersede checks, visibility and views."""

import json
import socket
from pathlib import Path

from glossogen.runtime.scenario_mcp_tool import calling_agent_id
from glossogen.team_workspace.team_log import ORACLE, RULE_FACT_USAGE, TeamLog
from glossogen.team_workspace.team_socket_server import TeamSocketServer

SEATS = ["agent_1", "agent_2"]
ALL = frozenset({"message", "board", "knowledge", "git"})


class SteppedClock:
    """A clock the test sets by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make_log(clock: SteppedClock, private: bool, view_dir: Path | None) -> TeamLog:
    return TeamLog(
        private=private,
        seats=SEATS,
        channels=ALL,
        clock=clock,
        queue=False,
        push_mode="all",
        digest_chars=1500,
        view_dir=view_dir,
        fact_usage=RULE_FACT_USAGE,
    )


def test_restore_keeps_each_records_time_and_pending_notices() -> None:
    clock = SteppedClock()
    log = make_log(clock=clock, private=False, view_dir=None)
    clock.now = 10.0
    assert log.handle(agent="agent_1", tool="board", argv=["claim", "k1", "plan"]).returncode == 0
    log.notices["agent_2"].append("a pending notice")
    state = json.loads(json.dumps(log.state()))
    clock.now = 500.0
    restored = make_log(clock=clock, private=False, view_dir=None)
    restored.restore(state)
    assert restored.board["k1"].vt == 10.0
    assert restored.records[0].vt == 10.0
    assert restored.notices["agent_2"] == ["a pending notice"]


def test_files_paths_are_relative_to_the_clone() -> None:
    log = make_log(clock=SteppedClock(), private=False, view_dir=None)
    log.deliverable = "solution/"
    assert log.file_path(path="/workspace/repo/solution/cli.py") == "solution/cli.py"
    assert log.file_path(path="/workspace/solution/cli.py") == "solution/cli.py"
    assert log.file_path(path="./cli.py") == "solution/cli.py"
    log.deliverable = "red-flags-report.md"
    assert log.file_path(path="notes/a1.md") == "notes/a1.md"
    assert log.file_path(path="red-flags-report.md") == "red-flags-report.md"


def test_unknown_options_are_refused_and_text_may_start_with_dashes() -> None:
    log = make_log(clock=SteppedClock(), private=False, view_dir=None)
    typo = log.handle(agent="agent_1", tool="board", argv=["claim", "k1", "plan", "--file", "a.py"])
    assert typo.returncode == 2 and "unknown option --file" in typo.output
    wrong_command = log.handle(
        agent="agent_1", tool="board", argv=["done", "k1", "--files", "a.py"]
    )
    assert wrong_command.returncode == 2 and "takes no --files" in wrong_command.output
    equals = log.handle(agent="agent_1", tool="board", argv=["claim", "k1", "plan", "--files=a.py"])
    assert equals.returncode == 0 and log.board["k1"].files == ["a.py"]
    dashes = log.handle(
        agent="agent_2",
        tool="know",
        argv=["fact", "width", "--width 0 exits 2", "--evidence", "x -> y"],
    )
    assert dashes.returncode == 0 and log.records[-1].text == "--width 0 exits 2"


def test_superseding_a_record_under_another_key_still_shows_teammates_records_under_key() -> None:
    log = make_log(clock=SteppedClock(), private=False, view_dir=None)
    log.handle(
        agent="agent_1", tool="know", argv=["fact", "sort", "stable", "--evidence", "a -> b"]
    )
    log.handle(agent="agent_2", tool="know", argv=["fact", "misc", "other", "--evidence", "c -> d"])
    misc = str(log.records[-1].record_id)
    reply = log.handle(
        agent="agent_2",
        tool="know",
        argv=["fact", "sort", "unstable", "--evidence", "e -> f", "--supersedes", misc],
    )
    assert reply.returncode == 1 and "agent_1 FACT sort" in reply.output


def test_oracle_records_reach_agents_in_private_mode() -> None:
    log = make_log(clock=SteppedClock(), private=True, view_dir=None)
    log.oracle_fact(key="sort", text="stable", evidence="oracle")
    digest = log.digest(agent="agent_1")
    assert digest is not None and any(ORACLE in line for line in digest.lines)


def test_views_are_rendered_only_when_a_record_is_added(tmp_path: Path) -> None:
    log = make_log(clock=SteppedClock(), private=False, view_dir=tmp_path / "view")
    renders = []
    original = log.render_views

    def counting_render() -> None:
        renders.append(1)
        original()

    log.render_views = counting_render
    log.handle(agent="agent_1", tool="board", argv=["help"])
    log.handle(agent="agent_1", tool="know", argv=["help"])
    log.handle(agent="agent_1", tool="board", argv=["list"])
    assert renders == []
    log.handle(agent="agent_1", tool="board", argv=["claim", "k1", "plan"])
    assert renders == [1]


def test_socket_commands_run_with_the_authors_clock_context() -> None:
    seen = []

    def per_agent_clock() -> float:
        seen.append(calling_agent_id.get())
        return 7.0

    log = TeamLog(
        private=False,
        seats=SEATS,
        channels=ALL,
        clock=per_agent_clock,
        queue=False,
        push_mode="all",
        digest_chars=1500,
        view_dir=None,
        fact_usage=RULE_FACT_USAGE,
    )
    server = TeamSocketServer(team_log=log)
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(server.sockets["agent_2"]))
            client.sendall(
                (json.dumps({"tool": "board", "argv": ["claim", "k1", "plan"]}) + "\n").encode()
            )
            reply = json.loads(client.makefile().readline())
        assert reply["returncode"] == 0
        assert seen == ["agent_2"]
    finally:
        server.close()


def test_a_fact_without_evidence_is_refused_with_the_tasks_own_evidence_form() -> None:
    from glossogen.team_workspace.team_log import DOCUMENT_FACT_USAGE

    log = TeamLog(
        private=False,
        seats=SEATS,
        channels=ALL,
        clock=SteppedClock(),
        queue=False,
        push_mode="all",
        digest_chars=1500,
        view_dir=None,
        fact_usage=DOCUMENT_FACT_USAGE,
    )
    reply = log.handle(agent="agent_1", tool="know", argv=["fact", "q1", "the answer is 7"])
    assert reply.returncode == 2
    assert "[DOCID]" in reply.output and "COMMAND -> OUTPUT" not in reply.output


def test_know_grep_takes_grep_flags_and_regular_expressions() -> None:
    log = make_log(clock=SteppedClock(), private=False, view_dir=None)
    log.handle(
        agent="agent_1", tool="know", argv=["fact", "ballast", "Ballast rule", "--evidence", "a"]
    )
    log.handle(
        agent="agent_1", tool="know", argv=["fact", "royalty", "Royalty cap", "--evidence", "b"]
    )
    for argv in (["grep", "-i", "ballast"], ["grep", "-ri", "BALLAST"], ["grep", "ballast|royalt"]):
        assert "Ballast rule" in log.handle(agent="agent_2", tool="know", argv=argv).output, argv
    both = log.handle(agent="agent_2", tool="know", argv=["grep", "ballast|royalt"]).output
    assert "Royalty cap" in both
    unbalanced = log.handle(agent="agent_2", tool="know", argv=["grep", "cap ("]).output
    assert unbalanced == "(no matching knowledge)"


def test_team_inbox_comes_a_page_at_a_time_and_loses_nothing(monkeypatch) -> None:
    import glossogen.team_workspace.team_log as team_log

    monkeypatch.setattr(team_log, "INBOX_CHARS", 200)
    log = make_log(clock=SteppedClock(), private=False, view_dir=None)
    for i in range(12):
        text = f"fact number {i} " + "x" * 30
        log.handle(agent="agent_1", tool="know", argv=["fact", f"k{i}", text, "--evidence", "e"])
    pages = []
    while True:
        page = log.handle(agent="agent_2", tool="team", argv=["inbox"]).output
        if page == "(nothing new)":
            break
        pages.append(page)
    assert len(pages) > 1 and "more: run `team inbox` again" in pages[0]
    shown = "\n".join(pages)
    assert all(f"fact number {i} " in shown for i in range(12))


def test_the_board_file_carries_no_ages_but_board_list_does(tmp_path: Path) -> None:
    clock = SteppedClock()
    log = make_log(clock=clock, private=False, view_dir=tmp_path / "view")
    log.handle(agent="agent_1", tool="board", argv=["claim", "k1", "plan"])
    clock.now = 90.0
    assert "held" not in (tmp_path / "view" / "board.md").read_text()
    assert "(held 90 s)" in log.handle(agent="agent_2", tool="board", argv=["list"]).output


def test_private_usage_drops_the_teammate_check_and_the_inbox() -> None:
    log = make_log(clock=SteppedClock(), private=True, view_dir=None)
    assert "teammate already used" not in log.usage()
    assert "team inbox" not in log.usage()
    assert (
        "teammate already used"
        in make_log(clock=SteppedClock(), private=False, view_dir=None).usage()
    )

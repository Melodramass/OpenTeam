"""TeamLog: write rules, digests, views and checkpoints of the board and knowledge channels."""

from pathlib import Path

from glossogen.team_workspace.team_log import DOCUMENT_FACT_USAGE, RULE_FACT_USAGE, TeamLog

SEATS = ["agent_1", "agent_2", "agent_3"]
ALL = frozenset({"message", "board", "knowledge", "git"})


def make_log(view_dir: Path | None, channels: frozenset[str], seats: list[str]) -> TeamLog:
    return TeamLog(
        private=False,
        seats=seats,
        channels=channels,
        clock=lambda: 5.0,
        queue=False,
        push_mode="all",
        digest_chars=1500,
        view_dir=view_dir,
        fact_usage=RULE_FACT_USAGE,
    )


def test_claims_are_exclusive_and_only_the_holder_closes_them() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    assert (
        log.handle(agent="agent_1", tool="board", argv=["claim", "sort", "do sort"]).returncode == 0
    )
    refused = log.handle(agent="agent_2", tool="board", argv=["claim", "sort", "mine"])
    assert refused.returncode == 1
    assert "held by agent_1" in refused.output
    assert log.handle(agent="agent_2", tool="board", argv=["done", "sort"]).returncode == 1
    assert (
        log.handle(agent="agent_1", tool="board", argv=["done", "sort", "on main"]).returncode == 0
    )
    assert (
        log.handle(agent="agent_2", tool="board", argv=["claim", "sort", "again"]).returncode == 1
    )
    assert log.handle(agent="agent_1", tool="board", argv=["claim", "join", "x"]).returncode == 0
    assert log.handle(agent="agent_1", tool="board", argv=["release", "join"]).returncode == 0
    assert log.handle(agent="agent_2", tool="board", argv=["claim", "join", "y"]).returncode == 0
    assert log.summary()["refusals"] == 3


def test_identical_reclaim_adds_no_record() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    log.handle(agent="agent_1", tool="board", argv=["claim", "sort", "do sort"])
    again = log.handle(agent="agent_1", tool="board", argv=["claim", "sort", "do sort"])
    assert "already hold" in again.output
    assert len(log.records) == 1


def test_fact_needs_evidence_and_supersede_marks_the_old_record() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    assert log.handle(agent="agent_1", tool="know", argv=["fact", "ties", "stable"]).returncode == 2
    assert (
        log.handle(
            agent="agent_1", tool="know", argv=["fact", "ties", "stable", "--evidence", "a -> b"]
        ).returncode
        == 0
    )
    assert (
        log.handle(
            agent="agent_2", tool="know", argv=["fail", "ties:rev", "not reversed"]
        ).returncode
        == 0
    )
    fixed = log.handle(
        agent="agent_3",
        tool="know",
        argv=["fact", "ties", "reversed", "--evidence", "c -> d", "--supersedes", "1"],
    )
    assert fixed.returncode == 0
    assert log.superseded_by == {1: 3}
    shown = log.handle(agent="agent_2", tool="know", argv=["show", "1"]).output
    assert "[superseded by #3]" in shown
    assert (
        log.handle(
            agent="agent_2",
            tool="know",
            argv=["fact", "x", "y", "--evidence", "z", "--supersedes", "99"],
        ).returncode
        == 2
    )


def test_digest_shows_teammates_records_once_within_budget() -> None:
    log = TeamLog(
        private=False,
        seats=SEATS,
        channels=ALL,
        clock=lambda: 0.0,
        queue=False,
        push_mode="all",
        digest_chars=200,
        view_dir=None,
        fact_usage=RULE_FACT_USAGE,
    )
    for index in range(6):
        log.handle(
            agent="agent_1", tool="know", argv=["fact", f"rule{index}", "x" * 60, "--evidence", "e"]
        )
    assert log.digest(agent="agent_1") is None
    digest = log.digest(agent="agent_2")
    assert digest is not None
    assert digest.more > 0
    assert len(digest.lines) + digest.more == 6
    assert log.digest(agent="agent_2") is None
    inbox = log.handle(agent="agent_2", tool="team", argv=["inbox"]).output
    assert inbox.count("FACT") == 6


def test_relevant_mode_pushes_supersedes_of_my_records_and_leaves_the_rest_to_the_inbox() -> None:
    log = TeamLog(
        private=False,
        seats=SEATS,
        channels=ALL,
        clock=lambda: 0.0,
        queue=False,
        push_mode="relevant",
        digest_chars=1500,
        view_dir=None,
        fact_usage=RULE_FACT_USAGE,
    )
    log.handle(agent="agent_1", tool="know", argv=["fact", "a", "one", "--evidence", "e"])
    log.digest(agent="agent_1")
    log.handle(agent="agent_2", tool="board", argv=["claim", "sort", "s"])
    log.handle(
        agent="agent_2",
        tool="know",
        argv=["fact", "a", "two", "--evidence", "e", "--supersedes", "1"],
    )
    digest = log.digest(agent="agent_1")
    assert digest is not None
    assert len(digest.lines) == 1
    assert "supersedes #1" in digest.lines[0]
    assert digest.more == 0, "records the mode does not show are not counted as more"


def test_files_mode_shows_pushes_to_my_files_and_leaves_the_rest_to_the_inbox() -> None:
    log = TeamLog(
        private=False,
        seats=SEATS,
        channels=ALL,
        clock=lambda: 0.0,
        queue=False,
        push_mode="files",
        digest_chars=1500,
        view_dir=None,
        fact_usage=RULE_FACT_USAGE,
    )
    wip = {"agent_1": ["solution/join.py"], "agent_2": [], "agent_3": []}
    log.wip_files = lambda agent: wip[agent]
    log.git_push(author="agent_1", commit="a1", subject="sort", files=["solution/sort.py"])
    log.handle(agent="agent_1", tool="know", argv=["fact", "a", "one", "--evidence", "e"])
    log.digest(agent="agent_1")
    log.handle(agent="agent_1", tool="board", argv=["claim", "sort:ties", "ties"])
    log.git_push(author="agent_1", commit="a2", subject="ties", files=["solution/util.py"])
    log.git_push(author="agent_2", commit="b1", subject="sort fix", files=["solution/sort.py"])
    log.git_push(
        author="agent_3", commit="c1", subject="join", files=["solution/join.py", "solution/x.py"]
    )
    log.git_push(author="agent_3", commit="c2", subject="csv", files=["solution/csv.py"])
    log.handle(agent="agent_2", tool="know", argv=["fact", "b", "two", "--evidence", "e"])
    log.handle(
        agent="agent_2",
        tool="know",
        argv=["fact", "a", "three", "--evidence", "e", "--supersedes", "2"],
    )
    log.oracle_fact(key="global", text="rule", evidence="runs")
    digest = log.digest(agent="agent_1")
    assert digest is not None
    assert "still hold sort:ties" in digest.lines[0], "notices come first"
    shown = digest.lines[1:]
    assert [line.split()[0] for line in shown] == ["#5", "#6", "#9", "#10"]
    assert "b1 sort fix" in shown[0], "a file agent_1 pushed before"
    assert "c1 join" in shown[1], "a file in agent_1's wip"
    assert "supersedes #2" in shown[2] and "oracle FACT" in shown[3]
    assert (
        digest.more == 0
    ), "agent_3's csv push and agent_2's unrelated fact stay in the inbox, uncounted"


def test_the_still_hold_notice_comes_once_per_claim() -> None:
    log = TeamLog(
        private=False,
        seats=SEATS,
        channels=ALL,
        clock=lambda: 0.0,
        queue=True,
        push_mode="files",
        digest_chars=1500,
        view_dir=None,
        fact_usage=RULE_FACT_USAGE,
    )
    log.handle(agent="agent_1", tool="board", argv=["claim", "sort", "s"])
    log.git_push(author="agent_1", commit="a1", subject="sort", files=["solution/sort.py"])
    first = log.digest(agent="agent_1")
    assert first is not None and "still hold sort" in first.lines[0]
    log.git_push(author="agent_1", commit="a2", subject="sort more", files=["solution/sort.py"])
    assert log.digest(agent="agent_1") is None
    log.handle(agent="agent_1", tool="board", argv=["done", "sort", "on main"])
    log.handle(agent="agent_1", tool="board", argv=["claim", "join", "j"])
    log.git_push(author="agent_1", commit="a3", subject="join", files=["solution/join.py"])
    again = log.digest(agent="agent_1")
    assert again is not None and "still hold join" in again.lines[0]


def test_records_without_files_restore() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    log.git_push(author="agent_1", commit="abc", subject="sort", files=["solution/sort.py"])
    state = log.state()
    copy = make_log(view_dir=None, channels=ALL, seats=SEATS)
    copy.restore(dict(state, records=[r.model_dump(exclude={"files"}) for r in log.records]))
    assert copy.records[0].files == []


def test_disabled_channels_offer_no_command_and_no_view(tmp_path: Path) -> None:
    log = make_log(view_dir=tmp_path, channels=frozenset({"knowledge", "git"}), seats=["agent_1"])
    assert log.commands() == ("know",)
    assert log.handle(agent="agent_1", tool="board", argv=["claim", "x", "y"]).returncode == 127
    assert "board" not in log.usage()
    assert not (tmp_path / "board.md").exists()
    log.handle(agent="agent_1", tool="know", argv=["fact", "a", "b", "--evidence", "c"])
    assert "#1 agent_1 FACT a: b" in (tmp_path / "knowledge.md").read_text()


def test_views_follow_writes_and_oracle_records(tmp_path: Path) -> None:
    log = make_log(view_dir=tmp_path, channels=ALL, seats=SEATS)
    log.oracle_claim(key="sort", holder="agent_2", text="implement sort")
    log.oracle_fact(key="global.comments", text="# lines are skipped", evidence="pooled runs")
    board = (tmp_path / "board.md").read_text()
    assert "sort  CLAIMED  agent_2" in board
    assert "oracle FACT global.comments" in (tmp_path / "knowledge" / "oracle.md").read_text()
    assert log.handle(agent="agent_2", tool="board", argv=["done", "sort", "ok"]).returncode == 0


def test_state_round_trips() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    log.handle(agent="agent_1", tool="board", argv=["claim", "sort", "s"])
    log.git_push(author="agent_2", commit="abc", subject="csv", files=["solution/csv.py"])
    log.handle(agent="agent_2", tool="know", argv=["fact", "a", "b", "--evidence", "c"])
    log.digest(agent="agent_3")
    copy = make_log(view_dir=None, channels=ALL, seats=SEATS)
    copy.restore(log.state())
    assert copy.records == log.records
    assert copy.board == log.board
    assert copy.digest(agent="agent_3") is None
    assert copy.handle(agent="agent_2", tool="board", argv=["claim", "sort", "x"]).returncode == 1


def test_writing_a_teammates_key_shows_their_records_first() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    log.handle(
        agent="agent_3",
        tool="know",
        argv=["fact", "designer", "Cristina Ortiz", "--evidence", "[72340]"],
    )
    again = log.handle(
        agent="agent_1",
        tool="know",
        argv=["fact", "designer", "Cristina Ortiz", "--evidence", "[1]"],
    )
    assert again.returncode == 1
    assert "#1 agent_3 FACT designer" in again.output and "--supersedes ID" in again.output
    assert len([r for r in log.records if r.kind == "fact"]) == 1
    own = log.handle(
        agent="agent_3", tool="know", argv=["fact", "designer", "Ortiz, WHO", "--evidence", "[2]"]
    )
    assert own.returncode == 0


def test_help_prints_the_usage_and_records_nothing() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    asks = [("board", ["help"]), ("board", ["-h"]), ("board", ["help", "sort", "a hand"])]
    asks.append(("know", ["help"]))
    for tool, argv in asks:
        result = log.handle(agent="agent_1", tool=tool, argv=argv)
        assert result.returncode == 0 and result.output == log.usage()
    assert log.records == []
    confirm = log.handle(agent="agent_1", tool="know", argv=["confirm", "1"])
    assert "unknown command: know confirm" in confirm.output


def test_a_new_fact_lists_related_records_under_other_keys() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    log.handle(
        agent="agent_1",
        tool="know",
        argv=[
            "fact",
            "parse.header",
            "No special header row: first row is data",
            "--evidence",
            "x",
        ],
    )
    log.handle(
        agent="agent_2", tool="know", argv=["fact", "sort:ties", "stable", "--evidence", "y"]
    )
    result = log.handle(
        agent="agent_2",
        tool="know",
        argv=["fact", "header", "Header row printed back verbatim", "--evidence", "z"],
    )
    assert result.returncode == 0
    assert "related records" in result.output and "#1 agent_1 FACT parse.header" in result.output
    assert "sort:ties" not in result.output


def test_markers_survive_truncation_of_long_records() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    log.handle(
        agent="agent_1", tool="know", argv=["fact", "long", "x" * 390, "--evidence", "y" * 700]
    )
    newer = ["fact", "long", "z", "--evidence", "w", "--supersedes", "1"]
    log.handle(agent="agent_2", tool="know", argv=newer)
    shown = log.handle(agent="agent_3", tool="know", argv=["show", "1"]).output
    assert "[superseded by #2]" in shown


def test_a_push_reminds_its_author_to_close_held_claims() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    log.handle(agent="agent_1", tool="board", argv=["claim", "sort", "implement sort"])
    log.git_push(author="agent_1", commit="abc", subject="sort", files=["solution/sort.py"])
    digest = log.digest(agent="agent_1")
    assert digest is not None and "still hold sort" in digest.lines[0]
    assert log.digest(agent="agent_1") is None
    log.handle(agent="agent_1", tool="board", argv=["done", "sort", "on main"])
    log.git_push(author="agent_1", commit="abd", subject="more", files=["solution/sort.py"])
    assert log.digest(agent="agent_1") is None


def test_usage_names_the_environment_s_evidence():
    log = TeamLog(
        private=False,
        seats=SEATS,
        channels=ALL,
        clock=lambda: 0.0,
        queue=False,
        push_mode="all",
        digest_chars=200,
        view_dir=None,
        fact_usage=DOCUMENT_FACT_USAGE,
    )
    usage = log.handle(agent="agent_1", tool="know", argv=["help"]).output
    assert DOCUMENT_FACT_USAGE in usage
    assert "COMMAND -> OUTPUT" not in usage


def queue_log() -> TeamLog:
    return TeamLog(
        private=False,
        seats=SEATS,
        channels=ALL,
        clock=lambda: 5.0,
        queue=True,
        push_mode="all",
        digest_chars=1500,
        view_dir=None,
        fact_usage=RULE_FACT_USAGE,
    )


def test_queue_items_stay_open_until_someone_claims_them() -> None:
    log = queue_log()
    assert (
        log.handle(
            agent="agent_1", tool="board", argv=["add", "reader/md", "markdown reader"]
        ).returncode
        == 0
    )
    assert (
        "reader/md  OPEN  added by agent_1"
        in log.handle(agent="agent_2", tool="board", argv=["list"]).output
    )
    again = log.handle(agent="agent_3", tool="board", argv=["add", "reader/md", "same thing"])
    assert again.returncode == 1 and "already exists: OPEN by agent_1" in again.output
    assert (
        log.handle(
            agent="agent_2", tool="board", argv=["claim", "reader/md", "taking it"]
        ).returncode
        == 0
    )
    assert (
        "held by agent_2"
        in log.handle(agent="agent_3", tool="board", argv=["claim", "reader/md", "x"]).output
    )
    assert 'board add KEY "WHAT"' in log.usage()


def test_queue_holds_one_unfinished_claim_per_agent() -> None:
    log = queue_log()
    assert log.handle(agent="agent_1", tool="board", argv=["claim", "cli", "cli"]).returncode == 0
    second = log.handle(agent="agent_1", tool="board", argv=["claim", "html", "html writer"])
    assert second.returncode == 1 and "you already hold cli" in second.output
    assert (
        log.handle(agent="agent_1", tool="board", argv=["done", "cli", "on main"]).returncode == 0
    )
    assert (
        log.handle(agent="agent_1", tool="board", argv=["claim", "html", "html writer"]).returncode
        == 0
    )
    assert log.summary()["refusals"] == 1


def test_without_the_queue_board_add_is_unknown_and_claims_stack() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    assert log.handle(agent="agent_1", tool="board", argv=["add", "cli", "cli"]).returncode == 2
    assert log.handle(agent="agent_1", tool="board", argv=["claim", "cli", "cli"]).returncode == 0
    assert log.handle(agent="agent_1", tool="board", argv=["claim", "html", "html"]).returncode == 0
    assert 'board add KEY "WHAT"' not in log.usage()


PRIVATE = frozenset({"knowledge", "git"})


def make_private_log(view_dir: Path | None) -> TeamLog:
    return TeamLog(
        private=True,
        seats=SEATS,
        channels=PRIVATE,
        clock=lambda: 5.0,
        queue=False,
        push_mode="files",
        digest_chars=1500,
        view_dir=view_dir,
        fact_usage=RULE_FACT_USAGE,
    )


def test_private_records_are_seen_only_by_their_author(tmp_path: Path) -> None:
    log = make_private_log(view_dir=tmp_path)
    fact = ["fact", "sort:ties", "ties keep input order", "--evidence", "sort x -> x"]
    assert log.handle(agent="agent_1", tool="know", argv=fact).returncode == 0
    log.git_push(author="agent_1", commit="abc1234", subject="sort", files=["solution/sort.py"])
    for argv in (["list"], ["grep", "ties"], ["show", "1"]):
        assert (
            "ties keep input order"
            not in log.handle(agent="agent_2", tool="know", argv=argv).output
        )
    assert "ties keep input order" in log.handle(agent="agent_1", tool="know", argv=["list"]).output
    assert log.digest(agent="agent_2") is None
    assert "team" not in log.commands(), "private records leave no inbox to read"
    same_key = log.handle(
        agent="agent_2",
        tool="know",
        argv=["fact", "sort:ties", "ties keep order", "--evidence", "sort y -> y"],
    )
    assert same_key.returncode == 0, "a teammate's record under the key is not shown or enforced"
    assert "ties keep input order" not in same_key.output
    cannot = log.handle(
        agent="agent_2", tool="know", argv=["fail", "sort:ties", "x", "--supersedes", "1"]
    )
    assert cannot.returncode == 2
    assert not (tmp_path / "knowledge.md").exists()
    assert not (tmp_path / "knowledge").exists()


def test_shared_records_still_reach_teammates() -> None:
    log = make_log(view_dir=None, channels=ALL, seats=SEATS)
    fact = ["fact", "sort:ties", "ties keep input order", "--evidence", "sort x -> x"]
    assert log.handle(agent="agent_1", tool="know", argv=fact).returncode == 0
    assert "ties keep input order" in log.handle(agent="agent_2", tool="know", argv=["list"]).output
    digest = log.digest(agent="agent_2")
    assert digest is not None and any("ties keep input order" in line for line in digest.lines)


def test_a_claim_names_files_without_locking_them() -> None:
    log = make_log(
        view_dir=None, channels=frozenset({"board", "message"}), seats=["agent_1", "agent_2"]
    )
    log.deliverable = "solution/"
    first = log.handle(
        agent="agent_1",
        tool="board",
        argv=["claim", "html", "html writer", "--files", "w/html.py,./util.py"],
    )
    assert first.returncode == 0
    assert log.board["html"].files == ["solution/w/html.py", "solution/util.py"]
    second = log.handle(
        agent="agent_2", tool="board", argv=["claim", "toc", "toc", "--files", "solution/util.py"]
    )
    assert second.returncode == 0, "a file named in a teammate's claim is not locked"
    assert "util.py: agent_1 holds it in html" in second.output and '"@util.py"' in second.output
    assert log.claimed_files(path="solution/util.py") == [("agent_1", "html"), ("agent_2", "toc")]
    listed = log.handle(agent="agent_1", tool="board", argv=["list"]).output
    assert "files: w/html.py, util.py" in listed
    assert (
        log.handle(agent="agent_1", tool="board", argv=["done", "html", "on main"]).returncode == 0
    )
    assert log.claimed_files(path="solution/util.py") == [("agent_2", "toc")]


def test_without_the_message_channel_an_overlapping_claim_names_no_send() -> None:
    log = make_log(view_dir=None, channels=frozenset({"board"}), seats=["agent_1", "agent_2"])
    log.deliverable = "solution/"
    log.handle(agent="agent_1", tool="board", argv=["claim", "html", "html", "--files", "util.py"])
    second = log.handle(
        agent="agent_2", tool="board", argv=["claim", "toc", "toc", "--files", "util.py"]
    )
    assert "util.py: agent_1 holds it in html" in second.output
    assert "send(" not in second.output


def test_files_only_go_with_a_claim() -> None:
    log = make_log(view_dir=None, channels=frozenset({"board"}), seats=["agent_1"])
    log.handle(agent="agent_1", tool="board", argv=["claim", "k", "plan"])
    result = log.handle(
        agent="agent_1", tool="board", argv=["done", "k", "note", "--files", "a.py"]
    )
    assert result.returncode == 2 and "board done takes no --files" in result.output

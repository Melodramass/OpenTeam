"""The browsecomp_plus shared directory: exclusive create, append, read cursors."""

from glossogen.team_workspace.shared_directory import SharedDirectory


def test_create_is_exclusive() -> None:
    fs = SharedDirectory(agent_ids=["agent_1", "agent_2"])
    assert fs.create(agent_id="agent_1", path="/criteria.md", text="C1 x").ok
    second = fs.create(agent_id="agent_2", path="criteria.md", text="C1 y")
    assert not second.ok
    assert fs.files["/criteria.md"] == "C1 x"
    assert fs.version == 1


def test_paths_cannot_leave_the_root() -> None:
    fs = SharedDirectory(agent_ids=["agent_1"])
    assert fs.create(agent_id="agent_1", path="../../etc/x", text="t").ok
    assert list(fs.files) == ["/etc/x"]
    assert not fs.create(agent_id="agent_1", path="/", text="t").ok


def test_changes_list_only_what_an_agent_has_not_read() -> None:
    fs = SharedDirectory(agent_ids=["agent_1", "agent_2"])
    fs.append(agent_id="agent_1", path="/log.md", text="candidate A")
    assert fs.changes_for(agent_id="agent_1") == []
    [change] = fs.changes_for(agent_id="agent_2")
    assert change.path == "/log.md"
    assert change.latest_line == "candidate A"
    fs.read(agent_id="agent_2", path="/log.md")
    assert fs.changes_for(agent_id="agent_2") == []


def test_append_reports_unread_text_from_others() -> None:
    fs = SharedDirectory(agent_ids=["agent_1", "agent_2"])
    fs.append(agent_id="agent_1", path="/log.md", text="one")
    result = fs.append(agent_id="agent_2", path="/log.md", text="two")
    assert result.ok
    assert "not read" in result.text
    assert fs.files["/log.md"] == "one\ntwo\n"


def test_append_after_create_starts_a_new_line() -> None:
    fs = SharedDirectory(agent_ids=["agent_1"])
    fs.create(agent_id="agent_1", path="/c.md", text="C1 yes [1]")
    fs.append(agent_id="agent_1", path="/c.md", text="C2 no [2]")
    assert fs.files["/c.md"] == "C1 yes [1]\nC2 no [2]\n"

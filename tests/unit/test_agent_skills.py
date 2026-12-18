import json
import shutil
from pathlib import Path

import pytest

from glossogen.agent_skills import AgentSkills, SkillContext

ROOT = Path(__file__).resolve().parents[2] / "skills"
ALL = frozenset({"message", "board", "knowledge", "git"})
TABKIT = dict(
    kind="coding",
    deliverable="solution/",
    reference_cmd="./tabkit",
    test_cmd="python3 run_public_tests.py",
    submit_cmd="echo DONE",
    probing_hints=["comment lines?"],
    probe_example="./tabkit count",
    layout_hint="one file per command",
)
RESEARCH = dict(
    kind="research",
    deliverable="",
    reference_cmd="",
    test_cmd="",
    submit_cmd="submit_answer",
    probing_hints=[],
    probe_example="",
    layout_hint="",
)


def test_progressive_dependencies_isolation_and_reload():
    context = SkillContext(channels=ALL, capabilities=frozenset({"shared_records"}), env=RESEARCH)
    skills = AgentSkills(ROOT, "research.json", ["agent_1", "agent_2"], context, auto_disclose=True)
    assert not skills.history
    loaded = skills.require("agent_1", "know")
    assert [x["name"] for x in loaded] == ["routing", "factuality", "knowledge"]
    assert not skills.loaded["agent_2"]
    assert not skills.require("agent_1", "know")
    assert len(skills.load("agent_1", "knowledge", reason="explicit", reload=True)) == 1
    assert skills.history[-1]["reload"]
    assert "know fact" in loaded[-1]["text"]


def test_channels_capabilities_and_team_size_select_skills():
    solo = AgentSkills(
        ROOT,
        "coding.json",
        ["agent_1"],
        SkillContext(
            channels=frozenset({"knowledge", "git"}),
            capabilities=frozenset({"shared_records"}),
            env=TABKIT,
        ),
        auto_disclose=True,
    )
    index = solo.index()
    for absent in ("- board:", "- messaging:", "- routing:", "- reference_probing:"):
        assert absent not in index
    assert "- knowledge:" in index
    with pytest.raises(ValueError):
        solo.load("agent_1", "board", reason="explicit")
    team = AgentSkills(
        ROOT,
        "coding.json",
        ["agent_1", "agent_2"],
        SkillContext(
            channels=ALL, capabilities=frozenset({"has_reference", "shared_records"}), env=TABKIT
        ),
        auto_disclose=True,
    )
    probing = team.require("agent_1", "reference")[0]["text"]
    assert "./tabkit" in probing and "comment lines?" in probing
    git = team.require("agent_1", "git")[0]["text"]
    assert (
        "push each piece once you have checked that it" in git
        and "python3 run_public_tests.py passes" in git
    )


def test_research_git_skill_does_not_claim_main_is_graded():
    skills = AgentSkills(
        ROOT,
        "research.json",
        ["agent_1", "agent_2"],
        SkillContext(channels=ALL, capabilities=frozenset({"shared_records"}), env=RESEARCH),
        auto_disclose=True,
    )
    text = skills.require("agent_1", "git")[0]["text"]
    assert "counts at the end" not in text
    assert "reaches teammates" in text


def test_cycle_unknown_and_hashes(tmp_path):
    root = tmp_path / "skills"
    shutil.copytree(ROOT, root)
    context = SkillContext(channels=ALL, capabilities=frozenset({"shared_records"}), env=RESEARCH)
    first = AgentSkills(root, "research.json", ["agent_1"], context, auto_disclose=True).pack_hash
    body = root / "research/factuality/SKILL.md"
    body.write_text(body.read_text() + "\nAdditional evidence instruction.\n")
    assert (
        AgentSkills(root, "research.json", ["agent_1"], context, auto_disclose=True).pack_hash
        != first
    )
    catalog = json.loads((root / "research.json").read_text())
    by_name = {entry["name"]: entry for entry in catalog["skills"]}
    by_name["factuality"]["dependencies"] = ["knowledge"]
    (root / "research.json").write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="cycle"):
        AgentSkills(root, "research.json", ["agent_1"], context, auto_disclose=True)


def test_index_mode_discloses_only_on_request():
    context = SkillContext(channels=ALL, capabilities=frozenset({"shared_records"}), env=RESEARCH)
    skills = AgentSkills(
        ROOT, "research.json", ["agent_1", "agent_2"], context, auto_disclose=False
    )
    assert not skills.require("agent_1", "know")
    skills.queue("agent_1", ["know", "communication"])
    assert not skills.take_pending("agent_1")
    assert [x["name"] for x in skills.load("agent_1", "knowledge", reason="explicit")] == [
        "factuality",
        "knowledge",
    ]


def test_private_records_drop_team_skills_and_teammate_wording():
    team = AgentSkills(
        ROOT,
        "coding.json",
        ["agent_1", "agent_2"],
        SkillContext(
            channels=frozenset({"knowledge", "git"}),
            capabilities=frozenset(),
            env=dict(TABKIT, private_records=True),
        ),
        auto_disclose=True,
    )
    index = team.index()
    for absent in ("- routing:", "- peer_awareness:", "- board:", "- messaging:"):
        assert absent not in index
    knowledge = team.load("agent_1", "knowledge", reason="explicit")[-1]["text"]
    assert "teammate" not in knowledge
    assert "/workspace/.team/" not in knowledge

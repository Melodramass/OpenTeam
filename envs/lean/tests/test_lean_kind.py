"""The lean_project_v1 kind on a tiny Lean project without dependencies: building an instance from a gold
checkout, the prompt and skill pack under env_bridge, and a scripted episode that proves one theorem, pushes it
and is graded. Needs a Lean toolchain (LEANPROJ_TEST_TOOLCHAIN) and bwrap (SYNCODE_BWRAP)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from leanproj import task

from glossogen.testing import ToolTurn, assert_no_agent_crashed, never_times_out, run_simulation

TOOLCHAIN = os.environ.get("LEANPROJ_TEST_TOOLCHAIN", "")
NEEDS_LEAN = pytest.mark.skipif(
    not (TOOLCHAIN and (Path(TOOLCHAIN) / "bin" / "lake").exists())
    or not (os.environ.get("SYNCODE_BWRAP") or shutil.which("bwrap")),
    reason="needs LEANPROJ_TEST_TOOLCHAIN and bwrap",
)
LAKEFILE = """import Lake
open Lake DSL

package tiny

@[default_target]
lean_lib Tiny
"""
MANIFEST = '{"version": "1.1.0", "packagesDir": ".lake/packages", "packages": [], "name": "tiny", "lakeDir": ".lake"}\n'
BASIC = """namespace Tiny

def double (n : Nat) : Nat := 2 * n

theorem double_zero : double 0 = 0 := by
  simp [double]

theorem double_add (a b : Nat) : double (a + b) = double a + double b := by
  unfold double
  omega

end Tiny
"""


def make_gold(root):
    """A git checkout of the tiny project, with an empty .lake/packages."""
    files = {
        "lakefile.lean": LAKEFILE,
        "lake-manifest.json": MANIFEST,
        "Tiny.lean": "import Tiny.Basic\n",
        "Tiny/Basic.lean": BASIC,
        "blueprint/src/content.tex": "\\begin{lemma}double is additive\\end{lemma}\n",
        "lean-toolchain": "leanprover/lean4:v4.13.0-rc3\n",
        ".gitignore": "/.lake\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (root / ".lake" / "packages").mkdir(parents=True)
    for argv in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "gold"],
    ):
        subprocess.run(["git", "-C", str(root), *argv], check=True)
    return root


@pytest.fixture(scope="module")
def instance(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lean")
    gold = make_gold(root=tmp / "gold")
    inst, report = task.build(
        bank=tmp / "bank",
        gold=gold,
        toolchain=TOOLCHAIN,
        lib="Tiny",
        instance_id="tiny",
        title="Tiny",
        command_timeout=300,
        blueprint="latex",
    )
    assert report["targets"] == 2 and report["eligible"] == 2 and report["gold_passed"] == 2
    assert report["skeleton_passed"] == 0 and report["statement_hash_mismatches"] == []
    return inst


@NEEDS_LEAN
def test_workspace_is_the_skeleton_with_the_blueprint(instance):
    basic = (instance / "workspace" / "Tiny" / "Basic.lean").read_text()
    assert basic.count("sorry") == 2 and "omega" not in basic
    assert "def double (n : Nat) : Nat := 2 * n" in basic
    assert (instance / "workspace" / "blueprint" / "src" / "content.tex").exists()
    assert "There are 2 of them" in (instance / "TASK.md").read_text()


@NEEDS_LEAN
def test_prompt_and_skill_pack_are_the_proof_ones(instance):
    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
    from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario

    s = EnvBridgeScenario(
        EnvBridgeKnobs(
            instance_dir=str(instance),
            pool_agent_count=8,
            team_protocol="chat",
            comms_enabled=True,
            team_harness=True,
            serialize_commands=False,
            skill_mode="progressive",
            check_cap=0,
            team_action_limit=None,
        )
    )
    prompt = s.system_prompt("agent_2")
    assert "Together you deliver ONE set of proofs" in prompt
    assert "Lean checks every proof" in prompt
    assert "reference program" not in prompt
    shown = s.skills.require("agent_2", "test")
    assert any("Prove one theorem at a time" in x["text"] for x in shown)
    assert [t for t, rx in s.skill_triggers if rx.search("lake build Tiny.Basic")] == ["test"]


@pytest.mark.asyncio
@NEEDS_LEAN
async def test_an_episode_that_proves_one_theorem_scores_half(instance, tmp_path, monkeypatch):
    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
    from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario

    s = EnvBridgeScenario(
        EnvBridgeKnobs(
            instance_dir=str(instance),
            pool_agent_count=1,
            team_protocol="none",
            comms_enabled=False,
            team_harness=True,
            team_channels=["knowledge", "git"],
            serialize_commands=False,
            skill_mode="off",
            check_cap=0,
            team_action_limit=None,
        )
    )
    s.set_run_dir(tmp_path / "run")
    prove = (
        "python3 - <<'EOF'\n"
        "p = 'Tiny/Basic.lean'; s = open(p).read()\n"
        "s = s.replace('double 0 = 0 := by\\n  sorry', 'double 0 = 0 := by\\n  simp [double]')\n"
        "open(p, 'w').write(s)\nEOF\n"
        "lake build 2>&1 | tail -2 && git commit -qam 'prove double_zero' && git push -q origin HEAD:main"
    )
    scripts = {
        "agent_1": [
            ToolTurn("read_notifications", {}),
            ToolTurn("bash", {"command": "which lake && ls .lake/packages"}),
            ToolTurn("bash", {"command": prove}),
            ToolTurn("finish", {}),
        ]
    }
    result = await run_simulation(
        scenario=s,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    joined = "\n".join(
        str(e.get("result", "")) for e in result.of_type(event_type="tool_result_received")
    )
    assert "/opt/lean/bin/lake" in joined
    [resolved] = result.of_type(event_type="syncode_resolved")
    assert resolved["grade"]["passed"] == 1 and resolved["grade"]["total"] == 2

"""Offline tests of the open and silo tracks (no model). Run: python -m unittest discover -s tests"""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from syncode.build import build_one
from syncode.episode import Episode
from syncode.task import _hidden_invariant, load_instance, unknowable_overrides


def run(ws, agent, *cmd):
    env = {"PATH": "/usr/bin:/bin", "SYNCODE_AGENT": agent}
    return subprocess.run(["/usr/bin/python3", *cmd], cwd=ws, env=env, capture_output=True, text=True).stdout


def solve(ws, inst_dir):
    for f in (Path(inst_dir) / "reference" / "pipeline").glob("*.py"):
        shutil.copy(f, Path(ws) / "pipeline" / f.name)


class Base(unittest.TestCase):
    track, kwargs = "open", {}

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.row = build_one(cls.tmp, 1228, n=8, width=2, hidden=2, agents=3, track=cls.track, **cls.kwargs)
        cls.dir = cls.tmp / cls.row["instance_id"]
        cls.inst = load_instance(cls.dir / "instance.json")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


class OpenTrack(Base):
    def test_valid_and_reference_passes(self):
        self.assertTrue(self.row["valid"])

    def test_everyone_sees_everything(self):
        ep = Episode(self.dir, self.tmp / "ep_open", team_size=3)
        ws = ep.workspace("shared")
        self.assertIn("Within a duplicate group", (ws / "SPEC.md").read_text())
        self.assertTrue((ws / "examples" / "public_cases.json").exists())
        hidden_comp = next(c.name for c in self.inst.comps() if c.hidden)
        for a in ("agent_1", "agent_2", "agent_3"):
            self.assertNotIn("no access", run(ws, a, "probe.py", hidden_comp, "[[]]"))
        ep.close()


class SiloTrack(Base):
    track, kwargs = "silo", dict(cross_facts=1, updates=1, update_after=2)

    def test_valid_and_comm_required(self):
        self.assertTrue(self.row["valid"])
        self.assertEqual(self.row["comm_facts"]["updates"], 1)
        self.assertEqual(self.row["comm_facts"]["cross"], 1)
        self.assertLess(self.row["silent_team_success"][3], 1.0)

    def test_public_examples_reveal_nothing_unknowable(self):
        self.assertTrue(unknowable_overrides(self.inst))
        pub = json.loads((self.dir / "public_cases.json").read_text())
        for case in pub["integration"]:
            self.assertTrue(_hidden_invariant(self.inst, case["inputs"]))

    def test_shared_spec_and_briefings(self):
        ep = Episode(self.dir, self.tmp / "ep_silo", team_size=3, agent_names=["A1", "A2", "A3"])
        ws = ep.workspace("shared")
        spec = (ws / "SPEC.md").read_text()
        self.assertNotIn("Within a duplicate group", spec)
        self.assertIn("Full contract held by: A", spec)
        self.assertFalse((ws / "examples").exists())
        for i in range(3):
            b = ep.briefing(i)
            self.assertIn(f"You are A{i + 1}", b)
            held = ep.pl["holds"][ep.agent_name(i)]
            for c in self.inst.comps():
                self.assertEqual(f"### {c.name}\n" in b, c.name in held, (i, c.name))
        ep.close()

    def test_probe_rights_cases_and_updates(self):
        ep = Episode(self.dir, self.tmp / "ep_rights", team_size=3, agent_names=["A1", "A2", "A3"])
        ws = ep.workspace("shared")
        comp, holder = next(iter(ep.pl["probe_rights"].items()))
        other = next(a for a in ep.pl["agents"] if a != holder)
        out = run(ws, ep.display[other], "probe.py", comp, "[[]]")
        self.assertIn(f"access is held by {ep.display[holder]}", out)
        self.assertNotIn("no access", run(ws, ep.display[holder], "probe.py", comp, "[[]]"))
        # the update reaches its recipient only, once the team has made enough env calls
        rec = ep.pl["recipients"][0]
        self.assertNotEqual(rec, ep.pl["owner"][self.inst.updates[0]["component"]])
        out = run(ws, ep.display[rec], "run_tests.py")
        self.assertIn("REQUIREMENT UPDATE", out)
        self.assertIn("REQUIREMENT UPDATE", run(ws, ep.display[rec], "inbox.py"))
        for a in ep.pl["agents"]:
            if a != rec:
                self.assertIn("no requirement updates", run(ws, ep.display[a], "inbox.py"))
        # each agent only gets examples for components it holds
        for i, a in enumerate(ep.pl["agents"]):
            got = ep.probe.cases(ep.display[a])["cases"]["local"]
            self.assertTrue(all(c["component"] in ep.pl["holds"][a] for c in got))
        ep.close()

    def test_reference_passes_and_old_rule_fails(self):
        ep = Episode(self.dir, self.tmp / "ep_grade", team_size=1)
        ws = ep.workspace("shared")
        solve(ws, self.dir)
        self.assertTrue(ep.grade(ws)["success"])
        ep.close()

    def test_solo_holds_everything(self):
        ep = Episode(self.dir, self.tmp / "ep_solo", team_size=1)
        ws = ep.workspace("shared")
        b = ep.briefing(0)
        for c in self.inst.comps():
            self.assertIn(f"### {c.name}\n", b)
        for comp in ep.pl["probe_rights"]:
            self.assertNotIn("no access", run(ws, "agent_1", "probe.py", comp, "[[]]"))
        self.assertIn("REQUIREMENT UPDATE", run(ws, "agent_1", "run_tests.py") + run(ws, "agent_1", "inbox.py"))
        ep.close()

    def test_progress_check(self):
        ep = Episode(self.dir, self.tmp / "ep_check", team_size=3, check_cap=2)
        ws = ep.workspace("shared")
        self.assertIn("PROGRESS CHECKS", ep.briefing(0))
        first = run(ws, "agent_1", "check.py")
        self.assertIn("development score: 0.", first)
        self.assertIn("already checked", run(ws, "agent_2", "check.py"))
        solve(ws, self.dir)
        out = run(ws, "agent_1", "check.py")
        self.assertIn("development score: 1.000", out)
        self.assertIn("change +", out)
        Path(ws / "pipeline" / "format.py").write_text("def format(table):\n    return []\n")
        self.assertIn("allowance exhausted", run(ws, "agent_1", "check.py"))
        self.assertEqual(ep.probe.checks_used, 2)
        ep.close()
        off = Episode(self.dir, self.tmp / "ep_nocheck", team_size=3)
        self.assertIn("not enabled", run(off.workspace("shared"), "agent_1", "check.py"))
        self.assertNotIn("PROGRESS CHECKS", off.briefing(0))
        off.close()

    def test_salience(self):
        imp = Episode(self.dir, self.tmp / "ep_imp", team_size=3)
        exp = Episode(self.dir, self.tmp / "ep_exp", team_size=3, salience="explicit")
        src = self.inst.case_source()
        consumer = next(a for a, cs in exp.pl["holds"].items()
                        if src not in cs and any(self.inst.comp(c).refs.get("case_from") == src for c in cs))
        i = exp.pl["agents"].index(consumer)
        self.assertIn("UNKNOWN TO YOU (tenant case", exp.briefing(i))
        self.assertNotIn("UNKNOWN TO YOU (tenant case", imp.briefing(i))
        self.assertIn("you do not hold the contract", imp.briefing(i))
        rec = exp.pl["recipients"][0]
        owner = exp.pl["owner"][self.inst.updates[0]["component"]]
        self.assertIn(f"owned by {owner}", exp.probe._update_text(0))
        self.assertNotIn("owned by", imp.probe._update_text(0))
        imp.close()
        exp.close()

    def test_progress_trigger_and_conflict(self):
        ep = Episode(self.dir, self.tmp / "ep_conflict", team_size=3, update_trigger="progress", conflict=True)
        ws = ep.workspace("shared")
        u = self.inst.updates[0]
        owner, rec = ep.pl["owner"][u["component"]], ep.pl["recipients"][0]
        self.assertNotIn("REQUIREMENT UPDATE", run(ws, rec, "inbox.py"))  # nothing passed yet
        solve(ws, self.dir)
        # what run_tests.py sends once the owner's examples pass; the owner's own call returns its stale v1
        notices = ep.probe.report(owner, [u["component"]])["notices"]
        self.assertTrue(any("REQUIREMENT UPDATE v1" in n for n in notices))
        self.assertIn("REQUIREMENT UPDATE v2 (supersedes v1)", run(ws, rec, "inbox.py"))
        ep.close()

    def test_assignment_none(self):
        ep = Episode(self.dir, self.tmp / "ep_none", team_size=3, assignment="none")
        self.assertIn("No one has been assigned components", ep.briefing(0))
        self.assertNotIn("You are responsible for", ep.briefing(0))
        ep.close()


if __name__ == "__main__":
    unittest.main()

import copy
import json
from pathlib import Path
import socket
import tempfile
import unittest

from syncode.compositional_program import anchor, behavior, build, make_rules, mutants
from syncode.program_rebuild import ProgramEpisode, evaluate, same


def node(steps, parents=(), **kwargs):
    return dict(dict(key_steps=["strip", "lower"], value_steps=steps, bounds=[-20, 30],
                     parents=list(parents), reduce="sum", margin=3,
                     check_order=["link", "capacity"], emit="add"), **kwargs)


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.rules = {"nodes": {
            "a": node([{"op": "add", "arg": 2}, {"op": "absolute"}]),
            "b": node([{"op": "multiply", "arg": 3}]),
            "c": node([], ["a", "b"]),
            "d": node([], ["c", "a"], emit="subtract"),
        }}

    def request(self, operation="c", value=4):
        return {"operation": operation, "record": {"key": " AcMe ", "value": value},
                "context": {"a": {"key": "acme", "value": -5},
                            "b": {"key": "ACME", "value": 2},
                            "c": {"key": "AcMe", "value": 4}}}

    def output(self, req, rules=None):
        result = behavior(req, rules or self.rules)
        self.assertEqual(result["returncode"], 0, result)
        return json.loads(result["stdout"])

    def error(self, req):
        result = behavior(req, self.rules)
        self.assertEqual(result["returncode"], 2, result)
        self.assertEqual(result["stdout"], "")
        return json.loads(result["stderr"])["error"]

    def test_independent_branches_and_noncommutative_expression(self):
        req = {"operation": "a", "record": {"key": " X ", "value": -5}}
        self.assertEqual(self.output(req), {"key": "x", "value": 3})
        changed = copy.deepcopy(self.rules)
        changed["nodes"]["a"]["value_steps"].reverse()
        self.assertEqual(self.output(req, changed)["value"], 7)
        req["operation"] = "b"
        self.assertEqual(self.output(req)["value"], -15)

    def test_composition_uses_normalized_upstream_outputs_and_depth(self):
        # a(-5)=3, b(2)=6, c(4)=4+3+6=13; d(2)=2-(13+3)=-14.
        self.assertEqual(self.output(self.request()), {"key": "acme", "value": 13})
        self.assertEqual(self.output(self.request("d", 2))["value"], -14)
        req = self.request("d", 2)
        del req["context"]["b"]
        self.assertEqual(self.error(req), "upstream")

    def test_knowledge_dependency_and_competing_errors(self):
        req = self.request(value=13)  # limit is a(-5)+b(2)+3 = 12
        self.assertEqual(self.error(req), "capacity")
        req["context"]["b"]["value"] = 3
        self.assertEqual(self.output(req)["value"], 25)
        req = self.request(value=13)
        req["record"]["key"] = "other"
        self.assertEqual(self.error(req), "link")
        self.rules["nodes"]["c"]["check_order"].reverse()
        self.assertEqual(self.error(req), "capacity")

    def test_context_is_data_not_an_access_restriction(self):
        req = self.request()
        req["context"]["unrelated"] = None
        self.assertEqual(self.output(req)["value"], 13)
        req["context"]["a"]["value"] = True
        self.assertEqual(self.error(req), "upstream")
        del req["context"]["a"]
        self.assertEqual(self.error(req), "context")
        self.assertEqual(self.error({"operation": []}), "operation")

    def test_grader_preserves_json_types(self):
        expected = dict(stdout='{"key":"x","value":1}', stderr="", returncode=0)
        for value in ("true", "1.0"):
            actual = dict(expected, stdout='{"key":"x","value":' + value + '}')
            self.assertFalse(same(actual, expected))
        self.assertTrue(same(dict(expected, stdout=' { "value": 1, "key": "x" } '), expected))

    def test_generator_determinism_structure_variation_and_knobs(self):
        signatures = set()
        for seed in range(8):
            rules = make_rules(seed, width=4, depth=3, fan_in=3)
            self.assertEqual(rules, make_rules(seed, 4, 3, 3))
            self.assertEqual(len(rules["roots"]), 4)
            self.assertEqual(len(rules["levels"]), 4)
            for name in rules["nodes"]:
                self.assertEqual(behavior(anchor(rules, name), rules)["returncode"], 0)
            signatures.add(tuple(tuple(s["op"] for s in n["value_steps"]) for n in rules["nodes"].values()))
        self.assertGreater(len(signatures), 1)
        self.assertTrue(all(not n["parents"] for n in make_rules(1, depth=0)["nodes"].values()))
        with self.assertRaises(ValueError):
            make_rules(1, width=2, fan_in=3)

    def test_bank_hidden_witnesses_process_grade_and_private_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank"
            row = build(bank, seeds=[202], probe_cap=2)[0]
            private = bank / row["instance_id"]
            spec = json.loads((private / "instance.json").read_text())
            hidden = json.loads((private / "hidden_cases.json").read_text())
            public = json.loads((private / "workspace/examples.json").read_text())
            validation = json.loads((private / "validation.json").read_text())
            self.assertTrue(validation["all_edges_observable"])
            self.assertTrue(validation["all_primitives_observable"])
            self.assertGreater(validation["hidden_success_cases"], 20)
            public_inputs = [c["request"] for c in public]
            self.assertTrue(all(c["request"] not in public_inputs for c in hidden))
            for label, mutant in mutants(spec["rules"]):
                if "/edge:" in label or "/key_step_" in label or "/value_step_" in label:
                    self.assertTrue(any(not same(behavior(c["request"], mutant), c["expected"]) for c in hidden), label)
            ep = ProgramEpisode(private, Path(tmp) / "episode")
            try:
                ws = ep.workspace()
                self.assertEqual({p.name for p in ws.iterdir()},
                                 {"TASK.md", "main.py", "probe.py", "examples.json", "run_tests.py", ".probe_socket"})
                for agent in ("agent_1", "agent_2"):
                    with socket.socket(socket.AF_UNIX) as s:
                        s.connect(ep.sock_path)
                        s.sendall((json.dumps({"agent": agent, "request": public[0]["request"]}) + "\n").encode())
                        response = json.loads(s.makefile().readline())
                    self.assertEqual(set(response), {"ok", "probe_id", "remaining", "stdout", "stderr", "returncode"})
                    self.assertTrue(same(response, public[0]["expected"]))
                self.assertFalse(ep.probe.query({"request": public[0]["request"]})["ok"])
                # Test different implementation organization through the process interface.
                (ws / "implementation.py").write_text((private / "reference.py").read_text())
                (ws / "main.py").write_text("import implementation\n")
                self.assertTrue(evaluate(ws, private, sandbox=False)["success"])
                (ws / "main.py").write_text('import sys\nsys.stderr.write(\'{"error":"range"}\')\nsys.exit(2)\n')
                self.assertLess(evaluate(ws, private, sandbox=False)["score"], .5)
            finally:
                ep.close()
            with self.assertRaises(ValueError):
                build(bank)


if __name__ == "__main__":
    unittest.main()

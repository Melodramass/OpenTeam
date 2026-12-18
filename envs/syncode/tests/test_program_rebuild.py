import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from syncode.program_rebuild import behavior, build, evaluate, make_rules, record


class ProgramTests(unittest.TestCase):
    def setUp(self):
        self.rules = make_rules(101, "coupled")
        self.rules.update(lo_inclusive=True, hi_inclusive=True, keep="first", identity="id",
                          invalid="error", round_stage="record", rounding="floor")
        for p in self.rules["profiles"].values():
            p.update(case="lower", negative="keep")

    def output(self, request, **changes):
        response = behavior(request, dict(self.rules, **changes))
        self.assertEqual(response["returncode"], 0)
        return json.loads(response["stdout"])["totals"]

    def test_order_needs_combination(self):
        request = {"sources": {"north": [record(ts=5), record(ts=20, amt=9)]}}
        self.assertEqual(self.output(request, order="dedup_first"), [])
        self.assertEqual(self.output(request, order="window_first"), [{"tenant": "acme", "amount": 9}])

    def test_rounding_before_or_after_aggregation(self):
        r = {"sources": {"north": [record(amt=1), record(id="b", amt=1)]}, "rates": {"USD": [1, 2]}}
        self.assertEqual(self.output(r, round_stage="record")[0]["amount"], 0)
        self.assertEqual(self.output(r, round_stage="total")[0]["amount"], 1)

    def test_config_precedence(self):
        r = {"sources": {"north": [record()]}, "config": {"lo": 30}, "options": {"lo": 10}}
        self.assertEqual(self.output(r, precedence="config"), [])
        self.assertEqual(self.output(r, precedence="options")[0]["amount"], 7)

    def test_invalid_is_program_behavior(self):
        r = behavior({"sources": {"north": [record(ts=True)]}}, self.rules)
        self.assertEqual(r["returncode"], 2)
        self.assertEqual(json.loads(r["stderr"]), {"error": "invalid_record"})

    def test_bank_mutations_reference_and_open_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank"
            rows = build(bank)
            self.assertTrue(all(r["valid"] for r in rows))
            ws = Path(tmp) / "candidate"
            ws.mkdir()
            for row in rows:
                root = bank / row["instance_id"]
                # Deliberately use a different module organization than reference.py.
                (ws / "implementation.py").write_text((root / "reference.py").read_text())
                (ws / "main.py").write_text("import implementation\n")
                result = evaluate(ws, root, sandbox=False)
                self.assertTrue(result["success"], result)
            (ws / "main.py").write_text('print(\'{"totals": []}\')\n')
            result = evaluate(ws, root, sandbox=False)
            self.assertFalse(result["success"])
            self.assertLess(result["score"], .2)
            self.assertFalse((bank / rows[0]["instance_id"] / "workspace/instance.json").exists())


if __name__ == "__main__":
    unittest.main()

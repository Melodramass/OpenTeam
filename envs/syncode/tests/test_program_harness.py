"""Run with OpenTeam's Python 3.12 and its src on PYTHONPATH.

Uses the real shell sandbox, query socket, directory, adapter and grading path;
only the model/runtime logger are replaced by an in-memory runtime handle.
"""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario
from syncode.program_rebuild import same

ROOT = Path(__file__).resolve().parents[1]
INSTANCE = ROOT / "banks/program_rebuild_pilot_v2/ledger_coupled_101"


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    def scene(self, protocol="chat_and_dir"):
        return EnvBridgeScenario(EnvBridgeKnobs(
            instance_dir=str(INSTANCE), syncode_root=str(ROOT), pool_agent_count=2,
            team_protocol=protocol, comms_enabled=protocol in ("chat", "chat_and_dir")))

    async def test_tool_surface(self):
        for protocol in ("none", "chat", "shared_dir", "chat_and_dir"):
            s = self.scene(protocol)
            for agent in s.get_agents("test", "self-hosted"):
                self.assertEqual("send" in agent.tool_names, s._knobs.comms_enabled)
                self.assertEqual("create_file" in agent.tool_names, s.has_dir)
            if not s._knobs.comms_enabled:
                self.assertIsNotNone(s.validate_outgoing_message("agent_1", "workspace"))
        self.assertFalse(same(dict(returncode=0, stdout='{}', stderr='null'),
                              dict(returncode=0, stdout='{}', stderr='')))

    async def test_directory_probe_isolation_and_grading(self):
        s = self.scene()
        events, notifications = [], []
        inbox = {"agent_1": [], "agent_2": []}

        async def log(*, event):
            events.append(event)

        def drain(agent, channel):
            old, inbox[agent] = inbox[agent], []
            return old

        s.bind_runtime(SimpleNamespace(current_round=1, event_logger=SimpleNamespace(log=log),
                       drain_unread_channel_messages=drain,
                       notify_workspace_changed=lambda: notifications.append(True)))
        with tempfile.TemporaryDirectory() as tmp:
            s.set_run_dir(Path(tmp))
            await s.on_round_advanced(1)
            try:
                self.assertEqual(s.workspaces["agent_1"], s.workspaces["agent_2"])
                self.assertIsNone(s.validate_outgoing_message("agent_1", "workspace"))
                await asyncio.gather(s._file_op("agent_1", "create", "/claims/x", "one"),
                                     s._file_op("agent_2", "create", "/claims/x", "two"))
                self.assertEqual(s.fs.version, 1)
                self.assertEqual(len(notifications), 1)
                winner = "agent_1" if s.fs.files["/claims/x"] == "one" else "agent_2"
                peer = "agent_2" if winner == "agent_1" else "agent_1"
                payload = json.loads(await s._delivery(peer, "observe"))
                self.assertEqual(payload["shared_dir"]["changes"][0]["path"], "/claims/x")
                await s._file_op(peer, "read", "/claims/x")
                self.assertEqual(s.fs.changes_for(peer), [])
                condition = s.parse_wait_until(peer, {"workspace_version_gt": 1})
                self.assertFalse(condition.workspace_predicate())
                await s._file_op(winner, "append", "/claims/x", "P0001 evidence")
                self.assertTrue(condition.workspace_predicate())
                self.assertEqual(s._workspace_version(peer), 2)
                self.assertTrue(s.fs.changes_for(peer))
                self.assertEqual(sum(s.actions.values()), 0)
                inbox[peer].append(SimpleNamespace(message_id="m1", sender_agent_id=winner,
                                  recipient_agent_ids=[peer], reply_to=None, text="see /claims/x"))
                delivery = json.loads(await s.deliver_wake_context(peer, ["new_message"]))
                self.assertEqual(delivery["messages"][0]["id"], "m1")
                self.assertEqual(json.loads(await s._delivery(peer, "observe"))["messages"], [])
                out = await s._run_command("agent_1", "python3 probe.py '{\"sources\":{}}'")
                self.assertEqual(out["returncode"], 0, out)
                self.assertIn("P0001", out["output"])
                self.assertEqual(s.episode.probe.used, 1)
                out = await s._run_command("agent_2", f"test ! -e {INSTANCE}/instance.json && echo PRIVATE_HIDDEN")
                self.assertIn("PRIVATE_HIDDEN", out["output"], out)
                ws = s.workspaces["agent_1"]
                # Trusted test setup, never exposed to the model.
                (ws / "implementation.py").write_text((INSTANCE / "reference.py").read_text())
                (ws / "main.py").write_text("import implementation\n")
                await s._resolve(1, "conformance")
                self.assertTrue(s.outcomes[1].success, s.outcomes[1])
                self.assertEqual(s.outcomes[1].grade["score"], 1)
                self.assertTrue((Path(tmp) / "shared_dir.json").exists())
                self.assertIsNotNone(s.validate_outgoing_message("agent_1", "workspace"))
            finally:
                s.episode.close()


if __name__ == "__main__":
    unittest.main()

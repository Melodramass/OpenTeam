"""The official regrade: it judges the final main's ANSWER.md with the official sampling, and the live judge
keeps its own sampling."""

import io
import json
import tarfile
from pathlib import Path

from browsecomp_plus import regrade_official, task


def final_main(run_dir: Path, answer: str | None) -> None:
    syncode = run_dir / "syncode"
    syncode.mkdir(parents=True)
    with tarfile.open(syncode / "final_main.tar.gz", "w:gz") as tar:
        files = {"./TASK.md": "task"}
        if answer is not None:
            files["./ANSWER.md"] = answer
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def episode(out: Path, name: str, status: str, answer: str | None) -> Path:
    directory = out / name
    instance, arm = name.split("__")
    # The run recorded an absolute attempt path from another machine; only its name is used.
    comparison = {
        "instance": instance,
        "arm": arm,
        "status": status,
        "success": False,
        "attempt": "/elsewhere/runs/" + name + "/attempts/17",
        "arm_wall_hours": 0.4,
    }
    directory.mkdir(parents=True)
    (directory / "comparison.json").write_text(json.dumps(comparison))
    final_main(run_dir=directory / "attempts/17/runs/program_rebuild/100", answer=answer)
    return directory


def bank_with(tmp_path: Path, instance: str) -> Path:
    bank = tmp_path / "bank"
    (bank / instance).mkdir(parents=True)
    (bank / instance / "answer.json").write_text(json.dumps({"question": "Q?", "answer": "Gold"}))
    return bank


def test_final_answer_is_judged_and_missing_or_invalid_episodes_are_not(tmp_path, monkeypatch):
    calls = []

    def fake_judge(question, response, correct_answer):
        calls.append((question, response, correct_answer))
        return {
            "correct": True,
            "extracted_final_answer": "Gold",
            "reasoning": "same",
            "judge_model": "j",
        }

    monkeypatch.setattr(task, "judge", fake_judge)
    out = tmp_path / "out"
    answered = episode(out=out, name="q1__t8", status="completed", answer="Exact Answer: Gold\n")
    missing = episode(out=out, name="q2__t8", status="completed", answer=None)
    broken = episode(
        out=out, name="q3__t8", status="infrastructure_error", answer="Exact Answer: Gold\n"
    )
    bank = bank_with(tmp_path=tmp_path, instance="q1")

    row = regrade_official.regrade_episode(episode=answered, bank=bank)
    assert (row["valid"], row["success"], row["live_success"], row["arm_wall_hours"]) == (
        True,
        True,
        False,
        0.4,
    )
    assert calls == [("Q?", "Exact Answer: Gold\n", "Gold")]
    row = regrade_official.regrade_episode(episode=missing, bank=bank)
    assert (row["valid"], row["success"], row["missing_answer"]) == (True, False, True)
    row = regrade_official.regrade_episode(episode=broken, bank=bank)
    assert (row["valid"], row["success"]) == (False, None)
    assert len(calls) == 1


class Reply:
    def __init__(self, body: dict):
        self.body = body

    def __enter__(self):
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "extracted_final_answer: Gold\nreasoning: ok\ncorrect: yes"
                            }
                        }
                    ]
                }
            ).encode()
        )

    def __exit__(self, *exc):
        return False


def sent_body(monkeypatch, extra_body: str | None) -> dict:
    sent = {}

    def urlopen(request, timeout):
        _ = timeout
        sent.update(json.loads(request.data))
        return Reply(body=sent)

    monkeypatch.setattr(task.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("SYNCODE_JUDGE_BASE_URL", "http://judge/v1")
    monkeypatch.setenv("SYNCODE_JUDGE_MODEL", "judge-model")
    if extra_body is None:
        monkeypatch.delenv("SYNCODE_JUDGE_EXTRA_BODY", raising=False)
    else:
        monkeypatch.setenv("SYNCODE_JUDGE_EXTRA_BODY", extra_body)
    assert (
        task.judge(question="Q?", response="Exact Answer: Gold", correct_answer="Gold")["correct"]
        is True
    )
    return sent


def test_live_judge_keeps_temperature_zero_and_thinking_off(monkeypatch):
    body = sent_body(monkeypatch=monkeypatch, extra_body=None)
    assert body["temperature"] == 0.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_official_sampling_replaces_the_live_sampling(monkeypatch):
    body = sent_body(
        monkeypatch=monkeypatch, extra_body=json.dumps(regrade_official.OFFICIAL_SAMPLING)
    )
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.7, 0.8, 20)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}

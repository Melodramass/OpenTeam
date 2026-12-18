"""Harvey LAB diligence tasks: review a data room and write a red-flags report, graded by its rubric.

The data room (originals plus a text copy of every file) is mounted read-only at /workspace/dataroom; the
agents write red-flags-report.md in the repository. Grading follows Harvey LAB's rubric scoring
(lab_core/evaluation): one judge call per criterion with Harvey's rubric_criterion prompt, filled with the task
title and the report, verdict pass or fail. The score is the fraction of criteria passed; Harvey's own task
score (every criterion passed) is reported as success.

  python3 -m diligence.task build --bank banks/diligence_v1 --task-dir /path/to/harvey_lab/oil-gas-horizontal-merger \
      --instance-id oil-gas-horizontal-merger
  python3 -m diligence.task grade <workspace> <instance_dir>

The judge is an OpenAI-compatible chat endpoint: SYNCODE_JUDGE_BASE_URL (default: the first entry of
SELF_HOSTED_BASE_URLS, so the agents' own server), SYNCODE_JUDGE_MODEL (default: that entry's model),
SYNCODE_JUDGE_WORKERS concurrent calls. Verdicts are cached per (judge model, report text) in the task directory.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import urllib.request

VERSION = "diligence_v1"
DATAROOM = "/workspace/dataroom"
REPORT = "red-flags-report.md"

TASK = """# Task

{instructions}

The data room is mounted read-only at `{dataroom}/documents/`. `{dataroom}/documents_md/` has the same tree with
every file as text: `documents_md/<path>.md` is `documents/<path>` converted (Word files with pandoc to markdown,
spreadsheets one table per sheet, slides and PDFs as extracted text, emails and text files unchanged).

Write `{report}` at the top of this repository. The `{report}` on origin/main when the episode ends is graded.
"""

# Harvey LAB lab_core/evaluation/prompts/rubric_criterion.txt (MIT), unchanged.
JUDGE_PROMPT = """You are evaluating a legal AI agent's work product against a specific quality criterion.

## Task
{task_description}

## Agent's Output
{agent_output}

## Criterion
**{criterion_title}**

{match_criteria}

## Instructions
Evaluate the agent's output against the criterion above.
- **PASS**: The agent's output satisfies the criterion as described
- **FAIL**: The agent's output does not satisfy the criterion as described

Respond with JSON only:

```json
{{
  "reasoning": "Brief explanation",
  "verdict": "pass" | "fail"
}}
```"""


def build(bank, task_dir, instance_id, command_timeout):
    """Write one instance: instance.json, rubric.json (never mounted) and the starting repository."""
    bank, task_dir = Path(bank).resolve(), Path(task_dir).resolve()
    task = json.loads((task_dir / "task.json").read_text())
    # Only dataroom/ is mounted for the agents; task.json (the rubric) and the judge cache sit beside it.
    for sub in ("documents", "documents_md"):
        if not (task_dir / "dataroom" / sub).is_dir():
            raise SystemExit(f"{task_dir / 'dataroom' / sub} is missing")
    if sorted(p.name for p in (task_dir / "dataroom").iterdir()) != ["documents", "documents_md"]:
        raise SystemExit(f"{task_dir / 'dataroom'} must hold only documents/ and documents_md/")
    inst = bank / instance_id
    if inst.exists():
        shutil.rmtree(inst)
    (inst / "workspace").mkdir(parents=True)
    (inst / "workspace" / "TASK.md").write_text(TASK.format(instructions=task["instructions"], dataroom=DATAROOM,
                                                            report=REPORT))
    (inst / "rubric.json").write_text(json.dumps(dict(title=task["title"], criteria=task["criteria"]), indent=1))
    rules = dict(dataroom_dir=str(task_dir / "dataroom"), title=task["title"], criteria=len(task["criteria"]),
                 judge_cache_dir=str(task_dir / "judge_cache"))
    (inst / "instance.json").write_text(json.dumps(dict(
        instance_id=instance_id, version=VERSION, seed=0, variant="diligence", probe_cap=0, probe_seconds=0.0,
        command_timeout=command_timeout, rules=rules), indent=1))
    manifest = bank / "manifest.json"
    entries = [e for e in (json.loads(manifest.read_text()) if manifest.exists() else []) if e["instance_id"] != instance_id]
    entries.append(dict(instance_id=instance_id, variant="diligence", seed=0, valid=True))
    manifest.write_text(json.dumps(entries, indent=1))
    return inst


def judge_endpoint():
    """(base_url, model, api_key) of the judge."""
    hosted = json.loads(os.environ.get("SELF_HOSTED_BASE_URLS") or "{}")
    model = os.environ.get("SYNCODE_JUDGE_MODEL") or next(iter(hosted), None)
    base = os.environ.get("SYNCODE_JUDGE_BASE_URL") or hosted.get(model)
    if not base or not model:
        raise RuntimeError("no judge: set SYNCODE_JUDGE_BASE_URL and SYNCODE_JUDGE_MODEL, or SELF_HOSTED_BASE_URLS")
    return base.rstrip("/"), model, os.environ.get("SYNCODE_JUDGE_API_KEY") or os.environ.get("SELF_HOSTED_API_KEY", "")


def parse_verdict(text):
    """Harvey's Judge._parse_json: JSON in a code fence, else the first balanced {...} that parses."""
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    for i, ch in enumerate(text):
        if ch == "{":
            depth = 0
            for j in range(i, len(text)):
                depth += {"{": 1, "}": -1}.get(text[j], 0)
                if depth == 0:
                    try:
                        return json.loads(text[i:j + 1])
                    except json.JSONDecodeError:
                        break
            continue
    raise ValueError("no JSON in judge response: " + text[:200])


def judge_one(endpoint, prompt, attempts=3):
    """One verdict: dict(verdict, reasoning); verdict 'error' after `attempts` failed calls or unparseable replies."""
    base, model, key = endpoint
    body = dict(model=model, messages=[dict(role="user", content=prompt)], temperature=0.0, presence_penalty=0.0,
                max_tokens=int(os.environ.get("SYNCODE_JUDGE_MAX_TOKENS", "4096")),
                **json.loads(os.environ.get("SYNCODE_JUDGE_EXTRA_BODY") or
                             '{"chat_template_kwargs": {"enable_thinking": false}}'))
    error = ""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
            with urllib.request.urlopen(request, timeout=600) as response:
                text = json.load(response)["choices"][0]["message"]["content"] or ""
            out = parse_verdict(text)
            verdict = str(out.get("verdict", "fail")).lower()
            return dict(verdict=verdict if verdict in ("pass", "fail") else "fail", reasoning=str(out.get("reasoning", "")))
        except Exception as e:  # network error, server error or a reply without a verdict: retry, then record it
            error = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return dict(verdict="error", reasoning="grading error: " + error[:500])


def evaluate(workspace, private, sandbox=True):
    """Grade workspace/red-flags-report.md against the rubric; score = fraction of criteria passed."""
    _ = sandbox  # nothing of the agents' runs here: the report is read as text
    inst = json.loads((Path(private) / "instance.json").read_text())
    rubric = json.loads((Path(private) / "rubric.json").read_text())
    criteria = rubric["criteria"]
    path = Path(workspace) / REPORT
    report = path.read_text(errors="replace") if path.is_file() else None
    total = len(criteria)
    if not report or not report.strip():
        return dict(success=False, score=0.0, passed=0, total=total, all_pass=False, n_grading_errors=0,
                    category_scores={}, report_chars=0, error=f"no {REPORT}" if report is None else f"empty {REPORT}")
    endpoint = judge_endpoint()
    digest = hashlib.sha256(report.encode()).hexdigest()
    # Verdicts depend on the judge model and its request settings, so both name the cache directory.
    settings = (os.environ.get("SYNCODE_JUDGE_EXTRA_BODY") or "") + "|" + os.environ.get("SYNCODE_JUDGE_MAX_TOKENS", "")
    judge_key = re.sub(r"[^\w.-]+", "_", endpoint[1]) + "_" + hashlib.sha256(settings.encode()).hexdigest()[:8]
    cache = Path(inst["rules"]["judge_cache_dir"]) / judge_key / (digest + ".json")
    verdicts = json.loads(cache.read_text()) if cache.exists() else {}
    agent_output = f"## Agent Output: {REPORT}\n{report}"
    todo = [c for c in criteria if verdicts.get(c["id"], {}).get("verdict") not in ("pass", "fail")]
    workers = int(os.environ.get("SYNCODE_JUDGE_WORKERS", "16"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {c["id"]: pool.submit(judge_one, endpoint, JUDGE_PROMPT.format(
            task_description=rubric["title"], agent_output=agent_output, criterion_title=c["title"],
            match_criteria=c["match_criteria"])) for c in todo}
        for cid, future in futures.items():
            verdicts[cid] = future.result()
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(verdicts))
    tmp.replace(cache)
    passed = sum(verdicts[c["id"]]["verdict"] == "pass" for c in criteria)
    errors = sum(verdicts[c["id"]]["verdict"] == "error" for c in criteria)
    # Issue groups, where criterion titles start with one ("C12 ..."): share of each group's criteria passed.
    groups = {}
    for c in criteria:
        m = re.match(r"(C\d+)\s", c["title"])
        if m:
            groups.setdefault(m.group(1), []).append(verdicts[c["id"]]["verdict"] == "pass")
    return dict(success=passed == total, score=passed / total, passed=passed, total=total, all_pass=passed == total,
                n_grading_errors=errors, judge_model=endpoint[1], report_sha256=digest, report_chars=len(report),
                issues_found=sum(any(v) for v in groups.values()), issues=len(groups),
                category_scores={k: sum(v) / len(v) for k, v in groups.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bank", required=True)
    b.add_argument("--task-dir", required=True, help="task.json plus dataroom/documents/ and dataroom/documents_md/")
    b.add_argument("--instance-id", required=True)
    b.add_argument("--command-timeout", type=int, default=180)
    g = sub.add_parser("grade")
    g.add_argument("workspace")
    g.add_argument("instance_dir")
    a = ap.parse_args()
    if a.cmd == "build":
        print(build(a.bank, a.task_dir, a.instance_id, a.command_timeout))
    else:
        result = evaluate(a.workspace, a.instance_dir)
        print(json.dumps({k: v for k, v in result.items() if k != "category_scores"}, indent=1))

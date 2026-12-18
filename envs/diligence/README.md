# diligence

Legal due-diligence tasks from [Harvey LAB](https://github.com/harveyai/harvey-labs) (MIT), as the `diligence_v1` instance kind of the `env_bridge` scenario. The team reviews a data room, mounted read-only at `/workspace/dataroom`, and writes `red-flags-report.md`. The report on `main` when the run ends is graded. The paper uses the oil and gas merger task (`oil-gas-horizontal-merger`, 438 rubric criteria) with a 2-hour budget.

Grading follows Harvey LAB's rubric scoring. Each criterion gets one judge call with Harvey's `rubric_criterion` prompt, and the verdict is pass or fail. The score is the fraction of criteria passed. Harvey's own task success, every criterion passed, is reported as `success`.

## Setup

The task directory holds Harvey's `task.json` and a `dataroom/` with two folders. `documents/` is Harvey's `documents/` for the task. `documents_md/` holds a text copy of every document at the same relative path with `.md` appended, as Harvey's `parse-doc` produces it (`lab_core/sandbox/parsers/parse_doc.py`: pandoc to markdown for `.docx`, pdfplumber for `.pdf`, and so on).

```bash
git clone https://github.com/harveyai/harvey-labs
mkdir -p /path/to/harvey_lab/oil-gas-horizontal-merger/dataroom
cp harvey-labs/tasks/diligence/oil-gas-horizontal-merger/task.json /path/to/harvey_lab/oil-gas-horizontal-merger/
cp -r harvey-labs/tasks/diligence/oil-gas-horizontal-merger/documents /path/to/harvey_lab/oil-gas-horizontal-merger/dataroom/
# then write dataroom/documents_md/ with parse-doc
cd envs/diligence
python -m diligence.task build --bank banks/diligence_v1 --task-dir /path/to/harvey_lab/oil-gas-horizontal-merger \
    --instance-id oil-gas-horizontal-merger
```

The bank records absolute paths to the data room, so it is not in git.

## Judge

The judge is an OpenAI-compatible chat endpoint, set with `SYNCODE_JUDGE_BASE_URL`, `SYNCODE_JUDGE_MODEL` and `SYNCODE_JUDGE_API_KEY`. If those are unset, the agents' own server judges, which is what live grading during a run uses. Requests send `temperature` 0 and `max_tokens`, so the endpoint has to accept both. The paper's numbers come from regrading each final report with GPT-5.5, using the same prompt and verdict parser:

```bash
SYNCODE_JUDGE_BASE_URL=<endpoint>/v1 SYNCODE_JUDGE_MODEL=gpt-5.5 SYNCODE_JUDGE_API_KEY=<key> \
    python -m diligence.task grade <workspace> banks/diligence_v1/oil-gas-horizontal-merger
```

Verdicts are cached per judge model and report text in the task directory's `judge_cache/`.

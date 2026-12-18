"""BrowseComp-Plus as an env_bridge instance kind (browsecomp_v1): the team answers one question in ANSWER.md.

Each instance is one query. The repository holds TASK.md with the question and the tools, which send requests over
the probe socket to this module's `behavior`, which forwards them to the official FAISS retriever (BCP_RETRIEVAL_URL,
default http://127.0.0.1:8090). With --tools search (the official main setting) `./search` prints the top 5 hits
with each document's first 512 tokens; with --tools browser, `./search`, `./open` and `./find` page through whole
documents as in TRACE (Tao et al. 2026). Requests are probes: probes.jsonl keeps every one with its docids.
ANSWER.md on origin/main when the episode ends is graded with the official BrowseComp-Plus grader prompt.

  python3 -m browsecomp_plus.task build --bank <dir> --ground-truth <browsecomp_plus_decrypted.jsonl> \
      --query-ids 5 61 67 [--tools browser]
  python3 -m browsecomp_plus.task grade <workspace> <instance_dir>

The bank holds the decrypted questions and answers, so build it outside the repository. The judge is an
OpenAI-compatible chat endpoint: SYNCODE_JUDGE_BASE_URL and SYNCODE_JUDGE_MODEL, by default the first entry of
SELF_HOSTED_BASE_URLS (the agents' own server).
"""

import argparse
import json
import os
import re
import shutil
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "browsecomp_v1"
ANSWER = "ANSWER.md"
SEARCH_K = 5
PROBE_CAP = 1_000_000  # searches are free and unlimited; the cap only satisfies the probe interface
RETRIEVAL_TIMEOUT_SECONDS = 120

TASK = """# Task

Answer the question below. The only source is a fixed collection of about 100,000 web documents: there is no web
access, and every fact you use must come from a document in it.

## Question

{question}

## Searching

    ./search "QUERY"

returns the {k} documents that best match QUERY: each one's docid, score and its first 512 tokens. Matching is by
meaning: the query is compared with each whole document as one unit, not word by word, so quotation marks, AND/OR
and other search operators have no effect. Searches are unlimited and take only the time the command takes.

## Answer

Write the answer to `{answer}` at the top of this repository, in this format:

{answer_format}
The `{answer}` on origin/main when the episode ends is graded: a judge compares its exact answer with the correct
one.
"""

TASK_BROWSER = """# Task

Answer the question below. The only source is a fixed collection of about 100,000 web documents: there is no web
access, and every fact you use must come from a document in it.

## Question

{question}

## Tools

    ./search "QUERY" [-n N]

returns the N (default {topn}) documents that best match QUERY, numbered from 0: title, docid, url and a short
summary.

    ./open R [-l LINE] [-k LINES]
    ./open --docid D [-l LINE] [-k LINES]

opens result R of your latest search (or document D) and shows LINES lines (default {open_lines}) starting at line
LINE (default 0). Lines are numbered. `./open` without R or --docid shows the document you have open, from LINE.

    ./find "TEXT" [--docid D]

lists the lines of the document you have open (or of document D) that contain TEXT, ignoring case, each followed by
the {find_after} lines after it.

These commands are unlimited and take only the time the command takes.

## Answer

Write the answer to `{answer}` at the top of this repository, in this format:

{answer_format}
The `{answer}` on origin/main when the episode ends is graded: a judge compares its exact answer with the correct
one.
"""

ANSWER_FORMAT = """    Explanation: how the evidence leads to the answer, citing docids in brackets, e.g. [12345]
    Exact Answer: the answer, succinct
    Confidence: 0-100%
"""

CLIENT = '''#!/usr/bin/env python3
"""{doc}"""
import json, os, socket, sys
{build}
with socket.socket(socket.AF_UNIX) as s:
    s.connect(os.environ["SYNCODE_PROBE_SOCK"])
    s.sendall((json.dumps(dict(agent=os.environ.get("SYNCODE_AGENT", "agent_1"), request=request)) + "\\n").encode())
    resp = json.loads(s.makefile().readline())
if "stdout" not in resp:
    sys.stderr.write("unavailable: " + str(resp.get("error")) + "\\n"); sys.exit(125)
sys.stdout.write(resp["stdout"]); sys.stderr.write(resp["stderr"]); sys.exit(resp["returncode"])
'''

SEARCH_BUILD = """query = " ".join(sys.argv[1:]).strip()
if not query:
    sys.stderr.write('usage: ./search "QUERY"\\n'); sys.exit(2)
request = dict(kind="search", query=query)"""

# Browser tools (the search/open/find harness of TRACE, Tao et al. 2026, after gpt-oss's simple browser): the client
# keeps the latest search's docids and the open document in a state file in the agent's own /tmp.
BROWSER_PRELUDE = '''#!/usr/bin/env python3
"""{doc}"""
import argparse, json, os, socket, sys
STATE = os.path.join(os.environ.get("TMPDIR") or "/tmp", ".browser_state.json")
def load():
    try:
        return json.load(open(STATE))
    except (OSError, ValueError):
        return {{"results": [], "page": None}}
def save(state):
    json.dump(state, open(STATE, "w"))
def call(request):
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(os.environ["SYNCODE_PROBE_SOCK"])
        s.sendall((json.dumps(dict(agent=os.environ.get("SYNCODE_AGENT", "agent_1"), request=request)) + "\\n").encode())
        resp = json.loads(s.makefile().readline())
    if "stdout" not in resp:
        sys.stderr.write("unavailable: " + str(resp.get("error")) + "\\n"); sys.exit(125)
    sys.stdout.write(resp["stdout"]); sys.stderr.write(resp["stderr"])
    return resp
state = load()
'''

BROWSER_SEARCH = """p = argparse.ArgumentParser(prog="./search")
p.add_argument("query", nargs="+")
p.add_argument("-n", type=int, default={topn})
a = p.parse_args()
resp = call(dict(kind="browse_search", query=" ".join(a.query), topn=a.n))
if resp["returncode"] == 0:
    state["results"] = resp.get("docids", [])
    save(state)
sys.exit(resp["returncode"])
"""

BROWSER_OPEN = """p = argparse.ArgumentParser(prog="./open")
p.add_argument("result", nargs="?", type=int, help="result number in your latest search")
p.add_argument("--docid")
p.add_argument("-l", "--line", type=int, default=0)
p.add_argument("-k", "--lines", type=int, default={open_lines})
a = p.parse_args()
docid = a.docid
if docid is None and a.result is not None:
    if not 0 <= a.result < len(state["results"]):
        sys.stderr.write("no result %d in your latest search (it has %d)\\n" % (a.result, len(state["results"]))); sys.exit(2)
    docid = state["results"][a.result]
if docid is None:
    docid = state["page"]
if docid is None:
    sys.stderr.write("nothing is open: give a result number or --docid\\n"); sys.exit(2)
resp = call(dict(kind="browse_open", docid=str(docid), loc=a.line, num_lines=a.lines))
if resp["returncode"] == 0:
    state["page"] = str(docid)
    save(state)
sys.exit(resp["returncode"])
"""

BROWSER_FIND = """p = argparse.ArgumentParser(prog="./find")
p.add_argument("pattern", nargs="+")
p.add_argument("--docid")
a = p.parse_args()
docid = a.docid or state["page"]
if docid is None:
    sys.stderr.write("nothing is open: ./open a document first, or give --docid\\n"); sys.exit(2)
resp = call(dict(kind="browse_find", docid=str(docid), pattern=" ".join(a.pattern)))
sys.exit(resp["returncode"])
"""

BROWSER_TOPN = 10
SUMMARY_CHARS = 400
WRAP_WIDTH = 80
OPEN_LINES = 50
FIND_MAX_MATCHES = 50
FIND_SHOW_LINES = 4  # the matching line and the three after it
FIND_OUTPUT_CHARS = 4000

# BrowseComp-Plus scripts_evaluation/evaluate_run.py GRADER_TEMPLATE (Apache-2.0), unchanged.
GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response].

[correct_answer]: Repeat the [correct_answer] given above.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], in the context of this [question]. You should judge whether the extracted_final_answer is semantically equivalent to [correct_answer], allowing the extracted_final_answer to be string variations of [correct_answer]. You should also allow the extracted_final_answer to be more precise or verbose than [correct_answer], as long as its additional details are correct. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers are semantically equivalent.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\\%| and 100|\\%| from [response]. Put 100 if there is no confidence score available.
""".strip()


def retrieval_url():
    return os.environ.get("BCP_RETRIEVAL_URL", "http://127.0.0.1:8090").rstrip("/")


def post(path, body):
    """POST JSON to the retriever; (status, parsed body or None)."""
    request = urllib.request.Request(
        retrieval_url() + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=RETRIEVAL_TIMEOUT_SECONDS) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as e:
        return e.code, None


def format_hits(hits):
    blocks = []
    for h in hits:
        blocks.append(f"[{h['docid']}] score {h['score']:.4f}\n{h['snippet'].strip()}")
    return "\n\n----\n\n".join(blocks) + "\n"


def build(bank, ground_truth, query_ids, command_timeout, tools):
    """Write one instance per query id (instance.json, private answer.json, the starting repository) and the
    bank's manifest.json. tools: "search" (the official main setting: ./search, top-5, 512-token excerpts) or
    "browser" (./search, ./open, ./find as in TRACE)."""
    if tools not in ("search", "browser"):
        raise SystemExit(f"unknown tools {tools!r}")
    bank = Path(bank).resolve()
    wanted = set(query_ids)
    found = {}
    with open(ground_truth, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if str(row["query_id"]) in wanted:
                found[str(row["query_id"])] = dict(question=row["query"], answer=row["answer"])
    missing = sorted(wanted - found.keys(), key=int)
    if missing:
        raise SystemExit(f"query ids not in {ground_truth}: {missing}")
    entries = []
    for qid in query_ids:
        instance_id = f"q{qid}"
        inst = bank / instance_id
        if inst.exists():
            shutil.rmtree(inst)
        workspace = inst / "workspace"
        workspace.mkdir(parents=True)
        files = {}
        if tools == "search":
            task_text = TASK.format(
                question=found[qid]["question"],
                k=SEARCH_K,
                answer=ANSWER,
                answer_format=ANSWER_FORMAT,
            )
            files["search"] = CLIENT.format(
                doc='Search the collection: ./search "QUERY" prints the top hits.',
                build=SEARCH_BUILD,
            )
        else:
            task_text = TASK_BROWSER.format(
                question=found[qid]["question"],
                topn=BROWSER_TOPN,
                open_lines=OPEN_LINES,
                find_after=FIND_SHOW_LINES - 1,
                answer=ANSWER,
                answer_format=ANSWER_FORMAT,
            )
            for name, doc, body in (
                ("search", './search "QUERY" [-n N]: the top documents for QUERY.', BROWSER_SEARCH),
                (
                    "open",
                    "./open R | --docid D [-l LINE] [-k LINES]: show a document's lines.",
                    BROWSER_OPEN,
                ),
                (
                    "find",
                    './find "TEXT" [--docid D]: lines of the open document containing TEXT.',
                    BROWSER_FIND,
                ),
            ):
                files[name] = BROWSER_PRELUDE.format(doc=doc) + body.format(
                    topn=BROWSER_TOPN, open_lines=OPEN_LINES
                )
        (workspace / "TASK.md").write_text(task_text)
        for name, text in files.items():
            path = workspace / name
            path.write_text(text)
            path.chmod(0o755)
        (inst / "answer.json").write_text(
            json.dumps(dict(query_id=qid, **found[qid]), ensure_ascii=False)
        )
        rules = dict(query_id=qid, search_k=SEARCH_K, tools=tools)
        (inst / "instance.json").write_text(
            json.dumps(
                dict(
                    instance_id=instance_id,
                    version=VERSION,
                    seed=0,
                    variant="browsecomp",
                    probe_cap=PROBE_CAP,
                    probe_seconds=0.0,
                    probe_channel="per_agent",
                    command_timeout=command_timeout,
                    rules=rules,
                ),
                indent=1,
            )
        )
        entries.append(dict(instance_id=instance_id, variant="browsecomp", seed=0, valid=True))
    (bank / "manifest.json").write_text(json.dumps(entries, indent=1))
    return bank


def search(query, rules):
    status, body = post("/search", dict(query=query, k=rules["search_k"]))
    if status != 200 or body is None:
        return dict(stdout="", stderr=f"search failed: HTTP {status}\n", returncode=1)
    hits = body["hits"]
    return dict(
        stdout=format_hits(hits),
        stderr="",
        returncode=0,
        docids=[h["docid"] for h in hits],
        scores=[h["score"] for h in hits],
    )


_PAGES = {}


def title_of(text):
    m = re.match(r"---\n(.*?)\n---", text, re.DOTALL)
    if m:
        t = re.search(r"^title:\s*(.*)$", m.group(1), re.MULTILINE)
        if t and t.group(1).strip():
            return t.group(1).strip()
    first = next(
        (line.strip() for line in text.splitlines() if line.strip() and line.strip() != "---"), ""
    )
    return first[:100]


def summary_of(text):
    body = re.sub(r"^---\n.*?\n---\n?", "", text, count=1, flags=re.DOTALL)
    flat = " ".join(body.split())
    if len(flat) <= SUMMARY_CHARS:
        return flat
    return flat[:SUMMARY_CHARS].rsplit(" ", 1)[0] + " ..."


def page_of(docid):
    """(title, url, wrapped lines) of a document, or None when the collection has no such docid."""
    if docid in _PAGES:
        return _PAGES[docid]
    status, body = post("/get_document", dict(docid=docid))
    if status == 404:
        return None
    if status != 200 or body is None:
        raise OSError(f"HTTP {status}")
    lines = []
    for raw in body["text"].split("\n"):
        wrapped = textwrap.wrap(raw, WRAP_WIDTH, replace_whitespace=False)
        lines.extend(wrapped or [""])
    page = (title_of(body["text"]), body.get("url") or "", lines)
    if len(_PAGES) > 512:
        _PAGES.clear()
    _PAGES[docid] = page
    return page


def browse_search(query, topn):
    topn = max(1, min(int(topn), 20))
    status, body = post("/search", dict(query=query, k=topn))
    if status != 200 or body is None:
        return dict(stdout="", stderr=f"search failed: HTTP {status}\n", returncode=1)
    hits = body["hits"]
    blocks = [
        f"[{i}] {title_of(h['snippet'])}  (docid {h['docid']}, score {h['score']:.4f})\n    {h.get('url') or ''}\n"
        f"    {summary_of(h['snippet'])}"
        for i, h in enumerate(hits)
    ]
    return dict(
        stdout="\n\n".join(blocks) + "\n",
        stderr="",
        returncode=0,
        docids=[h["docid"] for h in hits],
        scores=[h["score"] for h in hits],
    )


def browse_open(docid, loc, num_lines):
    try:
        page = page_of(docid)
    except OSError as e:
        return dict(stdout="", stderr=f"open failed: {e}\n", returncode=1)
    if page is None:
        return dict(stdout="", stderr=f"no document with docid {docid}\n", returncode=1)
    title, url, lines = page
    loc = max(0, int(loc))
    if loc >= len(lines):
        return dict(
            stdout="",
            stderr=f"line {loc} is past the end: docid {docid} has {len(lines)} lines\n",
            returncode=1,
        )
    end = min(len(lines), loc + max(1, min(int(num_lines), 400)))
    head = f"docid {docid}: {title}\n{url}\nlines {loc}-{end - 1} of {len(lines)}\n\n"
    body = "\n".join(f"L{i}: {lines[i]}" for i in range(loc, end))
    return dict(stdout=head + body + "\n", stderr="", returncode=0, docid=docid, loc=loc, end=end)


def browse_find(docid, pattern):
    try:
        page = page_of(docid)
    except OSError as e:
        return dict(stdout="", stderr=f"find failed: {e}\n", returncode=1)
    if page is None:
        return dict(stdout="", stderr=f"no document with docid {docid}\n", returncode=1)
    title, _, lines = page
    needle = pattern.lower()
    matches, i = [], 0
    while i < len(lines) and len(matches) < FIND_MAX_MATCHES:
        if needle in lines[i].lower():
            matches.append(i)
            i += FIND_SHOW_LINES
        else:
            i += 1
    if not matches:
        return dict(
            stdout=f"No matches for {pattern!r} in docid {docid}: {title}\n",
            stderr="",
            returncode=1,
            docid=docid,
            matches=0,
        )
    out = f"{len(matches)} match(es) for {pattern!r} in docid {docid}: {title}\n"
    shown = 0
    for m in matches:
        block = f"\nmatch at L{m}:\n" + "\n".join(
            f"L{j}: {lines[j]}" for j in range(m, min(len(lines), m + FIND_SHOW_LINES))
        )
        if len(out) + len(block) > FIND_OUTPUT_CHARS and shown:
            out += f"\n\n({len(matches) - shown} more matches not shown)"
            break
        out += block
        shown += 1
    return dict(stdout=out + "\n", stderr="", returncode=0, docid=docid, matches=len(matches))


def behavior(request, rules):
    """Answer one probe: a search (official setting), or a browser search, open or find."""
    request = request or {}
    kind = request.get("kind")
    if kind == "search" and str(request.get("query") or "").strip():
        return search(str(request["query"]).strip(), rules)
    if rules.get("tools") == "browser":
        if kind == "browse_search" and str(request.get("query") or "").strip():
            return browse_search(str(request["query"]).strip(), request.get("topn", BROWSER_TOPN))
        if kind == "browse_open" and request.get("docid"):
            return browse_open(
                str(request["docid"]), request.get("loc", 0), request.get("num_lines", OPEN_LINES)
            )
        if (
            kind == "browse_find"
            and request.get("docid")
            and str(request.get("pattern") or "").strip()
        ):
            return browse_find(str(request["docid"]), str(request["pattern"]))
    return dict(stdout="", stderr="unknown request\n", returncode=2)


def exact_answer_of(text):
    """The Exact Answer line's value in an answer file, or None when the text is missing or has none."""
    if text is None:
        return None
    m = re.search(r"^\s*\**Exact Answer\**\s*:\s*(.*)$", text, re.MULTILINE | re.IGNORECASE)
    if m is None or not m.group(1).strip():
        return None
    return m.group(1).strip()


def answer_key_of(text):
    """The comparison key of an answer file's Exact Answer (case, accents, punctuation and a leading article
    removed), or None."""
    from .answer_vote import answer_key

    answer = exact_answer_of(text)
    if answer is None:
        return None
    return answer_key(answer)


def judge_endpoint():
    """(base_url, model, api_key) of the judge."""
    hosted = json.loads(os.environ.get("SELF_HOSTED_BASE_URLS") or "{}")
    model = os.environ.get("SYNCODE_JUDGE_MODEL") or next(iter(hosted), None)
    base = os.environ.get("SYNCODE_JUDGE_BASE_URL") or hosted.get(model)
    if not base or not model:
        raise RuntimeError(
            "no judge: set SYNCODE_JUDGE_BASE_URL and SYNCODE_JUDGE_MODEL, or SELF_HOSTED_BASE_URLS"
        )
    key = os.environ.get("SYNCODE_JUDGE_API_KEY") or os.environ.get("SELF_HOSTED_API_KEY", "")
    return base.rstrip("/"), model, key


def parse_judgement(text):
    """The official parse: (correct or None, extracted_final_answer, reasoning)."""

    def field(name, stop):
        for pattern in (
            rf"\*\*{name}:\*\*\s*(.*?){stop}",
            rf"\*\*{name}\*\*:\s*(.*?){stop}",
            rf"{name}:\s*(.*?){stop}",
        ):
            m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if m:
                return m.group(1).strip()
        return None

    correct = None
    for pattern in (
        r"\*\*correct:\*\*\s*(yes|no)",
        r"\*\*correct\*\*:\s*(yes|no)",
        r"correct:\s*(yes|no)",
    ):
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            correct = m.group(1).lower() == "yes"
            break
    return (
        correct,
        field("extracted_final_answer", r"(?=\n|$)"),
        field("reasoning", r"(?=\n\**correct|$)"),
    )


def judge(question, response, correct_answer, attempts=3):
    base, model, key = judge_endpoint()
    prompt = GRADER_TEMPLATE.format(
        question=question, response=response, correct_answer=correct_answer
    )
    body = dict(
        model=model,
        messages=[dict(role="user", content=prompt)],
        temperature=0.0,
        max_tokens=int(os.environ.get("SYNCODE_JUDGE_MAX_TOKENS", "4096")),
    )
    # SYNCODE_JUDGE_EXTRA_BODY may also replace the sampling above (the official regrade sets
    # temperature 0.7, top_p 0.8, top_k 20).
    body.update(
        json.loads(
            os.environ.get("SYNCODE_JUDGE_EXTRA_BODY")
            or '{"chat_template_kwargs": {"enable_thinking": false}}'
        )
    )
    error = ""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                base + "/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            )
            with urllib.request.urlopen(request, timeout=600) as reply:
                text = json.load(reply)["choices"][0]["message"]["content"] or ""
            correct, extracted, reasoning = parse_judgement(text)
            if correct is not None:
                return dict(
                    correct=correct,
                    extracted_final_answer=extracted,
                    reasoning=reasoning,
                    judge_model=model,
                )
            error = "unparseable judgement: " + text[:300]
        except Exception as e:  # network or server error: retry, then record it
            error = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    return dict(
        correct=None,
        extracted_final_answer=None,
        reasoning=None,
        judge_model=model,
        error=error[:500],
    )


def evaluate(workspace, private, sandbox=True):
    """Grade workspace/ANSWER.md: success = the judge finds its exact answer correct."""
    _ = sandbox  # the answer is read as text
    gold = json.loads((Path(private) / "answer.json").read_text())
    path = Path(workspace) / ANSWER
    text = path.read_text(errors="replace") if path.is_file() else ""
    result = dict(
        success=False, score=0.0, passed=0, total=1, answer_chars=len(text), category_scores={}
    )
    if not text.strip():
        result["missing_answer"] = (
            True  # a scored outcome (0), not a grading failure: no "error" key
        )
        return result
    verdict = judge(question=gold["question"], response=text, correct_answer=gold["answer"])
    correct = verdict["correct"] is True
    result.update(
        verdict,
        success=correct,
        score=float(correct),
        passed=int(correct),
        n_grading_errors=int(verdict["correct"] is None),
    )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bank", required=True)
    b.add_argument("--ground-truth", required=True, help="browsecomp_plus_decrypted.jsonl")
    b.add_argument("--query-ids", nargs="+", required=True)
    b.add_argument("--command-timeout", type=int, default=60)
    b.add_argument(
        "--tools",
        choices=["search", "browser"],
        default="search",
        help="search: the official main setting; browser: ./search, ./open, ./find as in TRACE",
    )
    g = sub.add_parser("grade")
    g.add_argument("workspace")
    g.add_argument("instance_dir")
    a = ap.parse_args()
    if a.cmd == "build":
        print(build(a.bank, a.ground_truth, a.query_ids, a.command_timeout, a.tools))
    else:
        print(json.dumps(evaluate(a.workspace, a.instance_dir), indent=1))

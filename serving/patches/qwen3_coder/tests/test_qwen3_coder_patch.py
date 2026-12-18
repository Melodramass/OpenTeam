"""The patched Qwen3-Coder detector against the stock v0.5.23 one.

- Clean generations (no markup in values): patched == stock, streaming and non-streaming.
- Values that contain the format's own markup: patched returns them intact; stock is shown to cut them.
- Streaming in random pieces (and one character at a time) == non-streaming, for every case.
"""

import json
import random
import time

import pytest

from sglang.srt.entrypoints.openai.protocol import Tool

TOOLS = [
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                        "intent": {"type": "string"},
                    },
                    "required": ["command"],
                },
            },
        }
    ),
    Tool.model_validate(
        {
            "type": "function",
            "function": {
                "name": "read_notifications",
                "parameters": {"type": "object", "properties": {"note": {"type": "string"}}},
            },
        }
    ),
]


def call(name, *params):
    """One tool call exactly as the Qwen3.8 chat template writes it."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params)
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def nonstream(cls, text):
    result = cls().detect_and_parse(text, TOOLS)
    calls = {c.tool_index: (c.name, json.loads(c.parameters)) for c in result.calls}
    return result.normal_text, calls


def stream(cls, text, sizes):
    """Feed `text` in pieces of the given sizes, then finish(); merge the deltas as a client would."""
    detector = cls()
    pieces, i = [], 0
    for n in sizes:
        if i >= len(text):
            break
        pieces.append(text[i : i + n])
        i += n
    if i < len(text):
        pieces.append(text[i:])
    normal, merged = "", {}
    results = [detector.parse_streaming_increment(p, TOOLS) for p in pieces]
    results.append(detector.finish(TOOLS))
    for r in results:
        normal += r.normal_text
        for item in r.calls:
            entry = merged.setdefault(item.tool_index, [None, ""])
            if item.name:
                entry[0] = item.name
            entry[1] += item.parameters
    return normal, {k: (name, json.loads(params)) for k, (name, params) in merged.items()}


def random_sizes(seed, text):
    rng = random.Random(seed)
    return [rng.randint(1, 12) for _ in range(len(text))]


CFG = """mkdir -p /opt/pbench/cfg && cat > /opt/pbench/cfg/std.cfg <<'EOF'
<?xml version="1.0"?>
<def format="2">
  <function name="myfunc">
    <leak-ignore/>
    <noreturn>false</noreturn>
    <arg nr="1"><not-null/></arg>
  </function>
  <function name="exit"><noreturn>true</noreturn></function>
</def>
EOF
cd /tmp/p2 && /opt/pbench/executable t.c; echo "exit=$?\""""

# (case id, generation text, expected {index: (name, args)}) for values that carry the format's markup.
MARKUP_CASES = [
    ("cfg_function_close", call("bash", ("command", CFG)), {0: ("bash", {"command": CFG})}),
    (
        "agent_28_compact",
        call("bash", ("command", '<library><functions><function name="myfunc"><leak-ignore/></function></functions></library>'), ("intent", "probe")),
        {0: ("bash", {"command": '<library><functions><function name="myfunc"><leak-ignore/></function></functions></library>', "intent": "probe"})},
    ),
    (
        "pretty_function_then_functions",
        call("bash", ("command", "cat > a.xml <<'EOF'\n<functions>\n  <function name=\"f\">\n  </function>\n</functions>\nEOF")),
        {0: ("bash", {"command": "cat > a.xml <<'EOF'\n<functions>\n  <function name=\"f\">\n  </function>\n</functions>\nEOF"})},
    ),
    (
        "value_ends_with_function_close",
        call("bash", ("command", "printf '<function name=\"g\">\\n'\n</function>")),
        {0: ("bash", {"command": "printf '<function name=\"g\">\\n'\n</function>"})},
    ),
    (
        "inline_parameter_close",
        call("bash", ("command", "echo '</parameter> is a tag'"), ("timeout", "30")),
        {0: ("bash", {"command": "echo '</parameter> is a tag'", "timeout": 30})},
    ),
    (
        "parameter_close_on_own_line_then_text",
        call("bash", ("command", "cat <<'EOF'\n</parameter>\nnot a tag\nEOF")),
        {0: ("bash", {"command": "cat <<'EOF'\n</parameter>\nnot a tag\nEOF"})},
    ),
    (
        "inline_parameter_open",
        call("bash", ("command", "grep -n '<parameter=command>' notes.md")),
        {0: ("bash", {"command": "grep -n '<parameter=command>' notes.md"})},
    ),
    (
        "tool_call_tags_in_value",
        call("bash", ("command", "echo '<tool_call></tool_call>' > t.txt")),
        {0: ("bash", {"command": "echo '<tool_call></tool_call>' > t.txt"})},
    ),
    (
        "markup_then_second_call",
        call("bash", ("command", "echo '</function>'")) + "\n" + call("read_notifications", ("note", "x")),
        {0: ("bash", {"command": "echo '</function>'"}), 1: ("read_notifications", {"note": "x"})},
    ),
]

# Generations with no markup in values: the patch must not change anything.
CLEAN_CASES = [
    ("single", call("bash", ("command", "ls -la"))),
    ("typed", call("bash", ("command", "sleep 1"), ("timeout", "45"), ("intent", "wait"))),
    ("multiline", call("bash", ("command", "cd /workspace\nfor f in *.c; do echo $f; done\nmake -j8"))),
    ("angles", call("bash", ("command", "echo 'a<b' > f && cat < f && test 1 -lt 2"))),
    ("text_before", "Let me look.\n\n" + call("bash", ("command", "pwd"))),
    ("two_calls", call("bash", ("command", "a")) + "\n" + call("bash", ("command", "b"))),
    ("no_params", "<tool_call>\n<function=read_notifications>\n</function>\n</tool_call>"),
    ("missing_param_close_before_function", "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</function>\n</tool_call>"),
    ("missing_param_close_between", "<tool_call>\n<function=bash>\n<parameter=command>\nls\n<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>"),
    ("missing_tool_call_close", "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>"),
    ("null_value", call("bash", ("command", "true"), ("intent", "null"))),
]

# Generations cut off by the token limit: values run to the end, as the stock regex's `$` does.
TRUNCATED_CASES = [
    ("cut_in_value", "<tool_call>\n<function=bash>\n<parameter=command>\nls -la /tmp"),
    ("cut_in_close_tag", "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</param"),
    ("cut_after_param_close", "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n"),
]


@pytest.mark.parametrize("case_id,text", CLEAN_CASES, ids=[c[0] for c in CLEAN_CASES])
def test_clean_nonstream_unchanged(case_id, text, orig_cls, patched_cls):
    assert nonstream(patched_cls, text) == nonstream(orig_cls, text)


@pytest.mark.parametrize("case_id,text", CLEAN_CASES, ids=[c[0] for c in CLEAN_CASES])
def test_clean_stream_unchanged(case_id, text, orig_cls, patched_cls):
    whole = [len(text)]
    assert stream(patched_cls, text, whole) == stream(orig_cls, text, whole)


@pytest.mark.parametrize("case_id,text", TRUNCATED_CASES, ids=[c[0] for c in TRUNCATED_CASES])
def test_truncated_nonstream_unchanged(case_id, text, orig_cls, patched_cls):
    assert nonstream(patched_cls, text) == nonstream(orig_cls, text)


@pytest.mark.parametrize("case_id,text,expected", MARKUP_CASES, ids=[c[0] for c in MARKUP_CASES])
def test_markup_in_values_survives(case_id, text, expected, patched_cls):
    assert nonstream(patched_cls, text) == ("", expected)


@pytest.mark.parametrize("case_id,text,expected", MARKUP_CASES, ids=[c[0] for c in MARKUP_CASES])
def test_stock_parser_cuts_markup(case_id, text, expected, orig_cls):
    """The bug the patch fixes is real in the stock parser (streaming or not) for each markup case."""
    broken = nonstream(orig_cls, text) != ("", expected) or stream(orig_cls, text, [len(text)])[1] != expected
    if case_id in ("tool_call_tags_in_value", "inline_parameter_open"):
        pytest.skip("stock parser happens to handle this one; kept as a regression case for the patch")
    assert broken


ALL_TEXTS = (
    [(c[0], c[1]) for c in CLEAN_CASES]
    + [(c[0], c[1]) for c in MARKUP_CASES]
    + [(c[0], c[1]) for c in TRUNCATED_CASES]
)


@pytest.mark.parametrize("case_id,text", ALL_TEXTS, ids=[c[0] for c in ALL_TEXTS])
def test_streaming_matches_nonstream(case_id, text, patched_cls):
    expected_calls = nonstream(patched_cls, text)[1]
    for seed in range(40):
        assert stream(patched_cls, text, random_sizes(seed, text))[1] == expected_calls, seed
    assert stream(patched_cls, text, [1] * len(text))[1] == expected_calls


def test_streamed_normal_text(patched_cls, orig_cls):
    text = "I will check the file.\n\n" + call("bash", ("command", "cat f"))
    for seed in range(10):
        normal, _ = stream(patched_cls, text, random_sizes(seed, text))
        assert normal.strip() == "I will check the file."
    assert stream(patched_cls, text, [len(text)])[0] == stream(orig_cls, text, [len(text)])[0]


def test_plain_text_without_tool_call(patched_cls):
    text = "No tool needed: a < b and </function> appear in prose."
    assert nonstream(patched_cls, text) == (text, {})
    normal, calls = stream(patched_cls, text, random_sizes(0, text))
    assert calls == {} and normal == text


def test_truncated_streaming_closes_call(patched_cls):
    text = "<tool_call>\n<function=bash>\n<parameter=command>\nls -la /tmp"
    assert stream(patched_cls, text, random_sizes(1, text))[1] == {0: ("bash", {"command": "ls -la /tmp"})}


def test_value_is_released_once_end_is_confirmed(patched_cls):
    """Streaming holds a value only until the text after `</parameter>` confirms it."""
    detector = patched_cls()
    head = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n"
    first = detector.parse_streaming_increment(head, TOOLS)
    assert [c.parameters for c in first.calls if c.parameters] == []
    second = detector.parse_streaming_increment("</function>\n</tool_call>", TOOLS)
    assert "".join(c.parameters for c in second.calls) == '{"command": "ls"}'


@pytest.mark.xfail(strict=True, reason="known limit: a value containing a complete confirmed ending")
def test_known_limit_full_ending_inside_value(patched_cls):
    value = "cat <<'EOF'\n</parameter>\n<parameter=x>\nEOF"
    assert nonstream(patched_cls, call("bash", ("command", value)))[1] == {0: ("bash", {"command": value})}


def test_long_value_streams_in_linear_time(patched_cls):
    """A 200 KB heredoc streamed 4 characters at a time (a long file write) stays fast."""
    value = "cat > big.c <<'EOF'\n" + ("int f(int x) { return x < 3 ? x : f(x - 1); }\n" * 4400) + "EOF"
    text = call("bash", ("command", value))
    start = time.perf_counter()
    _, calls = stream(patched_cls, text, [4] * len(text))
    assert calls == {0: ("bash", {"command": value})}
    assert time.perf_counter() - start < 20

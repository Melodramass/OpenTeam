"""Replay real tool calls through the stock and patched detectors.

Usage: python tests/replay_corpus.py RUN.jsonl [RUN.jsonl ...] [--limit N]

Each `tool_call_invoked` event's arguments are written back in the Qwen3.8 chat-template format, parsed
non-streaming and streaming (random pieces), and compared with the original arguments. Reports, per
detector, how many calls come back exactly, and lists the patched detector's misses.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conftest  # noqa: E402  (sets up sglang and loads both detectors)
from test_qwen3_coder_patch import TOOLS, nonstream, random_sizes, stream  # noqa: E402

MARKUP = ("</parameter>", "<parameter=", "</function>", "<function=", "<tool_call>", "</tool_call>")


def encode(name, args):
    body = "".join(
        f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in args.items()
    )
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def normalize(args):
    return {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in args.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--limit", type=int, default=0, help="max calls per run file (0 = all)")
    a = ap.parse_args()
    stats = {"calls": 0, "with_markup": 0, "patched_ok": 0, "patched_stream_ok": 0, "stock_ok": 0, "agree_clean": 0, "clean": 0}
    misses = []
    for run in a.runs:
        n = 0
        for line in open(run):
            if '"tool_call_invoked"' not in line:
                continue
            e = json.loads(line)
            args = e.get("arguments")
            if not isinstance(args, dict) or not args:
                continue
            name = e.get("tool_name", "bash")
            if any("\n" in k or ">" in k for k in args):
                continue
            want = normalize(args)
            # The template strips one leading and one trailing newline from each value.
            if any(v.startswith("\n") or v.endswith("\n") for v in want.values()):
                want = {k: v.strip("\n") if (v.startswith("\n") or v.endswith("\n")) else v for k, v in want.items()}
                args = want
            text = encode(name, args)
            stats["calls"] += 1
            markup = any(m in v for v in want.values() for m in MARKUP)
            stats["with_markup"] += markup

            def got(detector_cls, streaming=False, seed=0):
                if streaming:
                    calls = stream(detector_cls, text, random_sizes(seed, text))[1]
                else:
                    calls = nonstream(detector_cls, text)[1]
                if len(calls) != 1:
                    return None
                (call_name, call_args), = calls.values()
                return call_name, normalize(call_args)

            patched = got(conftest.PATCHED.Qwen3CoderDetector)
            stock = got(conftest.ORIG.Qwen3CoderDetector)
            ok = patched == (name, want)
            stats["patched_ok"] += ok
            stats["stock_ok"] += stock == (name, want)
            stats["patched_stream_ok"] += got(conftest.PATCHED.Qwen3CoderDetector, True, stats["calls"]) == (name, want)
            if not markup:
                stats["clean"] += 1
                stats["agree_clean"] += patched == stock
            if not ok and len(misses) < 10:
                misses.append((run, name, {k: v[:200] for k, v in want.items()}, patched))
            n += 1
            if a.limit and n >= a.limit:
                break
    print(json.dumps(stats, indent=1))
    for m in misses:
        print("MISS", m)
    return 0 if stats["patched_ok"] == stats["calls"] == stats["patched_stream_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

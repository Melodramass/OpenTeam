#!/usr/bin/env python3
"""Run an interactive Claude Code session under a pty, unattended, until a deadline.

The first prompt is passed as Claude Code's positional argument. While it runs, a line written to --nudge-file is
typed into the session (then the file is removed). The terminal output goes to --screen, up to 512 MiB (the
session transcripts under CLAUDE_CONFIG_DIR are the record; the screen is for debugging). At the deadline the
session gets two Ctrl-C and is then killed.

Approval dialogs ("Do you want to proceed?  1. Yes  2. No") are answered Yes, as the operator of a
--dangerously-skip-permissions session would. Some checks (e.g. "Dangerous rm operation on '*'") ask even in bypass
mode, and a teammate's dialog shows in the lead's terminal: unanswered, it blocks that teammate for the rest of the
run. Each approval is logged to stderr.
"""
import argparse
import fcntl
import os
import pty
import re
import select
import signal
import struct
import sys
import termios
import time

SCREEN_LIMIT = 512 * 2**20
ANSI = re.compile(rb"\x1b\[[0-9;?<>=]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\\\)|\x1b[()][A-Za-z0-9]|\x1b[=>78]")
# Whitespace is dropped before matching: the terminal renders by cursor moves, so words arrive without spaces.
DIALOG = re.compile(r"Doyouwantto[^?]{0,120}\?.{0,600}?❯1\.Yes", re.S)
SOURCE = re.compile(r"(Bashcommand·fromthe\w+agent|[A-Z][a-z]+(?:command|file)?·fromthe\w+agent)")

APPROVE_KEY = os.environ.get("CC_APPROVE_KEY", "1").encode().decode("unicode_escape").encode()


def plain(data):
    return re.sub(r"\s+", "", ANSI.sub(b"", data).decode("utf-8", "replace"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--nudge-file", required=True)
    ap.add_argument("--screen", required=True)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = [c for c in a.command if c != "--"] + [open(a.prompt_file).read()]
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(command[0], command)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 200, 0, 0))
    written = 0
    tail = ""  # recent screen text (plain), searched for approval dialogs
    answered_at = 0.0
    with open(a.screen, "ab") as screen:
        while time.time() < a.deadline:
            ready, _, _ = select.select([fd], [], [], 1.0)
            if ready:
                try:
                    data = os.read(fd, 65536)
                except OSError:  # the session exited
                    break
                if written < SCREEN_LIMIT:
                    screen.write(data)
                    screen.flush()
                    written += len(data)
                tail = (tail + plain(data))[-20000:]
                match = DIALOG.search(tail)
                if match and time.time() - answered_at > 2:
                    source = SOURCE.findall(tail[max(0, match.start() - 3000):match.start()])
                    time.sleep(1)  # let the dialog take input focus first
                    os.write(fd, APPROVE_KEY)
                    answered_at = time.time()
                    tail = ""  # a later redraw of the same dialog must not count again until it reappears
                    print(f"[cc_driver] {time.strftime('%H:%M:%S')} approved: {source[-1] if source else '?'} "
                          f"{match.group(0)[:200]}", file=sys.stderr, flush=True)
            if os.path.exists(a.nudge_file):
                text = open(a.nudge_file).read().strip().replace("\n", " ")
                os.remove(a.nudge_file)
                os.write(fd, text.encode())
                time.sleep(0.5)
                os.write(fd, b"\r")
                print(f"[cc_driver] {time.strftime('%H:%M:%S')} typed: {text}", file=sys.stderr, flush=True)
        else:
            for _ in range(2):
                os.write(fd, b"\x03")
                time.sleep(1)
    try:
        os.kill(pid, signal.SIGTERM)
        time.sleep(5)
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    _, status = os.waitpid(pid, 0)
    sys.exit(os.waitstatus_to_exitcode(status))


if __name__ == "__main__":
    main()

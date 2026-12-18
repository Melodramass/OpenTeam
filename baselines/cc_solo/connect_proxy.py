#!/usr/bin/env python3
"""HTTP CONNECT proxy that only tunnels to an allowlist of host:443 (Claude Code's API and OAuth refresh).

  connect_proxy.py PORT LOG [host ...]

Every request is logged as one JSON line (time, target, allowed). Anything that is not a CONNECT to an allowed
host gets 403, so the sandbox can reach the model and nothing else (no pip, no git clone, no web).
Standard library only.
"""
import asyncio
import json
import sys
import time

ALLOW = {"api.anthropic.com", "console.anthropic.com", "platform.claude.com", "claude.ai"}


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        try:
            writer.close()
        except OSError:
            pass


def main(port, log_path, allow):
    log = open(log_path, "a", buffering=1)

    async def handle(reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
            writer.close()
            return
        line = head.split(b"\r\n", 1)[0].decode("latin-1")
        parts = line.split()
        method, target = (parts + ["", ""])[:2]
        host, _, tport = target.rpartition(":")
        ok = method == "CONNECT" and host in allow and tport == "443"
        log.write(json.dumps(dict(t=time.time(), method=method, target=target, allowed=ok)) + "\n")
        if not ok:
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        try:
            up_reader, up_writer = await asyncio.open_connection(host, 443)
        except OSError:
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await writer.drain()
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))

    async def serve():
        server = await asyncio.start_server(handle, "127.0.0.1", port)
        await server.serve_forever()

    asyncio.run(serve())


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], set(sys.argv[3:]) or ALLOW)

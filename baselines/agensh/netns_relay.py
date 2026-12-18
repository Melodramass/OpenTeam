#!/usr/bin/env python3
"""Give an offline sandbox (bwrap --unshare-net) a few named TCP services and nothing else.

  host:  netns_relay.py host DIR gitea=3000 mattermost=8065 ...
         listens on DIR/<name>.sock and forwards each connection to 127.0.0.1:<port> on the host.
  inner: netns_relay.py inner DIR 3000=gitea 8065=mattermost ...
         run inside the sandbox: listens on 127.0.0.1:<port> and forwards to DIR/<name>.sock.

The sandbox's /etc/hosts maps the service names to 127.0.0.1, so http://gitea:3000 works inside while the
sandbox has no route to any other host. Standard library only (the sandbox runs the host's python3).
"""
import asyncio
import os
import sys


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


def relay(connect):
    async def handle(reader, writer):
        try:
            upstream_reader, upstream_writer = await connect()
        except OSError:
            writer.close()
            return
        await asyncio.gather(pipe(reader, upstream_writer), pipe(upstream_reader, writer))
    return handle


async def main(mode, directory, pairs):
    servers = []
    for pair in pairs:
        left, right = pair.split("=")
        if mode == "host":
            name, port = left, int(right)
            path = os.path.join(directory, f"{name}.sock")
            if os.path.exists(path):
                os.unlink(path)
            servers.append(await asyncio.start_unix_server(
                relay(lambda port=port: asyncio.open_connection("127.0.0.1", port)), path=path))
            os.chmod(path, 0o666)
        else:
            port, name = int(left), right
            path = os.path.join(directory, f"{name}.sock")
            servers.append(await asyncio.start_server(
                relay(lambda path=path: asyncio.open_unix_connection(path)), "127.0.0.1", port))
    await asyncio.gather(*(s.serve_forever() for s in servers))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], sys.argv[3:]))

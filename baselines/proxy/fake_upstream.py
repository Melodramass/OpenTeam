#!/usr/bin/env python3
"""A scripted chat.completions server for testing qwen_proxy.py with real harness clients, no GPU.

After a user turn it calls a shell-like tool (filling every required string argument; `command` gets
FAKE_COMMAND), after a tool result it answers in text. FAKE_PROMPT_TOKENS overrides the reported prompt size. Every request is appended to REQUESTS (JSON lines).
"""
import json
import os
import time
import uuid

from aiohttp import web

COMMAND = os.environ.get("FAKE_COMMAND", "echo FAKE_TOOL_OK")
REQUESTS = os.environ.get("REQUESTS", "")
SHELL_NAMES = ("bash", "shell", "Bash", "run_shell_command", "powershell", "execute_command")


def reply(body):
    messages = body["messages"]
    last = messages[-1]
    tools = {t["function"]["name"]: t["function"] for t in body.get("tools") or []}
    message = {"role": "assistant", "reasoning_content": "fake thinking about the request", "content": None}
    finish = "stop"
    shell = next((n for n in SHELL_NAMES if n in tools), None)
    forced = os.environ.get("FAKE_TOOL")
    since = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "assistant"), -1)
    if any(m["role"] == "tool" for m in messages[since + 1:]):
        last = next(m for m in reversed(messages) if m["role"] == "tool")
    if last["role"] != "tool" and forced in tools:
        message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                                  "function": {"name": forced, "arguments": os.environ["FAKE_ARGS"]}}]
        finish = "tool_calls"
    elif last["role"] == "tool":
        message["content"] = "FAKE_DONE after tool: " + str(last["content"])[:80]
    elif shell:
        schema = tools[shell].get("parameters") or {}
        args = {}
        for name in schema.get("required") or []:
            kind = (schema.get("properties") or {}).get(name, {}).get("type")
            args[name] = COMMAND if name == "command" else (False if kind == "boolean" else
                                                            0 if kind in ("integer", "number") else "fake test")
        if "command" in (schema.get("properties") or {}):
            args["command"] = COMMAND
        message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                                  "function": {"name": shell, "arguments": json.dumps(args)}}]
        finish = "tool_calls"
    else:
        message["content"] = "FAKE_HELLO"
    return {"id": "chatcmpl-fake", "object": "chat.completion", "created": int(time.time()), "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": int(os.environ.get("FAKE_PROMPT_TOKENS") or len(json.dumps(messages)) // 4), "completion_tokens": 42, "total_tokens": 0,
                      "prompt_tokens_details": {"cached_tokens": 0}}}


async def completions(request):
    body = await request.json()
    if REQUESTS:
        with open(REQUESTS, "a") as f:
            f.write(json.dumps(body) + "\n")
    return web.json_response(reply(body))


if __name__ == "__main__":
    application = web.Application(client_max_size=512 * 1024 * 1024)
    application.router.add_post("/v1/chat/completions", completions)
    web.run_app(application, host="127.0.0.1", port=int(os.environ.get("PORT", "4191")), print=lambda *_: None)

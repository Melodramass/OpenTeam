#!/usr/bin/env python3
"""Serve the OpenAI Responses API and the Anthropic Messages API from one Qwen chat.completions server.

External harnesses (Agensh with Copilot CLI, DeLM with Claude Code) speak /v1/responses or /v1/messages.
Every request, whatever model name the client asks for, is answered by the local Qwen server (SGLang,
--reasoning-parser qwen3 --tool-call-parser qwen3_coder) with the sampling settings of our own runs.
Nothing is ever sent anywhere except UPSTREAM (which must be a loopback address).

The upstream call is not streamed: the reply is generated in full and then returned as one JSON body or as
one complete SSE stream (Agensh's egress proxy buffers whole responses anyway). Each request is logged as
one JSON line (agent, wall start/end, tokens) for timing analysis.

  UPSTREAM=http://127.0.0.1:8100/v1 UPSTREAM_KEY=... LOG=requests.jsonl PORT=4190 python3 qwen_proxy.py
"""
import asyncio
import base64
import itertools
import json
import os
import re
import sys
import time
import uuid
from urllib.parse import urlparse

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

UPSTREAM = os.environ.get("UPSTREAM", "http://127.0.0.1:8100/v1").rstrip("/")
UPSTREAM_KEY = os.environ.get("UPSTREAM_KEY", "glossogen-local")
MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen3.8-27B")
MAX_OUTPUT = int(os.environ.get("MAX_OUTPUT_TOKENS", "32768"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "262144"))
THINK_BUDGET = int(os.environ.get("THINK_BUDGET", "28000"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.6"))
TOP_P = float(os.environ.get("TOP_P", "0.95"))
LOG_PATH = os.environ.get("LOG", "")
DUMP_DIR = os.environ.get("DUMP_DIR", "")  # full request/response bodies, for debugging
DUMP_LIMIT = int(os.environ.get("DUMP_LIMIT", "40"))
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "4190"))
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "3600"))

if urlparse(UPSTREAM).hostname not in ("127.0.0.1", "localhost", "::1"):
    sys.exit(f"UPSTREAM must be a loopback address, got {UPSTREAM}")

_ids = itertools.count(1)
_dumped = itertools.count()


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def agent_of(request):
    """The worker label the harness puts in its credential (Agensh: local-proxy-<org>-workerN)."""
    auth = request.headers.get("Authorization", "")
    key = auth[7:] if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
    key = key.strip() or "unlabelled"
    match = re.search(r"(worker\d+|agent-\d+)$", key)
    return match.group(1) if match else key


def text_of(content):
    """Plain text of a Responses/Messages content value (string or list of parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            if isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif part.get("type") in ("input_image", "image"):
                parts.append("[image omitted]")
            elif part.get("type") == "tool_result":
                parts.append(text_of(part.get("content")))
    return "\n".join(parts)


def decode_reasoning(item):
    """Recover the reasoning text we encoded into a Responses reasoning item."""
    blob = item.get("encrypted_content")
    if isinstance(blob, str) and blob:
        try:
            return json.loads(base64.b64decode(blob))["r"]
        except (ValueError, KeyError, TypeError):
            pass
    return "\n".join(s.get("text", "") for s in item.get("summary") or [] if isinstance(s, dict))


def encode_reasoning(text):
    return base64.b64encode(json.dumps({"r": text}).encode()).decode()


class Chat:
    """Build an OpenAI chat message list; system text is merged at the front (Qwen's template wants one)."""

    def __init__(self):
        self.system = []
        self.messages = []
        self.pending_reasoning = None

    def add_system(self, text):
        if not text:
            return
        if self.messages:  # a later developer/system message: keep it in order as a user turn
            self.messages.append({"role": "user", "content": f"[system]\n{text}"})
        else:
            self.system.append(text)

    def assistant(self):
        """The current assistant message, or a new one carrying any pending reasoning."""
        last = self.messages[-1] if self.messages else None
        if last is None or last["role"] != "assistant" or self.pending_reasoning is not None:
            last = {"role": "assistant", "content": ""}
            if self.pending_reasoning:
                last["reasoning_content"] = self.pending_reasoning
            self.pending_reasoning = None
            self.messages.append(last)
        return last

    def add_assistant_text(self, text):
        message = self.assistant()
        message["content"] = (message["content"] + "\n" + text) if message["content"] else text

    def add_tool_call(self, call_id, name, arguments):
        message = self.assistant()
        message.setdefault("tool_calls", []).append(
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}})

    def add(self, role, content):
        self.pending_reasoning = None
        self.messages.append({"role": role, "content": content})

    def add_tool_result(self, call_id, content):
        self.pending_reasoning = None
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    def build(self):
        system = [{"role": "system", "content": "\n\n".join(self.system)}] if self.system else []
        return system + self.messages


# ---------------------------------------------------------------- Chat Completions (pass-through)
def chat_to_chat(body):
    """A client's chat.completions request, reduced to what the Qwen server needs.

    Copilot CLI with COPILOT_PROVIDER_WIRE_API=completions speaks this API directly. Only the conversation, the
    tools and the tool choice are kept; sampling, output cap and thinking are set in Proxy.complete as for every
    other API. System and developer messages are merged into one system message at the front (Qwen's template
    wants one), and any reasoning a client sends back is dropped, so the model sees only what the client counted."""
    chat = Chat()
    for message in body.get("messages") or []:
        role = message.get("role")
        if role in ("system", "developer"):
            chat.add_system(text_of(message.get("content")))
        elif role == "assistant":
            turn = {"role": "assistant", "content": text_of(message.get("content"))}
            if message.get("tool_calls"):
                turn["tool_calls"] = [
                    {"id": call.get("id") or new_id("call"), "type": "function",
                     "function": {"name": call["function"]["name"],
                                  "arguments": call["function"].get("arguments") or "{}"}}
                    for call in message["tool_calls"]]
            chat.messages.append(turn)
        elif role == "tool":
            chat.add_tool_result(message.get("tool_call_id"), text_of(message.get("content")))
        else:
            chat.add("user", text_of(message.get("content")))
    request = {"messages": chat.build()}
    tools = [t for t in body.get("tools") or [] if t.get("type", "function") == "function"]
    if tools:
        request["tools"] = tools
        if body.get("tool_choice") is not None:
            request["tool_choice"] = body["tool_choice"]
    # The client's output cap is ignored: a BYOK client does not know Qwen's limits, and every baseline gets the
    # same MAX_OUTPUT_TOKENS per reply.
    return request


def chat_events(body, reply):
    """The reply as chat.completion.chunk events: one delta with the whole message, then finish and usage."""
    choice = reply["choices"][0]
    message = choice["message"]
    base = {"id": reply.get("id") or new_id("chatcmpl"), "object": "chat.completion.chunk",
            "created": reply.get("created") or int(time.time()), "model": body.get("model") or MODEL}
    delta = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        delta["tool_calls"] = [dict(call, index=i) for i, call in enumerate(message["tool_calls"])]
    yield dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}])
    yield dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}])
    if (body.get("stream_options") or {}).get("include_usage"):
        yield dict(base, choices=[], usage=reply.get("usage"))


def chat_reply(body, reply):
    """The non-streamed reply with the client's model name and without the reasoning."""
    out = json.loads(json.dumps(reply))
    out["model"] = body.get("model") or MODEL
    for choice in out.get("choices") or []:
        (choice.get("message") or {}).pop("reasoning_content", None)
    return out


def function_tool(name, description, parameters):
    return {"type": "function", "function": {"name": name, "description": description or "",
                                             "parameters": parameters or {"type": "object", "properties": {}}}}


FREEFORM = {"type": "object", "properties": {"input": {"type": "string", "description": "The raw tool input."}},
            "required": ["input"]}


def freeform_description(tool):
    """A freeform (custom) tool becomes a function with one `input` string; its grammar goes into the text."""
    text = (tool.get("description") or "").replace(
        "This is a FREEFORM tool, so do not wrap the patch in JSON.", "").strip()
    text += "\n\nPut the complete raw input (exactly the text the grammar below describes) in the `input` argument."
    form = tool.get("format") or {}
    if form.get("type") == "grammar" and form.get("definition"):
        text += f"\nInput grammar ({form.get('syntax', 'lark')}):\n{form['definition']}"
    return text


# ---------------------------------------------------------------- Responses API
def responses_to_chat(body):
    chat = Chat()
    chat.add_system(body.get("instructions") or "")
    freeform = set()
    tools = []
    for tool in body.get("tools") or []:
        kind = tool.get("type")
        if kind == "function":
            tools.append(function_tool(tool["name"], tool.get("description"), tool.get("parameters")))
        elif kind == "custom":
            freeform.add(tool["name"])
            tools.append(function_tool(tool["name"], freeform_description(tool), FREEFORM))
    items = body.get("input")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    for item in items or []:
        kind = item.get("type", "message")
        if kind == "message":
            role, text = item.get("role"), text_of(item.get("content"))
            if role in ("system", "developer"):
                chat.add_system(text)
            elif role == "assistant":
                chat.add_assistant_text(text)
            else:
                chat.add("user", text)
        elif kind == "reasoning":
            chat.pending_reasoning = decode_reasoning(item)
        elif kind == "function_call":
            chat.add_tool_call(item["call_id"], item["name"], item.get("arguments") or "{}")
        elif kind == "custom_tool_call":
            chat.add_tool_call(item["call_id"], item["name"], json.dumps({"input": item.get("input", "")}))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            output = item.get("output")
            chat.add_tool_result(item["call_id"], output if isinstance(output, str) else text_of(output))
        elif kind == "additional_tools":
            for tool in item.get("tools") or []:
                if tool.get("type") == "function":
                    tools.append(function_tool(tool["name"], tool.get("description"), tool.get("parameters")))
    request = {"messages": chat.build(), "max_tokens": body.get("max_output_tokens")}
    if tools:
        request["tools"] = tools
        choice = body.get("tool_choice")
        if choice in ("auto", "none", "required"):
            request["tool_choice"] = choice
        elif isinstance(choice, dict) and choice.get("name"):
            request["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
    return request, freeform


def chat_to_responses(body, reply, freeform):
    message = reply["choices"][0]["message"]
    finish = reply["choices"][0].get("finish_reason")
    output = []
    reasoning = message.get("reasoning_content") or ""
    if reasoning:
        output.append({"type": "reasoning", "id": new_id("rs"), "summary": [],
                       "encrypted_content": encode_reasoning(reasoning)})
    if message.get("content"):
        output.append({"type": "message", "id": new_id("msg"), "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": message["content"], "annotations": [],
                                    "logprobs": []}]})
    for call in message.get("tool_calls") or []:
        name, arguments = call["function"]["name"], call["function"].get("arguments") or "{}"
        call_id = call.get("id") or new_id("call")
        if name in freeform:
            try:
                raw = json.loads(arguments).get("input", "")
            except (ValueError, AttributeError):
                raw = arguments
            output.append({"type": "custom_tool_call", "id": new_id("ctc"), "call_id": call_id, "name": name,
                           "input": raw, "status": "completed"})
        else:
            output.append({"type": "function_call", "id": new_id("fc"), "call_id": call_id, "name": name,
                           "arguments": arguments, "status": "completed"})
    usage = reply.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    response = {
        "id": new_id("resp"), "object": "response", "created_at": int(time.time()),
        "status": "incomplete" if finish == "length" else "completed",
        "incomplete_details": {"reason": "max_output_tokens"} if finish == "length" else None,
        "model": body.get("model") or MODEL, "output": output, "parallel_tool_calls": True,
        "tool_choice": body.get("tool_choice", "auto"), "tools": body.get("tools") or [],
        "usage": {"input_tokens": usage.get("prompt_tokens", 0),
                  "input_tokens_details": {"cached_tokens": details.get("cached_tokens") or 0},
                  "output_tokens": usage.get("completion_tokens", 0),
                  "output_tokens_details": {"reasoning_tokens": usage.get("reasoning_tokens") or 0},
                  "total_tokens": usage.get("total_tokens", 0)},
        "error": None, "metadata": {}, "store": False,
    }
    return response


def responses_events(response):
    """The SSE event sequence of a finished response."""
    seq = itertools.count()
    shell = dict(response, status="in_progress", output=[], usage=None)
    yield "response.created", {"type": "response.created", "sequence_number": next(seq), "response": shell}
    yield "response.in_progress", {"type": "response.in_progress", "sequence_number": next(seq), "response": shell}
    for index, item in enumerate(response["output"]):
        base = {"output_index": index, "item_id": item["id"]}
        if item["type"] == "message":
            empty = dict(item, status="in_progress", content=[])
            yield "response.output_item.added", {"type": "response.output_item.added", "sequence_number": next(seq),
                                                 "output_index": index, "item": empty}
            part = item["content"][0]
            yield "response.content_part.added", {"type": "response.content_part.added", "sequence_number": next(seq),
                                                  **base, "content_index": 0,
                                                  "part": dict(part, text="")}
            yield "response.output_text.delta", {"type": "response.output_text.delta", "sequence_number": next(seq),
                                                 **base, "content_index": 0, "delta": part["text"], "logprobs": []}
            yield "response.output_text.done", {"type": "response.output_text.done", "sequence_number": next(seq),
                                                **base, "content_index": 0, "text": part["text"], "logprobs": []}
            yield "response.content_part.done", {"type": "response.content_part.done", "sequence_number": next(seq),
                                                 **base, "content_index": 0, "part": part}
        elif item["type"] == "function_call":
            yield "response.output_item.added", {"type": "response.output_item.added", "sequence_number": next(seq),
                                                 "output_index": index,
                                                 "item": dict(item, arguments="", status="in_progress")}
            yield "response.function_call_arguments.delta", {
                "type": "response.function_call_arguments.delta", "sequence_number": next(seq), **base,
                "delta": item["arguments"]}
            yield "response.function_call_arguments.done", {
                "type": "response.function_call_arguments.done", "sequence_number": next(seq), **base,
                "name": item["name"], "arguments": item["arguments"]}
        elif item["type"] == "custom_tool_call":
            yield "response.output_item.added", {"type": "response.output_item.added", "sequence_number": next(seq),
                                                 "output_index": index,
                                                 "item": dict(item, input="", status="in_progress")}
            yield "response.custom_tool_call_input.delta", {
                "type": "response.custom_tool_call_input.delta", "sequence_number": next(seq), **base,
                "delta": item["input"]}
            yield "response.custom_tool_call_input.done", {
                "type": "response.custom_tool_call_input.done", "sequence_number": next(seq), **base,
                "input": item["input"]}
        else:
            yield "response.output_item.added", {"type": "response.output_item.added", "sequence_number": next(seq),
                                                 "output_index": index, "item": item}
        yield "response.output_item.done", {"type": "response.output_item.done", "sequence_number": next(seq),
                                            "output_index": index, "item": item}
    final = "response.incomplete" if response["status"] == "incomplete" else "response.completed"
    yield final, {"type": final, "sequence_number": next(seq), "response": response}


# ---------------------------------------------------------------- Messages API
def messages_to_chat(body):
    chat = Chat()
    chat.add_system(text_of(body.get("system")))
    tools = [function_tool(t["name"], t.get("description"), t.get("input_schema"))
             for t in body.get("tools") or [] if "input_schema" in t]
    for message in body.get("messages") or []:
        role, content = message.get("role"), message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if role == "system":  # Claude Code puts system notes (e.g. <total_tokens>) between turns
            chat.add_system(text_of(content))
        elif role == "assistant":
            # One Anthropic assistant message is one chat assistant turn.
            turn = {"role": "assistant", "content": "\n".join(b.get("text", "") for b in content
                                                              if b.get("type") == "text")}
            thinking = "\n".join(b.get("thinking", "") for b in content if b.get("type") == "thinking")
            if thinking:
                turn["reasoning_content"] = thinking
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}}
                     for b in content if b.get("type") == "tool_use"]
            if calls:
                turn["tool_calls"] = calls
            chat.pending_reasoning = None
            chat.messages.append(turn)
        else:
            texts = []
            for block in content:
                if block.get("type") == "tool_result":
                    result = text_of(block.get("content"))
                    if block.get("is_error"):
                        result = f"[tool error]\n{result}"
                    chat.add_tool_result(block["tool_use_id"], result)
                else:
                    texts.append(text_of([block]))
            text = "\n".join(t for t in texts if t)
            if text:
                chat.add("user", text)
    request = {"messages": chat.build(), "max_tokens": body.get("max_tokens")}
    if tools:
        request["tools"] = tools
        choice = body.get("tool_choice") or {}
        kind = choice.get("type")
        if kind == "any":
            request["tool_choice"] = "required"
        elif kind == "none":
            request["tool_choice"] = "none"
        elif kind == "tool":
            request["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
    return request


def chat_to_messages(body, reply):
    message = reply["choices"][0]["message"]
    finish = reply["choices"][0].get("finish_reason")
    content = []
    if message.get("reasoning_content"):
        content.append({"type": "thinking", "thinking": message["reasoning_content"], "signature": "qwen"})
    if message.get("content"):
        content.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        arguments = call["function"].get("arguments") or "{}"
        try:
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                raise ValueError
        except ValueError:
            parsed = {"_unparsed_arguments": arguments}
        content.append({"type": "tool_use", "id": call.get("id") or new_id("toolu"),
                        "name": call["function"]["name"], "input": parsed})
    usage = reply.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    stop = "max_tokens" if finish == "length" else "tool_use" if message.get("tool_calls") else "end_turn"
    return {"id": new_id("msg"), "type": "message", "role": "assistant", "model": body.get("model") or MODEL,
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": usage.get("prompt_tokens", 0) - cached, "output_tokens": usage.get("completion_tokens", 0),
                      "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}}


def messages_events(message):
    start = dict(message, content=[], stop_reason=None, usage=dict(message["usage"], output_tokens=1))
    yield "message_start", {"type": "message_start", "message": start}
    for index, block in enumerate(message["content"]):
        if block["type"] == "thinking":
            yield "content_block_start", {"type": "content_block_start", "index": index,
                                          "content_block": {"type": "thinking", "thinking": "", "signature": ""}}
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "thinking_delta", "thinking": block["thinking"]}}
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "signature_delta", "signature": block["signature"]}}
        elif block["type"] == "text":
            yield "content_block_start", {"type": "content_block_start", "index": index,
                                          "content_block": {"type": "text", "text": ""}}
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "text_delta", "text": block["text"]}}
        else:
            yield "content_block_start", {"type": "content_block_start", "index": index,
                                          "content_block": dict(block, input={})}
            yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                          "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}}
        yield "content_block_stop", {"type": "content_block_stop", "index": index}
    yield "message_delta", {"type": "message_delta",
                            "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                            "usage": {"output_tokens": message["usage"]["output_tokens"]}}
    yield "message_stop", {"type": "message_stop"}


# ---------------------------------------------------------------- upstream + server
CONTEXT_ERROR = re.compile(r"(\d+)\D+?(\d+)")


class Proxy:
    def __init__(self):
        self.session = None
        self.log = open(LOG_PATH, "a", buffering=1) if LOG_PATH else None

    async def start(self, _app):
        self.session = ClientSession(connector=TCPConnector(limit=0), timeout=ClientTimeout(total=REQUEST_TIMEOUT))

    async def stop(self, _app):
        await self.session.close()

    async def complete(self, request):
        """One non-streamed chat completion with the sampling settings of our own runs.

        An input that alone is too long ("The input (N tokens) is longer than the model's context length") goes
        back to the client as a context error, so the harness compacts."""
        wanted = request.pop("max_tokens", None)
        body = dict(request, model=MODEL, stream=False, temperature=TEMPERATURE, top_p=TOP_P,
                    max_tokens=min(int(wanted or MAX_OUTPUT), MAX_OUTPUT),
                    chat_template_kwargs={"enable_thinking": True})
        if THINK_BUDGET > 0:
            body["custom_params"] = {"thinking_budget": THINK_BUDGET}
        headers = {"Authorization": f"Bearer {UPSTREAM_KEY}"}
        for attempt in range(2):
            async with self.session.post(UPSTREAM + "/chat/completions", json=body, headers=headers) as response:
                text = await response.text()
                if response.status == 200:
                    return 200, json.loads(text), body["max_tokens"]
            # SGLang refuses input + max_tokens > context ("... 231003 tokens from the input messages and 32768
            # tokens for the completion"). An API without a client output cap would just answer, so shrink the
            # output budget to what fits and retry once; with less than 1024 tokens left the client must compact.
            match = re.search(r"(\d+) tokens from the input", text)
            room = MAX_MODEL_LEN - int(match.group(1)) - 16 if match else 0
            if attempt == 0 and room >= 1024:
                body["max_tokens"] = room
                continue
            return response.status, text, body["max_tokens"]

    def record(self, **row):
        if self.log:
            self.log.write(json.dumps(row) + "\n")

    def dump(self, kind, request_body, chat_request, reply, out):
        if not DUMP_DIR:
            return
        n = next(_dumped)
        if n >= DUMP_LIMIT:
            return
        os.makedirs(DUMP_DIR, exist_ok=True)
        with open(os.path.join(DUMP_DIR, f"{n:04d}_{kind}.json"), "w") as f:
            json.dump({"client_request": request_body, "chat_request": chat_request, "chat_reply": reply,
                       "client_reply": out}, f, indent=1)

    async def handle(self, request, kind):
        started = time.time()
        agent = agent_of(request)
        body = await request.json()
        if kind == "responses":
            chat_request, freeform = responses_to_chat(body)
        elif kind == "chat":
            chat_request, freeform = chat_to_chat(body), set()
        else:
            chat_request, freeform = messages_to_chat(body), set()
        status, reply, max_tokens = await self.complete(dict(chat_request))
        ended = time.time()
        row = dict(id=next(_ids), agent=agent, api=kind, path=request.path, client_model=body.get("model"),
                   start=started, end=ended, status=status, max_tokens=max_tokens,
                   n_messages=len(chat_request["messages"]), stream=bool(body.get("stream")))
        if status != 200:
            row["error"] = str(reply)[:500]
            self.record(**row)
            self.dump(kind, body, chat_request, reply, None)
            return self.error(kind, status, str(reply))
        usage = reply.get("usage") or {}
        message = reply["choices"][0]["message"]
        row.update(input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0),
                   cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                   reasoning_tokens=usage.get("reasoning_tokens"), finish=reply["choices"][0].get("finish_reason"),
                   tool_calls=len(message.get("tool_calls") or []),
                   reasoning_chars=len(message.get("reasoning_content") or ""),
                   content_chars=len(message.get("content") or ""))
        self.record(**row)
        if kind == "chat":
            out = chat_reply(body, reply)
            self.dump(kind, body, chat_request, reply, out)
            if not body.get("stream"):
                return web.json_response(out)
            stream = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chat_events(body, reply)) + "data: [DONE]\n\n"
            return web.Response(text=stream, content_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        if kind == "responses":
            out = chat_to_responses(body, reply, freeform)
            events = responses_events(out)
        else:
            out = chat_to_messages(body, reply)
            events = messages_events(out)
        self.dump(kind, body, chat_request, reply, out)
        if not body.get("stream"):
            return web.json_response(out)
        stream = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)
        return web.Response(text=stream, content_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @staticmethod
    def error(kind, status, text):
        too_long = "context length" in text
        status = 400 if too_long else status
        if kind == "messages":
            # Claude Code compacts on "prompt is too long: N tokens > M maximum".
            sizes = re.search(r"\((\d+) tokens\) is longer than the model's context length \((\d+) tokens\)", text)
            message = (f"prompt is too long: {sizes.group(1)} tokens > {sizes.group(2)} maximum" if sizes
                       else f"prompt is too long: {text[:300]}") if too_long else text[:1000]
            kind_name = "invalid_request_error" if status < 500 else "api_error"
            return web.json_response({"type": "error", "error": {"type": kind_name, "message": message}}, status=status)
        code = "context_length_exceeded" if too_long else None
        return web.json_response({"error": {"message": text[:1000], "type": "invalid_request_error",
                                            "param": None, "code": code}}, status=status)

    async def responses(self, request):
        return await self.handle(request, "responses")

    async def chat(self, request):
        return await self.handle(request, "chat")

    async def messages(self, request):
        return await self.handle(request, "messages")

    async def count_tokens(self, request):
        body = await request.json()
        chars = len(json.dumps(body.get("messages") or [])) + len(json.dumps(body.get("system") or ""))
        chars += len(json.dumps(body.get("tools") or []))
        return web.json_response({"input_tokens": chars // 3})

    async def models(self, _request):
        names = [MODEL] + [n for n in os.environ.get("MODEL_ALIASES", "").split(",") if n]
        return web.json_response({"object": "list", "data": [
            {"id": n, "object": "model", "created": 0, "owned_by": "local", "type": "model", "display_name": n}
            for n in names]})

    async def health(self, _request):
        return web.Response(text="ok\n")


def app():
    proxy = Proxy()
    application = web.Application(client_max_size=512 * 1024 * 1024)
    application.on_startup.append(proxy.start)
    application.on_cleanup.append(proxy.stop)
    for prefix in ("", "/v1"):
        application.router.add_post(prefix + "/responses", proxy.responses)
        application.router.add_post(prefix + "/chat/completions", proxy.chat)
        application.router.add_post(prefix + "/messages", proxy.messages)
        application.router.add_post(prefix + "/messages/count_tokens", proxy.count_tokens)
        application.router.add_get(prefix + "/models", proxy.models)
    application.router.add_get("/healthz", proxy.health)
    application.router.add_get("/health", proxy.health)
    return application


if __name__ == "__main__":
    web.run_app(app(), host=HOST, port=PORT, access_log=None, print=lambda *_: None)

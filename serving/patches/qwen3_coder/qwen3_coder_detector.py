"""Qwen3-Coder tool-call detector for SGLang v0.5.23, patched so markup inside argument values survives.

Patch q3c-v1 (replaces sglang/srt/function_call/qwen3_coder_detector.py in the SGLang image).

The Qwen3-Coder format writes argument values raw, with no escaping:

    <tool_call>
    <function=bash>
    <parameter=command>
    ...value...
    </parameter>
    </function>
    </tool_call>

The stock detector ends a value at the first `</parameter>`, `<parameter=` or `</function>` it sees. A value
that itself contains one of those strings (a cppcheck .cfg has `<function name=...>...</function>`) is cut
there, and the rest of the value is lost or dropped. This version accepts an end marker only where the
format's own structure confirms it, by looking at what follows:

- `</parameter>`: the next non-blank text is `<parameter=`, a confirmed `</function>`, `</tool_call>`, or the
  end of the generation.
- `</function>`: the next non-blank text is `</tool_call>`, `<tool_call>`, `<function=`, or the end of the
  generation.
- `<parameter=` (a value the model left without `</parameter>`): it starts a line and is followed by a
  well-formed `<parameter=NAME>` tag.

`<parameter=` and `</function>` are markup only inside an open `<function=...>`; elsewhere (prose) they are
normal text, where the stock detector turned them into a call with tool_index -1.

When the text after a candidate marker has not arrived yet, the streaming parser waits for it. `finish()`
treats the end of the generation as confirmation. Non-streaming parsing runs the same state machine over the
whole text, so both paths agree. Everything else (name handling, type conversion, JSON fragments, normal
text) is unchanged from v0.5.23.

Known limit: a value that contains a complete confirmed ending, such as `</parameter>` followed by blank
lines and `<parameter=x>` at the start of a line, is still split there.
"""

import json
import logging
import re
from typing import Any, List, Optional

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from sglang.srt.function_call.utils import (
    get_schema_properties,
    infer_type_from_json_schema,
    safe_literal_eval,
)

logger = logging.getLogger(__name__)

PATCH_VERSION = "q3c-v1"
_announced = False

_CONFIRMED, _REJECTED, _UNKNOWN = "confirmed", "rejected", "unknown"
_BLANK = " \t\r\n"
_PARAM_TAG = re.compile(r"<parameter=[A-Za-z_][\w.\-]*>")
_PARAM_TAG_PREFIX = re.compile(r"<parameter=[A-Za-z_]?[\w.\-]*\Z")


class Qwen3CoderDetector(BaseFormatDetector):
    def __init__(self):
        super().__init__()
        global _announced
        if not _announced:
            logger.info("qwen3_coder detector: patch %s active", PATCH_VERSION)
            _announced = True

        # Sentinel tokens
        self.tool_call_start_token: str = "<tool_call>"
        self.tool_call_end_token: str = "</tool_call>"
        self.tool_call_prefix: str = "<function="
        self.function_end_token: str = "</function>"
        self.parameter_prefix: str = "<parameter="
        self.parameter_end_token: str = "</parameter>"
        self._longest_marker = max(
            len(self.parameter_end_token), len(self.parameter_prefix), len(self.function_end_token)
        )

        # Index pointing to the next character to be processed in buffer
        self.parsed_pos: int = 0
        # Parameter count inside the current tool being processed, used to determine whether to add comma
        self.current_tool_param_count: int = 0
        # Flag indicating whether current tool has already sent '{'
        self.json_started: bool = False
        # Whether the cursor is inside a <tool_call> block (text there is not normal text)
        self.is_inside_tool_call: bool = False
        self.current_func_name: Optional[str] = None
        # Offset into the current parameter's value before which no end marker can be confirmed; lets a
        # long value streamed in small pieces be scanned once instead of from its start on every piece.
        self._value_scan_from: int = 0
        # True while finish() drains the buffer: the end of the text then confirms a pending marker.
        self._final: bool = False

    def has_tool_call(self, text: str) -> bool:
        return self.tool_call_start_token in text

    def _get_arguments_config(
        self, func_name: str, tools: Optional[list[Tool]]
    ) -> dict:
        """Extract argument configuration for a function."""
        if tools is None:
            return {}
        for config in tools:
            try:
                config_type = config.type
                config_function = config.function
                config_function_name = config_function.name
            except AttributeError:
                continue

            if config_type == "function" and config_function_name == func_name:
                try:
                    params = config_function.parameters
                except AttributeError:
                    return {}

                if isinstance(params, dict):
                    properties = get_schema_properties(params)
                    if properties or "properties" in params:
                        return properties
                    return params
                else:
                    return {}
        logger.warning(f"Tool '{func_name}' is not defined in the tools list.")
        return {}

    def _get_param_type(self, param_schema: Any) -> str:
        """Infer the parser conversion type from a JSON schema parameter."""
        inferred_type = infer_type_from_json_schema(param_schema)
        if inferred_type is None:
            return "string"
        return str(inferred_type).strip().lower()

    def _convert_param_value(
        self, param_value: str, param_name: str, param_config: dict, func_name: str
    ) -> Any:
        """Convert parameter value based on its type in the schema."""
        # Handle null value for any type
        if param_value.lower() == "null":
            return None

        if param_name not in param_config:
            if param_config != {}:
                logger.warning(
                    f"Parsed parameter '{param_name}' is not defined in the tool "
                    f"parameters for tool '{func_name}', directly returning the string value."
                )
            return param_value

        param_type = self._get_param_type(param_config[param_name])
        if param_type in ["string", "str", "text", "varchar", "char", "enum"]:
            return param_value
        elif (
            param_type.startswith("int")
            or param_type.startswith("uint")
            or param_type.startswith("long")
            or param_type.startswith("short")
            or param_type.startswith("unsigned")
        ):
            try:
                param_value = int(param_value)
            except Exception:
                logger.warning(
                    f"Parsed value '{param_value}' of parameter '{param_name}' is not an integer in tool "
                    f"'{func_name}', degenerating to string."
                )
            return param_value
        elif param_type.startswith("num") or param_type.startswith("float"):
            try:
                maybe_convert = (
                    False if "." in param_value or "e" in param_value.lower() else True
                )
                param_value: float = float(param_value)
                if maybe_convert and param_value.is_integer():
                    param_value = int(param_value)
            except Exception:
                logger.warning(
                    f"Parsed value '{param_value}' of parameter '{param_name}' is not a float in tool "
                    f"'{func_name}', degenerating to string."
                )
            return param_value
        elif param_type in ["boolean", "bool", "binary"]:
            param_value = param_value.lower()
            if param_value not in ["true", "false"]:
                logger.warning(
                    f"Parsed value '{param_value}' of parameter '{param_name}' is not a boolean (`true` of `false`) in tool '{func_name}', degenerating to false."
                )
            return param_value == "true"
        else:
            if (
                param_type in ["object", "array", "arr"]
                or param_type.startswith("dict")
                or param_type.startswith("list")
            ):
                try:
                    param_value = json.loads(param_value)
                    return param_value
                except Exception:
                    logger.warning(
                        f"Parsed value '{param_value}' of parameter '{param_name}' cannot be parsed with json.loads in tool "
                        f"'{func_name}', will try other methods to parse it."
                    )
            try:
                param_value = safe_literal_eval(param_value)
            except Exception:
                logger.warning(
                    f"Parsed value '{param_value}' of parameter '{param_name}' cannot be converted via Python `ast.literal_eval()` in tool '{func_name}', degenerating to string."
                )
            return param_value

    # ------------------------------------------------------------------
    # End-marker confirmation (the patch)
    # ------------------------------------------------------------------

    def _skip_blank(self, s: str, i: int) -> int:
        while i < len(s) and s[i] in _BLANK:
            i += 1
        return i

    def _followed_by(self, s: str, i: int, accepted) -> str:
        """Whether the first non-blank text at s[i:] starts one of `accepted` (callables or strings)."""
        j = self._skip_blank(s, i)
        rest = s[j:]
        if not rest:
            return _CONFIRMED if self._final else _UNKNOWN
        undecided = False
        for item in accepted:
            verdict = item(s, j) if callable(item) else self._starts(rest, item)
            if verdict == _CONFIRMED:
                return _CONFIRMED
            if verdict == _UNKNOWN:
                undecided = True
        if undecided:
            return _CONFIRMED if self._final else _UNKNOWN
        return _REJECTED

    @staticmethod
    def _starts(rest: str, token: str) -> str:
        if rest.startswith(token):
            return _CONFIRMED
        if token.startswith(rest):
            return _UNKNOWN
        return _REJECTED

    def _function_end_state(self, s: str, i: int) -> str:
        """s[i:] starts with </function>: is it the end of the call?"""
        if not s.startswith(self.function_end_token, i):
            return self._starts(s[i:], self.function_end_token)
        return self._followed_by(
            s,
            i + len(self.function_end_token),
            (self.tool_call_end_token, self.tool_call_start_token, self.tool_call_prefix),
        )

    def _parameter_tag_state(self, s: str, i: int) -> str:
        """s[i:] starts with a well-formed <parameter=NAME> tag?"""
        if _PARAM_TAG.match(s, i):
            return _CONFIRMED
        if _PARAM_TAG_PREFIX.match(s, i) or self.parameter_prefix.startswith(s[i:]):
            return _UNKNOWN
        return _REJECTED

    def _parameter_end_state(self, s: str, i: int) -> str:
        """s[i:] starts with </parameter>: is it the end of the value?"""
        return self._followed_by(
            s,
            i + len(self.parameter_end_token),
            (self._parameter_tag_state, self._function_end_state, self.tool_call_end_token),
        )

    def _next_parameter_state(self, s: str, i: int) -> str:
        """s[i:] starts with <parameter= inside a value that has no </parameter>: a new parameter?"""
        if i == 0 or s[i - 1] != "\n":
            return _REJECTED
        return self._parameter_tag_state(s, i)

    def _find_value_end(self, value: str):
        """(end, marker_length) of the parameter value at the start of `value`, or None to wait for more."""
        pos = self._value_scan_from
        while True:
            candidates = []
            for token, state, consumed in (
                (self.parameter_end_token, self._parameter_end_state, len(self.parameter_end_token)),
                (self.parameter_prefix, self._next_parameter_state, 0),
                (self.function_end_token, self._function_end_state, 0),
            ):
                k = value.find(token, pos)
                if k != -1:
                    candidates.append((k, state, consumed))
            if not candidates:
                if self._final:
                    return len(value), 0
                # A marker may be split across pieces: rescan its possible start next time.
                self._value_scan_from = max(pos, len(value) - self._longest_marker)
                return None
            k, state, consumed = min(candidates, key=lambda c: c[0])
            verdict = state(value, k)
            if verdict == _UNKNOWN and self._final:
                verdict = _CONFIRMED  # the generation ended inside the marker's confirming text
            if verdict == _CONFIRMED:
                return k, consumed
            if verdict == _UNKNOWN:
                self._value_scan_from = k
                return None
            pos = k + 1

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """One-shot parsing for non-streaming scenarios (the streaming state machine over the whole text)."""
        if self.tool_call_start_token not in text:
            return StreamingParseResult(normal_text=text)

        try:
            parser = type(self)()
            items = list(parser.parse_streaming_increment(text, tools).calls)
            items += parser.finish(tools).calls

            merged = {}
            for item in items:
                entry = merged.setdefault(item.tool_index, [None, ""])
                if item.name:
                    entry[0] = item.name
                entry[1] += item.parameters or ""
            calls = []
            for index, (name, parameters) in merged.items():
                if name is None:
                    continue
                try:
                    parameters = json.dumps(json.loads(parameters), ensure_ascii=False)
                except Exception:
                    pass
                calls.append(ToolCallItem(tool_index=index, name=name, parameters=parameters))

            # Determine normal text (text before the first tool call)
            start_idx = text.find(self.tool_call_start_token)
            if start_idx == -1:
                start_idx = text.find(self.tool_call_prefix)
            normal_text = text[:start_idx] if start_idx > 0 else ""

            return StreamingParseResult(normal_text=normal_text, calls=calls)

        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            return StreamingParseResult(normal_text=text)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """End of the generation: confirm pending markers, close an open call, release held normal text."""
        self._final = True
        try:
            result = self.parse_streaming_increment("", tools)
        finally:
            self._final = False
        calls = list(result.calls)
        normal_text = result.normal_text
        if self.current_func_name is not None:
            if not self.json_started:
                calls.append(ToolCallItem(tool_index=self.current_tool_id, parameters="{"))
                self.json_started = True
            calls.append(ToolCallItem(tool_index=self.current_tool_id, parameters="}"))
            self.current_func_name = None
        if self._buffer and not self.is_inside_tool_call:
            normal_text += self._buffer
        self._buffer = ""
        self.parsed_pos = 0
        return StreamingParseResult(calls=calls, normal_text=normal_text)

    def parse_streaming_increment(
        self, new_text: str, tools: List[Tool]
    ) -> StreamingParseResult:
        """
        Robust cursor-based streaming parser.
        """
        self._buffer += new_text

        # Guard against empty buffer
        if not self._buffer:
            return StreamingParseResult()

        calls = []
        normal_text_chunks = []

        while True:
            # Working text slice
            current_slice = self._buffer[self.parsed_pos :]

            # Optimization: If almost empty, wait for more
            if not current_slice:
                break

            # -------------------------------------------------------
            # 1. Priority detection: check if it's the start of Tool Call
            # -------------------------------------------------------
            if current_slice.startswith(self.tool_call_start_token):
                self.parsed_pos += len(self.tool_call_start_token)
                self.is_inside_tool_call = True
                continue

            # -------------------------------------------------------
            # 2. Function Name: <function=name>
            # -------------------------------------------------------
            if current_slice.startswith(self.tool_call_prefix):
                end_angle = current_slice.find(">")
                if end_angle != -1:
                    func_name = current_slice[len(self.tool_call_prefix) : end_angle]

                    self.current_tool_id += 1
                    self.current_tool_name_sent = True
                    self.current_tool_param_count = 0
                    self.json_started = False
                    self.current_func_name = func_name

                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=func_name,
                            parameters="",
                        )
                    )

                    self.parsed_pos += end_angle + 1
                    continue
                else:
                    # Incomplete tag
                    break

            # -------------------------------------------------------
            # 3. Parameter: <parameter=name>value...
            # -------------------------------------------------------
            if current_slice.startswith(self.parameter_prefix) and self.current_func_name is not None:
                name_end = current_slice.find(">")
                if name_end != -1:
                    value_start_idx = name_end + 1
                    rest_of_slice = current_slice[value_start_idx:]

                    # The value ends at the first end marker the format's structure confirms
                    # (see the module docstring); None means the deciding text has not arrived yet.
                    found = self._find_value_end(rest_of_slice)

                    if found is not None:
                        end_pos, end_token_len = found
                        self._value_scan_from = 0

                        param_name = current_slice[
                            len(self.parameter_prefix) : name_end
                        ]
                        raw_value = rest_of_slice[:end_pos]

                        # Cleanup value
                        if raw_value.startswith("\n"):
                            raw_value = raw_value[1:]
                        if raw_value.endswith("\n"):
                            raw_value = raw_value[:-1]

                        # JSON Construction
                        if not self.json_started:
                            calls.append(
                                ToolCallItem(
                                    tool_index=self.current_tool_id, parameters="{"
                                )
                            )
                            self.json_started = True

                        param_config = self._get_arguments_config(
                            self.current_func_name, tools
                        )
                        converted_val = self._convert_param_value(
                            raw_value, param_name, param_config, self.current_func_name
                        )

                        # Construct JSON fragment: "key": value
                        json_key_val = f"{json.dumps(param_name)}: {json.dumps(converted_val, ensure_ascii=False)}"

                        if self.current_tool_param_count > 0:
                            fragment = f", {json_key_val}"
                        else:
                            fragment = json_key_val

                        calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id, parameters=fragment
                            )
                        )
                        self.current_tool_param_count += 1

                        # Advance cursor
                        total_len = (name_end + 1) + end_pos + end_token_len
                        self.parsed_pos += total_len
                        continue

                # Incomplete parameter tag or value
                break

            # -------------------------------------------------------
            # 4. Function End: </function>
            # -------------------------------------------------------
            if current_slice.startswith(self.function_end_token) and self.current_func_name is not None:
                if not self.json_started:
                    calls.append(
                        ToolCallItem(tool_index=self.current_tool_id, parameters="{")
                    )
                    self.json_started = True

                calls.append(
                    ToolCallItem(tool_index=self.current_tool_id, parameters="}")
                )
                self.parsed_pos += len(self.function_end_token)
                self.current_func_name = None
                continue

            # -------------------------------------------------------
            # 5. Tool Call End: </tool_call>
            # -------------------------------------------------------
            if current_slice.startswith(self.tool_call_end_token):
                self.parsed_pos += len(self.tool_call_end_token)
                self.is_inside_tool_call = False
                continue

            # -------------------------------------------------------
            # 6. Handling content / whitespace / normal text
            # -------------------------------------------------------
            next_open_angle = current_slice.find("<")

            if next_open_angle == -1:
                # This entire segment is plain text
                if not self.is_inside_tool_call:
                    normal_text_chunks.append(current_slice)
                # Inside a tool call this is the whitespace between tags: discard it
                self.parsed_pos += len(current_slice)
                continue

            elif next_open_angle == 0:
                # Looks like a Tag, but doesn't match any known Tag above
                possible_tags = [
                    self.tool_call_start_token,
                    self.tool_call_end_token,
                    self.tool_call_prefix,
                    self.function_end_token,
                    self.parameter_prefix,
                    self.parameter_end_token,
                ]

                is_potential_tag = False
                for tag in possible_tags:
                    if tag.startswith(current_slice):
                        is_potential_tag = True
                        break

                if is_potential_tag and not self._final:
                    break  # Wait for more
                else:
                    # Just a plain '<' symbol
                    if not self.is_inside_tool_call:
                        normal_text_chunks.append("<")
                    self.parsed_pos += 1
                    continue

            else:
                # '<' is in the middle
                text_segment = current_slice[:next_open_angle]
                if not self.is_inside_tool_call:
                    normal_text_chunks.append(text_segment)
                self.parsed_pos += next_open_angle
                continue

        # Memory Cleanup: Slice the buffer
        # Keep unparsed part, discard parsed part
        if self.parsed_pos > 0:
            self._buffer = self._buffer[self.parsed_pos :]
            self.parsed_pos = 0

        normal_text = "".join(normal_text_chunks) if normal_text_chunks else ""
        return StreamingParseResult(calls=calls, normal_text=normal_text)

    def supports_structural_tag(self) -> bool:
        return True

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError

    def get_structural_tag_name(self) -> str:
        return "qwen_3_coder"

"""Test stub for sglang.srt.environ: only the flag base_format_detector reads."""


class _Flag:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value


class _Envs:
    SGLANG_FORWARD_UNKNOWN_TOOLS = _Flag(False)


envs = _Envs()

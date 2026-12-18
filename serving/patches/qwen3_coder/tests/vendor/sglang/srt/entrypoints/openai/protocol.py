"""Test stub: the two protocol models the function_call package imports (shape as in SGLang v0.5.23)."""
from typing import Any, Dict, Optional

from pydantic import BaseModel


class Function(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    strict: bool = False


class Tool(BaseModel):
    type: str = "function"
    function: Function


class ToolChoiceFuncName(BaseModel):
    name: Optional[str] = None


class ToolChoice(BaseModel):
    function: ToolChoiceFuncName
    type: str = "function"

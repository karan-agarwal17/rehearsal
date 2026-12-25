"""The one interface an agent has to offer to be rehearsed."""

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any]
    result: Any = None


class AgentSession(Protocol):
    """One conversation. `world` and `tool_calls` are read after the last turn."""

    world: dict[str, Any]
    tool_calls: list[ToolCall]

    def reply(self, message: str) -> str: ...


AgentFactory = Callable[[dict[str, Any]], AgentSession]


def load_agent(target: str) -> AgentFactory:
    """Load `path/to/file.py:function`."""
    path, _, name = target.rpartition(":")
    if not path:
        raise ValueError(f"expected path/to/file.py:function, got {target!r}")
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if spec is None or spec.loader is None or not Path(path).exists():
        raise FileNotFoundError(path)
    # So an agent can import its neighbours, as it could with `python -m`.
    if (here := str(Path.cwd())) not in sys.path:
        sys.path.insert(0, here)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory: AgentFactory = getattr(module, name)
    return factory

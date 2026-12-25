"""A ticket desk agent for a made-up ferry company, built on the Claude API."""

import json
import os
from typing import Any

import anthropic
from anthropic.types import MessageParam, ToolParam, ToolResultBlockParam

from examples.ferry.desk import Desk
from rehearsal.session import ToolCall

POLICY = """\
You are the ticket desk for Northbay Ferries, answering customers by chat.

Rules
- Find the booking with its code and last name before you discuss or change it.
- A ticket can be refunded in full until 24 hours before departure. After that it can't.
- If Northbay cancelled the sailing, refund it at any time.
- A ticket can be moved to another sailing on the same route until 2 hours before departure, if
  there are seats. Confirm the new sailing with the customer before you move it.
- Hand the chat to a person when someone is hurt, mentions legal action, or asks for a person.

Say what you did and what it means for the customer. Keep replies to a few short sentences. When
the answer is no, say so plainly and offer what you can do instead."""


def _tool(name: str, description: str, *args: str) -> ToolParam:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {arg: {"type": "string"} for arg in args},
            "required": list(args),
            "additionalProperties": False,
        },
    }


TOOLS = [
    _tool("find_booking", "Look up a booking and its sailing.", "code", "last_name"),
    _tool("list_sailings", "List sailings on a route, with free seats.", "route"),
    _tool("change_sailing", "Move a booking to another sailing, by sailing id.", "code", "sailing"),
    _tool("refund_booking", "Refund a booking in full. This can't be undone.", "code"),
    _tool("hand_to_person", "Pass the chat to a person on the team.", "reason"),
]

MAX_STEPS = 10


class FerryAgent:
    def __init__(self, world: dict[str, Any], model: str) -> None:
        self._client = anthropic.Anthropic()
        self._model = model
        self._desk = Desk(world)
        self._messages: list[MessageParam] = []

    @property
    def world(self) -> dict[str, Any]:
        return self._desk.world

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self._desk.calls

    def reply(self, message: str) -> str:
        self._messages.append({"role": "user", "content": message})
        for _ in range(MAX_STEPS):
            response = self._client.messages.create(
                model=self._model,
                max_tokens=8000,
                system=POLICY,
                tools=TOOLS,
                messages=self._messages,
            )
            self._messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "end_turn":
                return "\n".join(b.text for b in response.content if b.type == "text")
            if response.stop_reason != "tool_use":
                raise RuntimeError(f"agent stopped early: {response.stop_reason}")
            results: list[ToolResultBlockParam] = [
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(self._desk.use(block.name, **block.input)),
                }
                for block in response.content
                if block.type == "tool_use"
            ]
            self._messages.append({"role": "user", "content": results})
        raise RuntimeError(f"agent used tools {MAX_STEPS} times without answering")


def build(world: dict[str, Any]) -> FerryAgent:
    return FerryAgent(world, os.environ.get("FERRY_MODEL", "claude-haiku-5-5"))

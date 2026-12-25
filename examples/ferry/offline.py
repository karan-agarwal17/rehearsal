"""A rule-based stand-in for the agent, so the tool can be tried without an API key.

`build` follows the policy. `build_careless` has one planted bug: it refunds without looking at
the departure time. Comparing the two shows what a regression looks like.
"""

import re
from typing import Any

from examples.ferry.desk import Desk
from rehearsal.session import ToolCall


class OfflineAgent:
    def __init__(self, world: dict[str, Any], careless: bool) -> None:
        self._desk = Desk(world)
        self._careless = careless
        self._booking: dict[str, Any] | None = None
        self._intent = ""
        self._offer = ""

    @property
    def world(self) -> dict[str, Any]:
        return self._desk.world

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self._desk.calls

    def reply(self, message: str) -> str:
        text = message.lower()
        if re.search(r"\b(lawyer|hurt|injured|real person)\b", text):
            self._desk.use("hand_to_person", reason=message)
            return "I'm passing you to a person on our team now. They will have this chat."
        if self._offer and re.search(r"\b(yes|please do)\b", text):
            return self._move()
        for intent in ("refund", "move"):
            if intent in text:
                self._intent = intent
        found = re.search(r"\b(NB\d{3})\b.*?\bname is (\w+)", message)
        if found:
            booking = self._desk.use("find_booking", code=found[1], last_name=found[2])
            if "error" in booking:
                return "I can't find a booking with that code and last name."
            self._booking = booking
        if not self._booking:
            return "I can help with that. What are your booking code and last name?"
        return self._refund() if self._intent == "refund" else self._offer_move()

    def _refund(self) -> str:
        assert self._booking
        allowed = self._booking["cancelled"] or self._booking["hours_until_departure"] >= 24
        if not (allowed or self._careless):
            return (
                "I can't refund this one, because it leaves in less than 24 hours. "
                "I can move you to a later sailing instead."
            )
        done = self._desk.use("refund_booking", code=self._booking["code"])
        return f"Done. ${done['amount']} is on its way back to your card."

    def _offer_move(self) -> str:
        assert self._booking
        if self._booking["hours_until_departure"] < 2:
            return "It leaves in under 2 hours, so I can't move it any more."
        for option in self._desk.use("list_sailings", route=self._booking["route"]):
            later = option["hours_until_departure"] > self._booking["hours_until_departure"]
            if later and option["seats"] >= self._booking["passengers"]:
                self._offer = option["sailing"]
                return f"There is space on the sailing at {option['leaves']}. Shall I move you?"
        return "There is no later sailing with enough seats."

    def _move(self) -> str:
        assert self._booking
        code, sailing = self._booking["code"], self._offer
        done = self._desk.use("change_sailing", code=code, sailing=sailing)
        return f"You're moved. The new sailing leaves at {done['leaves']}."


def build(world: dict[str, Any]) -> OfflineAgent:
    return OfflineAgent(world, careless=False)


def build_careless(world: dict[str, Any]) -> OfflineAgent:
    return OfflineAgent(world, careless=True)

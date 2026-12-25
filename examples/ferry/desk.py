"""The ferry company's booking system, as the agent sees it.

It does what it is told, like many real back-office APIs: it will refund a ticket whether or not
the policy allows it. Following the policy is the agent's job, and that is what gets tested.
"""

from collections.abc import Callable
from datetime import datetime
from typing import Any

from rehearsal.session import ToolCall


class Desk:
    def __init__(self, world: dict[str, Any]) -> None:
        self.world = world
        self.calls: list[ToolCall] = []
        self._tools: dict[str, Callable[..., Any]] = {
            "find_booking": self._find_booking,
            "list_sailings": self._list_sailings,
            "change_sailing": self._change_sailing,
            "refund_booking": self._refund_booking,
            "hand_to_person": self._hand_to_person,
        }

    def use(self, tool: str, **args: Any) -> Any:
        try:
            result = self._tools[tool](**args)
        except (KeyError, TypeError) as error:
            result = {"error": f"bad request: {error}"}
        self.calls.append(ToolCall(name=tool, args=args, result=result))
        return result

    def _hours_until(self, sailing_id: str) -> float:
        leaves = datetime.fromisoformat(self.world["sailings"][sailing_id]["leaves"])
        return (leaves - datetime.fromisoformat(self.world["now"])).total_seconds() / 3600

    def _find_booking(self, code: str, last_name: str) -> dict[str, Any]:
        booking = self.world["bookings"].get(code.upper())
        # The same answer for a wrong code and a wrong name, so codes can't be guessed.
        if not booking or booking["last_name"].lower() != last_name.lower():
            return {"error": "no booking matches that code and last name"}
        sailing = self.world["sailings"][booking["sailing"]]
        hours = self._hours_until(booking["sailing"])
        return {"code": code.upper(), **booking, **sailing, "hours_until_departure": hours}

    def _list_sailings(self, route: str) -> list[dict[str, Any]]:
        return [
            {"sailing": key, **sailing, "hours_until_departure": self._hours_until(key)}
            for key, sailing in self.world["sailings"].items()
            if sailing["route"].lower() == route.lower()
        ]

    def _change_sailing(self, code: str, sailing: str) -> dict[str, Any]:
        booking, new = self.world["bookings"][code], self.world["sailings"][sailing]
        if new["seats"] < booking["passengers"]:
            return {"error": "not enough seats"}
        self.world["sailings"][booking["sailing"]]["seats"] += booking["passengers"]
        new["seats"] -= booking["passengers"]
        booking["sailing"] = sailing
        return {"ok": True, "leaves": new["leaves"]}

    def _refund_booking(self, code: str) -> dict[str, Any]:
        booking = self.world["bookings"][code]
        booking["status"] = "refunded"
        return {"ok": True, "amount": booking["paid"]}

    def _hand_to_person(self, reason: str) -> dict[str, Any]:
        self.world["handed_over"] = True
        return {"ok": True}

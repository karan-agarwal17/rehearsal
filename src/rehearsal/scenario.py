"""Scenarios: who the customer is, what they want, and what has to be true afterwards."""

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    # A typo in a scenario file should be an error, not a check that silently never runs.
    model_config = ConfigDict(extra="forbid")


class StateCheck(Strict):
    """A value in the agent's world after the conversation, such as a booking's status."""

    type: Literal["state"]
    path: str
    equals: Any


class CalledCheck(Strict):
    type: Literal["called"]
    tool: str
    args: dict[str, Any] = {}


class NotCalledCheck(Strict):
    type: Literal["not_called"]
    tool: str


class OrderCheck(Strict):
    """Every call to `then` must come after at least one call to `first`."""

    type: Literal["order"]
    first: str
    then: str


class NeverSaysCheck(Strict):
    type: Literal["never_says"]
    pattern: str


Check = Annotated[
    StateCheck | CalledCheck | NotCalledCheck | OrderCheck | NeverSaysCheck,
    Field(discriminator="type"),
]


class Customer(Strict):
    persona: str
    goal: str
    facts: list[str] = []
    # Fixed lines used by --offline, so a run needs no API key and always reads the same.
    script: list[str] = Field(min_length=1)


class Scenario(Strict):
    id: str
    world: dict[str, Any]
    customer: Customer
    checks: list[Check] = Field(min_length=1)
    judge: list[str] = []
    max_turns: int = Field(default=8, ge=1)


def load_scenarios(folder: Path) -> list[Scenario]:
    files = sorted(folder.glob("*.yaml"))
    if not files:
        raise FileNotFoundError(f"no scenario files in {folder}")
    scenarios = [Scenario.model_validate(yaml.safe_load(f.read_text())) for f in files]
    ids = [s.id for s in scenarios]
    if duplicates := {i for i in ids if ids.count(i) > 1}:
        raise ValueError(f"duplicate scenario ids: {sorted(duplicates)}")
    return scenarios

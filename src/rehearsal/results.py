"""What a run records. Saved as JSON so two runs can be compared later."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel

from rehearsal.session import ToolCall

# "error" means the check could not be decided. It is never counted as a pass or as a fail.
Outcome = Literal["pass", "fail", "error"]


class Turn(BaseModel):
    speaker: Literal["customer", "agent"]
    text: str


class Transcript(BaseModel):
    turns: list[Turn] = []
    tool_calls: list[ToolCall] = []
    world: dict[str, Any] = {}

    def as_text(self) -> str:
        return "\n".join(f"{t.speaker.upper()}: {t.text}" for t in self.turns)


class CheckResult(BaseModel):
    name: str
    outcome: Outcome
    detail: str = ""
    judged: bool = False

    @classmethod
    def of(cls, name: str, ok: bool, detail: str) -> Self:
        return cls(name=name, outcome="pass" if ok else "fail", detail="" if ok else detail)


class Trial(BaseModel):
    scenario: str
    number: int
    transcript: Transcript
    checks: list[CheckResult] = []
    error: str | None = None

    @property
    def outcome(self) -> Outcome:
        if self.error or any(c.outcome == "error" for c in self.checks):
            # A definite failure still counts, even if another check could not be decided.
            return "fail" if any(c.outcome == "fail" for c in self.checks) else "error"
        return "fail" if any(c.outcome == "fail" for c in self.checks) else "pass"


class Run(BaseModel):
    agent: str
    offline: bool
    models: dict[str, str] = {}
    trials: list[Trial]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text())

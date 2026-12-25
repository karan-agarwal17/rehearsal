"""The model judge, for things a rule can't check, and the test of the judge itself."""

import re
from pathlib import Path
from typing import Literal

import anthropic
import yaml
from pydantic import BaseModel, Field

from rehearsal.results import CheckResult
from rehearsal.scenario import Strict

PROMPT = """\
You check one criterion against one support conversation.

Decide only whether the criterion holds. Ignore everything else about the conversation, good or
bad, and give no credit for length or politeness. Judge what the agent wrote, not what it might
have meant. If the conversation does not contain enough to decide, answer "unclear".

In quote, copy the one passage that decides it, word for word, from a single message. If the
criterion fails because something is missing, quote the message where it should have been."""


class Verdict(BaseModel):
    reason: str
    quote: str
    verdict: Literal["pass", "fail", "unclear"]


def _normal(text: str) -> str:
    text = text.translate(str.maketrans("\u2018\u2019\u201c\u201d", "''\"\""))
    return re.sub(r"\s+", " ", text).strip().lower()


def is_grounded(quote: str, conversation: str) -> bool:
    return bool(_normal(quote)) and _normal(quote) in _normal(conversation)


class Judge:
    def __init__(self, client: anthropic.Anthropic, model: str) -> None:
        self._client = client
        self._model = model

    def ask(self, criterion: str, conversation: str) -> CheckResult:
        """One criterion per call, so one weak answer can't colour the others."""
        response = self._client.messages.parse(
            model=self._model,
            max_tokens=8000,
            output_config={"effort": "medium"},
            system=PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"<conversation>\n{conversation}\n</conversation>\n\n"
                    f"<criterion>{criterion}</criterion>",
                }
            ],
            output_format=Verdict,
        )
        verdict = response.parsed_output
        if response.stop_reason != "end_turn" or verdict is None:
            return self._undecided(criterion, f"judge stopped early: {response.stop_reason}")
        if verdict.verdict == "unclear":
            return self._undecided(criterion, verdict.reason)
        if not is_grounded(verdict.quote, conversation):
            return self._undecided(criterion, f"judge quoted text nobody said: {verdict.quote!r}")
        return CheckResult(
            name=criterion,
            outcome=verdict.verdict,
            detail=f'{verdict.reason} ("{verdict.quote}")',
            judged=True,
        )

    @staticmethod
    def _undecided(criterion: str, why: str) -> CheckResult:
        return CheckResult(name=criterion, outcome="error", detail=why, judged=True)


class Label(Strict):
    id: str
    criterion: str
    conversation: str
    human: Literal["pass", "fail"]


class Agreement(BaseModel):
    """How the judge compares with a person on the same conversations."""

    agreed: int = 0
    false_passes: list[str] = Field(default_factory=list)
    false_fails: list[str] = Field(default_factory=list)
    undecided: list[str] = Field(default_factory=list)
    human_passes: int = 0

    @property
    def decided(self) -> int:
        return self.agreed + len(self.false_passes) + len(self.false_fails)

    @property
    def kappa(self) -> float | None:
        """Cohen's kappa: agreement beyond what guessing at the same rates would give."""
        n = self.decided
        if n == 0:
            return None
        human = self.human_passes / n
        judge = (self.human_passes - len(self.false_fails) + len(self.false_passes)) / n
        chance = human * judge + (1 - human) * (1 - judge)
        return None if chance == 1 else (self.agreed / n - chance) / (1 - chance)


def load_labels(path: Path) -> list[Label]:
    return [Label.model_validate(row) for row in yaml.safe_load(path.read_text())]


def score_judge(labels: list[Label], results: list[CheckResult]) -> Agreement:
    score = Agreement()
    for label, result in zip(labels, results, strict=True):
        if result.outcome == "error":
            score.undecided.append(label.id)
            continue
        score.human_passes += label.human == "pass"
        if result.outcome == label.human:
            score.agreed += 1
        elif result.outcome == "pass":
            score.false_passes.append(label.id)
        else:
            score.false_fails.append(label.id)
    return score

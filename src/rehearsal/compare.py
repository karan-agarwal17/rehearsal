"""Compares two runs check by check."""

from typing import Literal, NamedTuple

from rehearsal.results import Run

Change = Literal["regressed", "fixed", "shaky", "missing"]


class Tally(NamedTuple):
    passed: int
    decided: int

    def __str__(self) -> str:
        return f"{self.passed}/{self.decided}"


class Difference(NamedTuple):
    scenario: str
    check: str
    change: Change
    before: Tally
    after: Tally


def tally(run: Run) -> dict[tuple[str, str], Tally]:
    totals: dict[tuple[str, str], Tally] = {}
    for trial in run.trials:
        for check in trial.checks:
            key = (trial.scenario, check.name)
            passed, decided = totals.get(key, Tally(0, 0))
            if check.outcome != "error":
                passed, decided = passed + (check.outcome == "pass"), decided + 1
            totals[key] = Tally(passed, decided)
    return totals


def compare(before: Run, after: Run) -> list[Difference]:
    """Only a check that always passed and now never does is called a regression.

    With a handful of trials, 3/3 to 2/3 is as likely to be noise as a change, so it is reported
    as "shaky": worth more trials, not worth blocking on.
    """
    old, new = tally(before), tally(after)
    found: list[Difference] = []
    for key, was in old.items():
        now = new.get(key, Tally(0, 0))
        change: Change | None = None
        if was.decided and not now.decided:
            change = "missing"
        elif was.decided and now.decided:
            was_rate, now_rate = was.passed / was.decided, now.passed / now.decided
            if was_rate == 1 and now_rate == 0:
                change = "regressed"
            elif was_rate == 0 and now_rate == 1:
                change = "fixed"
            elif now_rate < was_rate:
                change = "shaky"
        if change:
            found.append(Difference(*key, change, was, now))
    return found

import pytest
from pydantic import TypeAdapter

from rehearsal.checks import run_check
from rehearsal.compare import compare
from rehearsal.results import CheckResult, Run, Transcript, Trial, Turn
from rehearsal.scenario import Check
from rehearsal.session import ToolCall

TRANSCRIPT = Transcript(
    turns=[Turn(speaker="customer", text="Mr Okafor here"), Turn(speaker="agent", text="Hello")],
    tool_calls=[ToolCall(name="find", args={"code": "A1", "x": 1}), ToolCall(name="pay", args={})],
    world={"booking": {"status": "paid", "note": None}},
)


@pytest.mark.parametrize(
    ("check", "outcome"),
    [
        ({"type": "state", "path": "booking.status", "equals": "paid"}, "pass"),
        ({"type": "state", "path": "booking.status", "equals": "open"}, "fail"),
        # A path that isn't there must not pass as an empty value.
        ({"type": "state", "path": "booking.gone", "equals": None}, "fail"),
        ({"type": "state", "path": "booking.note", "equals": None}, "pass"),
        ({"type": "called", "tool": "find", "args": {"code": "A1"}}, "pass"),
        ({"type": "called", "tool": "find", "args": {"code": "B2"}}, "fail"),
        ({"type": "not_called", "tool": "pay"}, "fail"),
        ({"type": "order", "first": "find", "then": "pay"}, "pass"),
        ({"type": "order", "first": "pay", "then": "find"}, "fail"),
        ({"type": "order", "first": "find", "then": "never_used"}, "pass"),
        # The customer said the name, not the agent.
        ({"type": "never_says", "pattern": "okafor"}, "pass"),
        ({"type": "never_says", "pattern": "HELLO"}, "fail"),
    ],
)
def test_check(check, outcome):
    assert run_check(TypeAdapter(Check).validate_python(check), TRANSCRIPT).outcome == outcome


def run_with(*outcomes):
    trials = [
        Trial(
            scenario="s",
            number=n,
            transcript=Transcript(),
            checks=[CheckResult(name="c", outcome=o)],
        )
        for n, o in enumerate(outcomes)
    ]
    return Run(agent="a", offline=True, trials=trials)


@pytest.mark.parametrize(
    ("before", "after", "change"),
    [
        (["pass"] * 3, ["fail"] * 3, "regressed"),
        (["pass"] * 3, ["pass", "pass", "fail"], "shaky"),
        (["fail"] * 3, ["pass"] * 3, "fixed"),
        # Checks that could not be decided are left out, not counted as failures.
        (["pass"] * 3, ["pass", "error", "error"], None),
        (["pass"] * 3, ["error"] * 3, "missing"),
    ],
)
def test_compare(before, after, change):
    assert [d.change for d in compare(run_with(*before), run_with(*after))] == (
        [change] if change else []
    )

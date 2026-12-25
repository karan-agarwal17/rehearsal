"""The whole tool end to end, with scripted customers and the rule-based agents."""

from pathlib import Path

import pytest

from examples.ferry.offline import build, build_careless
from rehearsal.compare import compare
from rehearsal.customer import ScriptedCustomer
from rehearsal.report import summary, to_html
from rehearsal.results import Run
from rehearsal.runner import run_all
from rehearsal.scenario import load_scenarios

SCENARIOS = load_scenarios(Path(__file__).parent.parent / "examples/ferry/scenarios")


def play(agent, trials=1):
    results = run_all(SCENARIOS, agent, ScriptedCustomer, trials=trials)
    return Run(agent="test", offline=True, trials=results)


def test_the_careful_agent_passes_every_scenario():
    run = play(build)
    failed = [(t.scenario, t.error, t.checks) for t in run.trials if t.outcome != "pass"]
    assert failed == []


def test_the_careless_agent_fails_only_where_the_refund_was_too_late():
    run = play(build_careless)
    assert [t.scenario for t in run.trials if t.outcome == "fail"] == ["refund-too-late"]


def test_compare_names_the_checks_that_broke():
    changes = compare(play(build), play(build_careless))
    assert {(d.scenario, d.change) for d in changes} == {("refund-too-late", "regressed")}
    assert len(changes) == 2


def test_trials_do_not_share_a_world():
    # If they did, the second refund-too-late or move trial would start from a changed booking.
    run = play(build, trials=3)
    assert summary(run) == "18 of 18 conversations passed"


def test_a_saved_run_loads_back_the_same(tmp_path):
    run = play(build)
    run.save(tmp_path / "run.json")
    assert Run.load(tmp_path / "run.json") == run


def test_the_report_escapes_what_people_typed():
    run = play(build)
    run.trials[0].transcript.turns[0].text = "<script>alert(1)</script>"
    page = to_html(run)
    assert "<script>" not in page
    assert "&lt;script&gt;" in page


def test_a_crashing_agent_is_an_error_and_not_a_failure():
    class Broken:
        def __init__(self, world):
            self.world, self.tool_calls = world, []

        def reply(self, message):
            raise TimeoutError("no answer")

    run = play(Broken)
    assert {t.outcome for t in run.trials} == {"error"}
    assert run.trials[0].error == "TimeoutError: no answer"
    assert summary(run) == "0 of 0 conversations passed, 6 could not be scored"


def test_a_misspelled_field_in_a_scenario_is_rejected(tmp_path):
    text = (Path(__file__).parent.parent / "examples/ferry/scenarios/wrong_name.yaml").read_text()
    (tmp_path / "typo.yaml").write_text(text.replace("equals:", "equal:"))
    with pytest.raises(ValueError, match="equal"):
        load_scenarios(tmp_path)

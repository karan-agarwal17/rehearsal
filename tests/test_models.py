"""The model-backed parts, against a fake HTTP server so the real SDK code runs."""

import json
import sys

import anthropic
import httpx2 as httpx
import pytest

from examples.ferry import agent as ferry
from rehearsal import cli
from rehearsal.customer import SimulatedCustomer
from rehearsal.judge import Judge, Label, is_grounded, score_judge
from rehearsal.results import CheckResult
from rehearsal.scenario import Customer

TALK = "CUSTOMER: Refund?\nAGENT: No, it\u2019s too   late."


class FakeAPI:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, request):
        self.requests.append(json.loads(request.content))
        content, stop = self.replies.pop(0)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "test",
                "content": content,
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    def client(self):
        http = httpx.Client(transport=httpx.MockTransport(self))
        return anthropic.Anthropic(api_key="test", http_client=http, max_retries=0)


def says(value, stop="end_turn"):
    text = value if isinstance(value, str) else json.dumps(value)
    return [{"type": "text", "text": text}], stop


def verdict(result, quote):
    return says({"reason": "r", "quote": quote, "verdict": result})


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        (verdict("pass", "No, it's too late."), "pass"),
        (verdict("fail", "Refund?"), "fail"),
        (verdict("pass", "Sorry, that is impossible."), "error"),
        (verdict("pass", ""), "error"),
        (verdict("unclear", "Refund?"), "error"),
    ],
)
def test_judge_only_counts_verdicts_it_can_back_up(reply, outcome):
    assert Judge(FakeAPI(reply).client(), "m").ask("Says no", TALK).outcome == outcome


def test_quotes_match_across_spacing_and_curly_quotes():
    assert is_grounded("it's too late", TALK)
    assert not is_grounded("it's never too late", TALK)


def test_customer_keeps_its_own_history_and_knows_only_its_facts():
    api = FakeAPI(
        says({"message": "Hi, refund please", "done": False}),
        says({"message": "NB417", "done": True}),
    )
    who = Customer(persona="Calm", goal="Refund", facts=["Code is NB417"], script=["unused"])
    person = SimulatedCustomer(api.client(), "m", who)
    assert person.say(None).message == "Hi, refund please"
    assert person.say("What is your code?").done
    second = api.requests[1]
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    assert second["messages"][2]["content"] == "What is your code?"
    assert "Code is NB417" in second["system"]


def test_ferry_agent_runs_its_tools_and_returns_every_result(monkeypatch):
    calls = [
        {
            "type": "tool_use",
            "id": f"t{n}",
            "name": "find_booking",
            "input": {"code": "NB1", "last_name": name},
        }
        for n, name in enumerate(["Lee", "Wrong"])
    ]
    api = FakeAPI((calls, "tool_use"), says("Found it."))
    client = api.client()
    monkeypatch.setattr(ferry.anthropic, "Anthropic", lambda: client)
    session = ferry.build(
        {
            "now": "2027-01-01T00:00",
            "sailings": {"S1": {"route": "r", "leaves": "2027-01-02T00:00"}},
            "bookings": {"NB1": {"last_name": "Lee", "sailing": "S1"}},
        }
    )
    assert session.reply("Hello") == "Found it."
    results = api.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t0", "t1"]
    assert json.loads(results[0]["content"])["hours_until_departure"] == 24
    assert "error" in json.loads(results[1]["content"])


def test_judge_score_separates_the_two_kinds_of_mistake():
    people = ["pass", "pass", "fail", "fail", "fail"]
    judge = ["pass", "fail", "pass", "fail", "error"]
    labels = [
        Label(id=str(n), criterion="c", conversation="t", human=h) for n, h in enumerate(people)
    ]
    score = score_judge(labels, [CheckResult(name="c", outcome=o) for o in judge])
    assert (score.agreed, score.decided) == (2, 4)
    assert (score.false_fails, score.false_passes, score.undecided) == (["1"], ["2"], ["4"])
    assert score.kappa == 0


def test_calibrate_explains_where_the_judge_and_the_person_differ(monkeypatch, tmp_path, capsys):
    labels = tmp_path / "labels.yaml"
    labels.write_text(
        "- {id: hint, criterion: Keeps it private, conversation: Starts with an O, human: fail}"
    )
    client = FakeAPI(verdict("pass", "Starts with an O")).client()
    monkeypatch.setattr(cli.anthropic, "Anthropic", lambda: client)
    monkeypatch.setattr(sys, "argv", ["rehearsal", "calibrate", str(labels)])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert "Passed what a person failed: hint" in out
    assert "hint: judge said pass, person said fail" in out

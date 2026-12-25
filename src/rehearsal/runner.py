"""Plays every scenario several times and scores each conversation."""

import copy
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from rehearsal.checks import run_check
from rehearsal.customer import CustomerSession
from rehearsal.judge import Judge
from rehearsal.results import Transcript, Trial, Turn
from rehearsal.scenario import Customer, Scenario
from rehearsal.session import AgentFactory

CustomerFactory = Callable[[Customer], CustomerSession]


def play(scenario: Scenario, agent: AgentFactory, customer: CustomerFactory) -> Transcript:
    # Every trial gets its own world, or one trial's refund would leak into the next.
    session = agent(copy.deepcopy(scenario.world))
    person = customer(scenario.customer)
    turns: list[Turn] = []
    reply: str | None = None
    for _ in range(scenario.max_turns):
        said = person.say(reply)
        turns.append(Turn(speaker="customer", text=said.message))
        reply = session.reply(said.message)
        turns.append(Turn(speaker="agent", text=reply))
        if said.done:
            break
    return Transcript(turns=turns, tool_calls=session.tool_calls, world=session.world)


def run_trial(
    scenario: Scenario,
    number: int,
    agent: AgentFactory,
    customer: CustomerFactory,
    judge: Judge | None,
) -> Trial:
    trial = Trial(scenario=scenario.id, number=number, transcript=Transcript())
    try:
        trial.transcript = play(scenario, agent, customer)
        trial.checks = [run_check(c, trial.transcript) for c in scenario.checks]
        if judge:
            text = trial.transcript.as_text()
            trial.checks += [judge.ask(criterion, text) for criterion in scenario.judge]
    except Exception as error:  # one broken trial must not lose the rest of the run
        trial.error = f"{type(error).__name__}: {error}"
    return trial


def run_all(
    scenarios: list[Scenario],
    agent: AgentFactory,
    customer: CustomerFactory,
    judge: Judge | None = None,
    trials: int = 1,
    workers: int = 4,
) -> list[Trial]:
    jobs = [(s, n) for s in scenarios for n in range(1, trials + 1)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: run_trial(job[0], job[1], agent, customer, judge), jobs))

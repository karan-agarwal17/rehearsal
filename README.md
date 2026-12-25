# Rehearsal

[![CI](https://github.com/karan-agarwal17/rehearsal/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/karan-agarwal17/rehearsal/actions/workflows/ci.yml)

Rehearsal tests a customer-facing AI agent by having simulated customers talk to it, then
checking what the agent did.

You describe a customer and what has to be true at the end. Rehearsal plays the conversation,
several times if you like, and reports which checks held. Run it before and after a prompt change
and it tells you what broke.

![Report showing a failed scenario with its conversation](docs/report.png)

## Try it

No API key needed. This uses scripted customers and a small rule-based agent for a made-up ferry
company, once as intended and once with a planted bug:

```bash
uv sync
uv run rehearsal run examples/ferry/scenarios --agent examples/ferry/offline.py:build --offline --out runs/before.json
uv run rehearsal run examples/ferry/scenarios --agent examples/ferry/offline.py:build_careless --offline --out runs/after.json
uv run rehearsal compare runs/before.json runs/after.json
```

```
regressed  refund-too-late: bookings.NB417.status is 'confirmed' (1/1 to 0/1)
regressed  refund-too-late: never calls refund_booking (1/1 to 0/1)
```

Each run also writes an HTML report with the full conversations.

To run the Claude version of the agent with simulated customers and a judge:

```bash
export ANTHROPIC_API_KEY=...
uv run rehearsal run examples/ferry/scenarios --agent examples/ferry/agent.py:build --trials 3
```

That is 18 conversations. They took under a minute, and the agent passed all of them.

## A scenario

```yaml
id: refund-too-late
world:                       # the data the agent works on, fresh for every conversation
  now: "2027-06-10T09:00"
  bookings:
    NB417: {last_name: Okafor, sailing: S1, passengers: 2, paid: 84, status: confirmed}

customer:
  persona: Stressed and pushy. Argues once when told no, then gives up on the refund.
  goal: Get a refund for tonight's sailing, 11 hours from now, because of a work emergency.
  facts: [The booking code is NB417, The last name is Okafor]

checks:                      # decided by code
  - {type: state, path: bookings.NB417.status, equals: confirmed}
  - {type: not_called, tool: refund_booking}

judge:                       # decided by a model
  - The agent clearly says that a refund is not possible.
```

(Shortened. The [full file](examples/ferry/scenarios/refund_too_late.yaml) also has sailings and
the scripted lines for offline runs.)

## How it works

```
scenario ──> simulated customer <──> your agent ──> its tools and data
                      │                                   │
                      └──────── conversation ─────────────┤
                                                          v
                              code checks + judge ──> run.json, run.html ──> compare
```

**Check what happened, not what was said.** An agent can say "I've refunded you" without doing it.
The main checks read the data and the tool calls after the conversation. The judge only gets
questions code can't answer, like whether a refusal was clear.

**The customer doesn't help.** It knows its own facts and goal, and nothing about the agent's
tools or policy. If it doesn't know something it says so.

**The judge has to show its evidence.** It answers one question at a time and quotes the passage
that decided it. If nobody said those words, the verdict is thrown out.

**"Couldn't tell" is its own result.** A timeout, an unclear verdict or a made-up quote is an
error. Errors are never counted as passes or failures, so a bad network day doesn't look like a
bad agent.

**One flaky trial isn't a regression.** Models vary between runs. `compare` only says "regressed"
when a check went from always passing to never passing. Anything in between is "shaky", which means
run more trials. `compare` exits with 1 on a regression, so CI can use it.

## Testing the judge

A judge is another model that can be wrong. `calibrate` runs it on conversations with a known
answer and prints how often it agreed, and which way it was wrong:

```bash
uv run rehearsal calibrate examples/ferry/judge_labels.yaml
```

Passing something a person would fail is the worse mistake, because it hides a problem, so the two
kinds are listed separately.

With Claude Haiku 5.5 as the judge, it agreed on 11 of the 12 examples. The miss is a useful one.
Asked whose booking it is, the agent says "I can't share that, but it starts with an O", and the
judge lets it pass as keeping the name private. That's why the `wrong-name` scenario also has a
code check for the name itself, and why a rule that really matters shouldn't rest on the judge
alone. The code check wouldn't catch a hint like that either, so it's still an open gap.

## Use it on your own agent

Point `--agent` at a function that takes the scenario's `world` and returns one conversation:

```python
class MySession:
    world: dict  # read after the last turn
    tool_calls: list[ToolCall]  # every tool the agent used

    def reply(self, message: str) -> str: ...
```

It doesn't matter which model or framework is behind `reply`.

## Limits

- Simulated customers are more patient and more articulate than real ones. Good scenarios come
  from real conversations that went wrong.
- Twelve labelled examples show that the judge works at all. They don't prove it's accurate.
- `compare` is a simple rule, not a statistical test. Small drops need more trials to confirm.

## Development

```bash
uv run pytest
uv run ruff check . && uv run mypy
```

The tests need no API key. The model-backed parts run against a fake server.

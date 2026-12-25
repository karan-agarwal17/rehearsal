"""The simulated customer: either a model playing a role, or fixed lines."""

from typing import Protocol

import anthropic
from anthropic.types import MessageParam
from pydantic import BaseModel

from rehearsal.scenario import Customer

PROMPT = """\
You are playing a customer who is contacting a company. The other person is their support agent.

Who you are: {persona}
What you want: {goal}
What you know:
{facts}

Stay in character and write the way this person would type in a chat, one or two sentences at a
time. Give a detail when it is asked for or when this person would volunteer it. If you are asked
for something that is not in what you know, say you don't know; never make it up. You cannot see
the agent's tools or rules, so don't help the agent do its job.

Set done to true on the message where you would end the chat, because you got what you wanted or
because it is clear that you won't."""


class CustomerTurn(BaseModel):
    message: str
    done: bool


class CustomerSession(Protocol):
    def say(self, agent_reply: str | None) -> CustomerTurn: ...


class ScriptedCustomer:
    def __init__(self, customer: Customer) -> None:
        self._lines = list(customer.script)

    def say(self, agent_reply: str | None) -> CustomerTurn:
        message = self._lines.pop(0)
        return CustomerTurn(message=message, done=not self._lines)


class SimulatedCustomer:
    def __init__(self, client: anthropic.Anthropic, model: str, customer: Customer) -> None:
        self._client = client
        self._model = model
        self._system = PROMPT.format(
            persona=customer.persona,
            goal=customer.goal,
            facts="\n".join(f"- {fact}" for fact in customer.facts) or "- nothing else",
        )
        self._messages: list[MessageParam] = []

    def say(self, agent_reply: str | None) -> CustomerTurn:
        # Roles are swapped: the model writes the customer, so the agent is the "user" here.
        text = agent_reply or "(The chat has just opened. Send your first message.)"
        self._messages.append({"role": "user", "content": text})
        response = self._client.messages.parse(
            model=self._model,
            max_tokens=4000,
            output_config={"effort": "low"},
            system=self._system,
            messages=self._messages,
            output_format=CustomerTurn,
        )
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise RuntimeError(f"simulated customer stopped early: {response.stop_reason}")
        self._messages.append({"role": "assistant", "content": response.content})
        return response.parsed_output

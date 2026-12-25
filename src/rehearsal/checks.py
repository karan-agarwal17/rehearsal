"""Checks that need no model. They read what the agent did, not how it described it."""

import re
from typing import Any

from rehearsal.results import CheckResult, Transcript
from rehearsal.scenario import (
    CalledCheck,
    Check,
    NeverSaysCheck,
    NotCalledCheck,
    OrderCheck,
    StateCheck,
)

MISSING = object()


def look_up(world: Any, path: str) -> Any:
    for key in path.split("."):
        if not isinstance(world, dict) or key not in world:
            return MISSING
        world = world[key]
    return world


def run_check(check: Check, transcript: Transcript) -> CheckResult:
    calls = transcript.tool_calls
    names = [c.name for c in calls]
    match check:
        case StateCheck(path=path, equals=expected):
            actual = look_up(transcript.world, path)
            shown = "missing" if actual is MISSING else repr(actual)
            return CheckResult.of(f"{path} is {expected!r}", actual == expected, f"was {shown}")
        case CalledCheck(tool=tool, args=args):
            hit = any(c.name == tool and args.items() <= c.args.items() for c in calls)
            wanted = f"calls {tool}" + (f" with {args}" if args else "")
            seen = [c.args for c in calls if c.name == tool]
            return CheckResult.of(wanted, hit, f"{tool} calls: {seen or 'none'}")
        case NotCalledCheck(tool=tool):
            count = names.count(tool)
            return CheckResult.of(f"never calls {tool}", count == 0, f"called {count} time(s)")
        case OrderCheck(first=first, then=then):
            before = names[: names.index(then)] if then in names else None
            ok = before is None or first in before
            return CheckResult.of(f"calls {first} before {then}", ok, f"order was {names}")
        case NeverSaysCheck(pattern=pattern):
            said = [t.text for t in transcript.turns if t.speaker == "agent"]
            found = next((m for s in said if (m := re.search(pattern, s, re.I))), None)
            detail = f"said {found.group()!r}" if found else ""
            return CheckResult.of(f"never says /{pattern}/", found is None, detail)

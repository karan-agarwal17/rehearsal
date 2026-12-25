"""Command line: run, compare, calibrate."""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

from rehearsal.compare import compare
from rehearsal.customer import ScriptedCustomer, SimulatedCustomer
from rehearsal.judge import Judge, load_labels, score_judge
from rehearsal.report import summary, to_html
from rehearsal.results import Run
from rehearsal.runner import run_all
from rehearsal.scenario import load_scenarios
from rehearsal.session import load_agent

DEFAULT_MODEL = "claude-haiku-5-5"


def cmd_run(args: argparse.Namespace) -> int:
    scenarios = load_scenarios(args.scenarios)
    agent = load_agent(args.agent)
    if args.offline:
        # Scripted customers say the same thing every time, and nothing can judge tone offline.
        run = Run(
            agent=args.agent,
            offline=True,
            trials=run_all(scenarios, agent, ScriptedCustomer, trials=args.trials),
        )
    else:
        client = anthropic.Anthropic()
        models = {"customer": args.customer_model, "judge": args.judge_model}
        trials = run_all(
            scenarios,
            agent,
            lambda who: SimulatedCustomer(client, args.customer_model, who),
            Judge(client, args.judge_model),
            trials=args.trials,
        )
        run = Run(agent=args.agent, offline=False, models=models, trials=trials)

    run.save(args.out)
    page = args.out.with_suffix(".html")
    page.write_text(to_html(run))
    for trial in run.trials:
        print(f"{trial.outcome:5}  {trial.scenario} #{trial.number}")
        for check in trial.checks:
            if check.outcome != "pass":
                print(f"         {check.outcome}: {check.name}. {check.detail}")
        if trial.error:
            print(f"         {trial.error}")
    print(f"\n{summary(run)}\nSaved {args.out} and {page}")
    # Failing scenarios are a finding, so they exit 0. Only a run that scored nothing is broken.
    return 0 if any(t.outcome != "error" for t in run.trials) else 1


def cmd_compare(args: argparse.Namespace) -> int:
    before, after = Run.load(args.before), Run.load(args.after)
    if before.offline != after.offline:
        print("Can't compare an offline run with a live one.", file=sys.stderr)
        return 2
    differences = compare(before, after)
    for d in differences:
        print(f"{d.change:9}  {d.scenario}: {d.check} ({d.before} to {d.after})")
    if not differences:
        print("No check got better or worse.")
    return 1 if any(d.change in ("regressed", "missing") for d in differences) else 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    labels = load_labels(args.labels)
    judge = Judge(anthropic.Anthropic(), args.judge_model)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda x: judge.ask(x.criterion, x.conversation), labels))
    score = score_judge(labels, results)
    kappa = "n/a" if score.kappa is None else f"{score.kappa:.2f}"
    print(f"Agreed with the human label on {score.agreed} of {score.decided} (kappa {kappa})")
    print(f"Passed what a person failed: {', '.join(score.false_passes) or 'none'}")
    print(f"Failed what a person passed: {', '.join(score.false_fails) or 'none'}")
    print(f"Could not decide: {', '.join(score.undecided) or 'none'}")
    for label, result in zip(labels, results, strict=True):
        if result.outcome != label.human:
            print(f"\n{label.id}: judge said {result.outcome}, person said {label.human}")
            print(f"  {result.detail}")
    return 0


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parser() -> argparse.ArgumentParser:
    judge_model = os.environ.get("REHEARSAL_JUDGE_MODEL", DEFAULT_MODEL)
    root = argparse.ArgumentParser(prog="rehearsal", description=__doc__)
    commands = root.add_subparsers(required=True)

    run = commands.add_parser("run", help="play the scenarios against an agent")
    run.add_argument("scenarios", type=Path, help="folder of scenario .yaml files")
    run.add_argument("--agent", required=True, help="path/to/file.py:function")
    run.add_argument("--trials", type=positive, default=1, help="conversations per scenario")
    run.add_argument("--offline", action="store_true", help="scripted customers, no API key")
    run.add_argument("--out", type=Path, default=Path("runs/latest.json"))
    run.add_argument("--customer-model", default=DEFAULT_MODEL)
    run.add_argument("--judge-model", default=judge_model)
    run.set_defaults(func=cmd_run)

    diff = commands.add_parser("compare", help="show what changed between two runs")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    diff.set_defaults(func=cmd_compare)

    check = commands.add_parser("calibrate", help="test the judge against human labels")
    check.add_argument("labels", type=Path)
    check.add_argument("--judge-model", default=judge_model)
    check.set_defaults(func=cmd_calibrate)
    return root


def main() -> None:
    args = parser().parse_args()
    sys.exit(args.func(args))

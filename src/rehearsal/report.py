"""A single HTML file with every conversation, so a failure can be read and not just counted."""

from html import escape
from itertools import groupby

from rehearsal.results import Run, Trial

CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1c2024;--dim:#667080;--line:#e2e5e9;--soft:#f5f6f8;
--pass:#18794e;--fail:#c62a2f;--error:#946800}
@media(prefers-color-scheme:dark){:root{--bg:#15171a;--fg:#e8eaed;--dim:#9aa3af;--line:#2c3036;
--soft:#1e2125;--pass:#4cc38a;--fail:#ff8589;--error:#f0c000}}
body{font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:860px;
margin:40px auto;padding:0 20px}
h1{font-size:22px;margin:0}h2{font-size:16px;margin:32px 0 8px}
.dim{color:var(--dim)}.pass{color:var(--pass)}.fail{color:var(--fail)}.error{color:var(--error)}
details{border:1px solid var(--line);border-radius:8px;margin:8px 0;padding:10px 14px}
summary{cursor:pointer;font-weight:600}ul{list-style:none;padding:0}li{margin:6px 0}
li b{display:inline-block;width:48px}li small{display:block;margin-left:48px;color:var(--dim)}
.turn{background:var(--soft);border-radius:8px;padding:8px 12px;margin:6px 0;white-space:pre-wrap;
overflow-wrap:anywhere}
.customer{margin-right:80px}.agent{margin-left:80px}.turn span{display:block;font-size:12px}
code{font-size:13px;overflow-wrap:anywhere}
"""


def summary(run: Run) -> str:
    outcomes = [t.outcome for t in run.trials]
    decided = outcomes.count("pass") + outcomes.count("fail")
    text = f"{outcomes.count('pass')} of {decided} conversations passed"
    if errors := outcomes.count("error"):
        text += f", {errors} could not be scored"
    return text


def _trial(trial: Trial) -> str:
    checks = "".join(
        f'<li><b class="{c.outcome}">{c.outcome}</b>{escape(c.name)}'
        f"{' <span class=dim>(judge)</span>' if c.judged else ''}"
        f"{f'<small>{escape(c.detail)}</small>' if c.detail else ''}</li>"
        for c in trial.checks
    )
    turns = "".join(
        f'<div class="turn {t.speaker}"><span class=dim>{t.speaker}</span>{escape(t.text)}</div>'
        for t in trial.transcript.turns
    )
    calls = "".join(
        f"<li><code>{escape(c.name)}({escape(str(c.args))})</code></li>"
        for c in trial.transcript.tool_calls
    )
    error = f'<p class="error">{escape(trial.error)}</p>' if trial.error else ""
    is_open = " open" if trial.outcome != "pass" else ""
    return (
        f'<details{is_open}><summary>Trial {trial.number}: <span class="{trial.outcome}">'
        f"{trial.outcome}</span></summary>{error}<ul>{checks}</ul>{turns}"
        f"{f'<p class=dim>Tools used</p><ul>{calls}</ul>' if calls else ''}</details>"
    )


def to_html(run: Run) -> str:
    sections = "".join(
        f"<h2>{escape(name)}</h2>{''.join(map(_trial, trials))}"
        for name, trials in groupby(run.trials, key=lambda t: t.scenario)
    )
    how = "offline, scripted customers, no judge" if run.offline else str(run.models)
    return (
        "<!doctype html><html lang=en><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width'>"
        f"<title>Rehearsal report</title><style>{CSS}</style>"
        f"<h1>{escape(summary(run))}</h1>"
        f"<p class=dim>{escape(run.agent)} · {escape(how)}</p>{sections}</html>\n"
    )

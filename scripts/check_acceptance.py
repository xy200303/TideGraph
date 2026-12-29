"""Report the eight optimization checklists and detect drift in the phase plan."""

import re
from collections import Counter
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def report(checklist: str, plan: str, *, require_complete: bool = False) -> str:
    totals: Counter[str] = Counter()
    passed: Counter[str] = Counter()
    current = None
    for line in checklist.splitlines():
        if line.startswith("## "):
            current = None
            if match := re.match(r"## (P\d+-\d+) ", line):
                current = match[1]
                if current in totals:
                    raise ValueError(f"duplicate section {current}")
                totals[current] = 0
        elif match := re.match(r"- \[([ xX])\] ", line):
            if not current:
                raise ValueError(f"unassigned criterion: {line}")
            totals[current] += 1
            passed[current] += int(match[1] != " ")

    planned = {}
    for key, count in re.findall(
        r"^\| [A-D] \| \[(P\d+-\d+) [^|]+\| (\d+) \|", plan, re.MULTILINE
    ):
        if key in planned:
            raise ValueError(f"duplicate plan row {key}")
        planned[key] = int(count)
    if not totals or not all(totals.values()) or dict(totals) != planned:
        raise ValueError(f"checklist {dict(totals)} disagrees with plan {planned}")

    if require_complete:
        missing = [f"{key} {passed[key]}/{count}" for key, count in totals.items()
                   if passed[key] != count]
        if missing:
            raise ValueError("incomplete acceptance criteria: " + ", ".join(missing))

    lines = []
    for priority in sorted({key.split("-")[0] for key in totals}):
        keys = sorted(k for k in totals if k.startswith(priority + "-"))
        done = sum(passed[k] for k in keys)
        count = sum(totals[k] for k in keys)
        detail = ", ".join(f"{k} {passed[k]}/{totals[k]}" for k in keys)
        lines.append(f"{priority}  {done}/{count}  ({detail})")
    lines.append(f"Checklist only  {passed.total()}/{totals.total()}")
    return "\n".join(lines)


def read_report(*, require_complete: bool = False) -> str:
    return report(
        (DOCS / "releases/0.6.0/八项优化实施与验收.md").read_text(encoding="utf8"),
        (DOCS / "releases/0.6.0/分阶段重构计划.md").read_text(encoding="utf8"),
        require_complete=require_complete,
    )


if __name__ == "__main__":
    print(read_report())

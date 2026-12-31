"""Report the eight optimization checklists and detect drift in the phase plan."""

import re
from collections import Counter
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


# Only the independent-host recovery run in #19 was deferred for these releases.
# Keep its checkbox open and include it in the published completion count.
RECOVERY = "跨机多分区测试中协调器不收取完整边表。分别在最后一块提交前、发布清单前中断，恢复后每个源行范围恰好提交一次。"


def report(checklist: str, plan: str, *, require_complete: bool = False,
           release_version: str | None = None) -> str:
    pending = []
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
            if match[1] == " ":
                pending.append((current, line[match.end():]))

    planned = {}
    for key, count in re.findall(
        r"^\| [A-D] \| \[(P\d+-\d+) [^|]+\| (\d+) \|", plan, re.MULTILINE
    ):
        if key in planned:
            raise ValueError(f"duplicate plan row {key}")
        planned[key] = int(count)
    if not totals or not all(totals.values()) or dict(totals) != planned:
        raise ValueError(f"checklist {dict(totals)} disagrees with plan {planned}")

    waived = (
        require_complete and release_version in ("0.6.0", "0.6.1")
        and len(pending) == 1 and pending[0][0] == "P1-02"
        and totals["P1-02"] == 5 and pending[0][1].startswith(RECOVERY)
    )
    if require_complete and not waived:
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
    if waived:
        lines.append(f"WAIVER v{release_version} only: #19 independent-host Flight recovery NOT verified")
    return "\n".join(lines)


def read_report(*, require_complete: bool = False, release_version: str | None = None) -> str:
    return report(
        (DOCS / "releases/0.6.0/八项优化实施与验收.md").read_text(encoding="utf8"),
        (DOCS / "releases/0.6.0/分阶段重构计划.md").read_text(encoding="utf8"),
        require_complete=require_complete, release_version=release_version,
    )


if __name__ == "__main__":
    print(read_report())

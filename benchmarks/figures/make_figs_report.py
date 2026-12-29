"""CLI entry point generating all 9 vector PDF/SVG benchmark report figures."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures.report import generate_report_figures  # noqa: E402


def main() -> None:
    generate_report_figures()


if __name__ == "__main__":
    main()

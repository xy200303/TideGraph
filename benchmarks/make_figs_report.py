"""CLI entry point generating all 9 vector PDF/SVG benchmark report figures."""

from __future__ import annotations

from figures.report import generate_report_figures


def main() -> None:
    generate_report_figures()


if __name__ == "__main__":
    main()

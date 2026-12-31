"""Render new samples using the existing TideGraph XeLaTeX and figure styles."""

import json
import subprocess
import tempfile
from pathlib import Path

from .study_render import draw
from .report_choices import cross_figure
from .report_execution import execution_panels
from .report_panels import charts
from .plots import plt
from .paper_plots import native_figure, paper_style, python_figure

OUT = Path(__file__).resolve().parents[2] / "docs/benchmarks/0.6.0"


def compile_pdf(path, engine="xelatex"):
    pdf = path.with_suffix(".pdf").name
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            engine,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-no-shell-escape",
            "-output-directory=" + tmp,
            path.name,
        ]
        for _ in range(2):
            proc = subprocess.run(
                cmd, cwd=OUT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            if proc.returncode:
                raise RuntimeError(proc.stdout[-1800:].decode("utf8", errors="replace"))
        log = (Path(tmp) / path.with_suffix(".log").name).read_text(
            encoding="utf8", errors="replace"
        )
        for line in log.splitlines():
            if "Overfull " in line or "Missing character" in line:
                print(path.name, line)
        (OUT / pdf).write_bytes((Path(tmp) / pdf).read_bytes())


def legends(t):
    return {
        "python": t(
            "BFS 与 PageRank 的原始耗时、经验累积分布及时间与误差的关系。粗线为四分位区间，竖线为中位数。",
            "BFS and PageRank samples, empirical distribution and time vs error. Thick lines span quartiles. Ticks show medians.",
        ),
        "bfs_cache": t(
            "BFS 中位耗时。IPC 和 GraphAr 单独设色，深色表示面板内较长的耗时。",
            "Median BFS time. Each panel uses its own scale. Darker cells indicate longer times.",
        ),
        "pagerank": t(
            "不同状态驻留方式的单次耗时、四分位区间与中位数。",
            "Samples, interquartile ranges and medians by state residency.",
        ),
        "mst": t(
            "同一输入上 Kruskal 和 Borůvka 的中位耗时。连线标明配对关系。",
            "Paired median times for Kruskal and Borůvka on identical inputs.",
        ),
        "sbm": t(
            "SBM 拟合耗时。点与竖线分别表示中位数与 P95。",
            "SBM fitting time. Dots mark medians and ticks mark P95.",
        ),
        "operator_cost": t(
            "全量候选与分桶方案的原始耗时、四分位区间与中位数。",
            "Samples, interquartile ranges and medians with all pairs or bucketed candidates.",
        ),
    }


def report(en, pdf, chapters, py, study, cross):
    paper_style()
    if not en:
        for c in study:
            draw(c)
        for key, *_ in chapters:
            dest = OUT / "figures" / key
            if key == "python":
                python_figure(py, dest)
            else:
                native_figure(key, read_sample(key), dest)
    with plt.rc_context():
        if not en:
            charts(study, OUT / "figures")
            cross_figure(cross, OUT / "figures")
        execution_panels(study, OUT, en)
    compile_pdf(OUT / pdf.replace(".pdf", ".tex"))


def read_sample(key):
    return json.loads((OUT / (key + ".json")).read_text(encoding="utf8"))["cases"]

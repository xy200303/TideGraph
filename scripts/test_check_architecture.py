"""Negative cases for the production dependency boundary."""

import tempfile
import unittest
from pathlib import Path

from check_architecture import (
    DIRECT, ROOT, binding_problems, cpu_tree_problems, dependency_problems, dependency_report,
    kernel_memory_problems,
)


def check_edge(source, target, *, features=None, **kwargs):
    packages = {name: {"name": name, "features": {}, "dependencies": []} for name in DIRECT}
    package = packages[source]
    package["features"] = features or {}
    package["dependencies"].append({"kind": None, "name": target, "optional": False, **kwargs})
    return dependency_problems({"packages": list(packages.values())})


class DependencyTests(unittest.TestCase):
    def test_only_builtin_registration_names_concrete_kernels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runtime = root / "crates/runtime/src"
            (runtime / "planner").mkdir(parents=True)
            reference = "pub use tg_kernels_cpu::score;"
            (runtime / "builtin.rs").write_text(reference, encoding="utf-8")
            planner = runtime / "planner/builtin.rs"
            planner.write_text("// tg_kernels_gpu::score\nuse tg_backend::KernelPlugin;", encoding="utf-8")
            self.assertEqual(binding_problems(root), [])
            planner.write_text(reference + "\ntg_analytics_gpu::run();", encoding="utf-8")
            issues = binding_problems(root)
            self.assertEqual(len(issues), 2)
            self.assertIn("builtin.rs:2", issues[1])

    def test_memory_policy_stays_outside_migrated_kernels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cpu = root / "crates/analytics-cpu/src"
            (cpu / "pagerank").mkdir(parents=True)
            kernel = cpu / "pagerank/scatter.rs"
            kernel.write_text("// Headroom\nlet a = scores.page(0)?;", encoding="utf-8")
            self.assertEqual(kernel_memory_problems(root), [])
            kernel.write_text("use tg_core::Headroom;\ngraph.resource_budget();", encoding="utf-8")
            (cpu / "wcc.rs").write_text("budget.reserve_measured();", encoding="utf-8")
            (cpu / "spectral.rs").write_text("graph.resource_budget();", encoding="utf-8")
            (cpu / "centrality.rs").write_text("Headroom::local(None);", encoding="utf-8")
            (cpu / "traversal").mkdir()
            (cpu / "traversal" / "shortest.rs").write_text("graph.resource_budget();", encoding="utf-8")
            self.assertEqual(len(kernel_memory_problems(root)), 6)

    def test_report_distinguishes_optional_and_dev_dependencies(self):
        dep = {"kind": None, "name": "b", "optional": True}
        packages = [
            {"name": "a", "dependencies": [dep, dep, dict(dep, kind="dev", name="c")]},
            {"name": "b", "dependencies": []},
            {"name": "c", "dependencies": []},
        ]
        report = dependency_report({"packages": packages})
        self.assertIn("b | 1 | - | -", report)
        self.assertIn("a | 0 | - | b", report)
        self.assertIn("c | 0 | - | -", report)

    def test_default_cache_excludes_async_runtimes(self):
        root = "0tidegraph v0.0.0|default\n1tg-core v0.0.0|\n"
        valid = root + "2lru v0.19.2|"
        self.assertFalse(cpu_tree_problems(valid))
        self.assertTrue(cpu_tree_problems(root + "2foyer-memory v0.22.3|default"))
        for features in ("rt", "net,rt", "rt,rt-multi-thread", "io-util,rt", "full,rt"):
            self.assertTrue(cpu_tree_problems(valid + "\n3tokio v1.54.1|" + features))
        for unexpected in ("tokio", "tokio-util", "foyer-tokio", "wgpu", "cudarc", "tonic",
                           "arrow-flight", "governor", "postgres", "redb", "object_store"):
            with self.subTest(package=unexpected):
                self.assertTrue(cpu_tree_problems(valid + f"\n2{unexpected} v1.0.0|rt (*)"))
        self.assertTrue(cpu_tree_problems(""))
        self.assertTrue(cpu_tree_problems("invalid"))

    def test_reverse_and_cross_domain_edges(self):
        for source, target in (
            ("tg-runtime", "tg-distributed"),
            ("tg-kernels-cpu", "tg-runtime"),
            ("tg-analytics-cpu", "tg-kernels-gpu"),
            ("tg-statistics", "tg-backend"),
            ("tg-statistics-cpu", "tg-backend"),
            ("tg-server", "tg-statistics-cpu"),
        ):
            with self.subTest(source=source, target=target):
                for kind in [None, "build"]:
                    errors = check_edge(source, target, kind=kind, optional=True)
                    self.assertIn(f"{source} -> {target}", errors[0])

    def test_external_benchmark_path(self):
        path = str(ROOT / "benchmarks" / "rust_components")
        self.assertIn("tg-core -> timing", check_edge("tg-core", "timing", path=path)[0])
        self.assertIn("tg-core -> timing", check_edge("tg-core", "timing", path=path, kind="dev")[0])

    def test_external_benchmark_example(self):
        packages = {name: {"name": name, "features": {}, "dependencies": []} for name in DIRECT}
        packages["tidegraph"]["targets"] = [{
            "name": "measurement", "src_path": str(ROOT / "benchmarks" / "operator.rs")
        }]
        problems = dependency_problems({"packages": list(packages.values())})
        self.assertIn("tidegraph -> measurement", problems[0])

    def test_runtime_gpu_requires_explicit_feature(self):
        args = ("tg-runtime", "tg-analytics-gpu")
        self.assertTrue(check_edge(*args))
        self.assertTrue(check_edge(*args, optional=True))
        self.assertFalse(check_edge(*args, optional=True, rename="gpu_ops", features={"gpu": ["dep:gpu_ops"]}))

    def test_statistical_adapter_and_contract(self):
        self.assertFalse(check_edge("tg-backend", "tg-statistics"))
        self.assertFalse(check_edge("tg-analytics-cpu", "tg-statistics-cpu"))


if __name__ == "__main__":
    unittest.main()

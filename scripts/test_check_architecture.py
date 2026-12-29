"""Negative and boundary cases for dependency, memory, and directory layout gates."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from check_architecture import (
    CargoTarget,
    DIRECT,
    ROOT,
    binding_problems,
    cargo_targets_from_manifests,
    cargo_targets_from_metadata,
    collect_worktree_files,
    compare_layout_no_new,
    cpu_tree_problems,
    dependency_problems,
    dependency_report,
    format_layout_report,
    kernel_memory_problems,
    layout_problems,
    scan_layout,
    scan_worktree_layout,
)


def check_edge(source, target, *, features=None, **kwargs):
    packages = {name: {"name": name, "features": {}, "dependencies": []} for name in DIRECT}
    package = packages[source]
    package["features"] = features or {}
    package["dependencies"].append({"kind": None, "name": target, "optional": False, **kwargs})
    return dependency_problems({"packages": list(packages.values())})


def make_virtual_scan(sources: dict[str, str], manifest_extra: dict[str, str] | None = None):
    manifests = {
        "Cargo.toml": '[workspace]\nmembers = ["crates/core", "crates/server"]\nexclude = ["sdks/python", "benchmarks"]\n',
        "crates/core/Cargo.toml": '[package]\nname = "tg-core"\nversion = "0.1.0"\n',
        "crates/server/Cargo.toml": '[package]\nname = "tg-server"\nversion = "0.1.0"\n',
        "sdks/python/Cargo.toml": '[package]\nname = "tidegraph-py"\nversion = "0.1.0"\n[lib]\nname = "_native"\npath = "rust/lib.rs"\n',
        "benchmarks/Cargo.toml": '[package]\nname = "tg-bench"\nversion = "0.1.0"\n[workspace]\n',
    }
    if manifest_extra:
        manifests.update(manifest_extra)
    all_files = {**manifests, **sources}
    targets = cargo_targets_from_manifests(all_files.keys(), all_files.__getitem__)
    return scan_layout(
        all_files.keys(),
        targets,
        read_text=all_files.__getitem__,
        read_bytes=lambda p: all_files[p].encode("utf-8"),
    )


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
            kernel.write_text(
                "// Headroom\nuse tg_core::{Workspace, WorkspaceBuffer};\n"
                "fn step(ws: &Workspace) -> tg_core::Result<WorkspaceBuffer<u32>> { ws.with_capacity(8) }\n",
                encoding="utf-8",
            )
            self.assertEqual(kernel_memory_problems(root), [])
            kernel.write_text("use tg_core::Headroom;\ngraph.resource_budget();", encoding="utf-8")
            (cpu / "wcc.rs").write_text("budget.reserve_measured();", encoding="utf-8")
            (cpu / "spectral.rs").write_text("graph.resource_budget();", encoding="utf-8")
            (cpu / "centrality.rs").write_text("Headroom::local(None);", encoding="utf-8")
            (cpu / "traversal").mkdir()
            (cpu / "traversal" / "shortest.rs").write_text("graph.resource_budget();", encoding="utf-8")
            (cpu / "community").mkdir()
            (cpu / "community" / "k_core.rs").write_text("budget.reserve_output::<u32>(n)?;", encoding="utf-8")
            (cpu / "community" / "lpa.rs").write_text("let q: Reservation;", encoding="utf-8")
            kernels_cpu = root / "crates/kernels-cpu/src"
            kernels_cpu.mkdir(parents=True)
            (kernels_cpu / "jaccard.rs").write_text("budget.allocate_output::<f32>(n)?;", encoding="utf-8")
            stats_cpu = root / "crates/statistics-cpu/src"
            stats_cpu.mkdir(parents=True)
            (stats_cpu / "ergm.rs").write_text("process_budget();", encoding="utf-8")
            self.assertEqual(len(kernel_memory_problems(root)), 10)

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


class LayoutScannerTests(unittest.TestCase):
    def test_valid_layouts_pass_and_helper_mod_is_not_target(self):
        sources = {
            "crates/core/src/lib.rs": (
                "// #[path = \"fake.rs\"]\n"
                "/* include!(\"fake.rs\") mod traversal { } */\n"
                "const EXAMPLE: &str = r#\"#[path = \"x.rs\"] include!(\"y.rs\")\"#;\n"
                "mod rows;\nmod traversal;\n"
            ),
            "crates/core/src/rows.rs": "pub fn count() -> usize { 1 }\n",
            "crates/core/src/traversal/mod.rs": (
                "mod shortest;\n#[cfg(test)]\nmod tests;\n"
                "const SHADER: &str = include_str!(\"shaders/step.wgsl\");\n"
            ),
            "crates/core/src/traversal/shortest.rs": "pub fn run() {}\n",
            "crates/core/src/traversal/shaders/step.wgsl": "@compute @workgroup_size(64) fn main() {}\n",
            "crates/core/src/traversal/tests/mod.rs": "mod cases;\n",
            "crates/core/src/traversal/tests/cases.rs": "#[test] fn ok() {}\n",
            "crates/server/src/lib.rs": "pub fn serve() {}\n",
            "crates/server/src/main.rs": "fn main() { tg_server::serve(); }\n",
            "crates/server/tests/roundtrip/main.rs": "mod edits;\n#[test] fn t() {}\n",
            "crates/server/tests/roundtrip/edits.rs": "pub fn check() {}\n",
            "crates/server/tests/common/mod.rs": "pub fn fixture() {}\n",
            "sdks/python/rust/lib.rs": "mod graph;\n",
            "sdks/python/rust/graph.rs": "pub struct PyGraph;\n",
            "benchmarks/src/lib.rs": "pub mod operators;\n",
            "benchmarks/src/main.rs": "fn main() {}\n",
            "benchmarks/src/operators/mod.rs": "pub mod mst;\n",
            "benchmarks/src/operators/mst.rs": "pub fn bench() {}\n",
        }
        manifests = {
            "Cargo.toml": '[workspace]\nmembers = ["crates/core", "crates/server"]\nexclude = ["sdks/python", "benchmarks"]\n',
            "crates/core/Cargo.toml": '[package]\nname = "tg-core"\nversion = "0.1.0"\n',
            "crates/server/Cargo.toml": '[package]\nname = "tg-server"\nversion = "0.1.0"\n',
            "sdks/python/Cargo.toml": '[package]\nname = "tidegraph-py"\nversion = "0.1.0"\n[lib]\nname = "_native"\npath = "rust/lib.rs"\n',
            "benchmarks/Cargo.toml": '[package]\nname = "tg-bench"\nversion = "0.1.0"\n[workspace]\n',
        }
        all_files = {**manifests, **sources}
        targets = cargo_targets_from_manifests(all_files.keys(), all_files.__getitem__)
        test_names = {t.name for t in targets if "test" in t.kind}
        self.assertEqual(test_names, {"roundtrip"})
        result = scan_layout(all_files.keys(), targets, read_text=all_files.__getitem__)
        self.assertEqual(result.issues, ())

    def test_coexistence_and_case_collisions_report_both_paths_at_once(self):
        result = make_virtual_scan({
            "crates/core/src/lib.rs": "mod bfs;\nmod dual;\nmod deep;\n",
            "crates/core/src/bfs.rs": "mod direction;\n",
            "crates/core/src/bfs/direction.rs": "pub fn step() {}\n",
            "crates/core/src/dual.rs": "pub fn a() {}\n",
            "crates/core/src/dual/mod.rs": "pub fn b() {}\n",
            "crates/core/src/deep/mod.rs": "mod nested;\n",
            "crates/core/src/deep/nested.rs": "mod leaf;\n",
            "crates/core/src/deep/nested/leaf.rs": "pub fn x() {}\n",
            "crates/core/src/Graph.rs": "pub struct G;\n",
            "crates/core/src/graph/csr.rs": "pub struct Csr;\n",
            "crates/core/src/build.rs": "mod merge;\n",
            "crates/core/src/build/merge.rs": "pub fn run() {}\n",
        })
        rules = {(i.rule, i.path) for i in result.issues}
        self.assertIn(("module_dir_coexistence", "crates/core/src/bfs.rs"), rules)
        self.assertIn(("module_dir_coexistence", "crates/core/src/build.rs"), rules)
        self.assertIn(("module_dir_coexistence", "crates/core/src/dual.rs"), rules)
        self.assertIn(("duplicate_module_roots", "crates/core/src/dual/mod.rs"), rules)
        self.assertIn(("module_dir_coexistence", "crates/core/src/deep/nested.rs"), rules)
        self.assertIn(("case_collision", "crates/core/src/Graph.rs"), rules)
        for issue in result.issues:
            if issue.rule in ("module_dir_coexistence", "case_collision", "duplicate_module_roots"):
                self.assertIsNotNone(issue.related, issue.format_line())
                self.assertIn("<->", issue.format_line())

    def test_missing_root_duplicate_root_path_and_inline_bypasses(self):
        result = make_virtual_scan(
            {
                "crates/core/src/lib.rs": "pub fn ok() {}\n",
                "crates/core/src/bad/mod.rs": "pub fn a() {}\n",
                "crates/core/src/bad/main.rs": "fn main() {}\n",
                "crates/core/src/spliced.rs": 'include!("spliced_part.inc");\n',
                "crates/server/src/lib.rs": 'const S: &str = include_str!("asset.sql");\n',
                "crates/server/src/asset.sql": "SELECT 1;\n",
                "benchmarks/src/main.rs": "mod operators { pub mod mst; }\nfn main() {}\n",
                "benchmarks/src/operators/mst.rs": "pub fn run() {}\n",
                "benchmarks/examples/probe.rs": '#[path = "support/rss.rs"]\nmod rss;\nfn main() {}\n',
                "benchmarks/examples/support/rss.rs": "pub fn peak() {}\n",
                "benchmarks/accuracy_eval.rs": "fn main() {}\n",
            },
            manifest_extra={
                "benchmarks/Cargo.toml": (
                    '[package]\nname = "tg-bench"\nversion = "0.1.0"\n[workspace]\n'
                    '[[example]]\nname = "accuracy_eval"\npath = "accuracy_eval.rs"\n'
                ),
            },
        )
        by_key = result.issue_map()
        self.assertIn(("duplicate_module_roots", "crates/core/src/bad/mod.rs"), by_key)
        self.assertIn(("include_macro_bypass", "crates/core/src/spliced.rs"), by_key)
        self.assertIn(("missing_module_root", "benchmarks/src/operators"), by_key)
        self.assertIn(("inline_dir_module", "benchmarks/src/main.rs"), by_key)
        self.assertIn(("missing_module_root", "benchmarks/examples/support"), by_key)
        self.assertIn(("path_attribute_bypass", "benchmarks/examples/probe.rs"), by_key)
        # Explicit [[example]] and pure include_str! asset must not false-positive
        self.assertNotIn(("missing_module_root", "benchmarks/accuracy_eval.rs"), by_key)
        self.assertNotIn(("include_macro_bypass", "crates/server/src/lib.rs"), by_key)

    def test_incremental_no_new_forbids_swapping_violations_and_missing_base(self):
        base = make_virtual_scan({
            "crates/core/src/lib.rs": "mod old_a;\nmod old_b;\n",
            "crates/core/src/old_a.rs": "mod sub;\n",
            "crates/core/src/old_a/sub.rs": "",
            "crates/core/src/old_b.rs": "mod sub;\n",
            "crates/core/src/old_b/sub.rs": "",
            "sdks/python/rust/lib.rs": "",
            "benchmarks/src/main.rs": "fn main() {}\n",
        })
        # Deleting old_a violation only -> passes no-new, still fails strict because old_b remains
        reduced = make_virtual_scan({
            "crates/core/src/lib.rs": "mod old_a;\nmod old_b;\n",
            "crates/core/src/old_a/mod.rs": "mod sub;\n",
            "crates/core/src/old_a/sub.rs": "",
            "crates/core/src/old_b.rs": "mod sub;\n",
            "crates/core/src/old_b/sub.rs": "",
            "sdks/python/rust/lib.rs": "",
            "benchmarks/src/main.rs": "fn main() {}\n",
        })
        self.assertEqual(compare_layout_no_new(reduced, base), [])
        self.assertEqual(len(reduced.issues), 1)

        # Deleting old_a while adding a conflict in sdks/python/rust or benchmarks -> fails no-new!
        swapped_py = make_virtual_scan({
            "crates/core/src/lib.rs": "mod old_a;\nmod old_b;\n",
            "crates/core/src/old_a/mod.rs": "mod sub;\n",
            "crates/core/src/old_a/sub.rs": "",
            "crates/core/src/old_b.rs": "mod sub;\n",
            "crates/core/src/old_b/sub.rs": "",
            "sdks/python/rust/lib.rs": "mod bindings;\n",
            "sdks/python/rust/bindings.rs": "mod sub;\n",
            "sdks/python/rust/bindings/sub.rs": "",
            "benchmarks/src/main.rs": "fn main() {}\n",
        })
        diff_errors = compare_layout_no_new(swapped_py, base)
        self.assertEqual(len(diff_errors), 1)
        self.assertIn("sdks/python/rust/bindings.rs", diff_errors[0])

        with self.assertRaisesRegex(ValueError, "cannot resolve base commit"):
            layout_problems("no-new", base="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef", root=ROOT, use_cargo_metadata=False)

    def test_unicode_space_worktree_untracked_deleted_and_outside_junction_safety(self):
        with tempfile.TemporaryDirectory() as outer:
            outer_path = Path(outer)
            sentinel = outer_path / "外部 哨兵"
            sentinel.mkdir()
            (sentinel / "secret.rs").write_text("mod trap;\n", encoding="utf-8")
            (sentinel / "secret").mkdir()
            (sentinel / "secret/trap.rs").write_text("", encoding="utf-8")

            repo = outer_path / "汐图 临时仓"
            (repo / "crates/core/src").mkdir(parents=True)
            (repo / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/core"]\n', encoding="utf-8")
            (repo / "crates/core/Cargo.toml").write_text('[package]\nname = "tg-core"\nversion = "0.1.0"\n', encoding="utf-8")
            (repo / ".gitignore").write_text("/target/\n", encoding="utf-8")
            (repo / "crates/core/src/lib.rs").write_text("mod legacy;\n", encoding="utf-8")
            (repo / "crates/core/src/legacy.rs").write_text("mod child;\n", encoding="utf-8")
            (repo / "crates/core/src/legacy").mkdir()
            (repo / "crates/core/src/legacy/child.rs").write_text("", encoding="utf-8")

            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)

            # Remove tracked legacy.rs and add legacy/mod.rs + an untracked violation + an empty dir + ignored target
            (repo / "crates/core/src/legacy.rs").unlink()
            (repo / "crates/core/src/legacy/mod.rs").write_text("mod child;\n", encoding="utf-8")
            (repo / "crates/core/src/empty_orphan").mkdir()
            (repo / "target/debug").mkdir(parents=True)
            (repo / "target/debug/gen.rs").write_text("", encoding="utf-8")
            (repo / "crates/core/src/fresh.rs").write_text("mod bad;\n", encoding="utf-8")
            (repo / "crates/core/src/fresh").mkdir()
            (repo / "crates/core/src/fresh/bad.rs").write_text("", encoding="utf-8")

            # Link outside sentinel inside crates/core/src (junction on Windows, symlink elsewhere)
            link_path = repo / "crates/core/src/outside_link"
            if sys.platform == "win32":
                subprocess.run(["cmd", "/c", "mklink", "/J", str(link_path), str(sentinel)],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                os.symlink(sentinel, link_path)

            files_first = collect_worktree_files(repo)
            files_second = collect_worktree_files(repo)
            self.assertEqual(files_first, files_second)
            posix_set = {p.as_posix() for p in files_first}
            self.assertNotIn("crates/core/src/legacy.rs", posix_set)
            self.assertIn("crates/core/src/legacy/mod.rs", posix_set)
            self.assertIn("crates/core/src/fresh.rs", posix_set)
            self.assertFalse(any("outside_link" in p or "secret" in p for p in posix_set))
            self.assertFalse(any(p.startswith("target/") for p in posix_set))

            errs, _ = layout_problems("no-new", base="HEAD", root=repo, use_cargo_metadata=False)
            self.assertEqual(len(errs), 1)
            self.assertIn("crates/core/src/fresh.rs", errs[0])

    def test_large_file_moved_into_mod_rs_stays_in_review_report(self):
        big_body = "pub fn step() -> usize { 1 }\n" * 1050
        result = make_virtual_scan({
            "crates/core/src/lib.rs": "pub mod big;\n",
            "crates/core/src/big/mod.rs": big_body + "mod helper;\n",
            "crates/core/src/big/helper.rs": "pub fn h() {}\n",
            "sdks/python/rust/lib.rs": "",
            "benchmarks/src/main.rs": "fn main() {}\n",
        })
        self.assertEqual(result.issues, ())
        self.assertEqual(len(result.large_files), 1)
        self.assertEqual(result.large_files[0].path, "crates/core/src/big/mod.rs")
        self.assertTrue(result.large_files[0].is_entry_file)
        report_text = "\n".join(format_layout_report(result))
        self.assertIn("crates/core/src/big/mod.rs [entry-file]", report_text)

    def test_manifest_target_parser_matches_live_cargo_metadata(self):
        files = collect_worktree_files(ROOT)
        read_text = lambda rel: (ROOT / rel).read_text(encoding="utf-8")
        from_manifests = cargo_targets_from_manifests(files, read_text)
        from_metadata = cargo_targets_from_metadata(ROOT, files)
        self.assertEqual(
            {(t.package, t.name, t.src_path) for t in from_manifests},
            {(t.package, t.name, t.src_path) for t in from_metadata},
        )


if __name__ == "__main__":
    unittest.main()

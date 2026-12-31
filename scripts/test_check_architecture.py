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
    kernel_allocation_problems,
    layout_problems,
    scan_layout,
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

    def test_kernel_buffers_use_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "crates/kernels-gpu/src"
            src.mkdir(parents=True)
            (src / "lib.rs").write_text("#[cfg(test)] pub(crate) mod fixtures;", encoding="utf-8")
            (src / "fixtures.rs").write_text("fn data() { vec![1]; }", encoding="utf-8")
            p = src / "compute.rs"
            ok = '''
                // vec![1]
                fn compute(ws: &Workspace, input: &[u32]) -> Result<Vec<u32>> {
                    let msg = "Vec::new()";
                    let scratch = ws.collect(input.iter().copied())?;
                    Ok(scratch.into_column())
                }
                #[cfg(test)] mod local { fn t() { let _ = vec![1]; } }
            '''
            p.write_text(ok, encoding="utf-8")
            self.assertEqual(kernel_allocation_problems(root), [])
            for source in (
                "Vec::<u32>::with_capacity(n)", "std::collections::HashSet::new()",
                "use std::vec::Vec as Col; Col::new()", "type Temp = Vec<u32>; Temp::default()",
                "Vec::<(usize, f32)>::with_capacity(n)", "v.to_vec()", "items.collect()", "items.collect::<Vec<_>>()",
                "std::vec! [0; n]", "ahash::AHashMap::<u32, u32>::new()",
                "let tmp: Vec<u8> = Default::default()", "BinaryHeap::\nnew()",
            ):
                p.write_text(ok + source, encoding="utf-8")
                self.assertEqual(len(kernel_allocation_problems(root)), 1, source)
            p.unlink()
            for package in ("analytics-cpu", "statistics-cpu", "kernels-cpu", "analytics-gpu", "distributed"):
                p = root / "crates" / package / "src/ops/compute.rs"
                p.parent.mkdir(parents=True)
                p.write_text("fn f() { VecDeque::new(); }", encoding="utf-8")
            self.assertEqual(len(kernel_allocation_problems(root)), 5)
            kernel = root / "crates/analytics-cpu/src/ops/compute.rs"
            kernel.write_text("tg_core::workspace::staging::column(n)?;", encoding="utf-8")
            self.assertTrue(any("owning grant" in e for e in kernel_allocation_problems(root)))
            sbm = root / "crates/statistics-cpu/src/sbm.rs"
            sbm.write_text("staging::column(n)?;", encoding="utf-8")
            self.assertTrue(any("sbm.rs" in e and "owning grant" in e for e in kernel_allocation_problems(root)))
            implicit = root / "crates/runtime/src/implicit_graph.rs"
            implicit.parent.mkdir(parents=True)
            implicit.write_text("let x = vec![0f32; n];", encoding="utf-8")
            self.assertTrue(any("implicit_graph.rs" in e for e in kernel_allocation_problems(root)))
            implicit.write_text("let x = ws.alloc_filled(n, 0f32)?;", encoding="utf-8")
            self.assertFalse(any("implicit_graph.rs" in e for e in kernel_allocation_problems(root)))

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
            kernel.write_text(
                'const MSG: &str = "Headroom"; /* resource_budget */\n'
                '#[cfg(test)] mod tests { fn test() { ResourceBudget::new(); } }\n',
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
        def read_text(rel):
            return (ROOT / rel).read_text(encoding="utf-8")

        from_manifests = cargo_targets_from_manifests(files, read_text)
        from_metadata = cargo_targets_from_metadata(ROOT, files)
        self.assertEqual(
            {(t.package, t.name, t.src_path) for t in from_manifests},
            {(t.package, t.name, t.src_path) for t in from_metadata},
        )

    def test_missing_intermediate_module_roots_and_valid_container_exemptions(self):
        root = "crates/demo/src/"
        lib = root + "lib.rs"
        target = CargoTarget("demo", ("lib",), "demo", lib, "crates/demo")
        files = {
            lib: "mod outer;",
            root + "outer/inner/mod.rs": "mod leaf;",
            root + "outer/inner/leaf.rs": "",
        }
        result = scan_layout(files, [target], read_text=files.get)
        self.assertEqual(
            [(i.rule, i.path, i.related) for i in result.issues],
            [("missing_module_root", "crates/demo/src/outer", "crates/demo/src/outer/inner/leaf.rs")],
        )

        # Multi-level missing intermediate roots and helper subdir under `<pkg>/tests` missing mod.rs
        deep_result = make_virtual_scan(
            {
                "crates/core/src/lib.rs": "mod a;\n",
                "crates/core/src/a/b/c/mod.rs": "pub fn f() {}\n",
                "crates/core/src/shaders/nested/step.wgsl": "@compute @workgroup_size(64) fn m() {}\n",
                "crates/server/src/lib.rs": "pub fn s() {}\n",
                "crates/server/tests/roundtrip/main.rs": "#[test] fn t() {}\n",
                "crates/server/tests/common/mod.rs": "pub mod sub;\n",
                "crates/server/tests/common/sub/mod.rs": "pub fn ok() {}\n",
                "crates/server/tests/broken_helper/sub/util.rs": "pub fn bad() {}\n",
                "tests/parity/suite/main.rs": "#[test] fn p() {}\n",
                "tests/fixtures/nested/sample.csv": "src,dst\n0,1\n",
                "sdks/python/rust/lib.rs": "",
                "benchmarks/src/main.rs": "fn main() {}\n",
            },
            manifest_extra={
                "crates/core/Cargo.toml": (
                    '[package]\nname = "tg-core"\nversion = "0.1.0"\n'
                    '[[test]]\nname = "suite"\npath = "../../tests/parity/suite/main.rs"\n'
                ),
            },
        )
        by_key = deep_result.issue_map()
        self.assertIn(("missing_module_root", "crates/core/src/a"), by_key)
        self.assertIn(("missing_module_root", "crates/core/src/a/b"), by_key)
        self.assertIn(("missing_module_root", "crates/server/tests/broken_helper"), by_key)
        self.assertIn(("missing_module_root", "crates/server/tests/broken_helper/sub"), by_key)
        # Valid resource dirs, external [[test]] target ancestor dirs, and helper dirs with mod.rs pass
        self.assertNotIn(("missing_module_root", "crates/core/src/shaders"), by_key)
        self.assertNotIn(("missing_module_root", "crates/core/src/shaders/nested"), by_key)
        self.assertNotIn(("missing_module_root", "crates/server/tests"), by_key)
        self.assertNotIn(("missing_module_root", "crates/server/tests/common"), by_key)
        self.assertNotIn(("missing_module_root", "tests"), by_key)
        self.assertNotIn(("missing_module_root", "tests/parity"), by_key)
        self.assertNotIn(("missing_module_root", "tests/fixtures"), by_key)

    def test_cfg_attr_path_redirects_single_multiline_nested_and_non_code_negatives(self):
        root = "crates/demo/src/"
        lib = root + "lib.rs"
        target = CargoTarget("demo", ("lib",), "demo", lib, "crates/demo")

        # Direct, single-line cfg_attr, multi-line cfg_attr, and nested cfg_attr must all trigger
        for snippet in (
            '#[cfg_attr(windows, path = "renamed.rs")] mod foo;',
            "#![cfg_attr(\n    all(unix, not(target_os = \"macos\")),\n    allow(dead_code),\n    path = \"unix_foo.rs\"\n)]\nmod foo;",
            "#[cfg_attr(\n    any(unix, windows),\n    cfg_attr(not(miri), path = \"deep.rs\",)\n)]\nmod foo;",
            "#[core::prelude::v1::cfg_attr(test, path = \"test_foo.rs\")]\nmod foo;",
        ):
            with self.subTest(snippet=snippet):
                files = {lib: snippet, root + "renamed.rs": "", root + "foo.rs": ""}
                issues = scan_layout(files, [target], read_text=files.get).issues
                self.assertEqual([x.rule for x in issues], ["path_attribute_bypass"])

        # Comments, raw/normal strings, doc attributes, and non-path macro args must NOT trigger
        clean_code = (
            '// #[cfg_attr(windows, path = "renamed.rs")] mod foo;\n'
            '/* #[cfg_attr(unix,\n path = "renamed.rs")] */\n'
            '#[doc = "#[cfg_attr(windows, path = \\"renamed.rs\\")]"]\n'
            '#[route(path = "/readyz")]\n'
            '#[cfg_attr(feature = "web", route(path = "/readyz"))]\n'
            'const LITERAL: &str = r#"#[cfg_attr(windows, path = "renamed.rs")]"#;\n'
            "pub fn ok() {}\n"
        )
        clean_files = {lib: clean_code}
        self.assertEqual(scan_layout(clean_files, [target], read_text=clean_files.get).issues, ())

    def test_unreadable_sources_and_strict_cli_return_nonzero(self):
        root = "crates/demo/src/"
        lib = root + "lib.rs"
        target = CargoTarget("demo", ("lib",), "demo", lib, "crates/demo")

        # 1. Missing / None reader return or omitted reader must raise instead of defaulting to pass
        with self.assertRaisesRegex(RuntimeError, "cannot read scanned source"):
            scan_layout([lib, root + "unreadable.rs"], [target], read_text={lib: ""}.get)
        with self.assertRaisesRegex(ValueError, "requires read_text or read_bytes"):
            scan_layout([lib], [target])

        def raising_reader(_path: str) -> str:
            raise PermissionError("simulated permission denied")

        with self.assertRaisesRegex(RuntimeError, "simulated permission denied"):
            scan_layout([lib], [target], read_text=raising_reader)

        # 2. Invalid UTF-8 Rust source on disk fails `scan_worktree_layout` and CLI `--layout strict`
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            (repo / "crates/core/src").mkdir(parents=True)
            (repo / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/core"]\n', encoding="utf-8")
            (repo / "crates/core/Cargo.toml").write_text('[package]\nname = "tg-core"\nversion = "0.1.0"\n', encoding="utf-8")
            (repo / "crates/core/src/lib.rs").write_bytes(b"pub fn bad() {}\n\xff\xfe")
            with self.assertRaisesRegex(RuntimeError, "cannot read worktree file crates/core/src/lib.rs"):
                layout_problems("strict", root=repo, use_cargo_metadata=False, use_git=False)

            # 3. Structural violation in temp worktree makes strict check return non-zero errors
            (repo / "crates/core/src/lib.rs").write_text(
                '#[cfg_attr(windows, path = "alt.rs")]\nmod foo;\n',
                encoding="utf-8",
            )
            (repo / "crates/core/src/outer/inner").mkdir(parents=True)
            (repo / "crates/core/src/outer/inner/mod.rs").write_text("", encoding="utf-8")
            errs, _ = layout_problems("strict", root=repo, use_cargo_metadata=False, use_git=False)
            self.assertEqual(len(errs), 2)
            self.assertTrue(any("missing_module_root" in e and "crates/core/src/outer" in e for e in errs))
            self.assertTrue(any("path_attribute_bypass" in e and "crates/core/src/lib.rs" in e for e in errs))

            import check_architecture
            import io
            from unittest import mock

            stderr_buf = io.StringIO()
            with (
                mock.patch.object(check_architecture, "ROOT", repo),
                mock.patch.object(check_architecture, "workspace_problems", return_value=[]),
                mock.patch.object(
                    check_architecture,
                    "layout_problems",
                    side_effect=lambda mode, base=None, root=repo: layout_problems(
                        mode, base=base, root=root, use_cargo_metadata=False, use_git=False
                    ),
                ),
                mock.patch("sys.stderr", stderr_buf),
            ):
                self.assertEqual(check_architecture.main(["--layout", "strict"]), 1)
            self.assertIn("missing_module_root", stderr_buf.getvalue())
            self.assertIn("path_attribute_bypass", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()

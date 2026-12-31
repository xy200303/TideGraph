"""Exercise the release decision without changing the worktree or contacting a registry."""
import contextlib
import io
import unittest
from subprocess import CompletedProcess
from unittest.mock import patch

import release
from check_acceptance import RECOVERY, report


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.output))
        self.enterContext(contextlib.redirect_stderr(self.output))

    def test_unfinished_criteria_are_visible_in_reports_and_stop_release(self):
        plan = "| A | [P0-01 sample] | 2 |"
        checklist = "## P0-01 sample\n- [x] done\n- [ ] pending"
        self.assertIn("1/2", report(checklist, plan))
        with self.assertRaisesRegex(ValueError, "P0-01 1/2"):
            report(checklist, plan, require_complete=True)
        complete = checklist.replace("[ ]", "[X]")
        self.assertIn("2/2", report(complete, plan, require_complete=True))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            report(complete, plan.replace("2", "1"), require_complete=True)

    def test_only_independent_recovery_is_deferred_for_named_releases(self):
        plan = "| C | [P1-02 streaming] | 5 |"
        pending = "## P1-02 streaming\n" + "- [x] done\n" * 4 + "- [ ] " + RECOVERY
        for version in ("0.6.0", "0.6.1"):
            with self.subTest(version=version):
                result = report(pending, plan, require_complete=True, release_version=version)
                self.assertIn("4/5", result)
                self.assertIn(f"WAIVER v{version} only: #19", result)
                for text in (pending.replace(RECOVERY, "another criterion"),
                             pending.replace("[x]", "[ ]", 1)):
                    with self.assertRaisesRegex(ValueError, "P1-02"):
                        report(text, plan, require_complete=True, release_version=version)
        for version in (None, "0.6.2", "0.7.0"):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "P1-02"):
                report(pending, plan, require_complete=True, release_version=version)

    @patch("release.read_report", return_value="all checked")
    @patch("release.subprocess.run")
    def test_verify_visits_both_optional_platforms_even_after_failure(self, run, read):
        run.side_effect = [CompletedProcess([], rc) for rc in (0, 1, 0, 0, 0)]
        self.assertEqual(release.main(["verify", "--macos", "--offline"]), 1)
        self.assertTrue(read.call_args.kwargs["require_complete"])
        targets = []
        for call in run.call_args_list:
            cmd = call.args[0]
            self.assertTrue(cmd[1].endswith("audit_rust_deps.py"))
            self.assertIn("--msrv-only", cmd)
            self.assertNotIn("--strict", cmd)
            self.assertIn("--offline", cmd)
            targets.append(cmd[cmd.index("--target") + 1])
        self.assertEqual(targets, [
            "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu",
            "x86_64-pc-windows-msvc", "x86_64-apple-darwin", "aarch64-apple-darwin",
        ])
        self.assertIn("Rust version check failed for aarch64-unknown-linux-gnu", self.output.getvalue())

    @patch("release.read_report", side_effect=ValueError("incomplete"))
    @patch("release.subprocess.run", return_value=CompletedProcess([], 0))
    def test_unchecked_item_blocks_even_when_all_rust_checks_pass(self, run, read):
        self.assertEqual(release.main(["verify"]), 1)
        self.assertEqual(run.call_count, 3)
        self.assertIn("incomplete", self.output.getvalue())

    @patch("release.read_report", return_value="all checked")
    @patch("release.subprocess.run", return_value=CompletedProcess([], 0))
    def test_complete_checklist_and_compatible_rust_versions_pass(self, run, read):
        self.assertEqual(release.main(["verify"]), 0)
        self.assertEqual(run.call_count, 3)
        for call in run.call_args_list:
            self.assertNotIn("--offline", call.args[0])

    @patch("release.run_abi_check")
    @patch("release.check_all", return_value=[])
    @patch("release.verify_tag", return_value=[])
    @patch("release.existing_git_tags", return_value=set())
    @patch("release.verify_release", return_value=1)
    @patch("release.subprocess.run")
    def test_tag_preview_and_apply_cannot_skip_failed_checks(self, run, verify, *_):
        for args in ([], ["--apply"], ["--apply", "--push"]):
            with self.subTest(args=args):
                self.assertEqual(release.main(["tag", *args]), 1)
                run.assert_not_called()
        self.assertEqual(verify.call_count, 3)

    @patch("release.check_layout", return_value=["layout violation [module_dir_coexistence] crates/core/src/foo.rs"])
    @patch("release.read_report", return_value="all checked")
    @patch("release.subprocess.run", return_value=CompletedProcess([], 0))
    def test_layout_violation_blocks_verify_and_tag(self, run, _read, _layout):
        self.assertEqual(release.main(["verify"]), 1)
        self.assertIn("module_dir_coexistence", self.output.getvalue())
        run.reset_mock()
        with (
            patch("release.run_abi_check"),
            patch("release.check_all", return_value=[]),
            patch("release.verify_tag", return_value=[]),
            patch("release.existing_git_tags", return_value=set()),
        ):
            self.assertEqual(release.main(["tag", "--apply", "--push"]), 1)
            for call in run.call_args_list:
                self.assertNotEqual(call.args[0][0], "git")


if __name__ == "__main__":
    unittest.main()

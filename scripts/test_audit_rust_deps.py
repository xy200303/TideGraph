"""Exercise the direct license inventory and the separate Rust version check."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

import audit_rust_deps as audit


def package(name, version="1.0.0", license_text="MIT", rust="1.89"):
    return {
        "id": f"{name}@{version}", "name": name, "version": version,
        "rust_version": rust, "license": license_text, "license_file": None,
    }


def edge(dep, *kinds):
    return {
        "name": "local_alias", "pkg": dep["id"],
        "dep_kinds": [{"kind": k, "target": None} for k in kinds or (None,)],
    }


def graph(members, dependencies, nodes):
    return {
        "workspace_members": [m["id"] for m in members],
        "packages": members + dependencies,
        "resolve": {"nodes": [{"id": p["id"], "deps": deps} for p, deps in nodes]},
    }


class DependencyInventory(unittest.TestCase):
    def test_each_member_and_dependency_kind_is_counted_once(self):
        facade, core = package("tidegraph"), package("tg-core")
        old, new = package("renamed"), package("renamed", "2.0.0")
        transitive = package("indirect")
        data = graph([facade, core], [old, new, transitive], [
            (facade, [edge(core), edge(old, "dev")]),
            (core, [edge(old, None, "dev"), edge(new, "build")]),
            (old, [edge(transitive)]),
        ])
        rows = audit.direct_dependencies(data, set(data["workspace_members"]))
        self.assertEqual([(r["name"], r["version"]) for r in rows],
                         [("renamed", "1.0.0"), ("renamed", "2.0.0")])
        self.assertEqual(rows[0]["used_by"], {"normal": ["tg-core"], "dev": ["tg-core", "tidegraph"]})
        self.assertEqual(rows[1]["used_by"], {"build": ["tg-core"]})

    def inventory(self, core, python, *args):
        out = io.StringIO()
        with (
            patch("sys.argv", ["audit_rust_deps.py", "--target", "test", "--json", *args]),
            patch.object(audit, "metadata", side_effect=[core, python]),
            contextlib.redirect_stdout(out),
        ):
            status = audit.main()
        return status, json.loads(out.getvalue())["manifests"]

    def test_missing_and_unfamiliar_licenses_are_informational(self):
        core, sdk = package("tidegraph"), package("tidegraph-py")
        custom = package("custom", license_text="LicenseRef-Custom AND MIT")
        missing = package("missing", license_text=None)
        by_file = package("by-file", license_text=None)
        by_file["license_file"] = "COPYING"
        status, reports = self.inventory(
            graph([core], [custom], [(core, [edge(custom)])]),
            graph([sdk], [core, missing, by_file], [(sdk, [edge(core), edge(missing), edge(by_file)])]),
        )
        self.assertEqual(status, 0)
        root = reports["Cargo.toml"]["direct_dependencies"]
        self.assertEqual(root[0]["license"], custom["license"])
        rows = reports["sdks/python/Cargo.toml"]["direct_dependencies"]
        self.assertEqual([row["name"] for row in rows], ["by-file", "missing"])
        self.assertEqual(rows[0]["license_file"], "COPYING")
        self.assertIsNone(rows[1]["license"])

    def test_indirect_rust_requirement_still_fails_without_reading_licenses(self):
        facade, sdk, direct = package("tidegraph"), package("tidegraph-py"), package("direct")
        indirect = package("indirect", rust="99.0")
        root = graph([facade], [direct, indirect], [(facade, [edge(direct)]), (direct, [edge(indirect)])])
        with patch.object(audit, "direct_dependencies", side_effect=AssertionError):
            status, reports = self.inventory(root, graph([sdk], [], []), "--msrv-only")
        self.assertEqual(status, 1)
        self.assertEqual(reports["Cargo.toml"]["higher_minimum"], ["indirect 1.0.0 (99.0)"])
        for info in reports.values():
            self.assertNotIn("direct_dependencies", info)

    @patch.object(audit, "run", return_value="{}")
    def test_inventory_uses_locked_target_and_all_features(self, run):
        audit.metadata("Cargo.toml", "aarch64-apple-darwin", True)
        args = run.call_args.args
        self.assertEqual(args[args.index("--filter-platform") + 1], "aarch64-apple-darwin")
        for flag in ("--offline", "--locked", "--all-features"):
            self.assertIn(flag, args)

    def test_rust_minor_versions_are_numeric(self):
        self.assertEqual(audit.version("1.89.0"), audit.version("1.89"))
        self.assertLess(audit.version("1.89"), audit.version("1.100"))
        self.assertGreater(audit.version("1.89.1"), audit.version("1.89"))


if __name__ == "__main__":
    unittest.main()

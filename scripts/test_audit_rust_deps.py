"""Exercise the dependency inventory without Cargo or registry access."""

import unittest

from audit_rust_deps import approved_form, version


class DependencyInventory(unittest.TestCase):
    def test_rejects_unrecognized_and_conjunctive_terms(self):
        for expression in (
            "",
            "LGPL-3.0-or-later OR MPL-2.0",
            "Apache-2.0 WITH LLVM-exception",
            "MIT AND ISC",
            "(MIT OR Apache-2.0) AND Unicode-3.0",
            "MIT AND",
            "LicenseRef-MIT",
            "((MIT OR Apache-2.0)",
            "()",
            "MIT OR",
        ):
            with self.subTest(expression=expression):
                self.assertFalse(approved_form(expression))

    def test_known_alternatives(self):
        for expression in (
            "MIT",
            "Apache-2.0/MIT",
            "MIT AND BSD-3-Clause",
            "(MIT OR Apache-2.0) AND BSD-3-Clause",
            "BSD-2-Clause AND (MIT OR Zlib)",
            "Zlib OR Apache-2.0",
            "MIT OR Apache-2.0 OR Zlib",
        ):
            with self.subTest(expression=expression):
                self.assertTrue(approved_form(expression))

    def test_rust_minor_versions_are_numeric(self):
        self.assertEqual(version("1.89.0"), version("1.89"))
        self.assertLess(version("1.89"), version("1.100"))
        self.assertGreater(version("1.89.1"), version("1.89"))


if __name__ == "__main__":
    unittest.main()

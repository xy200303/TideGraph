"""Negative fixtures for the recursive C ABI gate."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_abi import FFI, GO_HEADER, HEADER, check


class AbiGate(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for rel in [HEADER, GO_HEADER]:
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("TgStatus tg_example(void);", encoding="utf-8")
        self.module = self.root / FFI / "graph" / "read.rs"
        self.module.parent.mkdir(parents=True, exist_ok=True)
        (self.root / FFI / "lib.rs").write_text("mod graph;", encoding="utf-8")
        self.export = '''#[unsafe(no_mangle)]
pub unsafe extern "C"
fn tg_example() -> TgStatus { ffi_guard(|| Ok(())) }'''
        self.module.write_text(self.export, encoding="utf-8")

    def test_nested_export(self):
        self.assertEqual(check(self.root), [])

    def test_column_slots_and_pointer_qualifiers(self):
        signature = ("TgStatus tg_example(const char* const* names, struct ArrowArray* values, "
                     "struct ArrowSchema* schema);")
        rust = self.export.replace("tg_example()", "tg_example(names: *const *const c_char, "
                                   "values: *mut FFI_ArrowArray, schema: *mut FFI_ArrowSchema,)")
        self.module.write_text(rust, encoding="utf-8")
        for rel in (HEADER, GO_HEADER):
            (self.root / rel).write_text(signature, encoding="utf-8")
        self.assertEqual(check(self.root), [])
        for before, after in [
            (", schema: *mut FFI_ArrowSchema", ""),
            ("FFI_ArrowArray", "FFI_ArrowSchema"),
            ("*const *const", "*mut *const"),
            ("-> TgStatus", "-> u8"),
        ]:
            self.module.write_text(rust.replace(before, after), encoding="utf-8")
            with self.subTest(change=before):
                self.assertIn("signature mismatch", str(check(self.root)))

    def test_missing_and_unlisted_exports(self):
        self.module.write_text(self.export.replace("tg_example", "tg_surprise"), encoding="utf-8")
        errors = str(check(self.root))
        self.assertIn("missing export tg_example", errors)
        self.assertIn("tg_surprise() absent", errors)

    def test_duplicate_export(self):
        (self.root / FFI / "lib.rs").write_text(self.export, encoding="utf-8")
        self.assertIn("duplicate tg_example", str(check(self.root)))

    def test_unguarded_does_not_borrow_next_function_guard(self):
        self.module.write_text(
            self.export.replace("ffi_guard(|| Ok(()))", 'panic!("ffi_guard()") /* catch_unwind() */')
            + self.export.replace("tg_example", "tg_other"), encoding="utf-8"
        )
        self.assertIn("tg_example() lacks an entry panic boundary", str(check(self.root)))

    def test_mangling_and_go_copy(self):
        self.module.write_text(self.export.split("\n", 1)[1], encoding="utf-8")
        (self.root / GO_HEADER).write_text("", encoding="utf-8")
        errors = str(check(self.root))
        self.assertIn("no_mangle", errors)
        self.assertIn("differs", errors)


if __name__ == "__main__":
    unittest.main()

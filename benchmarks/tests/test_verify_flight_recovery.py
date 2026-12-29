"""Run archive tests, optionally with a private copy of a fresh loopback run."""

from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

BENCHMARKS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS_DIR / "verify"))

from verify_flight_recovery import load, verify_directory, verify_report  # noqa: E402

SAMPLE = BENCHMARKS_DIR / "results" / "flight-recovery-windows.json"
LOCAL = os.environ.get("TG_TEST_RECOVERY_LOCAL_DIR")


class RecoveryReport(unittest.TestCase):
    def test_archive(self):
        report = load(SAMPLE)
        self.assertEqual(report["transport"], "loopback")
        verify_report(report)

    def test_reject_invalid_recovery(self):
        original = load(SAMPLE)
        for run, section, field, value in [
            (0, "", "published", True),
            (0, "", "committed", 9),
            (0, "controller", "cleanup_failures", 0),
            (1, "controller", "phase", "tile"),
            (1, "payload", "checkpoint_hits", 9),
            (1, "payload", "anchor_tasks", 0),
            (1, "payload", "partition_receipts", 1),
            (2, "payload", "result_bytes", 512),
            (2, "payload", "result_pages", 1),
            (2, "payload", "task_bytes", -1),
            (2, "transport", "messages_sent", 0),
            (2, "transport", "rx_bytes", 1),
        ]:
            with self.subTest(run=run, field=field):
                report = deepcopy(original)
                entry = report["phases"][run]
                if section:
                    entry = entry["controller"]
                    if section != "controller":
                        entry = entry[section]
                entry[field] = value
                with self.assertRaises(ValueError):
                    verify_report(report)


@contextmanager
def restore(path):
    data = path.read_bytes()
    try:
        yield
    finally:
        path.write_bytes(data)


@unittest.skipUnless(LOCAL, "set TG_TEST_RECOVERY_LOCAL_DIR to a fresh local test directory")
class RecoveryFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(LOCAL)
        if verify_directory(source) != "loopback":
            raise ValueError("expected a local recovery fixture")
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = shutil.copytree(source, Path(temporary.name) / "copy")

    def test_reject_local_or_mislabeled_run(self):
        with self.assertRaisesRegex(ValueError, "loopback is insufficient"):
            verify_directory(self.root, require_external=True)
        report = self.root / "evidence.json"
        with restore(report):
            modified = load(report)
            modified["transport"] = "external"
            report.write_text(json.dumps(modified), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "worker address class"):
                verify_directory(self.root, require_external=True)

    def test_corrupted_arrow(self):
        path = next((self.root / "output").glob("tg-*/tile-8-0/tile.edges.arrow"))
        with restore(path):
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_directory(self.root)

    def test_inconsistent_counters(self):
        for file, field, reason in [
            ("manifest/controller.json", "cleanup_failures", "controller record"),
            ("finish/worker-1.json", "rx_bytes", "wrong tx_bytes"),
            ("tile/worker-0.json", "tx_bytes", "wrong rx_bytes"),
        ]:
            path = self.root / file
            with self.subTest(file=file), restore(path):
                record = load(path)
                record[field] += 9999
                path.write_text(json.dumps(record), encoding="utf8")
                with self.assertRaisesRegex(ValueError, reason):
                    verify_directory(self.root)

    def test_wrong_tie_break_in_last_row(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        graph = self.root / "output" / "graph"
        path = graph / "edge/node_sim_node/ordered_by_source/adj_list/chunk8.parquet"
        with restore(path):
            original = pq.read_table(path)
            columns = original.to_pydict()
            columns["destination"][-1] = 5
            pq.write_table(pa.table(columns, schema=original.schema), path)
            with self.assertRaisesRegex(ValueError, "wrong destination in chunk8"):
                verify_directory(self.root)


if __name__ == "__main__":
    unittest.main()

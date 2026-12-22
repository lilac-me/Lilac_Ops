import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from host_memory import host_memory


class HostMemoryTest(unittest.TestCase):
    def test_clip_merge_then_intersect(self):
        with sqlite3.connect(":memory:") as db:
            steps = [(1, 1_000_000, 12_000_000)]
            self.assertIsNone(host_memory(db, steps, []))
            db.executescript("""
                CREATE TABLE PYTORCH_API(startNs TEXT, endNs TEXT, name INTEGER);
                CREATE TABLE STRING_IDS(id INTEGER, value TEXT);
                INSERT INTO STRING_IDS VALUES (1,'aten::empty_strided'),(2,'aten::fill_'),
                    (3,'Optimizer.step#Other.step'),(4,'aten::add');
                INSERT INTO PYTORCH_API VALUES (0,7000000,1),(2000000,4000000,1),
                    (3000000,9000000,2),(9000000,13000000,3),(0,15000000,4);
            """)
            gaps = [(0, 3000000), (2000000, 5000000), (8000000, 13000000)]
            host = host_memory(db, steps, gaps)
            self.assertEqual(host["allocation"]["calls"], 2)
            self.assertEqual(host["allocation"]["union_ms"], 6)
            self.assertEqual(host["allocation_or_fill"]["free_overlap_ms"], 5)
            self.assertEqual(host["optimizer"]["free_overlap_ms"], 3)
            self.assertEqual(host_memory(db, steps, [])["optimizer"]["free_overlap_ms"], 0)
            self.assertIsNone(host_memory(db, steps + steps, gaps))

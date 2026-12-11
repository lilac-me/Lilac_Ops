"""Focused regressions for native DB host links and cross-shape unions."""
from pathlib import Path
import sqlite3
import sys
import unittest

SKILLS = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(SKILLS / "agentloop-train-profiling" / "scripts"),
    str(SKILLS / "agentloop-train-compute" / "scripts"),
]
from native_host_attribution import host_attribution, summarize_hosts
from rank_device_kernels import rank


class NativeProfileScanTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO STRING_IDS VALUES
                (1,'kernel'),(2,'4'),(3,'8'),(4,'FP32'),(5,'ND'),(6,'AI_VECTOR_CORE'),
                (7,'device_host_api'),(8,'aten::test'),(9,'fsdp::outer'),
                (10,'ProfilerStep#11'),(11,'aic_mac_ratio'),(12,'cross_thread');
            CREATE TABLE TASK (
                globalTaskId INTEGER PRIMARY KEY, startNs INTEGER, endNs INTEGER, connectionId INTEGER);
            INSERT INTO TASK VALUES (1,1000000,3000000,101),(2,2000000,4000000,102);
            CREATE TABLE COMPUTE_TASK_INFO (
                globalTaskId INTEGER PRIMARY KEY, name INTEGER, inputShapes INTEGER, inputDataTypes INTEGER,
                inputFormats INTEGER, outputShapes INTEGER, outputDataTypes INTEGER, outputFormats INTEGER,
                taskType INTEGER, blockNum INTEGER);
            INSERT INTO COMPUTE_TASK_INFO VALUES (1,1,2,4,5,2,4,5,6,1),(2,1,3,4,5,3,4,5,6,1);
            CREATE TABLE TASK_PMU_INFO (globalTaskId INTEGER, value REAL, name INTEGER);
            INSERT INTO TASK_PMU_INFO VALUES (1,0.5,11),(1,0.8,11);
            CREATE TABLE OVERLAP_ANALYSIS (startNs INTEGER, endNs INTEGER, type INTEGER);
            INSERT INTO OVERLAP_ANALYSIS VALUES (1500000,2500000,1),(2000000,3000000,1);
            CREATE TABLE CONNECTION_IDS (id INTEGER, connectionId INTEGER);
            INSERT INTO CONNECTION_IDS VALUES (1,101),(1,101),(2,102),(3,103),(4,103),(5,105);
            CREATE TABLE PYTORCH_API (startNs TEXT,endNs TEXT,globalTid INTEGER,connectionId INTEGER,name INTEGER);
            INSERT INTO PYTORCH_API VALUES
                ('100','120',1,1,7),('500','550',1,2,7),
                ('90','130',1,NULL,8),('10','900',1,NULL,9),('0','999',1,NULL,10),
                ('95','125',2,NULL,12),('100','120',2,3,7),('200','220',2,4,7),
                ('1999','2100',1,5,7);
        """)

    def test_family_uses_interval_union_and_keeps_shape_and_host_evidence(self):
        report = rank(self.db, 5)
        family = report["kernel_families"][0]
        self.assertEqual(family["calls"], 2)
        self.assertEqual(family["shape_buckets"], 2)
        self.assertEqual(family["event_ms"], 4)
        self.assertEqual(family["union_ms"], 3)
        self.assertEqual(family["union_ms_without_communication"], 1.5)
        self.assertEqual({r["input_shapes"] for r in family["top_shape_buckets"]}, {"4", "8"})
        self.assertEqual(sum(r["calls"] for r in family["top_shape_buckets"]), 2)
        self.assertEqual(family["hosts"]["statuses"], {"linked": 2})
        hosts = {x["host_operator"]: x for x in family["hosts"]["groups"]}
        self.assertEqual(hosts["aten::test"]["host_parent"], "fsdp::outer")
        self.assertNotIn("cross_thread", hosts["aten::test"]["sample_host_chain"])

    def test_missing_ambiguous_and_anchor_only_connections(self):
        links = host_attribution(self.db, [101, 103, 104, 105])
        self.assertEqual(links[101]["host_operator"], "aten::test")
        self.assertEqual(links[103]["status"], "ambiguous")
        self.assertNotIn(104, links)
        self.assertEqual(links[105]["status"], "anchor_only")
        counts = summarize_hosts([101, 103, 104, 105], links)["statuses"]
        self.assertEqual(counts, {"linked": 1, "ambiguous": 1, "unmatched": 1, "anchor_only": 1})

    def test_conflicting_innermost_spans_are_ambiguous(self):
        self.db.execute("INSERT INTO PYTORCH_API VALUES ('90','130',1,NULL,12)")
        link = host_attribution(self.db, [101])[101]
        self.assertEqual(link["status"], "ambiguous")
        self.assertNotIn("host_operator", link)


if __name__ == "__main__":
    unittest.main()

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
from analyze_collective_exposure import classify_gaps, long_gap_context, native_window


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

    def test_same_parent_in_nested_backward_is_separate(self):
        self.db.executescript("""
            INSERT INTO STRING_IDS VALUES (13,'OtherBackward0');
            INSERT INTO PYTORCH_API VALUES ('490','560',1,NULL,8);
            INSERT INTO PYTORCH_API VALUES ('480','570',1,NULL,9);
            INSERT INTO PYTORCH_API VALUES ('470','580',1,NULL,13);
        """)
        rows = rank(self.db, 5)["kernel_families"][0]["hosts"]["groups"]
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["backward_context"] for r in rows}, {False, True})
        self.assertEqual({r["host_parent"] for r in rows}, {"fsdp::outer"})
        self.assertEqual(sum(r["calls"] for r in rows), 2)

    def test_long_gap_uses_same_thread_with_clipped_span(self):
        self.db.executescript("""
            INSERT INTO STRING_IDS VALUES (13,'before_launch'),(14,'wrong_thread');
            INSERT INTO PYTORCH_API VALUES
              ('2000000','14000000',1,NULL,13),('4000000','7000000',2,NULL,14);
        """)
        rows = long_gap_context(self.db, [(0,10000000)], {10000000: {(101, 100, "k")}})
        self.assertEqual(rows[0]["next_host"]["host_tid"], 1)
        self.assertEqual([r["name"] for r in rows[0]["midpoint_spans"]], ["before_launch"])
        self.assertEqual(rows[0]["midpoint_spans"][0]["overlap_ms"], 8)

    def test_long_gaps_and_ambiguous_connections(self):
        gaps = [(0, 100000), (200000, 1200000), (2000000, 12000000)]
        events = {100000: {(1, -1, "k")}, 1200000: {(2, 0, "r"), (3, 0, "r")},
                  12000000: {(4, 5000000, "s")}}
        report = classify_gaps(gaps, events)
        self.assertEqual(report["0.1–1 ms"]["before_gap"]["calls"], 1)
        self.assertIn("unmatched_or_ambiguous", report["1–10 ms"])
        long = report[">=10 ms"]["inside_gap"]
        self.assertEqual(long["ms"], 10)
        self.assertEqual(long["before_api_start_ms"], 3)
        self.assertEqual(long["longest"][0]["next_kernel"], "s")

    def test_distinct_streams_and_half_open_intervals(self):
        self.assertIsNone(rank(self.db)["kernel_families"][0]["streams"])
        self.db.executescript("""
            ALTER TABLE TASK ADD COLUMN streamId INTEGER;
            UPDATE TASK SET streamId=globalTaskId;
            INSERT INTO TASK VALUES (3,1500000,2500000,101,1),(4,4000000,5000000,102,3);
            INSERT INTO COMPUTE_TASK_INFO VALUES (3,1,2,4,5,2,4,5,6,1),(4,1,3,4,5,3,4,5,6,1);
        """)
        f = rank(self.db)["kernel_families"][0]
        self.assertEqual(f["streams"], dict(calls_by_stream={"1":2, "2":1, "3":1},
                         peak=2, concurrent_ms=1, active_ms={"1":3, "2":1}))
        self.assertEqual(f["event_ms"], 6)
        self.assertEqual(f["union_ms"], 4)
        self.assertTrue(all(g["streams"]["peak"] == 1 for g in f["hosts"]["groups"]))
        self.db.execute("UPDATE TASK SET streamId=NULL WHERE globalTaskId=2")
        self.assertIsNone(rank(self.db)["kernel_families"][0]["streams"])

    def test_native_window_is_independent_of_step_csv(self):
        self.db.executescript("""
            CREATE TABLE RANK_DEVICE_MAP (rankId INTEGER, deviceId INTEGER);
            INSERT INTO RANK_DEVICE_MAP VALUES (17,1);
            DELETE FROM OVERLAP_ANALYSIS;
            INSERT INTO OVERLAP_ANALYSIS VALUES (1000000,3000000,0),(3000000,4000000,2);
        """)
        window = native_window(self.db, [(1, 0, 4000000)])
        self.assertEqual((window["rank"], window["device"]), (17, 1))
        self.assertTrue(window["compute_in_step"])
        self.assertEqual(window["totals_us"], {"Computing":2000, "Communication":0,
                         "Communication(Not Overlapped)":1000, "Free":0})
        self.assertFalse(native_window(self.db, [(1, 0, 3999999)])["compute_in_step"])

    def test_reject_cross_rank_overlap(self):
        self.db.execute("ALTER TABLE TASK ADD COLUMN deviceId INTEGER")
        self.db.execute("UPDATE TASK SET deviceId=globalTaskId")
        with self.assertRaisesRegex(ValueError, "single device"):
            rank(self.db)

    def test_full_scan_by_default(self):
        full = rank(self.db)
        self.assertEqual(full["scan_coverage"], dict(families=1, shape_buckets=2, truncated=False))
        self.assertEqual(len(full["hotspots"]), 2)
        self.assertTrue(rank(self.db, 1)["scan_coverage"]["truncated"])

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

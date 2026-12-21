import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from long_calls import scan_long_calls


class LongCalls(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE TASK(globalTaskId,connectionId,streamId,startNs,endNs);
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId,name,inputShapes,inputDataTypes,
                                           inputFormats,outputShapes,taskType);
            CREATE TABLE COMMUNICATION_SCHEDULE_TASK_INFO(globalTaskId,name);
            CREATE TABLE STRING_IDS(id,value);
            INSERT INTO STRING_IDS VALUES(1,'rare'),(2,'INT64'),(3,'AI_CPU'),(4,'scheduler');
            INSERT INTO COMPUTE_TASK_INFO VALUES(1,1,NULL,2,NULL,NULL,3),(2,1,NULL,2,NULL,NULL,3);
            INSERT INTO TASK VALUES(1,41,3,0,100000000),(2,42,4,200000000,299999999),
                                  (3,43,7,50000000,160000000);
            INSERT INTO COMMUNICATION_SCHEDULE_TASK_INFO VALUES(3,4);
            CREATE TABLE OVERLAP_ANALYSIS(startNs,endNs,type);
            INSERT INTO OVERLAP_ANALYSIS VALUES(0,80000000,1),(70000000,150000000,1),(0,160000000,0);
        """)
        self.event = dict(op_id=12, name="call", start_ns=50000000, end_ns=150000000, wall_ms=100.,
                          connection_id=53, timing=None, exposed_ms=0, host_chain=None,
                          scheduler=[], dispatch_path="unknown")
        self.bucket = dict(op="test", group="g", ranks=8, elements=1, dtype="INT32", algorithm=None,
                           events=[self.event])

    def scan(self):
        return scan_long_calls(self.db, [(3, 0, 400000000)], dict(rank=2, device=1), [self.bucket])

    def test_inclusive_raw_ns_hidden_overlap_and_orphan(self):
        result = self.scan()
        self.assertEqual(result["counts"], dict(compute=1, communication=1, scheduler=1))
        self.assertEqual((result["primary_sum_ms"], result["primary_union_ms"]), (200, 150))
        self.assertEqual(result["scheduler_union_ms"], 110)
        by_kind = {e["kind"]: e for e in result["events"]}
        self.assertEqual(by_kind["compute"]["engine"], "AI_CPU")
        self.assertEqual(by_kind["compute"]["outside_comm_ms"], 0)
        self.assertIsNone(by_kind["communication"]["timing"])
        self.assertIsNone(by_kind["scheduler"]["parent"])
        self.assertEqual(by_kind["scheduler"]["outside_compute_ms"], 0)
        self.assertEqual(by_kind["communication"]["exposed_ms"], 0)
        self.assertTrue(all(r["rank"] == 2 and r["step"] == 3 for r in by_kind.values()))

    def test_parent_below_threshold_and_missing_scheduler_table(self):
        self.event.update(end_ns=51000000, wall_ms=1,
                          scheduler=[dict(start_ns=50000000, stream=7, connection_id=43)])
        result = self.scan()
        self.assertEqual(result["counts"]["communication"], 0)
        self.assertEqual(result["events"][1]["parent"]["wall_ms"], 1)
        self.db.execute("DROP TABLE COMMUNICATION_SCHEDULE_TASK_INFO")
        self.assertFalse(self.scan()["scheduler_available"])

    def test_multiple_invocations_never_collapsed_or_summed_into_threshold(self):
        self.db.execute("UPDATE TASK SET endNs=endNs+1 WHERE globalTaskId=2")
        result = self.scan()
        self.assertEqual(result["counts"]["compute"], 2)
        self.assertEqual(len(set(e["id"] for e in result["events"])), 4)
        self.db.execute("UPDATE TASK SET endNs=startNs+60000000")
        self.assertEqual(self.scan()["counts"]["compute"], 0)

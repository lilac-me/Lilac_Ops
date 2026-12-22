import copy
from pathlib import Path
import sqlite3
import sys
import unittest

skills = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(skills / "agentloop-train-profiling/scripts"))
sys.path.insert(0, str(skills / "agentloop-train-communication/scripts"))
from collective_evidence import breakdown, collectives, dispatch_evidence, summary, task_links
from align_collectives import align


class CommunicationEvidence(unittest.TestCase):
    def test_scheduler_requires_nested_api_and_unique_parent(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE STRING_IDS(id, value);
            INSERT INTO STRING_IDS VALUES (1,'launch'),(2,'reduce_scatterAicpuKernel'),(3,'AI_CPU');
            CREATE TABLE TASK(globalTaskId,connectionId,streamId,taskId,startNs,endNs);
            INSERT INTO TASK VALUES (1,101,9,4,100,200),(2,102,9,5,201,206),(3,103,9,6,207,209);
            CREATE TABLE COMMUNICATION_SCHEDULE_TASK_INFO(globalTaskId,name,taskType);
            INSERT INTO COMMUNICATION_SCHEDULE_TASK_INFO VALUES (1,2,3),(2,2,3),(3,2,3);
            CREATE TABLE CANN_API(name,connectionId,globalTid,startNs,endNs);
            INSERT INTO CANN_API VALUES (1,42,6,10,90),(1,43,6,95,110),(0,101,6,12,18),
                                         (0,102,7,12,17),(0,103,6,80,93);
        """)
        calls = [dict(connection_id=k) for k in (42, 43)]
        links = dispatch_evidence(db, calls)
        self.assertEqual([(t["task_type"], t["task"]) for t in links[42]["tasks"]], [("AI_CPU", 4)])
        self.assertEqual(links[43]["tasks"], [])
        db.execute("INSERT INTO CANN_API VALUES (0,101,6,97,100)")
        self.assertFalse(dispatch_evidence(db, calls)[42]["tasks"])
        db.execute("DROP TABLE COMMUNICATION_SCHEDULE_TASK_INFO")
        self.assertEqual(dispatch_evidence(db, calls), {})

    def test_direct_task_counts_and_chronological_drift(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE STRING_IDS(id, value);
            INSERT INTO STRING_IDS VALUES (1,'Memcpy');
            CREATE TABLE TASK(globalTaskId,connectionId);
            INSERT INTO TASK VALUES (1,101),(2,101),(3,101);
            CREATE TABLE COMMUNICATION_TASK_INFO(globalTaskId,name,opId);
            INSERT INTO COMMUNICATION_TASK_INFO VALUES (1,1,20),(2,1,20),(3,1,21);
        """)
        self.assertEqual(task_links(db)[20, 101], {"Memcpy": 2})
        events = [dict(wall_ms=k, timing=None, scheduler=[], dispatch_path="unknown")
                  for k in (10, 14, 15, 3, 5, 120, 18, 20)]
        self.assertEqual(summary(events)["tail_minus_head_ms"], 7)
        self.assertIsNone(summary(events[:3])["tail_minus_head_ms"])

    def test_native_timing_identity(self):
        row = {"Start Timestamp(us)": 120, "Elapse Time(ms)": 3, "Transit Time(ms)": 1,
               "Wait Time(ms)": 2, "Synchronization Time(ms)": .5}
        self.assertEqual(breakdown([row], 120000, 3)["wait_ms"], 2)
        self.assertIsNone(breakdown([row], 220000, 3))
        self.assertIsNone(breakdown([row], 120000, 4))
        self.assertIsNone(breakdown([row, row], 120000, 3))

    def test_fully_hidden_and_optional_tables(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE STRING_IDS(id, value);
            INSERT INTO STRING_IDS VALUES (1,'rs__abc'),(2,'world');
            CREATE TABLE ENUM_HCCL_DATA_TYPE(id,name);
            CREATE TABLE COMMUNICATION_OP(opName,groupName,rankSize,count,dataType,startNs,endNs,connectionId);
            INSERT INTO COMMUNICATION_OP VALUES (1,2,8,16,1,0,1000000,11),(1,2,8,16,1,2000000,5000000,12);
        """)
        b, = collectives(db, [(0, 3000000), (1000000, 5000000)])
        self.assertEqual((b["event_ms"], b["event_ms_without_compute"], b["p50_ms"], b["p95_ms"]),
                         (4, 0, 2, 3))
        self.assertEqual(b["scheduler_matches"], 0)
        self.assertIsNone(b["transit_ms"])
        self.assertIsNone(b["algorithm"])

    def test_clock_offset_and_mismatch(self):
        def scan(rank, start, gap):
            events = [dict(host_chain=[str(i)], start_ns=t, wall_ms=10, timing=None,
                           exposed_ms=0, host_launch_ms=None, name="rs")
                      for i, t in enumerate((start, start + gap))]
            return dict(native_window=dict(rank=rank, compute_in_step=True), steps=[dict(id=1)],
                        collectives=[dict(op="rs", group="world", ranks=2, elements=1, dtype="float",
                                          algorithm="ring", calls=2, events=events)])
        a, b = scan(0, 123, 12000000), scan(1, 5000000000, 15000000)
        report = align([a, b], "rs", "world")
        self.assertEqual([r["start_drift_ms"] for r in report["calls"]], [0, 3])
        for field, val in (("algorithm", "tree"), ("elements", 2), ("events", None)):
            c = copy.deepcopy(b)
            if field == "events":
                c["collectives"][0]["events"][0]["host_chain"] = ["other"]
            else:
                c["collectives"][0][field] = val
            with self.assertRaises(ValueError):
                align([a, c], "rs", "world")
        with self.assertRaises(ValueError):
            align([a, a], "rs", "world")

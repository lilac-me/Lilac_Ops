import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_training_gate import run
from run_loop import run as optimize
from candidates import choose


def unit(name, t, peers=()):
    return dict(id=name, exposed_ms=t, path="PARTIAL", evidence="unit-test",
                compatible=list(peers), changes={name: True}, local_checks=True)


class LoopTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.policy = dict(steps=3, warmup=1, end=3, world_size=32, pairs=3, min_gain=.01,
                           loss=[1e-7, .001], grad_norm=[1e-6, .005], reserved_delta=10, hbm_limit_mib=60)
        self.records = []
        self.proposals = []

    def adapter(self, req):
        if req["action"] == "measure":
            conf = req["config"]
            self.records.append(conf)
            obj = run(("b" if conf else "a") + req["id"])
            obj["runtime_env"].update(conf)
            obj["mesh"] = {"dp": 8, "tp": 4}
            del obj["mesh_sp"]
            if len(conf) == 2:
                obj["samples"][1]["rank_range"][1][1] = .1
            result = dict(run=obj)
            if req["capture"]:
                result.update(archive_verified=True, scan=dict(native_step_trace_time_us=[{
                    "Stage": 100000, "Free": 5000, "Computing": 81000,
                    "Communication(Not Overlapped)": 14000, "Communication": 25000}],
                    collectives=[dict(group="experts", ranks=8, event_ms_without_compute=12)],
                    free_buckets={}, medium_gap_next_launch={}, kernel_families=[dict(
                        kernel="DifferentAfter" if conf else "UnknownMLP", calls=16,
                        shape_buckets=3, union_ms_without_communication=9)]))
            return result
        if req["action"] == "propose":
            self.proposals.append(req["queue"]["domains"]["compute"][0]["kernel"])
            return dict(exhausted=bool(req["retained"]),
                        decisions={k:dict(state="tested", reason="fixture", evidence="scan")
                                   for k in req["queue"]["domains"]},
                        units=[unit("exchange", 12, ["tile"]), unit("tile", .2, ["exchange"])])
        if req["action"] == "verify":
            changes = req["queue"]["comparison"]
            self.assertEqual(changes["delta_ms"]["stage_ms"], 0)
            self.assertEqual({x["kernel"] for x in changes["families"]}, {"UnknownMLP", "DifferentAfter"})
            return dict(dispatch_verified=True, profile_rescan=True)
        self.assertEqual(req["action"], "resources")
        return dict(runs=req["runs"], resources_verified=True)

    def test_reject_split_keep_rescan_and_resume(self):
        summary = optimize(self.root, self.policy, 8, self.adapter)
        self.assertEqual(self.records[:4], [{}, {}, {"exchange":True,"tile":True}, {"exchange":True}])
        self.assertEqual([a["status"] for a in summary["trials"]], ["ACCURACY_FAILED","BOUNDED_GAIN"])
        self.assertEqual(self.proposals, ["UnknownMLP", "UnknownMLP", "DifferentAfter"])
        self.assertEqual(summary["retained"], {"exchange":True})
        self.assertEqual(summary, optimize(self.root, self.policy, 8, lambda r: self.fail("restarted")))
        with self.assertRaises(ValueError):
            optimize(self.root, dict(self.policy, min_gain=.001), 8, self.adapter)

    def test_faster_control_cannot_reset_reference(self):
        original = run("initial")
        original["samples"][0].update(loss=.02, rank_range=[[.02, .02], [0, 0], [.001, .001]])
        result = optimize(self.root, self.policy, 8, self.adapter, original)
        self.assertEqual(result["status"], "REFERENCE_DRIFT")
        self.assertEqual(result["original"], "initial")
        self.assertFalse(self.proposals)
        with self.assertRaisesRegex(ValueError, "policy changed"):
            optimize(self.root, self.policy, 8, self.adapter)

    def test_interrupted_request_reconnects(self):
        requests = []
        def interrupt(req):
            requests.append(req["id"])
            if len(requests) == 2:
                raise ConnectionError("interrupted after submission")
            return self.adapter(req)
        with self.assertRaises(ConnectionError):
            optimize(self.root, self.policy, 4, interrupt)
        result = optimize(self.root, self.policy, 4, interrupt)
        self.assertEqual(requests[:3], ["0000-measure", "0001-measure", "0001-measure"])
        self.assertEqual(result["starts"], 4)

    def test_deadline_allows_reconnect_but_no_new_launch(self):
        p = dict(self.policy, deadline_unix=100, cold_start_seconds=20, cleanup_seconds=5)
        def interrupt(req):
            if req["id"] == "0001-measure":
                raise ConnectionError()
            return self.adapter(req)
        with patch("run_loop.time.time", return_value=60):
            with self.assertRaises(ConnectionError):
                optimize(self.root, p, 8, interrupt)
        with patch("run_loop.time.time", return_value=80):
            result = optimize(self.root, p, 8, self.adapter)
            self.assertEqual(result["status"], "TIME_BUDGET")
            self.assertEqual(result["starts"], 2)
            self.assertEqual(result["trials"][0]["status"], "DEFERRED")
            empty = optimize(self.root / "new", p, 8, self.adapter)
            self.assertEqual(empty["starts"], 0)

    def test_unsafe_and_conflicting_units(self):
        items = [dict(unit("unsafe", 50), local_checks=False), dict(unit("unknown", 70), path="UNKNOWN"),
                 unit("x", 5, ["y"]), unit("y", 1)]
        self.assertEqual(choose(items, {}, [])["units"], ["x"])
        items[-1].update(compatible=["x"], changes={"x":False})
        self.assertEqual(choose(items, {}, [])["units"], ["x"])
        self.assertIsNone(choose(items[:2], {}, []))

    def test_budget_stop_and_missing_archive(self):
        summary = optimize(self.root, self.policy, 4, self.adapter)
        self.assertEqual(summary["status"], "BUDGET_EXHAUSTED")
        self.assertEqual(summary["retained"], {})
        with self.assertRaises(ValueError):
            optimize(self.root / "bad", self.policy, 4,
                     lambda req: dict(self.adapter(req), archive_verified=False))

    def test_stop_before_proposal_when_control_unstable(self):
        def noisy(req):
            result = self.adapter(req)
            if len(self.records) == 2:
                result["run"]["samples"][0]["rank_range"][1][1] = .05
            return result
        self.assertEqual(optimize(self.root, self.policy, 8, noisy)["status"], "BASELINE_UNSTABLE")
        self.assertEqual(len(self.records), 2)

    def test_target_miss_guides_next_search_without_replacing_control(self):
        def adapt(req):
            result = self.adapter(req)
            if req["action"] == "propose":
                if req["trials"]:
                    self.assertFalse(req["retained"])
                    self.assertEqual(req["queue"]["control"]["run_tag"], "a0000-measure")
                    hint = req["queue"]["diagnostic"]
                    self.assertEqual(hint["domains"]["compute"][0]["kernel"], "DifferentAfter")
                    self.assertEqual(hint["config"], {"exchange": True})
                    result["exhausted"] = True
                result["units"] = [unit("exchange", 12)]
            return result
        result = optimize(self.root, dict(self.policy, target_step_ms=85), 6, adapt)
        self.assertEqual(result["last_gate"], "TARGET_MISSED")
        self.assertFalse(result["retained"])
        self.assertEqual(result["starts"], 3)

    def test_stream_dispatch_needs_native_proof(self):
        def adapt(req):
            result = self.adapter(req)
            if req["action"] == "propose":
                result["units"] = [dict(unit("split", 9), stream_kernels=["UnknownMLP"])]
            return result
        result = optimize(self.root, self.policy, 6, adapt)
        self.assertEqual(result["starts"], 3)
        self.assertEqual(result["last_gate"], "NOT_VERIFIED")
        self.assertEqual(result["trials"][0]["stream_checks"], {"UnknownMLP": False})
        self.assertFalse(result["retained"])

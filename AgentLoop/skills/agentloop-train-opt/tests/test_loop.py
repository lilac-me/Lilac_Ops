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
        if req["action"] == "layout":
            return dict(status="blocked" if req["mode"] == "recover" else "ready",
                        profile=req.get("profile"), memory_evidence="peaks", parallel_evidence="mesh",
                        exclusions=[dict(target=t, cause="locked", reason="fixed test mesh",
                                         evidence="fixture") for t in req.get("simpler_meshes", [])],
                        reason="fixture")
        if req["action"] == "compute":
            return dict(profile=req["profile"], reviews=[
                dict(index=f["index"], kernel=f["kernel"], route="native", status="excluded",
                     reason="measured slower", evidence="local timings") for f in req["families"]])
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
            return dict(dispatch_verified=True, profile_rescan=True, layout_evidence="mesh-log")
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

    def test_host_review_tracks_diagnostic_parent_without_resetting_control(self):
        from test_host_review import scan
        seen = []
        def adapt(req):
            if req["action"] == "verify":
                seen.append(req["queue"]["host_review"])
                return dict(dispatch_verified=True, profile_rescan=True)
            result = self.adapter(req)
            if req["action"] == "measure" and req["capture"]:
                n = len(req["config"])
                sample = scan(*[(18000, 4000, 8), (3000, 8000, 6), (2000, 5000, 2)][n])
                sample["host_pools"][0].update(run_tag=result["run"]["run_tag"], end_step=3)
                sample["kernel_families"] = result["scan"]["kernel_families"]
                result["scan"] = sample
                result["run"]["profiled_optimizer_step"] = 3
                result["run"]["samples"][1]["rank_range"][1][1] = 0
            if req["action"] == "propose":
                if not req["trials"]:
                    result["units"] = [unit("exchange", 1)]
                else:
                    diag = req["queue"]["diagnostic"]
                    self.assertEqual(diag["worklist"][0]["kind"], "check_wait_shift")
                    result["units"] = [unit("reuse", 1)]
            return result
        result = optimize(self.root, dict(self.policy, target_step_ms=85), 4, adapt)
        self.assertFalse(result["retained"])
        self.assertEqual(len(seen), 2)
        self.assertTrue(seen[0]["check_wait_shift"])
        self.assertEqual(seen[1]["before"], seen[0]["after"])
        self.assertEqual(seen[1]["delta_ms"]["free_ms"], -3)
        self.assertEqual(seen[1]["pool_changes"][0]["delta"]["allocations"], -4)
        self.assertNotIn("check_wait_shift", seen[1])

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

    def operator_adapter(self, req):
        response = self.adapter(req)
        if req["action"] == "compute" and not req["config"]:
            response["reviews"][0].update(route="triton", status="candidate", unit="tile")
            response["units"] = [dict(unit("tile", 2), forecast="before.json", rollback="restore")]
        if req["action"] == "propose":
            response["decisions"]["compute"]["state"] = "deferred"
            response["exhausted"] = True
        if req["action"] == "verify":
            response["compute_dispatch"] = {"tile": dict(hits=8, evidence="kernel-details.csv")}
        return response

    def test_system_exhaustion_cannot_skip_compute_or_rescan(self):
        s = optimize(self.root, self.policy, 7, self.operator_adapter)
        self.assertEqual(s["retained"], {"tile": True})
        self.assertEqual(s["starts"], 6)
        self.assertEqual(s["status"], "EXHAUSTED")
        self.assertEqual(list(s["compute_reviews"]), ["a0000-measure", "b0005-measure"])
        self.assertEqual(s, optimize(self.root, self.policy, 7, lambda _: self.fail("replayed")))

    def test_zero_dispatch_reopens_compute_without_promoting_candidate(self):
        def fallback(req):
            result = self.operator_adapter(req)
            if req["action"] == "verify":
                result["compute_dispatch"]["tile"]["hits"] = 0
            return result
        s = optimize(self.root, self.policy, 7, fallback)
        self.assertEqual(s["retained"], {})
        self.assertEqual(s["trials"][0]["missing_dispatch"], ["tile"])
        self.assertEqual(sum(x.endswith("-compute") for x in s["history"]), 2)
        self.assertEqual(s["status"], "NEEDS_NEW_EVIDENCE")

    def test_review_cannot_be_skipped_or_have_a_stale_source(self):
        for issue in ("missing", "stale", "unsafe", "blocked"):
            def incomplete(req):
                result = self.operator_adapter(req)
                if req["action"] == "compute":
                    if issue == "missing":
                        result["reviews"] = []
                    elif issue == "stale":
                        result["profile"] = "other"
                    elif issue == "unsafe":
                        result["units"][0]["local_checks"] = False
                    else:
                        result["reviews"][0]["status"] = "blocked"
                        result["units"] = []
                return result
            if issue == "blocked":
                s = optimize(self.root / issue, self.policy, 7, incomplete)
                self.assertEqual(s["status"], "NEEDS_NEW_EVIDENCE")
            else:
                with self.assertRaises(ValueError):
                    optimize(self.root / issue, self.policy, 7, incomplete)

    def test_a0_only_hbm_overflow_allows_diagnosis_not_acceptance(self):
        original = dict(run("original"), hbm_max_mib=61)
        s = optimize(self.root, self.policy, 7, self.operator_adapter, original)
        self.assertEqual(s["release_gate"], "MEMORY_FAILED")
        self.assertEqual(s["release_blocked"], "ORIGINAL_HBM")
        self.assertEqual(s["trials"][0]["status"], "DIAGNOSTIC_ONLY")
        self.assertEqual(len(s["compute_reviews"]), 2)
        self.assertEqual(s["retained"], {})
        self.assertFalse(any(x.endswith("-resources") for x in s["history"]))
        original["samples"][0].update(loss=.02, rank_range=[[.02, .02], [0, 0], [.001, .001]])
        fail = optimize(self.root / "drift", self.policy, 7, self.operator_adapter, original)
        self.assertEqual(fail["status"], "REFERENCE_DRIFT")
        self.assertFalse(fail["trials"])

    def test_still_unsafe_control_blocks_compute(self):
        s = optimize(self.root, dict(self.policy, hbm_limit_mib=41), 7, self.operator_adapter)
        self.assertEqual(s["status"], "MEMORY_FAILED")
        self.assertFalse(s["compute_reviews"])

    def test_gain_reopens_compute_on_new_profile_despite_stop_flag(self):
        def adapt(req):
            if req["action"] == "verify" and req["compute_units"]:
                return dict(profile_rescan=True, dispatch_verified=True,
                            compute_dispatch={"math": dict(hits=1, evidence="native")})
            result = self.adapter(req)
            if req["action"] == "propose":
                result.update(stop_on_gain=True, units=[unit("system", 10)])
            if req["action"] == "compute" and req["config"]:
                result["reviews"][0].update(route="ascendc", status="candidate", unit="math")
                result["units"] = [dict(unit("math", 1), forecast="before", rollback="restore")]
            return result
        s = optimize(self.root, self.policy, 7, adapt)
        self.assertEqual(s["starts"], 7)
        self.assertEqual(self.records[-1], {"system":True, "math":True})
        self.assertEqual(s["trials"][-1]["status"], "ACCURACY_FAILED")
        self.assertEqual(s["retained"], {"system":True})

    def test_oom_before_profile_recovers_once_then_freezes_new_aa(self):
        order = []
        def recover(req):
            order.append(req["action"])
            if req["action"] == "measure" and not req["config"]:
                return dict(oom=dict(rank=3, phase="optimizer", evidence="first-error.log"))
            r = self.adapter(req)
            if req["action"] == "layout" and req["mode"] == "recover":
                self.assertEqual(req["failures"][0]["oom"]["rank"], 3)
                r.update(status="trial", config={"shard":2}, local_checks=True)
            if req["action"] == "propose":
                r.update(exhausted=True)
            return r
        s = optimize(self.root, self.policy, 6, recover)
        self.assertEqual(order, ["measure", "layout", "measure", "measure", "layout", "compute", "propose"])
        self.assertEqual(s["starts"], 3)
        self.assertEqual(s["control_config"], {"shard":2})
        self.assertFalse(s["retained"])
        self.assertEqual(s["original"], s["control"])

    def test_parallel_probe_replaces_compute_shapes_without_replacing_reference(self):
        seen = []
        def probe(req):
            result = self.adapter(req)
            if req["action"] == "layout" and not req["config"] and not req["trials"]:
                result.update(status="trial", config={"tp":1}, target={"tp":1}, batch_evidence="fixture", local_checks=True,
                              comparison=dict(kind="single_axis", axis="tp", derived_axes=["dp"],
                                              baseline="A", offload="o", chunking="c", hypothesis="reduce exposure"))
            if req["action"] == "measure" and req["config"]:
                result["run"]["mesh"] = {"dp":32,"tp":1}
            if req["action"] == "compute":
                seen.append((req["config"], req["families"][0]["kernel"]))
            if req["action"] == "propose":
                result.update(exhausted=True)
            return result
        s = optimize(self.root, dict(self.policy, target_step_ms=85), 7, probe)
        self.assertEqual(seen, [({"tp":1}, "DifferentAfter")])
        self.assertTrue(s["trials"][0]["layout_trial"])
        result = s["trials"][0]["layout_comparison"]
        self.assertTrue(result["axis_observed"])
        self.assertEqual(result["changed_axes"], ["dp", "tp"])
        self.assertEqual(result["extra_axes"], [])
        self.assertEqual(s["last_gate"], "TARGET_MISSED")
        self.assertEqual(s["original"], s["control"])
        self.assertFalse(s["retained"])

    def test_layout_attribution_needs_runtime_evidence(self):
        def probe(req):
            result = self.adapter(req)
            if req["action"] == "layout" and not req["trials"]:
                self.assertEqual(req["search"]["baseline"], "simplest_feasible")
                result.update(status="trial", config={"tp": 1}, target={"tp":1}, batch_evidence="fixture", local_checks=True,
                              comparison=dict(kind="single_axis", axis="tp", derived_axes=["dp"],
                                              baseline="A", offload="o", chunking="c", hypothesis="reduce exposure"))
            elif req["action"] == "measure" and req["config"]:
                result["run"]["mesh"] = {"dp": 32, "tp": 1}
            elif req["action"] == "verify":
                self.assertEqual(req["queue"]["layout_comparison"]["base_profile"], req["before"])
                result.pop("layout_evidence")
            return result
        s = optimize(self.root, self.policy, 3, probe)
        self.assertEqual(s["trials"][0]["status"], "NOT_VERIFIED")
        self.assertFalse(s["retained"])

    def test_compute_can_build_on_vetted_diagnostic_mesh(self):
        def staged(req):
            result = self.adapter(req)
            if req["action"] == "layout" and not req["config"] and not req["trials"]:
                result.update(status="trial", config={"variant":"mesh"}, target={"tp":1}, batch_evidence="fixture", local_checks=True, comparison={"kind":"combined"})
            if req["action"] == "measure" and req["config"]:
                result["run"]["mesh"] = {"dp":32,"tp":1}
            if req["action"] == "compute" and not any(t["compute_units"] for t in req["trials"]):
                result["reviews"][0].update(status="candidate", unit="layout_tile")
                result["units"] = [dict(unit("layout_tile", 1), changes={"variant":"mesh+tile"},
                                        forecast="forecast", rollback="mesh")]
            if req["action"] == "verify" and req["compute_units"]:
                result.update(compute_dispatch={"layout_tile":dict(hits=3, evidence="profile")})
            if req["action"] == "propose":
                result.update(exhausted=True)
            return result
        s = optimize(self.root, dict(self.policy, target_step_ms=85), 6, staged)
        self.assertEqual([t["status"] for t in s["trials"]], ["TARGET_MISSED","TARGET_MISSED"])
        self.assertEqual(len(s["compute_reviews"]), 1)

    def test_capacity_over_limit_preserves_completed_original(self):
        def recover(req):
            result = self.adapter(req)
            if req["action"] == "measure" and not req["config"]:
                result["run"]["hbm_max_mib"] = 61
            if req["action"] == "layout" and req["mode"] == "recover":
                result.update(status="trial", config={"swap":True}, local_checks=True)
            if req["action"] == "propose":
                result.update(exhausted=True)
            return result
        s = optimize(self.root, self.policy, 5, recover)
        self.assertEqual(s["release_gate"], "MEMORY_FAILED")
        self.assertNotEqual(s["original"], s["control"])
        self.assertEqual(s["starts"], 3)
        self.assertEqual(len(s["compute_reviews"]), 1)

    def test_direct_proposal_cannot_hide_operator(self):
        def bypass(req):
            r = self.operator_adapter(req)
            if req["action"] == "propose":
                r.pop("units")
                r.update(exhausted=False, config={"tile":True}, local_checks=True)
            return r
        with self.assertRaisesRegex(ValueError, "compatible units"):
            optimize(self.root, self.policy, 6, bypass)

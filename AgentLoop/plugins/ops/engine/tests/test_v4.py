"""Exercise the V4 controller and real subprocess protocol with synthetic measurements."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from critical_path import estimate, exposure
from deployment_strategy import strategy
from experience_store import recent
from feedback_analyzer import classify
from opportunity_planner import plan
from optimization_loop import observe, prepare, run
from serial_acceptance import atomic, immutable, load
from simulate_v4 import setup
from trial_runner import Quarantine


class V4Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = self.root / "ledger"
        self.run_dir = self.root / "out"

    def state(self):
        return load(self.ledger / "acceptance_state.json")

    def test_reprofile_then_rollback_then_exhaustion(self):
        cfg = setup(self.root)
        result = run(cfg, self.run_dir, self.ledger)
        self.assertEqual(result["status"], "EXHAUSTED")
        report = (self.run_dir / "summary.md").read_text()
        self.assertIn("模拟数据", report)
        self.assertIn("ROLLBACK", report)
        self.assertEqual([w["status"] for w in result["waves"]], ["REPROFILE_REQUIRED", "COMPLETE"])
        rows = [w["feedback"][0] for w in result["waves"]]
        self.assertEqual([r["reason"] for r in rows], ["IMPROVED", "NO_GAIN"])
        self.assertEqual(rows[1]["parent"], rows[0]["candidate"])
        self.assertEqual(result["calibration"]["floor"], 0)
        self.assertTrue(result["calibration"]["passed"])
        self.assertEqual([s["side"] for s in load(self.run_dir / "calibrate.json")["samples"]],
                         ["baseline", "candidate"] * 3)
        folder, = self.run_dir.glob("calibrate-*")
        self.assertEqual([Path(p["path"]).parent.name.split("-")[0]
                          for p in load(folder / "pairs.json")["probes"]],
                         ["baseline", "candidate", "candidate", "baseline", "baseline", "candidate"])
        self.assertAlmostEqual(result["final"]["gain"], 0.25)
        self.assertTrue(result["final"]["passed"])
        self.assertEqual(load(self.root / "live.json"), self.state()["incumbent"])
        self.assertIsNone(self.state()["rollback_required"])
        self.assertEqual(len(self.state()["history"]), 2)
        self.assertGreater(result["slot_seconds"]["standard"], 0)
        self.assertEqual(len(recent(cfg["v4"])), 2)
        cfg["v4"]["context"]["model"] = "other"
        self.assertEqual(recent(cfg["v4"]), [])
        self.assertFalse((self.ledger / ".adaptive.busy").exists())
        self.assertEqual(load(self.run_dir / "wave-0003/opportunities.json")[0]["blocked"], "DUPLICATE")
        cfg["v4"]["max_waves"] = 3
        self.assertEqual(run(cfg, self.root / "resume", self.ledger)["status"], "WAVE_LIMIT")

    def test_miss_aborts_before_measure_and_restores(self):
        result = run(setup(self.root, "miss"), self.run_dir, self.ledger)
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["waves"][0]["feedback"][0]["reason"], "NOT_INVOKED")
        self.assertFalse(list(self.run_dir.rglob("measure-*")))
        self.assertEqual(load(self.root / "live.json"), self.state()["initial"])
        self.assertIn("rollback_receipt", self.state()["history"][0])

    def test_bad_measurement_cannot_promote(self):
        run(setup(self.root, "invalid"), self.run_dir, self.ledger)
        self.assertEqual(self.state()["history"][0]["decision"], "ABORT")
        self.assertEqual(load(self.root / "live.json"), self.state()["initial"])

    def test_dirty_rollback_fences_following_waves(self):
        with self.assertRaises(Quarantine):
            run(setup(self.root, "dirty"), self.run_dir, self.ledger)
        self.assertTrue((self.ledger / ".adaptive.busy").exists())
        self.assertTrue(self.state()["rollback_required"])
        self.assertFalse((self.run_dir / "wave-0002").exists())

    def test_fail_final_does_not_claim_total_gain(self):
        cfg = setup(self.root, "regress")
        cfg["v4"]["max_waves"] = 1
        result = run(cfg, self.run_dir, self.ledger)
        self.assertEqual(result["status"], "FINAL_REVIEW_REQUIRED")
        self.assertFalse(result["final"]["passed"])
        self.assertEqual(load(self.root / "live.json"), self.state()["incumbent"])

    def test_stale_profile_rejected(self):
        with self.assertRaisesRegex(ValueError, "stale observation"):
            run(setup(self.root, "stale"), self.run_dir, self.ledger)
        self.assertEqual(self.state()["history"], [])

    def test_no_commands_during_dry_run(self):
        cfg = setup(self.root)
        self.assertEqual(run(cfg, self.run_dir, self.ledger, True)["status"], "CONFIG_ONLY")
        self.assertFalse(self.run_dir.exists())
        self.assertFalse((self.root / "live.json").exists())
        self.assertFalse((self.ledger / "search_progress.json").exists())
        cfg["convergence"] = {}
        with self.assertRaises(ValueError):
            run(cfg, self.run_dir, self.ledger, True)

    def test_wait_union_and_unknown_estimate(self):
        share = exposure(dict(duration_us=100, waits=[[5, 40], [0, 20]], hidden=[[20, 50], [25, 60]]))
        self.assertAlmostEqual(share, .2)
        self.assertAlmostEqual(estimate(share, 1.5), 1/14)
        self.assertIsNone(estimate(exposure({"cumulative": 1000}), 2))
        with self.assertRaises(ValueError):
            exposure(dict(duration_us=10, waits=[[2, 11]]))

    def test_only_fast_paths_explicitly_supported(self):
        job = dict(domain="kernel", changes_execution_shape=False, change="code")
        modes = ["restart", "hot", "recapture"]
        self.assertEqual(strategy(job, modes), "hot")
        self.assertEqual(strategy(dict(job, change="layout"), modes), "restart")
        self.assertEqual(strategy(dict(job, change="graph"), modes), "recapture")
        self.assertEqual(strategy(dict(job, change="graph"), []), "restart")
        self.assertEqual(strategy(dict(job, changes_execution_shape=True), modes), "restart")

    def test_feedback_priority_and_advisor_scope(self):
        cfg, _, switches = prepare(setup(self.root), self.state())
        opts = cfg["v4"]
        opts["wave_size"] = 1
        recipe = opts["recipes"][0]
        advice = [dict(recipe, target="new.idea", priority=20)]
        def choose(costs):
            return plan(cfg, self.state(), self.ledger, opts, {"signals": {"fallback": {"count": 4}}},
                        advice, dict(costs=costs, feedback=[]), switches, 0)[0]["tasks"][0]
        with self.assertRaisesRegex(ValueError, "unapproved"):
            choose({})
        opts["discover"] = ["graph"]
        self.assertEqual(choose({})["lane"], "open")
        self.assertEqual(choose({"open": 10})["lane"], "standard")
        atomic(Path(recipe["request"]["path"]), {"unexpected": True})
        with self.assertRaisesRegex(ValueError, "evidence file changed"):
            choose({})

    def test_classification(self):
        entry = dict(decision="ROLLBACK", incremental_gain=.01)
        report = dict(whole_model_correctness_passed=True, guards={"ttft": False})
        self.assertEqual(classify(entry, report)[0], "GUARD_FAILED")
        report["guards"]["ttft"] = True
        self.assertEqual(classify(entry, report)[0], "BELOW_THRESHOLD")
        report.update(local_gain_verified=True)
        self.assertEqual(classify(entry, report)[0], "LOCAL_ONLY")

    def test_restore_smoke_does_not_advance_search(self):
        cfg = setup(self.root)
        state = self.state()
        restored = run(cfg, self.run_dir, self.ledger, restore_version="initial")
        self.assertEqual(restored["status"], "RESTORED")
        self.assertEqual(load(self.root / "live.json"), state["initial"])
        self.assertEqual(self.state(), state)
        self.assertFalse((self.ledger / "search_progress.json").exists())

    def test_scheduler_join_to_operator_request(self):
        import csv
        from profile_ingest import ingest
        profile = self.root / "rank0"
        profile.mkdir()
        table = profile / "kernel_details.csv"
        with table.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Step Id", "Name", "Duration(us)", "Input Shapes", "Input Data Types",
                             "Start Time(us)", "Stream ID", "Accelerator Core", "aic_mac_time(us)"])
            writer.writerow([1, "aclnnNorm", 1, "32,128", "BF16", 10, 3, "AI_VECTOR_CORE", 0])
        (profile / "trace_view.json").write_text("[]")
        index = self.root / "scheduler.json"
        atomic(index, dict(ep_rank=0, source_rank=profile.name, kernel_details_sha256=immutable(table)["sha256"],
               scheduler_ranges=[dict(enclosing_host_steps=["ProfilerStep#1"],
                                      scheduler=dict(rank=0, phase="decode"))]))
        source = dict(scheduler=immutable(index), rank=0, profile=str(profile))
        opts = dict(model_root=str(self.root), kernel_targets=["decode.aclnnNorm"])
        data = ingest(dict(profiles=[source], signals={}), opts, self.root, 15)
        self.assertIn("decode.aclnnNorm", data["signals"])
        route = load(data["routes"][0]["path"])["route"]
        self.assertEqual(route["plugin"], "tilelang2ascendc-ops-generator")
        self.assertEqual(route["phase"], "decode")

    def test_advisor_runs_without_slots_on_current_observation(self):
        cfg = setup(self.root)
        opts = cfg["v4"]
        opts.update(advisor=opts["observe"][:-1] + ["advisor"], discover=["graph"], recipes=[])
        state = self.state()
        atomic(self.root / "live.json", state["incumbent"])
        cfg, _, modes = prepare(cfg, state)
        spent = dict(costs={}, feedback=[])
        evidence, advice = observe(cfg, self.root, state, spent)
        wave, _ = plan(cfg, state, self.ledger, opts, evidence, advice, spent, modes, 0)
        self.assertEqual(wave["tasks"][0]["target"], "decode.new")
        self.assertEqual(wave["tasks"][0]["lane"], "open")

    def test_new_profile_path_cannot_reopen_failed_target(self):
        cfg, _, modes = prepare(setup(self.root), self.state())
        opts = cfg["v4"]
        original = load(self.root / "request1.json")
        path = self.root / "relocated.json"
        atomic(path, dict(original, profile_dir="/another/profile"))
        observation = dict(routes=[immutable(path)], signals={"decode.Norm": {"calls": 4}})
        previous = dict(decision="ROLLBACK", target="decode.Norm", parent=self.state()["incumbent"]["sha256"])
        wave, details = plan(cfg, self.state(), self.ledger, opts, observation, [],
                             dict(feedback=[previous], costs={}), modes, 0)
        self.assertFalse(wave["tasks"])
        self.assertEqual(details[0]["blocked"], "DUPLICATE")

"""V3 scheduling and ledger invariants on synthetic data, without NPU or API calls."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptive_pool import Pool, reserve, run, validate
from serial_acceptance import atomic, load, transition
from simulate_pool import prepare
from trial_runner import Quarantine


class PoolTests(unittest.TestCase):
    def setup_wave(self, domains, slots=2):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg, self.plan = prepare(self.root, domains, slots)
        self.ledger = self.root / "ledger"
        self.wave = self.root / "wave"

    def state(self):
        return load(self.ledger / "acceptance_state.json")

    def execute(self):
        return run(self.cfg, self.plan, self.wave, self.ledger)

    def events(self):
        return [json.loads(row) for row in (self.wave / "events.jsonl").read_text().splitlines()]

    def test_concurrency_stale_reverification_and_exclusion(self):
        self.setup_wave(["kernel"] * 6)
        self.cfg.update(max_llm_concurrency=5, max_compile_concurrency=4)
        del self.cfg["commands"]["kernel"]["compile"]
        for job in self.plan["tasks"]:
            job["simulation"] = "barrier"
        result = self.execute()
        self.assertEqual(result["peak"]["propose"], 5)
        self.assertEqual(result["peak"]["integrate"], 1)
        self.assertEqual(result["peak"]["verify"], 2)
        self.assertEqual(set(result["tasks"].values()), {"ACCEPT"})
        active = set()
        for event in self.events():
            if event["action"] == "start":
                self.assertTrue(active.isdisjoint(event["slots"]))
                active.update(event["slots"])
                if event["stage"] == "integrate":
                    self.assertEqual(event["slots"], self.cfg["slots"])
            elif event["action"] == "finish":
                active.difference_update(event["slots"])
        self.assertFalse(active)
        state = self.state()
        self.assertTrue(any(j.get("previous_validations") for j in state["queue"]))
        parent = self.plan["parent_sha256"]
        for entry in state["history"]:
            self.assertEqual(entry["parent"], parent)
            parent = entry["candidate"]
        self.assertEqual(parent, state["incumbent"]["sha256"])

    def test_probe_failures_do_not_measure_or_advance(self):
        self.setup_wave(["graph", "host", "scheduler", "memory"])
        for job, mode in zip(self.plan["tasks"], ["miss", "drift", "flat", "duplicate"]):
            job["simulation"] = mode
        self.cfg["max_compile_concurrency"] = 1
        result = self.execute()
        self.assertEqual(result["peak"]["compile"], 1)
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["tasks"]["task_002"], "ROLLBACK")
        for event in self.events():
            if event["action"] == "start" and event["stage"] == "verify":
                self.assertEqual(event["slots"], self.cfg["slots"])
        state = self.state()
        self.assertEqual(state["initial"], state["incumbent"])
        self.assertIsNone(state["rollback_required"])
        self.assertEqual({e["reason"] for e in state["history"] if e["decision"] == "ABORT"},
                         {"NOT_INVOKED", "CORRECTNESS_FAILED", "INVALID_EVIDENCE"})
        for task in ("task_000", "task_001"):
            self.assertFalse(list((self.wave / "tasks" / task).glob("measure-*")))
        self.assertTrue(all("rollback_receipt" in e for e in state["history"]))

    def test_quarantine_on_bad_rollback(self):
        self.setup_wave(["host", "host"])
        for job in self.plan["tasks"]:
            job["simulation"] = "bad_rollback"
        with self.assertRaises(Quarantine):
            self.execute()
        self.assertTrue(self.state()["rollback_required"])
        self.assertTrue((self.ledger / ".adaptive.busy").exists())
        self.assertEqual(load(self.wave / "result.json")["status"], "QUARANTINED")
        self.assertEqual(len(self.state()["history"]), 1)

    def test_missing_and_wrong_evidence_are_not_accepted(self):
        self.setup_wave(["kernel", "kernel"])
        self.plan["tasks"][0]["simulation"] = "bad_parent"
        self.plan["tasks"][1]["simulation"] = "missing"
        self.assertEqual(set(self.execute()["tasks"].values()), {"FAILED"})
        self.assertFalse(self.state()["queue"])

    def test_shape_change_ends_wave(self):
        self.setup_wave(["parallel", "kernel", "graph"], slots=1)
        self.cfg.update(max_workers=1, initial_workers=1)
        for job in self.plan["tasks"]:
            job["changes_execution_shape"] = True
        result = self.execute()
        self.assertEqual(result["status"], "REPROFILE_REQUIRED")
        self.assertEqual(len(self.state()["history"]), 1)
        self.assertEqual(list(result["tasks"].values()).count("REPROFILE_REQUIRED"), 2)

    def test_dry_run_and_validation(self):
        self.setup_wave(["kernel", "graph"])
        out = run(self.cfg, self.plan, self.wave, self.ledger, dry_run=True)
        self.assertEqual(out["status"], "PLAN_ONLY")
        self.assertFalse(self.wave.exists())
        with self.assertRaisesRegex(ValueError, "distinct slots"):
            validate(dict(self.cfg, slots=["a", "a"]), self.plan, self.state())
        with self.assertRaisesRegex(ValueError, "stale plan"):
            validate(self.cfg, dict(self.plan, parent_sha256="old"), self.state())
        self.plan["tasks"][1]["target"] = self.plan["tasks"][0]["target"]
        with self.assertRaisesRegex(ValueError, "target"):
            self.execute()

    def test_resize_and_domain_feedback(self):
        self.setup_wave(["host", "host", "graph"])
        self.cfg.update(initial_workers=2, backlog_limit=2)
        pool = Pool(self.cfg, validate(self.cfg, self.plan, self.state()),
                    self.root, self.ledger, self.state())
        pool.adapt()
        self.assertEqual(pool.width, 3)
        pool.history["host"].extend([False] * 5)
        self.assertEqual(pool.select()["domain"], "graph")
        pool.ready = pool.todo
        pool.adapt()
        self.assertEqual(pool.width, 1)

    def test_overlapping_reservations(self):
        self.setup_wave(["kernel"])
        with reserve(self.cfg, self.wave, self.ledger):
            with self.assertRaises(BlockingIOError):
                with reserve(dict(self.cfg, slots=["sim1"]), self.root, self.root):
                    self.fail("slot was double booked")
        with reserve(self.cfg, self.wave, self.ledger):
            pass

    def test_unsafe_cleanup_halts_dispatch(self):
        self.setup_wave(["kernel"] * 4)
        self.cfg.update(initial_workers=1, max_workers=1)
        with patch("trial_runner.cleanup_group", return_value=False):
            with self.assertRaises(Quarantine):
                self.execute()
        self.assertEqual(sum(e["action"] == "start" for e in self.events()), 1)

    def test_real_subprocess_timeout_restores_incumbent(self):
        self.setup_wave(["graph"])
        self.cfg["timeout_seconds"] = 2
        self.plan["tasks"][0]["simulation"] = "timeout"
        self.assertEqual(self.execute()["tasks"]["task_000"], "ABORT")
        state = self.state()
        self.assertEqual(state["history"][0]["reason"], "BENCHMARK_TIMEOUT")
        self.assertIsNone(state["rollback_required"])
        self.assertFalse((self.ledger / ".adaptive.busy").exists())

    def test_slo_violation_blocks_faster_candidate(self):
        from serial_acceptance import sha
        self.setup_wave(["host"])
        contract = self.root / "strict.json"
        settings = load(self.root / "contract.json")
        settings["aisbench"]["max_latency_ms"]["ttft_p99_ms"] = 11
        atomic(contract, settings)
        self.ledger = self.root / "strict-ledger"
        transition(self.ledger, "init", contract=contract, baseline=self.root / "baseline.json")
        self.plan["contract_sha256"] = sha(contract)
        self.assertEqual(self.execute()["tasks"]["task_000"], "ROLLBACK")
        self.assertGreater(self.state()["history"][0]["incremental_gain"], 0)

    def test_full_token_check(self):
        from trial_runner import check_probe
        from serial_acceptance import immutable
        self.setup_wave(["host"])
        contract = self.root / "strict.json"
        golden = self.root / "golden.json"
        atomic(golden, {"long": list(range(200))})
        atomic(contract, {"aisbench": {"golden": immutable(golden)}})
        job = dict(contract=immutable(contract), acceptance_id="id", candidate={"sha256": "abc"})
        probe = dict(device_hits=1, correctness_passed=True, runtime_evidence="r",
                     correctness_evidence="c", acceptance_id="id", deployed_candidate_sha256="abc",
                     token_ids=load(golden))
        self.assertIsNone(check_probe(probe, job))
        probe["token_ids"]["long"][-1] = 0
        self.assertEqual(check_probe(probe, job), "CORRECTNESS_FAILED")

    def test_abort_requires_current_attempt_and_evidence(self):
        self.setup_wave(["kernel"])
        from trial_runner import invoke, verify_output
        job = validate(self.cfg, self.plan, self.state())[0]
        root = invoke(self.cfg["commands"]["kernel"]["verify"], "verify",
                      dict(job, workspace=str(self.root)), ["sim0"], 10)
        refs = verify_output(root, job)
        transition(self.ledger, "enqueue", task=job["task"],
                   **{k: v["path"] for k, v in refs.items()})
        row = transition(self.ledger, "begin", task=job["task"])["queue"][0]
        report = dict(task=job["task"], reason="OOM", evidence="device log",
                      contract_sha256=self.plan["contract_sha256"],
                      baseline_sha256=self.plan["parent_sha256"],
                      candidate_sha256=refs["candidate"]["sha256"],
                      acceptance_id=row["acceptance_id"])
        path = self.root / "abort.json"
        for key in report:
            atomic(path, dict(report, **{key: ""}))
            with self.assertRaises(ValueError):
                transition(self.ledger, "abort", report=path)
        atomic(path, report)
        state = transition(self.ledger, "abort", report=path)
        self.assertTrue(state["rollback_required"])
        self.assertEqual(state["history"][0]["reason"], "OOM")
        self.assertEqual(state["initial"], state["incumbent"])

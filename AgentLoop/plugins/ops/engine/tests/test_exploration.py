"""Opt-in multi-step search using isolated synthetic subprocesses."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptive_pool import Pool, run, validate
from serial_acceptance import check_evidence, load, verify_candidate
from simulate_pool import prepare
from trial_runner import Quarantine


class ExplorationTests(unittest.TestCase):
    def setup_job(self, mode="gain", domain="parallel"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config, self.plan = prepare(self.root, [domain])
        self.ledger = self.root / "ledger"
        self.wave = self.root / "wave"
        self.task = self.plan["tasks"][0]
        self.task.update(simulation=mode, changes_execution_shape=True, exploration={
            "hypothesis": "Trade spare HBM for fewer exposed collectives",
            "steps": ["resize graph memory pool", "reduce TP and update graph buckets"]})

    def state(self):
        return load(self.ledger / "acceptance_state.json")

    def execute(self):
        return run(self.config, self.plan, self.wave, self.ledger)

    def test_slower_prefix_can_unlock_one_profitable_commit(self):
        self.setup_job()
        result = self.execute()
        self.assertEqual(result["status"], "REPROFILE_REQUIRED")
        state = self.state()
        self.assertEqual(len(state["queue"]), 1)
        self.assertEqual(len(state["history"]), 1)
        entry, = state["history"]
        self.assertEqual(entry["decision"], "ACCEPT")
        report = check_evidence(entry["report"])
        trail = check_evidence(report["trail"])
        first, last = trail["steps"]
        self.assertLess(first["rate"], report["baseline_rates"][0])
        self.assertEqual(last["candidate"], state["incumbent"])
        self.assertEqual(check_evidence(state["incumbent"])["changes"], self.task["exploration"]["steps"])
        receipt = check_evidence(last["verification"])
        self.assertEqual(receipt["branch"]["input_sha256"], first["candidate"]["sha256"])
        self.assertEqual(receipt["parent_sha256"], state["initial"]["sha256"])
        self.assertEqual(entry["incremental_gain"], 0.25)
        with self.assertRaisesRegex(ValueError, "intermediate"):
            verify_candidate(check_evidence(first["verification"]), first["candidate"]["sha256"],
                             self.plan["contract_sha256"], self.plan["parent_sha256"])

    def test_flat_combination_and_wrong_comparator_restore_incumbent(self):
        for mode, expected in (("flat", "ROLLBACK"), ("wrong_baseline", "ABORT")):
            with self.subTest(mode=mode):
                self.setup_job(mode)
                self.execute()
                state = self.state()
                self.assertEqual(state["incumbent"], state["initial"])
                entry, = state["history"]
                self.assertEqual(entry["decision"], expected)
                self.assertIn("rollback_receipt", entry)

    def test_bad_prefix_stops_before_second_step(self):
        for mode in ("step_drift", "unsafe", "no_shape", "replay", "dirty"):
            with self.subTest(mode=mode):
                self.setup_job(mode)
                if mode in ("replay", "dirty"):
                    with self.assertRaises(Quarantine):
                        self.execute()
                    self.assertTrue((self.ledger / ".adaptive.busy").exists())
                else:
                    self.assertEqual(self.execute()["status"], "FAILED")
                self.assertEqual(len(list(self.wave.glob("tasks/*/explore-*"))), 1)
                self.assertFalse(self.state()["queue"])
                self.assertFalse(self.state()["history"])

    def test_agent_can_stop_when_prerequisite_is_disproved(self):
        self.setup_job("stop")
        self.assertEqual(self.execute()["tasks"][self.task["task"]], "STOPPED")
        self.assertFalse(self.state()["queue"])
        self.assertEqual(len(list(self.wave.glob("tasks/*/explore-*"))), 1)
        path, = self.wave.glob("tasks/*/exploration-*.json")
        self.assertEqual(load(path)["stop_reason"], "No additional HBM available")

    def test_plan_requires_explicit_support(self):
        self.setup_job()
        steps = self.task["exploration"]["steps"]
        self.task["exploration"]["steps"] = steps[:1]
        with self.assertRaisesRegex(ValueError, "two changes"):
            self.execute()
        self.task["exploration"]["steps"] = steps
        del self.config["commands"]["parallel"]["explore"]
        with self.assertRaisesRegex(ValueError, "configure explore"):
            self.execute()
        self.assertFalse(self.wave.exists())

    def test_agent_order_and_configured_domain(self):
        self.setup_job(domain="kv_layout")
        self.config["proposal_order"] = "listed"
        self.plan["tasks"].append(dict(self.task, task="second", target="other", priority=10))
        jobs = validate(self.config, self.plan, self.state())
        pool = Pool(self.config, jobs, self.wave, self.ledger, self.state())
        self.assertEqual(pool.select()["task"], self.task["task"])
        self.task["domain"] = "unconfigured"
        with self.assertRaisesRegex(ValueError, "explicitly configured"):
            validate(self.config, self.plan, self.state())

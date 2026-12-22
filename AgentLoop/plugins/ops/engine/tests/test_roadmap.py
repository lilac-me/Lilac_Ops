"""Default guidance, evidence-based detours and cross-wave convergence."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adaptive_pool import Pool, run, validate
from serial_acceptance import atomic, load
from simulate_pool import prepare


class RoadmapTests(unittest.TestCase):
    def setup_run(self, *domains):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ledger = self.root / "ledger"
        self.cfg, self.plan = prepare(self.root, domains)
        self.tasks = self.plan["tasks"]
        for job in self.tasks:
            job.update(changes_execution_shape=job["domain"] == "parallel", simulation="flat")

    def pool(self, *jobs):
        plan = dict(self.plan, tasks=list(jobs) or self.tasks)
        state = load(self.ledger / "acceptance_state.json")
        return Pool(self.cfg, validate(self.cfg, plan, state), self.root, self.ledger, state)

    def wave(self, index, *jobs, dry=False):
        parent = load(self.ledger / "acceptance_state.json")["incumbent"]["sha256"]
        plan = dict(self.plan, tasks=list(jobs), parent_sha256=parent)
        return run(self.cfg, plan, self.root / f"run{index}", self.ledger, dry_run=dry)

    def test_eight_directions_are_a_tiebreaker(self):
        domains = ["parallel", "host", "graph", "kernel", "communication", "pd", "pooling", "spec_decode"]
        self.setup_run(*reversed(domains))
        pool = self.pool()
        self.assertEqual([pool.select()["domain"] for _ in domains], domains)
        self.tasks[0]["priority"] = 4
        self.assertEqual(self.pool().select()["domain"], "spec_decode")
        self.cfg["proposal_order"] = "listed"
        self.tasks[-1]["priority"] = 9
        self.assertEqual(self.pool().select()["domain"], "spec_decode")

    def test_aliases_use_existing_adapters(self):
        self.setup_run("spec_decode", "memory", "pd", "multi_stream", "kernel")
        pool = self.pool()
        self.assertEqual([pool.select()["domain"] for _ in self.tasks],
                         ["kernel", "multi_stream", "pd", "memory", "spec_decode"])

    def test_review_then_suspend_and_revisit_once(self):
        self.setup_run("graph", "graph", "graph", "kernel")
        self.cfg["convergence"] = dict(review_after=1, suspend_after=2)
        a, b, c, d = self.tasks
        r = self.wave(1, a)
        self.assertEqual(r["progress"]["review"], ["graph"])
        pool = self.pool(b, d)
        self.assertEqual(pool.select()["domain"], "kernel")
        # Even proposals already waiting for a device yield to other directions.
        self.assertLess(pool.verification_order(dict(d, ready_at=100)),
                        pool.verification_order(dict(b, ready_at=0)))
        self.wave(2, b)
        self.assertEqual(self.wave(3, c)["tasks"][c["task"]], "DOMAIN_SUSPENDED")
        evidence = self.root / "changed_profile.json"
        atomic(evidence, {"new_graph_fallback": "decode"})
        c["revisit_evidence"] = str(evidence)
        r = self.wave(4, c)
        self.assertEqual(r["tasks"][c["task"]], "ROLLBACK")
        r = self.wave(5, dict(c, task="renamed"))
        self.assertEqual(r["tasks"]["renamed"], "DUPLICATE")
        self.assertEqual(r["progress"]["trials"], 3)

    def test_dedup_ignores_task_and_output_dir_and_resets_on_accept(self):
        self.setup_run("host", "memory")
        job, win = self.tasks
        self.wave(1, job)
        retry = dict(job, task="again")
        atomic(Path(job["request"]), {"output_dir": "/another", "synthetic": True})
        preview = self.wave(2, retry, dry=True)
        self.assertEqual(preview["blocked"], {"again": "DUPLICATE"})
        self.assertFalse((self.root / "run2").exists())
        win["simulation"] = "gain"
        r = self.wave(3, win)
        self.assertEqual(r["progress"]["without_accept"], 0)
        self.assertEqual(self.wave(4, retry)["tasks"]["again"], "ROLLBACK")

    def test_multi_step_counts_once_and_no_progress_persists(self):
        self.setup_run("host", "memory")
        self.cfg["convergence"] = {"stop_after": 1}
        job, another = self.tasks
        job["exploration"] = dict(hypothesis="try a combination", steps=["a", "b"])
        r = self.wave(1, job)
        self.assertEqual(r["progress"]["without_accept"], 1)
        self.assertEqual(r["progress"]["trials"], 1)
        self.assertEqual(self.wave(2, another)["status"], "NO_PROGRESS")
        state = load(self.ledger / "acceptance_state.json")
        self.assertIsNone(state["rollback_required"])
        self.assertEqual(len(state["history"]), 1)

    def test_failed_adapter_does_not_disprove_hypothesis(self):
        self.setup_run("graph")
        job, = self.tasks
        job["simulation"] = "missing"
        r = self.wave(1, job)
        self.assertEqual(r["progress"]["without_accept"], 1)
        self.assertIn("graph", r["progress"]["untried"])
        self.assertEqual(self.wave(2, job, dry=True)["blocked"], {})

    def test_budget_survives_waves_and_acceptance(self):
        self.setup_run("host", "graph")
        self.cfg["convergence"] = dict(max_trials=1)
        a, b = self.tasks
        a["simulation"] = "gain"
        r = self.wave(1, a, b)
        self.assertEqual(r["tasks"], {a["task"]: "ACCEPT", b["task"]: "TRIAL_LIMIT"})
        self.assertEqual(self.wave(2, b)["status"], "TRIAL_LIMIT")
        self.cfg["convergence"] = dict(max_wall_seconds=30)
        with patch("roadmap.time.time", return_value=10**12):
            r = self.wave(3, b)
        self.assertEqual(r["status"], "WALL_CLOCK_LIMIT")
        self.assertEqual(r["peak"], {})

    def test_cutoff_during_integration_waits_for_rollback(self):
        self.setup_run("host", "graph")
        pool = self.pool()
        with patch.object(pool.progress, "deadline_reached",
                          side_effect=lambda: bool(pool.peak["integrate"])):
            result = pool.run()
        self.assertEqual(result["status"], "WALL_CLOCK_LIMIT")
        self.assertEqual(set(result["tasks"].values()), {"ROLLBACK", "WALL_CLOCK_LIMIT"})
        state = load(self.ledger / "acceptance_state.json")
        self.assertIsNone(state["active"])
        self.assertIsNone(state["rollback_required"])

    def test_invalid_limits(self):
        self.setup_run("graph")
        for settings in ({"max_trials": True}, {"review_after": 10, "suspend_after": 2},
                         {"stop_after": 0}, {"unknown": 3}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.cfg["convergence"] = settings
                self.pool()

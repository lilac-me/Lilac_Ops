"""Logic-only state-machine tests. No NPU, service or AISBench is launched."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serial_acceptance import sha, transition, paired_gain


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


class SerialAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.contract = write(self.root / "contract.json", {"model": "test", "tp": 2})
        self.base = write(self.root / "base.json", {"revision": "base"})
        self.candidate = write(self.root / "candidate.json", {"revision": "candidate"})
        self.ledger = self.root / "ledger"
        transition(self.ledger, "init", contract=self.contract, baseline=self.base)

    def queue(self, task="task_001"):
        receipt = write(self.root / (task + "_verify.json"), {
            "contract_sha256": sha(self.contract),
            "parent_sha256": sha(self.base),
            "candidate_sha256": sha(self.candidate),
            "original_verifier_passed": True,
            "original_benchmark_passed": True,
            "runtime_mode_verified": True,
            "integration_correctness_passed": True,
            "verifier_artifacts": ["verify.json"],
            "benchmark_artifacts": ["bench.json"]})
        return transition(self.ledger, "enqueue", task=task,
                          candidate=self.candidate, verification=receipt)

    def report(self, gains, guards=None):
        return write(self.root / "report.json", {
            "contract_sha256": sha(self.contract),
            "baseline_sha256": sha(self.base),
            "candidate_sha256": sha(self.candidate),
            "deployed_candidate_sha256": sha(self.candidate),
            "baseline_rates": [100, 100, 100],
            "candidate_rates": gains,
            "guards": guards if guards is not None else {"p99": True, "tokens": True},
            "whole_model_correctness_passed": True,
            "local_gain_verified": True
        })

    def test_accept_advances_baseline(self):
        self.queue()
        transition(self.ledger, "begin", task="task_001")
        s = transition(self.ledger, "decide", report=self.report([105, 105, 105]))
        self.assertEqual(s["history"][-1]["decision"], "ACCEPT")
        self.assertEqual(s["incumbent"]["sha256"], sha(self.candidate))
        self.assertIsNone(s["rollback_required"])

    def test_no_gain_requires_verified_rollback(self):
        self.queue()
        transition(self.ledger, "begin", task="task_001")
        s = transition(self.ledger, "decide", report=self.report([99, 99, 99]))
        self.assertEqual(s["history"][-1]["decision"], "RETAIN_LOCAL_ROLLBACK")
        with self.assertRaises(ValueError):
            transition(self.ledger, "begin", task="task_002")
        wrong = write(self.root / "rollback_wrong.json", {
            "restored_deployment_sha256": "bad", "smoke_correctness_passed": True})
        with self.assertRaises(ValueError):
            transition(self.ledger, "confirm-rollback", receipt=wrong)
        good = write(self.root / "rollback_good.json", {
            "restored_deployment_sha256": sha(self.base), "smoke_correctness_passed": True})
        s = transition(self.ledger, "confirm-rollback", receipt=good)
        self.assertIsNone(s["rollback_required"])
        self.assertEqual(s["incumbent"]["sha256"], sha(self.base))

    def test_guard_failure_cannot_accept(self):
        self.queue()
        transition(self.ledger, "begin", task="task_001")
        s = transition(self.ledger, "decide", report=self.report([120]*3, {"p99": False}))
        self.assertEqual(s["history"][-1]["decision"], "RETAIN_LOCAL_ROLLBACK")

    def test_stale_parent_blocks_begin(self):
        self.queue()
        stale = write(self.root / "task_001_verify.json", {
            "parent_sha256": "wrong"})
        with self.assertRaises(ValueError):
            transition(self.ledger, "begin", task="task_001")
        s = json.loads((self.ledger / "acceptance_state.json").read_text())
        self.assertIsNone(s["active"])

    def test_insufficient_evidence(self):
        with self.assertRaises(ValueError):
            paired_gain({"baseline_rates": [1], "candidate_rates": [2]})

    def test_one_active_candidate(self):
        self.queue()
        transition(self.ledger, "begin", task="task_001")
        with self.assertRaises(ValueError):
            transition(self.ledger, "begin", task="task_001")


if __name__ == "__main__":
    unittest.main()

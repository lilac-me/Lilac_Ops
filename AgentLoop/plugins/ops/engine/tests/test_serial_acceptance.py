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
        current = json.loads((self.ledger / "acceptance_state.json").read_text())
        active = next(x for x in current["queue"] if x["task"] == current["active"])
        return write(self.root / (current["active"] + "_report.json"), {
            "contract_sha256": sha(self.contract),
            "acceptance_id": active["acceptance_id"],
            "baseline_sha256": current["incumbent"]["sha256"],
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
        pending = s["rollback_required"]
        good = write(self.root / "rollback_good.json", {
            "task": pending["task"], "acceptance_id": pending["acceptance_id"],
            "rejected_candidate_sha256": pending["rejected_candidate_sha256"],
            "decision_report_sha256": pending["decision_report_sha256"],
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

    def test_revalidate_after_first_accept(self):
        self.queue("task_001")
        candidate2 = write(self.root / "candidate2.json", {"revision": "candidate-2"})
        v2 = write(self.root / "task_002_verify_old.json", {
            "contract_sha256": sha(self.contract),
            "parent_sha256": sha(self.base),
            "candidate_sha256": sha(candidate2),
            "original_verifier_passed": True, "original_benchmark_passed": True,
            "runtime_mode_verified": True, "integration_correctness_passed": True,
            "verifier_artifacts": ["verify"], "benchmark_artifacts": ["bench"]})
        transition(self.ledger, "enqueue", task="task_002",
                   candidate=candidate2, verification=v2)
        transition(self.ledger, "begin", task="task_001")
        transition(self.ledger, "decide", report=self.report([110]*3))
        with self.assertRaisesRegex(ValueError, "stale candidate parent"):
            transition(self.ledger, "begin", task="task_002")
        fresh = write(self.root / "task_002_verify_new.json", {
            **json.loads(v2.read_text()), "parent_sha256": sha(self.candidate)})
        s = transition(self.ledger, "revalidate", task="task_002", verification=fresh)
        self.assertEqual(s["queue"][1]["validated_parent_sha256"], sha(self.candidate))
        s = transition(self.ledger, "begin", task="task_002")
        self.assertEqual(s["active"], "task_002")

    def test_rollback_receipt_cannot_be_reused(self):
        self.queue("task_001")
        transition(self.ledger, "begin", task="task_001")
        state = transition(self.ledger, "decide", report=self.report([90]*3))
        pending = state["rollback_required"]
        old_receipt = write(self.root / "rollback1.json", {
            "task": pending["task"], "acceptance_id": pending["acceptance_id"],
            "rejected_candidate_sha256": pending["rejected_candidate_sha256"],
            "decision_report_sha256": pending["decision_report_sha256"],
            "restored_deployment_sha256": sha(self.base), "smoke_correctness_passed": True})
        transition(self.ledger, "confirm-rollback", receipt=old_receipt)
        candidate2 = write(self.root / "candidate2.json", {"revision": "candidate-2"})
        verify2 = write(self.root / "verify2.json", {
            **json.loads((self.root / "task_001_verify.json").read_text()),
            "candidate_sha256": sha(candidate2)})
        transition(self.ledger, "enqueue", task="task_002",
                   candidate=candidate2, verification=verify2)
        transition(self.ledger, "begin", task="task_002")
        # Make a distinct report bound to the active candidate and attempt.
        current = json.loads((self.ledger / "acceptance_state.json").read_text())
        active = next(x for x in current["queue"] if x["task"] == "task_002")
        report = json.loads(self.report([90]*3).read_text())
        report["candidate_sha256"] = sha(candidate2)
        report["deployed_candidate_sha256"] = sha(candidate2)
        report["acceptance_id"] = active["acceptance_id"]
        path = write(self.root / "report2.json", report)
        transition(self.ledger, "decide", report=path)
        with self.assertRaisesRegex(ValueError, "rollback restoration not confirmed"):
            transition(self.ledger, "confirm-rollback", receipt=old_receipt)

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

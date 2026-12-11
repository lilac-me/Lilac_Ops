"""Logic-only tests; these do not certify CANNBot or NPU behavior."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
import dispatch_operator_batch as batch


class BatchDispatchTests(unittest.TestCase):
    def test_reject_duplicate_tasks(self):
        with self.assertRaises(ValueError):
            batch.run_batch("/tmp/unused", {}, ["task_001", "task_001"], 2, ["a", "b"])

    def test_reject_invalid_task(self):
        with self.assertRaises(ValueError):
            batch.run_batch("/tmp/unused", {}, ["../task_001"], 1, ["a"])

    def test_require_exclusive_slots(self):
        with self.assertRaises(ValueError):
            batch.run_batch("/tmp/unused", {}, ["task_001", "task_002"], 2, ["a", "a"])
        with self.assertRaises(ValueError):
            batch.run_batch("/tmp/unused", {}, ["task_001", "task_002"], 2, ["a"])

    def test_quarantines_slot_after_uncertain_cleanup(self):
        with TemporaryDirectory() as directory:
            calls = []

            def stub(run, task, config, task_root, selection_scope, extra_env):
                calls.append(task)
                return {"status": "UNSAFE_PROCESS_REMAINS",
                        "slot_safe_to_release": False,
                        "acceptance": "NOT_VERIFIED"}, Path(directory) / task

            with patch.object(batch, "dispatch", side_effect=stub):
                result = batch.run_batch(directory, {}, ["task_000", "task_001"],
                                         1, ["npu0"])
            self.assertEqual(calls, ["task_000"])
            self.assertEqual(result[1]["status"], "SKIPPED_RESOURCE_QUARANTINE")

    def test_parallel_results_are_unverified_and_ordered(self):
        with TemporaryDirectory() as directory:
            seen = []

            def stub(run, task, config, task_root, selection_scope, extra_env):
                self.assertEqual(selection_scope, "task")
                seen.append((task, extra_env["AGENTLOOP_RESOURCE_SLOT"]))
                return {"status": "CLI_COMPLETED_UNVERIFIED", "acceptance": "NOT_VERIFIED", "slot_safe_to_release": True}, Path(directory) / task

            with patch.object(batch, "dispatch", side_effect=stub):
                tasks = ["task_000", "task_001", "task_002"]
                result = batch.run_batch(directory, {}, tasks, 2, ["npu0", "npu1"])
            self.assertEqual([item["task"] for item in result], tasks)
            self.assertEqual(len(seen), 3)
            self.assertTrue(all(item["result"]["acceptance"] == "NOT_VERIFIED" for item in result))
            self.assertTrue(set(slot for _, slot in seen).issubset({"npu0", "npu1"}))


if __name__ == "__main__":
    unittest.main()

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retain_phase import record


def report(phase, rates):
    return {"stage": phase, "stage_measurement": {"baseline": [100, 100, 100],
            "candidate": rates, "threshold": 0.01},
            "stage_guards": {"latency": {"passed": True}}, "stage_performance_passed": min(rates) > 101,
            "whole_model": {"gain_fraction": 0.03, "latency_guards": {"TTFT": {"passed": False}}}}


class RetainPhaseTests(unittest.TestCase):
    def test_replay_and_independent_incumbents(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            contract, base, first, second = (c * 64 for c in "0123")
            decode = report("decode", [104, 105, 104])
            row = record(directory, contract, base, first, decode)
            self.assertEqual(row["next_baseline_sha256"], first)
            self.assertFalse(row["rollout_guards_passed"])
            record(directory, contract, base, first, decode)
            self.assertEqual(len(json.loads((directory / "decode.json").read_bytes())), 1)
            prefill = record(directory, contract, base, second, report("prefill", [100, 100, 100]))
            self.assertEqual(prefill["next_baseline_sha256"], base)
            self.assertEqual(record(directory, contract, first, second,
                                    dict(decode, correctness_failed=True))["next_baseline_sha256"], first)
            with self.assertRaises(ValueError):
                record(directory, contract, base, second, decode)

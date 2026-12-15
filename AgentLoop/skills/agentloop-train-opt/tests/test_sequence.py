import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from test_training_gate import run
from sequence_audit import PaddedSequence, parse_length
from training_gate import check_run, drift


class Row:
    """CPU byte row exposing just the tensor operations used to hash a block."""
    device = SimpleNamespace(type="cpu")

    def __init__(self, data):
        self.data = data
        self.shape = (1, len(data))

    def __getitem__(self, index):
        row, block = index
        assert row == 0
        return Row(self.data[block])

    def contiguous(self):
        return self

    def numpy(self):
        return memoryview(self.data)


class SequenceTest(unittest.TestCase):
    def test_parse(self):
        for length in (8192, 16384, 32768, 65536, 131072):
            for value in (length, str(length), f"{length//1024}K", f"{length//1024}k"):
                self.assertEqual(parse_length(value), length)
        for bad in (0, -1, True, None, 2.5, "", "32.0K", "64KB", "1+1", "0K", " 8K"):
            with self.assertRaises(ValueError):
                parse_length(bad)

    def test_grid_and_tail(self):
        for length in (8192, 32768, 65536, 131072, 32772):
            ids = (bytes(range(256)) * (1 + length // 256))[:length]
            labels = ids[::-1]
            reference = None
            for sp in (1, 2, 4):
                grid = PaddedSequence(length, sp, 8)
                width = grid.local_length
                parts = [grid.hashes(Row(ids[i:i+width]), Row(labels[i:i+width]))
                         for i in range(0, length, width)]
                digest = grid.batch_digest(parts, 1)
                reference = reference or digest
                self.assertEqual(digest, reference)
                with self.assertRaises(ValueError):
                    grid.batch_digest(parts[:-1], 1)
                with self.assertRaises(ValueError):
                    grid.hashes(Row(ids[:width]), Row(labels[:width-1]))
        for layout in [(11, 2, 2), (12, 2, 3), (4, 1, 5), (4, 0, 2)]:
            with self.assertRaises(ValueError):
                PaddedSequence(*layout)

    def test_previous_digest_and_last_token(self):
        ids, labels = bytes(32768), b"x" * 32768
        grid = PaddedSequence(len(ids), 1, 2)
        raw = grid.hashes(Row(ids), Row(labels))
        self.assertEqual(raw, [hashlib.sha256(bytes(16384) + b"x" * 16384).hexdigest()] * 2)
        self.assertNotEqual(raw, grid.hashes(Row(ids), Row(labels[:-1] + b"z")))

    def test_gate_rejects_mismatch_even_with_identical_tokens(self):
        policy = dict(steps=3, world_size=32, warmup=1, end=3, sequence_length=5,
                      loss=[0, 0], grad_norm=[0, 0])
        a = dict(run("a"), sequence_length=5, padded_global_batch_size=2)
        check_run(a, policy)
        for bad in (run("b"), dict(a, sequence_length=10, padded_global_batch_size=1),
                    dict(a, padded_global_batch_size=3)):
            with self.assertRaises(ValueError):
                check_run(bad, policy)
            with self.assertRaises(ValueError):
                drift(a, bad, policy)
        policy.pop("sequence_length")
        with self.assertRaises(ValueError):
            drift(a, dict(a, sequence_length=10, padded_global_batch_size=1), policy)

    def test_cli_freezes_effective_length(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            policy = root / "config.json"
            params = dict(steps=3, world_size=32, warmup=1, end=3, pairs=3, min_gain=.01,
                          loss=[0, 0], grad_norm=[0, 0], reserved_delta=0, hbm_limit_mib=60)
            policy.write_text(json.dumps(params))
            cli = Path(__file__).resolve().parents[1] / "scripts/run_loop.py"
            args = [sys.executable, "-B", str(cli), str(root), "--policy", str(policy),
                    "--budget", "6", "--seq-length", "128K"]
            result = subprocess.run(args, capture_output=True)
            self.assertEqual(result.returncode, 3, result.stderr)
            req = json.loads((root / "0000-measure.request.json").read_text())
            self.assertEqual(req["sequence_length"], 131072)
            policy.write_text(json.dumps(dict(params, sequence_length=65536)))
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)

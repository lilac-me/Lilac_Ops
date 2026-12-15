"""Exercise the external adapter via stdin, including layout recovery."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class AdapterTest(unittest.TestCase):
    def test_search_id_does_not_hide_layout_protocol(self):
        with tempfile.TemporaryDirectory() as dirname:
            root = Path(dirname)
            policy = root / "settings.json"
            policy.write_text(json.dumps(dict(
                steps=3, world_size=2, warmup=1, end=3, pairs=3, min_gain=.01,
                loss=[0, 0], grad_norm=[0, 0], reserved_delta=0, hbm_limit_mib=60)))
            adapter = root / "adapter.py"
            adapter.write_text("""import json, sys
from pathlib import Path

req = json.load(sys.stdin)
Path(__file__).with_name(req["action"] + ".json").write_text(json.dumps(req))
if req["action"] == "measure":
    print(json.dumps(dict(oom=dict(rank=0, phase="optimizer", evidence="fixture"))))
else:
    print(json.dumps(dict(status="blocked", memory_evidence="fixture",
                          parallel_evidence="fixture", reason="test stop")))
""")
            cli = Path(__file__).resolve().parents[1] / "scripts/run_loop.py"
            result = subprocess.run([sys.executable, "-B", str(cli), str(root),
                                     "--policy", str(policy), "--budget", "6", "--seq-length", "64K",
                                     "--adapter", sys.executable, "-B", str(adapter)],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "MEMORY_FAILED")
            measure = json.loads((root / "measure.json").read_text())
            layout = json.loads((root / "layout.json").read_text())
            on_disk = json.loads((root / "0001-layout.request.json").read_text())
            self.assertEqual(layout["search"], on_disk["search"])
            self.assertEqual(layout["search"]["baseline"], "simplest_feasible")
            self.assertEqual(layout["sequence_length"], 65536)
            self.assertEqual(layout["search_id"], measure["search_id"])
            self.assertEqual(measure["search"], measure["search_id"])

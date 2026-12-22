import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PhaseAnalysisTests(unittest.TestCase):
    def test_scheduler_steps_control_ranking_and_shape_counts(self):
        engine = Path(__file__).resolve().parents[1] / "infer_profile_analyze.py"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "worker_ep0"
            profile.mkdir()
            table = profile / "kernel_details.csv"
            with table.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Step Id", "Name", "Duration(us)", "Input Shapes", "Input Data Types",
                                 "Start Time(us)", "Stream ID", "Accelerator Core", "aic_mac_time(us)"])
                for step, shape in [(1, "4096,512"), (2, "128,512"), (2, "128,512"), (3, "12,512"), (4, "999,512")]:
                    writer.writerow([step, "test_kernel", 1, shape, "BF16", step*10, 3, "AI_VECTOR_CORE", 0])
            (profile / "trace_view.json").write_text("[]")
            evidence = root / "index.json"
            record = {"ep_rank": 0, "source_rank": profile.name, "kernel_details_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
                      "scheduler_ranges": [{"enclosing_host_steps": [f"ProfilerStep#{step}"], "scheduler": {"rank": 0, "phase": phase}}
                                           for step,phase in [(1,"prefill"),(2,"decode"),(3,"mixed"),(4,"prefill"),(4,"decode")]]}
            evidence.write_text(json.dumps(record))
            out = root / "analysis"
            args = [sys.executable, str(engine), "--profile", str(profile), "--rank", "0", "--phase", "auto",
                    "--phase-evidence", str(evidence), "--model-root", str(root), "--out", str(out)]
            subprocess.run(args, check=True, capture_output=True)
            self.assertEqual(json.loads((out/"phase_steps.json").read_bytes()), {"prefill":[1],"decode":[2],"mixed":[3]})
            for phase, shape, count in [("prefill","4096,512",1),("decode","128,512",2),("mixed","12,512",1)]:
                histogram = json.loads((out/phase/"shape_histograms.json").read_bytes())["test_kernel"]
                self.assertEqual([(v["shape"], v["calls"]) for v in histogram], [(shape, count)])
                self.assertTrue(json.loads((out/phase/"analysis_manifest.json").read_bytes())["phase_verified_by_tool"])
            record["ep_rank"] = 1
            evidence.write_text(json.dumps(record))
            failed = subprocess.run(args[:-1] + [str(root/"wrong-rank")], capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root/"wrong-rank").exists())

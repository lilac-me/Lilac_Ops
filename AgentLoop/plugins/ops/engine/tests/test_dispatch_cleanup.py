"""Process-group cleanup tests; local Linux only, no NPU needed."""
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dispatch_operator_tasks import cleanup_group, group_alive


@unittest.skipUnless(os.name == "posix", "requires POSIX process groups")
class DispatchCleanupTests(unittest.TestCase):
    def test_cleanup_reaps_leader(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                start_new_session=True)
        try:
            self.assertTrue(cleanup_group(proc, grace_seconds=0.1))
            self.assertIsNotNone(proc.poll())
            self.assertFalse(group_alive(proc.pid))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    def test_finished_leader_still_checks_process_group(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"],
                                start_new_session=True)
        proc.wait(timeout=2)
        self.assertTrue(cleanup_group(proc, grace_seconds=0.1))
        self.assertFalse(group_alive(proc.pid))


if __name__ == "__main__":
    unittest.main()

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from training_gate import evaluate
from plan_round import collective_changes, compare, plan


def run(tag):
    return dict(run_tag=tag, identity="same", mesh_sp=2, deterministic=True,
                runtime_env={"variant": tag[0]}, world_size=32, profiling_enabled=False,
                completed_steps=3, warmup_steps=1, measured_steps=2, measurement_end_step=3,
                global_physical_input_tokens_including_padding=20, global_supervised_tokens=12,
                max_peak_reserved_bytes=100, hbm_max_mib=42,
                mean_complete_step_ms=100 if tag.startswith("a") else 90,
                max_rank_window_seconds=.2 if tag.startswith("a") else .18,
                samples=[dict(step=i, loss=.01, grad_norm=0., lr=.001, batch=str(i), tokens=[10, 6],
                              rank_range=[[.01, .01], [0., 0.], [.001, .001]]) for i in (1, 2, 3)])


class GateTest(unittest.TestCase):
    def setUp(self):
        self.p = dict(steps=3, warmup=1, end=3, world_size=32, pairs=3, min_gain=.01,
                      loss=[1e-7, .001], grad_norm=[1e-6, .005], reserved_delta=10, hbm_limit_mib=60)
        self.a = [run(f"a{i}") for i in range(3)]
        self.b = [run(f"b{i}") for i in range(3)]
        self.e = dict(runs=[r["run_tag"] for r in self.a+self.b], dispatch_verified=True,
                      local_checks=True, profile_rescan=True, resources_verified=True)

    def gate(self):
        return evaluate(self.p, self.a, self.b, self.e)

    def test_real_image_gate_excludes_dummy_and_warmup(self):
        self.p["require_real_images"] = True
        with self.assertRaisesRegex(ValueError, "real training data"):
            self.gate()
        for r in self.a + self.b:
            r["data_kind"] = "real"
            for row in r["samples"]:
                if row["step"] == 1:
                    row["image_digest"] = "a" * 64
                row["image_workload"] = [1, 256] if row["step"] == 1 else [0, 0]
        with self.assertRaisesRegex(ValueError, "after first optimizer update"):
            self.gate()
        for r in self.a + self.b:
            r["samples"][1]["image_workload"] = [3, 768]
        with self.assertRaisesRegex(ValueError, "ordered image"):
            self.gate()
        for r in self.a + self.b:
            r["samples"][1]["image_digest"] = "b" * 64
        self.assertTrue(self.gate()["accepted"])
        self.b[0]["samples"][1]["image_digest"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "image workload"):
            self.gate()
        self.b[0]["samples"][1]["image_digest"] = "b" * 64
        self.b[0]["samples"][1]["image_workload"] = [3, 800]
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            self.gate()
        self.b[0]["samples"][1]["image_workload"] = [0, 4]
        with self.assertRaisesRegex(ValueError, "invalid real image"):
            self.gate()

    def test_repeated_matched_windows(self):
        self.assertTrue(self.gate()["accepted"])
        self.e["dispatch_verified"] = False
        self.assertEqual(self.gate()["status"], "NOT_VERIFIED")
        self.b = self.b[:1]
        self.assertEqual(self.gate()["status"], "SCREEN_ONLY")
        self.b = []
        self.assertEqual(self.gate()["status"], "CONTROL_READY")

    def test_same_mean_different_steps(self):
        for i, v in enumerate([.011, .009]):
            row = self.b[0]["samples"][i]
            row["loss"] = v
            row["rank_range"][0] = [v, v]
        result = self.gate()
        self.assertEqual(result["status"], "ACCURACY_FAILED")
        self.assertEqual(result["ab"][0]["loss"]["failed_steps"], [1, 2])

    def test_unstable_control_and_single_rank_spike(self):
        self.a[1]["samples"][0]["rank_range"][1][1] = 1e-5
        self.assertEqual(self.gate()["status"], "BASELINE_UNSTABLE")
        self.a[1]["samples"][0]["rank_range"][1][1] = 1e-7
        self.assertTrue(self.gate()["accepted"])

    def test_mismatched_work_and_incomplete_data(self):
        for k, v in (("batch", "other"), ("tokens", [10, 5]), ("step", 1), ("loss", float("nan"))):
            b = copy.deepcopy(self.b)
            b[0]["samples"][1][k] = v
            with self.assertRaises(ValueError):
                evaluate(self.p, self.a, b, self.e)
        self.b[2] = self.b[1]
        with self.assertRaises(ValueError):
            self.gate()

    def test_equal_tokens_do_not_hide_a_different_packing(self):
        self.p["require_packing"] = True
        with self.assertRaisesRegex(ValueError, "missing packing"):
            self.gate()
        for r in self.a + self.b:
            for row in r["samples"]:
                row["packing"] = "same"
        self.assertTrue(self.gate()["accepted"])
        self.b[-1]["samples"][0]["packing"] = "other"
        with self.assertRaisesRegex(ValueError, "packing"):
            self.gate()
        del self.p["require_packing"]
        del self.b[-1]["samples"][0]["packing"]
        with self.assertRaisesRegex(ValueError, "missing packing"):
            self.gate()

    def test_noise_and_resources(self):
        self.a[1].update(mean_complete_step_ms=115, max_rank_window_seconds=.23)
        self.assertEqual(self.gate()["status"], "NO_E2E_GAIN")
        self.b[1]["max_peak_reserved_bytes"] += 11
        self.assertEqual(self.gate()["status"], "MEMORY_FAILED")

    def test_absolute_target_strict_for_every_pair(self):
        self.p["target_step_ms"] = 91
        self.assertTrue(self.gate()["accepted"])
        self.b[1].update(mean_complete_step_ms=91, max_rank_window_seconds=.182)
        self.assertEqual(self.gate()["status"], "TARGET_MISSED")
        self.assertFalse(self.gate()["accepted"])
        self.b = self.b[:2]
        self.assertEqual(self.gate()["status"], "TARGET_MISSED")

    def test_original_and_hbm(self):
        for r, v in ((self.a[1], .010009), (self.b[1], .010018)):
            row = r["samples"][1]
            row.update(loss=v)
            row["rank_range"][0] = [v, v]
        self.assertEqual(self.gate()["status"], "ACCURACY_FAILED")
        self.b[0]["hbm_max_mib"] = 61
        self.assertEqual(self.gate()["status"], "MEMORY_FAILED")

    def test_same_host_and_group_other_message_remains(self):
        ar = dict(op="sum", group="ring", ranks=2, elements=64, dtype="bf16",
                  calls=5, event_ms_without_compute=12,
                  hosts=dict(statuses=dict(linked=5), groups=[dict(calls=5, sample_host_chain=["grad"])]))
        other = dict(ar, elements=4)
        rs = dict(ar, op="scatter", elements=32)
        result = collective_changes([ar, other], [rs, other])
        by_size = {row["elements"]: row for row in result["buckets"]}
        self.assertIsNone(by_size[64]["after"])
        self.assertIsNone(by_size[32]["before"])
        self.assertEqual(by_size[4]["after"]["calls"], 5)
        self.assertFalse(collective_changes([{}], [])["complete"])

    def test_hidden_collective_stays_in_review(self):
        b = dict(op="rs", group="world", ranks=4, elements=10, dtype="fp32", algorithm="ring",
                 calls=2, event_ms=100, event_ms_without_compute=20, p95_ms=60, max_ms=60)
        a = dict(b, event_ms=130, event_ms_without_compute=0, p95_ms=90, max_ms=90)
        row, = collective_changes([b], [a])["buckets"]
        self.assertTrue(row["review"])
        self.assertEqual(row["delta"]["exposed_ms"], -20)
        self.assertEqual(row["absolute_grew"], ["event_ms", "p95_ms", "max_ms"])
        self.assertEqual(len(collective_changes([b], [dict(a, algorithm="tree")])["buckets"]), 2)
        scan = dict(native_step_trace_time_us=[{"Stage": 200000, "Free": 0, "Computing": 200000,
                    "Communication(Not Overlapped)": 0, "Communication": 130000}],
                    collectives=[a], free_buckets={}, medium_gap_next_launch={}, kernel_families=[])
        work = plan(scan, {})["worklist"]
        self.assertEqual([(item["kind"], item["observed_ms"]) for item in work],
                         [("collective_absolute", 130)])

    def test_failed_mesh_bundle_gets_a_control(self):
        for run in self.b:
            run["mesh_sp"] = 1
            run["max_peak_reserved_bytes"] += 15
            run["samples"][1]["rank_range"][1][1] = .1
        gate = self.gate()
        self.assertEqual(gate["status"], "ACCURACY_FAILED")
        self.assertEqual(gate["contrast"]["check"], "REPLAY_MESH_ONLY")
        self.assertEqual(gate["contrast"]["max_reserved_delta_bytes"], 15)
        for run in self.b:
            run["runtime_env"] = dict(self.a[0]["runtime_env"])
        self.assertEqual(self.gate()["contrast"]["check"], "COMPARE_FIRST_UPDATE")

    def test_round_keeps_unknown_hotspots(self):
        scan = dict(native_step_trace_time_us=[{"Stage": 10000, "Free": 1000, "Computing": 7000,
                    "Communication(Not Overlapped)": 2000, "Communication": 3000}],
                    collectives=[], free_buckets={}, medium_gap_next_launch={},
                    kernel_families=[dict(kernel=k, calls=1, shape_buckets=2,
                                          union_ms_without_communication=t)
                                     for k, t in (("small", .01), ("unseen", 4))])
        after = copy.deepcopy(scan)
        after["native_step_trace_time_us"][0].update(Free=1600, Computing=6400)
        after["kernel_families"].pop()
        changes = compare(scan, after)
        self.assertEqual(changes["grew"], ["free_ms"])
        self.assertEqual(changes["families"][0]["calls_after"], 0)
        with self.assertRaisesRegex(ValueError, "preview"):
            compare(scan, dict(after, scan_coverage={"truncated": True}))
        report = plan(scan, {"status": "ACCURACY_FAILED"})
        self.assertEqual(report["action"], "ROLLBACK_AND_BISECT")
        self.assertEqual(len(report["pending"]), 6)
        self.assertEqual([x["kernel"] for x in report["domains"]["compute"]], ["unseen", "small"])
        self.assertEqual(plan(scan, self.gate())["action"], "RESCAN_RETAINED")
        ledger = dict(self.gate(), remaining=False, rescan_complete=True,
                      decisions={k: "pending" for k in report["domains"]})
        self.assertNotEqual(plan(scan, ledger)["action"], "DONE")
        with self.assertRaises(ValueError):
            plan(scan, dict(ledger, accepted=False))
        scan["native_step_trace_time_us"][0]["Free"] = 1500
        with self.assertRaises(ValueError):
            plan(scan, {})


if __name__ == "__main__":
    unittest.main()

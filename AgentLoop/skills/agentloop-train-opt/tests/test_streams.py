"""Family scheduling regressions with an arbitrary kernel and an uncommon shape."""
from copy import deepcopy
import unittest

from test_training_gate import plan, compare


def scan(concurrent=False):
    streams = (dict(peak=2, concurrent_ms=2, calls_by_stream={"2": 1, "3": 3})
               if concurrent else dict(peak=1, concurrent_ms=0, calls_by_stream={"3": 4}))
    group = dict(calls=4, p50_ms=1, p95_ms=4, backward_context=True,
                 union_ms_without_communication=5 if concurrent else 6)
    shape = dict(kernel="new-op", task_type="MIX_AIV", block_num=32,
                 input_dtypes="FLOAT", input_formats="ND", output_shapes="8",
                 output_dtypes="FLOAT", output_formats="ND")
    rows = [dict(shape, input_shapes=str(n), calls=1) for n in (1, 4, 8, 12)]
    family = dict(kernel="new-op", calls=4, shape_buckets=4, streams=streams,
                  event_ms=8 if concurrent else 7, union_ms=6 if concurrent else 7,
                  union_ms_without_communication=group["union_ms_without_communication"],
                  top_shape_buckets=rows[:3], hosts=dict(statuses={"linked": 4}, groups=[group]))
    times = {"Free": 1000, "Computing": 7000, "Communication(Not Overlapped)": 2000, "Communication": 3000}
    return dict(native_step_trace_time_us=[dict(times, Stage=10000, Step="1", Device_id="0")],
                steps=[{"id":1}], native_window=dict(device=0, rank=0, compute_in_step=True, totals_us=times),
                scan_coverage=dict(truncated=False), collectives=[], free_buckets={},
                medium_gap_next_launch={}, kernel_families=[family], hotspots=rows)


class StreamTest(unittest.TestCase):
    def test_dispatch_needs_serial_linked_backward(self):
        def clues(s):
            return [w for w in plan(s, {})["worklist"] if w["kind"] == "serial_backward"]
        s = scan()
        self.assertEqual(clues(s)[0]["host_group"], 0)
        self.assertFalse(clues(scan(True)))
        f = s["kernel_families"][0]
        f["hosts"]["groups"][0]["backward_context"] = False
        self.assertFalse(clues(s))
        f["hosts"]["groups"][0]["backward_context"] = True
        f["hosts"]["statuses"]["linked"] = 3
        self.assertFalse(clues(s))

    def test_wrong_step_rank_or_csv_cannot_supply_stream_evidence(self):
        s = scan(True)
        s["steps"].append({"id": 2})
        with self.assertRaisesRegex(ValueError, "same single step"):
            compare(scan(), s)
        s = scan(True)
        s["native_step_trace_time_us"][0]["Step"] = "888"
        with self.assertRaisesRegex(ValueError, "same single step"):
            compare(scan(), s)
        s = scan(True)
        s["native_step_trace_time_us"][0].update(Computing=6900, Free=1100)
        with self.assertRaisesRegex(ValueError, "different DB and CSV windows"):
            compare(scan(), s)
        s = scan(True)
        s["native_window"]["rank"] = 8
        with self.assertRaisesRegex(ValueError, "different profile ranks"):
            compare(scan(), s)
        for key, value in [("rank", None), ("compute_in_step", False)]:
            s = scan(True)
            s["native_window"][key] = value
            self.assertFalse(compare(scan(), s)["families"][0]["concurrency"]["overlap_verified"])

    def test_actual_overlap_and_entire_shape_multiset(self):
        def change(s):
            return compare(scan(), s)["families"][0]["concurrency"]
        s = scan(True)
        self.assertTrue(change(s)["overlap_verified"])
        self.assertEqual(change(s)["delta_event_ms"], 1)
        self.assertEqual(change(s)["delta_union_ms"], -1)
        for field, value in [("input_shapes", "16"), ("input_dtypes", "BF16"), ("calls", 2)]:
            other = deepcopy(s)
            other["hotspots"][-1][field] = value
            self.assertFalse(change(other)["overlap_verified"])
        for field, value in [("union_ms", 7), ("calls", 3), ("streams", None)]:
            other = deepcopy(s)
            other["kernel_families"][0][field] = value
            self.assertFalse(change(other)["overlap_verified"])
        other = deepcopy(s)
        other["kernel_families"][0]["hosts"]["statuses"]["linked"] = 3
        self.assertFalse(change(other)["overlap_verified"])
        s["kernel_families"][0]["streams"].update(peak=1, concurrent_ms=0)
        self.assertFalse(change(s)["overlap_verified"])

    def test_separate_busy_exposed_and_backward_queues(self):
        s = scan()
        f = s["kernel_families"][0]
        f.update(union_ms=9, union_ms_without_communication=0)
        for i in range(6):
            s["kernel_families"].append(dict(f, kernel=f"other_{i}", union_ms=20+i,
                                              union_ms_without_communication=8-i, hosts={}))
        s["kernel_families"].append(dict(f, kernel="covered", union_ms=35, hosts={}))
        queue = plan(s, {})
        order = queue["compute_order"]
        def names(key):
            return [queue["domains"]["compute"][i]["kernel"] for i in order[key]]
        self.assertEqual(names("union_ms")[0], "covered")
        self.assertEqual(names("outside_comm_ms")[0], "other_0")
        self.assertEqual(names("backward_ms"), ["new-op"])
        self.assertIn("new-op", names("review"))
        self.assertIn("covered", names("review"))
        self.assertEqual(len(names("review")), len(set(names("review"))))

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plan_round import compare, plan


def scan(exposed, free, allocations):
    row = {"Computing": 75000, "Communication": 50000, "Free": free,
           "Communication(Not Overlapped)": exposed}
    return dict(steps=[dict(id=1)], native_window=dict(device=1, rank=9, totals_us=row,
                                                      compute_in_step=True),
                native_step_trace_time_us=[dict(row, Stage=75000+free+exposed, Device_id=1, Step=1)],
                free_buckets={}, medium_gap_next_launch={}, collectives=[], kernel_families=[],
                host_memory=dict(allocation_or_fill=dict(union_ms=8, free_overlap_ms=free/2000)),
                host_pools=[dict(pool="activation", rank=5, start_step=2, end_step=7,
                                 allocations=allocations, evictions=1, reuses=4, drops=0)])


class HostReviewTest(unittest.TestCase):
    def test_wait_shift_and_rank_specific_deltas(self):
        a, b = scan(18000, 4000, 8), scan(3000, 8000, 4)
        review = compare(a, b)["host_review"]
        self.assertTrue(review["check_wait_shift"])
        self.assertEqual(review["overlap_delta_ms"]["allocation_or_fill"], 2)
        self.assertEqual(review["pool_changes"][0]["delta"]["allocations"], -4)
        self.assertEqual(review["pool_changes"][0]["rank"], 5)
        self.assertNotIn("check_wait_shift", compare(b, a)["host_review"])
        kinds = {x["kind"] for x in plan(b, {})["worklist"]}
        self.assertTrue({"pool_turnover", "allocation_or_fill_free"} <= kinds)
        b["host_pools"][0]["rank"] = 8
        self.assertTrue(all(r["delta"] is None for r in compare(a, b)["host_review"]["pool_changes"]))
        self.assertFalse(compare(a, b, same_optimizer_step=False)["host_review"]["matched_window"])

    def test_missing_and_bad_evidence(self):
        a, b = scan(18000, 4000, 8), scan(3000, 8000, 4)
        b["host_memory"] = None
        self.assertEqual(compare(a, b)["host_review"]["overlap_delta_ms"], {})
        b["host_pools"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan(b, {})
        a["host_pools"][0]["evictions"] = -1
        with self.assertRaisesRegex(ValueError, "counter"):
            plan(a, {})

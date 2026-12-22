import unittest
from unittest.mock import patch

import test_loop
from capacity import ladder, search, validate_probe, REMEDIES
from run_loop import run


class CapacityTest(unittest.TestCase):
    def setUp(self):
        self.sim = test_loop.LoopTest()
        self.sim.setUp()
        self.addCleanup(self.sim.doCleanups)
        self.policy = dict(self.sim.policy, hbm_limit_mib=63488)
        self.mesh = dict(ep=8, sp=8, ple=8)
        self.record = dict(mesh=self.mesh, hbm_max_mib=52800, run_tag="origin")

    def fit(self, target):
        return dict(status="fit", updates=2, ranks=32, hbm_max_mib=60000,
                    local_checks=True, first_update_verified=True, batch_verified=True,
                    evidence="max-rank", parallel_evidence="process groups",
                    batch_evidence="samples", config={"recipe": str(target)},
                    mesh=dict(self.mesh, **target), target=target)

    def test_ceilings_no_fake_peak_and_locked_axes(self):
        plans = ladder(self.record, self.policy)
        self.assertEqual(plans[0]["target"], {"ep": 1,"sp": 1})
        self.assertNotIn("estimated_mib", plans[0])
        self.assertEqual(plans[2]["sequence_live_ceiling_mib_if_other_costs_fixed"], 10688)
        self.assertTrue(all(p["target"]["sp"] == 8 for p in ladder(
            self.record, dict(self.policy, locked_axes={"sp":"fixed by user"}))))

    def test_live_set_predicts_smallest_fit_at_two_different_peaks(self):
        for live, expected in ((5000,4),(2500,2)):
            c = dict(self.record, capacity_model=dict(sequence_live_mib=live, expert_live_mib=0,
                                                      evidence="synthetic allocation trace"))
            r = ladder(c, self.policy)[0]
            self.assertEqual(r["target"], dict(ep=1,sp=expected))
            self.assertLessEqual(r["estimated_mib"], self.policy["hbm_limit_mib"])

    @patch("polling.time.sleep")
    def test_ep8_sp8_starts_capacity_before_data_or_second_control(self, sleep):
        order = []
        def adapter(req):
            order.append(req["action"])
            if req["action"] == "capacity_probe":
                return dict(status="queued", handle=req["id"])
            if req["action"] == "poll":
                target = req["target"]
                self.assertEqual(target["ep"], 1)
                if target["sp"] < 4:
                    checks = dict.fromkeys(REMEDIES, "checked") if req["mode"] == "rescue" else {}
                    return dict(status="oom", rank=6, phase="backward", memory_checks=checks,
                                target=target, evidence="allocator")
                return self.fit(target)
            result = self.sim.adapter(req)
            if req["action"] == "measure":
                result["run"]["mesh"] = self.mesh if not req["config"] else dict(ep=1, sp=4, ple=8)
                result["run"]["hbm_max_mib"] = 52800
            return result
        report = run(self.sim.root, self.policy, 8, adapter)
        self.assertEqual(order[:3], ["measure", "capacity_probe", "poll"])
        self.assertEqual([r["estimate"]["target"]["sp"] for r in report["capacity_probes"]], [1,1,2,2,4])
        self.assertTrue(report["trials"][0]["layout_comparison"]["target_matched"])
        self.assertEqual(report["trials"][0]["target_mesh"], dict(sp=4, ep=1))
        self.assertEqual(report["starts"], 8)
        self.assertFalse(report["retained"])
        self.assertNotIn("propose", order)
        self.assertEqual(run(self.sim.root, self.policy, 8, lambda r: self.fail("duplicate")), report)

    def test_no_pass_for_one_update_wrong_mesh_or_missing_ranks(self):
        target = dict(ep=1, sp=4)
        for change in (dict(updates=1), dict(mesh=self.mesh), dict(ranks=31),
                       dict(first_update_verified=False),dict(batch_verified=False)):
            with self.assertRaises(ValueError):
                validate_probe(dict(self.fit(target), **change), target, self.record, {}, self.policy)

    def test_no_hbm_margin_is_not_a_fit(self):
        row = self.fit(dict(ep=1, sp=1))
        row["hbm_max_mib"] = 65527
        self.assertEqual(validate_probe(row, row["target"], self.record, {}, self.policy), "over_limit")

    def test_capacity_budget_is_reserved(self):
        self.assertEqual(search(None, self.record, {}, self.policy, lambda:False, None, []),
                         "CAPACITY_BUDGET")

    def test_live_tensors_count_storage_once_and_ignore_offloaded_state(self):
        allocations = [dict(storage="act", shape=[16384, 8192], itemsize=2, copies=20, scale="sp"),
                       dict(storage="state", shape=[10**11], itemsize=4, device="cpu")]
        record = dict(self.record, live_sets=[dict(allocations=allocations, hbm_mib=52800,
                                                  evidence="fixture", phase="backward", rank=7)])
        plan = ladder(record, self.policy)[0]
        self.assertEqual(plan["target"], dict(ep=1, sp=4))
        self.assertEqual(plan["estimated_mib"], 52800 + 5120)
        allocations.append(allocations[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ladder(record, self.policy)

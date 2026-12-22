import unittest
from test_training_gate import run
import test_loop
from training_gate import evaluate, check_run
from run_loop import run as optimize


class MFUTest(unittest.TestCase):
    def setUp(self):
        self.sim = test_loop.LoopTest()
        self.sim.setUp()
        self.addCleanup(self.sim.doCleanups)
        self.policy = dict(self.sim.policy, objective="window_mfu", sequence_length=5,
                           padded_global_batch_size=2, peak_tflops_per_rank=1, flops_counter="reference")
        self.controls = [self.meter(run("a%d" % i)) for i in range(3)]
        self.candidates = [self.meter(run("b%d" % i)) for i in range(3)]

    def meter(self, r):
        r.update(sequence_length=5, padded_global_batch_size=2, flops_counter="reference")
        for i, row in enumerate(r["samples"]):
            row["useful_flops"] = [999, 10**12, 2*10**12][i]
        return r

    def test_wrong_gbs_rejected_even_if_consistent_across_repeats(self):
        for r in self.controls:
            r["padded_global_batch_size"] = 1
        with self.assertRaisesRegex(ValueError, "global batch"):
            check_run(self.controls[0], self.policy)

    def test_window_denominator_and_shared_numerator(self):
        def score():
            return evaluate(self.policy, self.controls, self.candidates, {})
        m = score()["window_mfu"]
        self.assertAlmostEqual(m["controls"][0], 3/(.2*32))
        self.assertAlmostEqual(m["pair_relative_gains"][0], .2/.18-1)
        self.candidates[0]["samples"][2]["useful_flops"] += 1
        with self.assertRaisesRegex(ValueError, "different checkpoint"):
            score()

    def adapter(self, req):
        self.assertEqual(req["padded_global_batch_size"], 2)
        if req["action"] == "layout":
            self.assertEqual(req["search"]["objective"], "window_mfu")
        if req["action"] == "residual":
            return dict(profile=req["profile"], findings={
                key: dict(state="blocked", cause="skew", evidence="per-rank timeline",
                          next_test="peer arrival") for key in req["costs"]})
        answer = self.sim.adapter(req)
        if "run" in answer:
            self.meter(answer["run"])
        return answer

    def test_retained_is_not_done(self):
        result = optimize(self.sim.root, self.policy, 10, self.adapter)
        self.assertEqual(result["status"], "NEEDS_NEW_EVIDENCE")
        self.assertIn("residual", result["history"][-1])
        self.assertFalse(result["search_complete"])
        self.assertTrue(result["retained"])

    def test_budget_means_incomplete(self):
        result = optimize(self.sim.root, self.policy, 7, self.adapter)
        self.assertEqual(result["status"], "BUDGET_EXHAUSTED")
        self.assertFalse(result["search_complete"])

    def test_share_uses_totals_excludes_hidden_comm_and_tracks_skew(self):
        from compute_share import assess
        p = dict(self.policy, min_compute_fraction=.9, profile_ranks=[0, 3])
        record = dict(run_tag="x", profiled_optimizer_step=3, completed_steps=3, measurement_end_step=2)
        record["native_steps"] = [
            dict(rank=k, optimizer_step=3, run_tag="x", evidence="trace.csv",
                 step_trace_time_us={"Computing": c, "Communication(Not Overlapped)": e,
                                     "Communication": 95, "Free": f, "Stage": c+e+f})
            for k,c,e,f in [(0,80,15,5),(3,190,4,6)]]
        r = assess(record, p)
        self.assertTrue(r["passed"])
        self.assertAlmostEqual(r["minimum"], .8)
        self.assertAlmostEqual(r["weighted"], .9)
        record["native_steps"].pop()
        with self.assertRaisesRegex(ValueError,"missing profile"):
            assess(record, p)

    def test_faster_misses_share_kept_for_search_only(self):
        p = dict(self.policy, min_compute_fraction=.9, profile_ranks=[0], steps=4, end=3)
        for record in self.controls+self.candidates:
            record.update(completed_steps=4)
            record["samples"].append(dict(record["samples"][-1], step=4))
        for record in (self.controls[0], self.candidates[0]):
            record.update(profiled_optimizer_step=4, native_steps=[
                dict(rank=0, optimizer_step=4, run_tag=record["run_tag"], evidence="trace.csv",
                     step_trace_time_us={"Computing": 8000, "Communication(Not Overlapped)": 500,
                                         "Communication": 6000, "Free": 1500, "Stage": 10000})])
        evidence = dict(runs=[r["run_tag"] for r in self.controls+self.candidates],
                        dispatch_verified=True, local_checks=True, profile_rescan=True, resources_verified=True)
        outcome = evaluate(p, self.controls, self.candidates, evidence)
        self.assertFalse(outcome["accepted"])
        self.assertTrue(outcome["search_gain"])
        self.assertEqual(outcome["status"],"COMPUTE_TARGET_MISSED")

    def test_loop_rescans_under_target_without_publishing(self):
        p = dict(self.policy, min_compute_fraction=.9, profile_ranks=[0], steps=4)
        def adapter(req):
            answer = self.adapter(req)
            if "run" in answer:
                r = answer["run"]
                r["samples"].append(dict(r["samples"][-1],step=4))
                r.update(completed_steps=4)
                if req["capture"]:
                    row = answer["scan"]["native_step_trace_time_us"][0]
                    answer["scan"]["native_window"] = dict(rank=0, device=None, totals_us=row)
                    r.update(profiled_optimizer_step=4, native_steps=[
                        dict(run_tag=r["run_tag"], optimizer_step=4, evidence="profile", rank=0,
                             step_trace_time_us=row)])
            return answer
        result = optimize(self.sim.root, p, 10, adapter)
        self.assertTrue(result["search_best"])
        self.assertFalse(result["retained"])
        self.assertFalse(result["search_complete"])
        self.assertEqual(result["release_blocked"],"COMPUTE_TARGET_MISSED")
        self.assertEqual(result["next_action"],"REDUCE_EXPOSED_AND_FREE")
        self.assertEqual(self.sim.proposals[-1],"DifferentAfter")


class RecoveryTest(unittest.TestCase):
    def test_keep_workload_and_restore_experiment(self):
        from layout import check_recovery
        policy = dict(padded_global_batch_size=24, sequence_length=65536, world_size=24)
        before = dict(sp=2, workspace="serial")
        trial = dict(config=dict(sp=4), reason="revert workspace experiment after OOM")
        check_recovery(trial, before, policy)
        for field in ("gbs", "global_batch_size", "world_size", "max_seq_len"):
            with self.assertRaisesRegex(ValueError, "frozen"):
                check_recovery(dict(trial, config={field: 8}), before, policy)
        trial["config"]["ep"] = 2
        with self.assertRaisesRegex(ValueError, "one independent axis"):
            check_recovery(trial, before, policy)
        check_recovery(dict(trial, coupling_reason="framework ties both group sizes"), before, policy)


class EnvironmentTest(unittest.TestCase):
    def test_reset_explicit_default_after_trial(self):
        from training_gate import check_env, expected_env
        policy = {"runtime_defaults": {"HCCL_BUFFSIZE": {"key": "buf", "default": "300"}}}
        changed = expected_env(policy, {"buf": 512})
        check_env(policy, {"buf": 512}, changed)
        self.assertEqual(expected_env(policy, {}), {"HCCL_BUFFSIZE": "300"})
        for observed in (None, changed, {}):
            with self.assertRaisesRegex(ValueError, "HCCL_BUFFSIZE"):
                check_env(policy, {}, observed)

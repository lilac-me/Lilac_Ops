import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from test_training_gate import run
from training_gate import drift
from continue_search import resume, write, numerical_pair


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        import test_window_mfu
        self.case = test_window_mfu.MFUTest()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.policy = dict(self.case.policy, steps=4, min_compute_fraction=.9,
                           profile_ranks=[0], grad_mode="no_spike")
        self.base = self.record("control", 80, 100)
        for f, v in (("original",self.base["run"]), ("control",self.base["run"]), ("scan",self.base["scan"])):
            write(self.path/f, v)
        write(self.path/"source",dict(original="original",control="control",scan="scan",config={}))

    def record(self, tag, compute, ms):
        obj = self.case.sim.adapter(dict(action="measure", id=tag, config={}, capture=True))
        r = self.case.meter(obj["run"])
        r.update(run_tag=tag, completed_steps=4, profiled_optimizer_step=4,
                 max_rank_window_seconds=2*ms/1000, mean_complete_step_ms=ms)
        r["samples"].append(dict(r["samples"][-1], step=4))
        row = obj["scan"]["native_step_trace_time_us"][0]
        row.update(Computing=compute*1000, Free=2000)
        row["Communication(Not Overlapped)"] = 98000-compute*1000
        obj["scan"]["native_window"] = dict(rank=0, device=None, totals_us=row)
        r["native_steps"]=[dict(run_tag=tag, rank=0, optimizer_step=4, evidence="native",step_trace_time_us=row)]
        return obj

    def test_continuation_reviews_both_source_and_measured_residual(self):
        audit = dict(threshold_ns=100000000, counts=dict(communication=1),
                     events=[dict(id="g", kind="communication", name="hcom_allGather",
                                  op="hcom_allGather", wall_ms=100)])
        write(self.path / "scan", dict(self.base["scan"], long_calls=audit))
        def adapter(q):
            if q["action"] == "long_call_review":
                self.assertEqual(q["review_order"], ["g"])
                return dict(profile=q["profile"], reviews=[dict(ids=["g"], status="candidate",
                            cause="producer", evidence="trace", next_test="align", opportunity="prefetch")])
            if q["action"] == "diagnose":
                self.assertEqual(q["analysis"]["long_call_follow_up"][0]["id"], "g")
                return dict(profile=q["profile"], forecast="earlier", rollback="restore", units=[
                    dict(id="prefetch", changes={"prefetch":True}, long_call_ids=["g"], path="PARTIAL",
                         exposed_ms=10, evidence="trace", local_checks=True)])
            if q["action"] == "measure":
                result = self.record(q["id"], 84, 95)
                result["scan"]["long_calls"] = audit
                return result
            self.assertEqual(q["action"], "verify")
            self.assertEqual(q["analysis"]["long_call_follow_up"][0]["previous_profile"], "control")
            return dict(after=q["after"], loss_reviewed=True, no_spike=True, hits={"prefetch":1}, evidence="ran")
        def go(fn):
            return resume(self.path / "queue", self.policy, 1, fn, self.path / "source")
        result = go(adapter)
        self.assertEqual(result["starts"], 1)
        self.assertEqual(len(result["long_call_reviews"]), 2)
        self.assertEqual(result, go(lambda req: self.fail("duplicate request")))

    def test_gradient_review_is_not_a_percent_rejection(self):
        a,b=run("a"),run("b")
        for idx,(x,y) in enumerate(zip(a["samples"],b["samples"])):
            x["grad_norm"]=3-idx
            y["grad_norm"]=.8*x["grad_norm"]
        p=dict(self.case.sim.policy,grad_mode="no_spike")
        report=drift(a,b,p)["grad_norm"]
        self.assertFalse(report["failed_steps"])
        self.assertEqual(report["annotated_steps"],[1,2,3])
        self.assertFalse(report["review_steps"])
        b["samples"][1]["grad_norm"]=15
        self.assertEqual(drift(a,b,p)["grad_norm"]["review_steps"],[2])
        b["samples"][1]["loss"]=float("nan")
        with self.assertRaises(ValueError):
            drift(a,b,p)

    def test_short_prefix_must_match(self):
        r=self.base["run"]
        short=dict(r, completed_steps=3, samples=r["samples"][:3])
        numerical_pair(r,short,self.policy)
        short["samples"]=[dict(x,lr=1) for x in short["samples"]]
        with self.assertRaisesRegex(ValueError,'unpaired'):
            numerical_pair(r,short,self.policy)

    def test_collect_retry_and_extend_without_resubmission(self):
        starts=[]
        def adapter(q):
            if q["action"]=="diagnose":
                if not q["collected"]:
                    return dict(profile=q["profile"],collect="arrival")
                name='mode'+str(len(q["trials"]))
                return dict(profile=q["profile"],rollback="restore",forecast="less wait",units=[
                    dict(id=name,path="PARTIAL",changes={name:True},exposed_ms=4,
                         evidence="peer",local_checks=True)])
            if q["action"]=="collect":
                return dict(profile=q["profile"],evidence="paired")
            if q["action"]=="verify":
                return dict(after=q["after"],loss_reviewed=True,no_spike=True,
                            hits={k:1 for k in q["units"]},evidence="dispatch")
            self.assertEqual(q["action"],"measure")
            starts.append(q["parent"])
            if len(starts)==1:
                return dict(failure=dict(phase="update",oom=True,evidence="trace"))
            return self.record(q["id"],80+len(starts)*4,100-len(starts))
        def go(n):
            return resume(self.path/'queue',self.policy,n,adapter,self.path/'source')
        first=go(2)
        self.assertEqual(first['trials'][-1]['status'],'COMPUTE_TARGET_MISSED')
        self.assertFalse(first['accepted'])
        result=go(3)
        self.assertEqual(result['next_action'],'CONFIRM_PAIRED_AB')
        self.assertEqual(starts,['control','control',first['best']])
        self.assertFalse(result["search_complete"])
        self.assertEqual(go(3),result)
        self.assertEqual(len(starts),3)

    def test_slower_share_hit_has_its_own_replayable_record(self):
        starts = []
        def adapter(q):
            if q["action"] == "diagnose":
                key = "trial" + str(len(q["trials"]))
                return dict(profile=q["profile"], rollback="control", forecast="less exposure",
                            units=[dict(id=key, changes={key: True}, path="PARTIAL",
                                        exposed_ms=9, evidence="native", local_checks=True)])
            if q["action"] == "measure":
                share, ms = [(88, 80), (94, 104), (92, 93), (90, 87), (95, 79)][len(starts)]
                starts.append(q["id"])
                return self.record(q["id"], share, ms)
            return dict(after=q["after"], loss_reviewed=len(starts) != 5, no_spike=True,
                        evidence="probes", hits={k: 1 for k in q["units"]})

        def go(n):
            return resume(self.path / "dual", self.policy, n, adapter, self.path / "source")
        self.assertIsNone(go(2)["target_candidate"])
        self.assertEqual(go(3)["target_candidate"]["tag"], starts[2])
        result = go(5)
        self.assertEqual(result["best"], starts[0])
        self.assertEqual(result["target_candidate"]["tag"], starts[3])
        self.assertAlmostEqual(result["target_candidate"]["fraction"], .90)
        self.assertEqual(result["target_candidate"]["step_ms"], 87)
        self.assertEqual(result["next_action"], "RESUME_DIAGNOSIS")
        self.assertFalse(result["accepted"])
        self.assertEqual(go(5), result)
        self.assertEqual(len(starts), 5)

    def test_failed_pair_splits_before_new_unit_even_on_restart(self):
        attempts = []

        def adapter(q):
            if q["action"] == "diagnose":
                names = ["x", "y"] if not q["trials"] else ["z", "x", "y"]
                return dict(profile=q["profile"], rollback="restore", forecast="less wait", units=[
                    dict(id=n, changes={n: True}, path="PARTIAL", exposed_ms=10-i,
                         compatible=names, evidence="native", local_checks=True)
                    for i, n in enumerate(names)])
            self.assertEqual(q["action"], "measure")
            attempts.append(q["units"])
            return dict(failure=dict(phase="backward", oom=True, evidence="oom log"))

        for budget in [1, 2]:
            resume(self.path / "queue", self.policy, budget, adapter, self.path / "source")
        self.assertEqual(attempts, [["x", "y"], ["x"]])

    def test_open_loss_review_is_diagnostic_only(self):
        def adapter(q):
            if q["action"] == "diagnose":
                name = "unit" + str(len(q["trials"]))
                return dict(profile=q["profile"], rollback="restore", forecast="less wait", units=[
                    dict(id=name, changes={name: True}, path="PARTIAL", exposed_ms=10,
                         evidence="native", local_checks=True)])
            if q["action"] == "measure":
                b = self.record(q["id"], 92, 94)
                s = b["run"]["samples"][-1]
                s["loss"] += .0002
                s["rank_range"] = [[s["loss"], s["loss"]], *s["rank_range"][1:]]
                self.assertEqual(numerical_pair(self.base["run"], b["run"],
                                                 dict(self.policy, loss=[0, 0]))["loss"]["failed_steps"], [4])
                return b
            self.assertEqual(q["control"]["loss"]["review_steps"], [4])
            self.assertAlmostEqual(q["original"]["loss"]["final_delta"], .0002)
            review = dict(after=q["after"], loss_reviewed=True, no_spike=True,
                          evidence="trace", hits={k: 1 for k in q["units"]})
            if "unit1" in q["units"]:
                review.update(loss_evidence="by-rank", loss_assessment="reviewed warmup, tail and update")
            return review
        result = resume(self.path/"review", dict(self.policy, loss="review"), 2, adapter, self.path/"source")
        self.assertEqual(result["trials"][0]["status"], "LOSS_REVIEW_REQUIRED")
        self.assertEqual(result["status"], "SCREEN_ONLY")
        self.assertFalse(result["accepted"])

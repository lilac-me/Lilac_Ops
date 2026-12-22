import json
import tempfile
import unittest
from pathlib import Path
import test_loop
from plan_round import plan
from run_loop import run
from call_review import track_calls, bind_calls
from candidates import choose
from compute_review import combine


def diagnosis(ids):
    return dict(ids=ids, status="blocked", cause="peer wait, arrival unknown", opportunity="align arrivals",
                evidence="measured windows", next_test="match peers")


class TestLongCallReview(unittest.TestCase):
    def setUp(self):
        self.fixture = test_loop.LoopTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.audit = dict(threshold_ns=100000000, counts=dict(compute=1, communication=1, scheduler=1),
                          primary_union_ms=120, scheduler_union_ms=100, events=[
            dict(id="k", kind="compute", name="UnknownMLP", wall_ms=100),
            dict(id="h", kind="communication", name="collective", wall_ms=120),
            dict(id="s", kind="scheduler", name="task", wall_ms=100)])
        self.reviews = [diagnosis(["k"]), diagnosis(["h", "s"])]

    def adapter(self, req):
        if req["action"] == "long_call_review":
            return dict(profile=req["profile"], reviews=self.reviews)
        result = self.fixture.adapter(req)
        if "scan" in result:
            result["scan"]["long_calls"] = self.audit
        return result

    def test_hidden_kernel_not_in_top_five_and_gate(self):
        scan = self.adapter(dict(action="measure", capture=True, config={}, id="x"))["scan"]
        row, = scan["kernel_families"]
        row["union_ms_without_communication"] = 0
        for i in range(8):
            scan["kernel_families"].append(dict(row, kernel=str(i), union_ms_without_communication=200))
        queue = plan(scan, {})
        self.assertEqual(queue["compute_order"]["review"][0], 8)
        self.assertEqual(queue["pending_long_calls"], ["k", "h", "s"])
        decisions = {k: dict(state="tested", reason="test", evidence="file") for k in queue["domains"]}
        ledger = dict(status="BOUNDED_GAIN", accepted=True, remaining=False,
                      rescan_complete=True, decisions=decisions)
        self.assertEqual(plan(scan, ledger)["action"], "REVIEW_LONG_CALLS")
        ledger["long_call_reviews"] = self.reviews
        self.assertEqual(plan(scan, ledger)["action"], "DONE")
        for invalid in ([diagnosis(["x"])], self.reviews + self.reviews, [dict(diagnosis(["s"]), opportunity=" ")]):
            with self.assertRaises(ValueError):
                plan(scan, dict(ledger, long_call_reviews=invalid))

    def test_capture_requires_review_even_without_budget_for_a_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            self.reviews = [diagnosis(["k"])]
            with self.assertRaisesRegex(ValueError, "incomplete long-call"):
                run(directory, self.fixture.policy, 2, self.adapter)
            self.assertTrue((Path(directory)/"0001-long_call_review.request.json").exists())
            self.assertEqual(len(self.fixture.records), 1)
            self.reviews.append(diagnosis(["h", "s"]))
            result = run(directory, self.fixture.policy, 2, self.adapter)
            self.assertEqual(result["starts"], 2)
            self.assertEqual(len(self.fixture.records), 2)

    def test_resume_keeps_review_without_charging_a_cold_start(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run(directory, self.fixture.policy, 2, self.adapter)
            self.assertEqual(result["starts"], 2)
            self.assertEqual(len(result["long_call_reviews"]), 1)
            resumed = run(directory, self.fixture.policy, 2, lambda req: self.fail("duplicate call"))
            self.assertEqual(result, resumed)

    def test_priority_is_not_the_dtype_or_duration_ranking(self):
        scan = self.adapter(dict(action="measure", capture=True, config={}, id="x"))["scan"]
        self.audit["events"].insert(0, dict(id="ar", kind="communication", name="AllReduce",
                                           op="hcom_allReduce", wall_ms=999, dtype="FP32"))
        self.audit["events"][2].update(op="hcom_allGather", dtype="INT32")
        self.audit["events"][3].update(parent=dict(name="hcom_allReduce__31_2_1"))
        self.audit["counts"]["communication"] += 1
        scan["collectives"] = [
            dict(group="g", ranks=8, op=op, event_ms_without_compute=t, event_ms=t)
            for op, t in (("ALL_REDUCE", 900), ("hcom_reduceScatter", 2), ("hcom_allGather", 1))]
        queue = plan(scan, {})
        self.assertEqual(queue["pending_long_calls"], ["k", "h", "ar", "s"])
        self.assertEqual(queue["communication_order"]["event_ms"], [0, 1, 2])
        items = queue["worklist"]
        self.assertEqual([x["event_id"] for x in items if x["kind"] == "long_call"],
                         queue["pending_long_calls"])
        self.assertEqual([x["source"] for x in items[-2:]], ["communication[0]"] * 2)
        ledger = dict(long_call_reviews=self.reviews + [diagnosis(["ar"])])
        queue = plan(scan, ledger)
        self.assertFalse(queue["pending_long_calls"])
        self.assertEqual([r["priority"] for r in queue["long_call_follow_up"]],
                         ["primary", "primary", "later", "later"])

    def test_candidate_cannot_be_lost_during_a_system_proposal(self):
        rows = track_calls({}, self.audit, [dict(self.reviews[0], status="candidate"),
                                            self.reviews[1]], "a")["follow_up"]
        with self.assertRaisesRegex(ValueError, "unassigned primary"):
            bind_calls(dict(exhausted=True), [], rows)
        bind_calls(dict(deferred_long_calls=[dict(ids=["k"], reason="blocked", evidence="trace")]),
                   [], rows)
        ar = dict(test_loop.unit("small_sync", 900, ["kernel"]), path="CRITICAL", long_call_ids=["ar"])
        kernel = dict(test_loop.unit("kernel", 3, ["small_sync"]), long_call_ids=["k"])
        bind_calls(dict(units=[ar]), [kernel], rows + [dict(id="ar", priority="later")])
        self.assertEqual(choose([ar, kernel], {}, [])["units"], ["kernel"])
        self.assertEqual(choose([ar], {}, [])["units"], ["small_sync"])
        selected, ids = combine(dict(config={"small_sync": True}, op="AllReduce", local_checks=True),
                                dict(units=[kernel]), {}, [])
        self.assertEqual(ids, ["kernel"])
        self.assertEqual(selected["config"], {"kernel": True})

    def test_dip_below_threshold_is_not_a_resolution(self):
        a = track_calls({}, self.audit, self.reviews, "a")
        b = track_calls(a, dict(events=[]), [], "b")
        self.assertEqual([r["id"] for r in b["watch"]], ["k", "h"])
        self.assertFalse(b["follow_up"])
        self.audit["events"][1].update(dtype="INT32")
        c = track_calls(b, self.audit, self.reviews, "c")
        self.assertEqual(c["follow_up"][0]["previous_profile"], "a")
        self.assertNotIn("previous_profile", c["follow_up"][1])
        self.assertEqual(c["watch"][0]["status"], "not_observed")

    def test_unstable_control_keeps_residuals_before_any_proposal(self):
        def adapter(req):
            result = self.adapter(req)
            if req["action"] == "measure" and not req["capture"]:
                result["run"]["samples"][1]["rank_range"][1][1] = .1
            return result
        result = run(self.fixture.root, self.fixture.policy, 4, adapter)
        self.assertEqual(result["status"], "BASELINE_UNSTABLE")
        self.assertEqual(result["history"][:3], ["0000-measure", "0001-long_call_review", "0002-measure"])
        review, = result["long_call_reviews"].values()
        self.assertEqual(review["follow_up"][0]["next_test"], "match peers")
        self.assertEqual(result["trials"], [])

    def test_proposal_retry_and_follow_up_on_retained_parent(self):
        self.reviews[0]["status"] = "candidate"
        def adapter(req):
            if req["action"] == "verify":
                self.assertEqual(req["queue"]["long_call_follow_up"][0]["previous_profile"], req["before"])
                return dict(dispatch_verified=True, profile_rescan=True)
            result = self.adapter(req)
            if req["action"] == "measure" and req["capture"]:
                result["scan"]["kernel_families"][0]["kernel"] = "UnknownMLP"
            if req["action"] == "propose":
                self.assertEqual(req["queue"]["long_call_follow_up"][0]["id"], "k")
                if result.get("exhausted"):
                    result["deferred_long_calls"] = [dict(ids=["k"], reason="still present", evidence="rescan")]
                elif retry:
                    result["units"][0]["long_call_ids"] = ["k"]
            return result
        retry = False
        with self.assertRaisesRegex(ValueError, "unassigned primary"):
            run(self.fixture.root, self.fixture.policy, 8, adapter)
        retry = True
        result = run(self.fixture.root, self.fixture.policy, 8, adapter)
        self.assertEqual(result["status"], "NEEDS_NEW_EVIDENCE")
        self.assertEqual(result["starts"], len(self.fixture.records))
        first, rejected, accepted = result["long_call_reviews"].values()
        self.assertEqual(accepted["follow_up"][0]["previous_profile"], first["follow_up"][0]["profile"])
        self.assertNotEqual(accepted["follow_up"][0]["previous_profile"], rejected["follow_up"][0]["profile"])
        self.assertEqual(result, run(self.fixture.root, self.fixture.policy, 8,
                                     lambda req: self.fail("duplicate request")))

    def test_v1_lock_keeps_old_request_schema(self):
        root = self.fixture.root
        (root / "policy.json").write_text(json.dumps(dict(policy=self.fixture.policy, budget=2,
                                                         layout_protocol=3, long_call_protocol=1)))
        result = run(root, self.fixture.policy, 2, self.adapter)
        req = json.loads((root / "0001-long_call_review.request.json").read_text())
        self.assertNotIn("review_order", req)
        self.assertEqual(result, run(root, self.fixture.policy, 2, lambda req: self.fail("duplicate")))

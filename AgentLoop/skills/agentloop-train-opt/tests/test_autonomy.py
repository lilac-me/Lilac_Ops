from unittest.mock import patch
import unittest

import test_loop
from layout import smaller_meshes, resolve_probes
from run_loop import run
from polling import await_result
from run_loop import write


class AutonomyTest(unittest.TestCase):
    def resume_v2(self, budget):
        # Exercise persisted searches created before automatic capacity probes.
        write(self.root / "policy.json", dict(policy=self.sim.policy, budget=budget, layout_protocol=2))

    def setUp(self):
        self.sim = test_loop.LoopTest()
        self.sim.setUp()
        self.addCleanup(self.sim.doCleanups)
        self.root = self.sim.root

    def test_oversharded_start_requires_ep_sp_and_simple_combination(self):
        r = dict(run_tag="original", mesh=dict(ep=8, sp=8, ple=8, fsdp=32))
        todo = smaller_meshes(r, [], 32)
        self.assertEqual(todo[:4], [{"ep": 4}, {"sp": 4}, {"ep": 1}, {"ep": 1, "sp": 4}])
        for t in ({"ep": 1}, {"sp": 1}, {"ep": 1, "sp": 4}, {"ep": 1, "sp": 1}):
            self.assertIn(t, todo)
        self.assertFalse(any("ple" in t or "fsdp" in t for t in todo))
        self.assertEqual(smaller_meshes(dict(mesh_sp=4, run_tag="other"), [], 32),
                         [{"sp": 2}, {"sp": 1}])
        self.assertEqual(smaller_meshes(dict(mesh_sp=1, run_tag="small"), [], 32), [])

    def test_ready_does_not_let_data_only_queue_pass(self):
        self.resume_v2(8)
        steps = []
        def adapter(req):
            result = self.sim.adapter(req)
            if req["action"] == "measure":
                result["run"]["mesh"] = dict(ep=8, sp=8)
            if req["action"] == "layout":
                steps.append(req["mode"])
                result.pop("exclusions")
            return result
        result = run(self.root, self.sim.policy, 8, adapter)
        self.assertEqual(steps, ["review", "simplify"])
        self.assertEqual(result["status"], "LAYOUT_BLOCKED")
        self.assertIn(dict(ep=1, sp=4), result["unresolved_meshes"])
        self.assertFalse(self.sim.proposals)
        self.assertEqual(len(self.sim.records), 2)
        def fixed(req):
            if req["action"] == "layout":
                self.assertEqual(req["mode"], "simplify")
                self.assertTrue(req["simpler_meshes"])
            self.assertNotEqual(req["action"], "measure")
            answer = self.sim.adapter(req)
            if req["action"] == "propose":
                answer["exhausted"] = True
            return answer
        repaired = run(self.root, self.sim.policy, 8, fixed)
        self.assertEqual(repaired["starts"], 2)
        self.assertIn("compute", " ".join(repaired["history"]))

    def test_capacity_needs_memory_alternatives(self):
        t = dict(sp=1)
        row = dict(target=t, cause="capacity", reason="peak", evidence="profile")
        with self.assertRaisesRegex(ValueError, "alternatives"):
            resolve_probes(dict(status="ready", exclusions=[row]), [t])
        row.update(offload="host full", chunking="minimum", recompute="all", prefetch="disabled")
        self.assertEqual(resolve_probes(dict(status="ready", exclusions=[row]), [t])["status"], "ready")

    @patch("polling.time.sleep")
    def test_one_invocation_polls_and_submits_smaller_mesh_after_oom(self, sleep):
        self.resume_v2(4)
        launched = []
        def adapter(req):
            if req["action"] == "measure":
                launched.append(req["config"])
                return dict(status="queued", handle=req["id"], poll_after_s=1)
            if req["action"] == "poll":
                self.assertEqual(req["id"], req["handle"])
                if req["config"] == {"ep": 4}:
                    return dict(oom=dict(rank=7, phase="backward", evidence="fixture"))
                result = self.sim.adapter(dict(req, action="measure"))
                result["run"]["mesh"] = dict(dict(ep=8, sp=8, ple=8), **req["config"])
                return result
            if req["action"] == "layout":
                answer = self.sim.adapter(req)
                answer.pop("exclusions")
                if req["mode"] == "simplify" and req["remaining"]:
                    t = req["simpler_meshes"][0]
                    answer["probes"] = [dict(
                        target=t, config=t, local_checks=True, memory_evidence="capacity",
                        parallel_evidence="group", batch_evidence="fixed batch", reason="less exposure",
                        comparison=dict(kind="single_axis", axis=next(iter(t)), baseline="original",
                                        offload="enabled", chunking="enabled", hypothesis="less traffic"))]
                return answer
            return self.sim.adapter(req)
        result = run(self.root, self.sim.policy, 4, adapter)
        self.assertEqual(launched, [{}, {}, {"ep": 4}, {"sp": 4}])
        self.assertEqual(result["trials"][0]["status"], "MEMORY_FAILED")
        self.assertTrue(result["trials"][1]["layout_comparison"]["target_matched"])
        self.assertEqual(sleep.call_count, 4)
        self.assertEqual(run(self.root, self.sim.policy, 4, adapter), result)
        self.assertEqual(len(launched), 4)

    @patch("polling.time.sleep")
    def test_resume_polls_same_handle_without_new_submission(self, sleep):
        req = dict(id="0000-measure", action="measure")
        path = self.root / "pending.json"
        def launch(r):
            self.assertEqual(r, req)
            return dict(status="running", handle="existing")
        sleep.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            await_result(launch, req, path, write)
        sleep.side_effect = None
        def reconcile(r):
            self.assertEqual((r["action"], r["handle"]), ("poll", "existing"))
            return dict(run="completed")
        self.assertEqual(await_result(reconcile, req, path, write), dict(run="completed"))

    def test_joint_lower_mesh_reachable_even_without_winning_intermediate(self):
        self.resume_v2(3)
        def adapter(req):
            if req["action"] == "measure":
                self.assertEqual(req["window"]["steps"], self.sim.policy["steps"])
                r = self.sim.adapter(req)
                r["run"]["mesh"] = dict(ep=1, sp=4, ple=8) if req["config"] else dict(ep=8, sp=8, ple=8)
                return r
            result = self.sim.adapter(req)
            if req["action"] == "layout" and req["remaining"]:
                result.pop("exclusions")
                if req["mode"] == "review":
                    result.update(status="trial", config={"fsdp": 16}, local_checks=True)
                else:
                    self.assertEqual(req["deferred_trial"]["config"], {"fsdp":16})
                    result.update(status="trial", target={"ep":1, "sp":4}, local_checks=True,
                                  batch_evidence="fixed global batch, adjusted accumulation",
                                  config={"mesh_recipe":"simple"}, comparison={"kind":"combined"})
            return result
        result = run(self.root, self.sim.policy, 3, adapter)
        self.assertEqual(self.sim.records, [{}, {}, {"mesh_recipe":"simple"}])
        self.assertTrue(result["trials"][0]["layout_comparison"]["target_matched"])

    def test_requested_mesh_must_actually_run(self):
        self.resume_v2(3)
        def adapter(req):
            result = self.sim.adapter(req)
            if req["action"] == "measure":
                result["run"]["mesh"] = dict(sp=8, ep=8)
            if req["action"] == "layout" and req["remaining"]:
                result.update(status="trial", target={"ep": 1, "sp": 4}, local_checks=True,
                              config={"preset":"ignored"}, comparison={"kind":"combined"},
                              batch_evidence="test")
            return result
        result = run(self.root, self.sim.policy, 3, adapter)
        self.assertEqual(result["trials"][0]["status"], "NOT_VERIFIED")
        self.assertFalse(result["retained"])

    @patch("polling.time.sleep")
    def test_poll_refuses_a_different_job(self, sleep):
        req = dict(id="0000-measure", action="measure")
        states = iter([dict(status="running", handle="job1"), dict(status="running", handle="job2")])
        with self.assertRaisesRegex(ValueError, "different job"):
            await_result(lambda r: next(states), req, self.root / "state.json", write)

    def test_no_implicit_batch_change(self):
        def adapter(req):
            result = self.sim.adapter(req)
            if req["action"] == "measure":
                result["run"].update(sequence_length=5, padded_global_batch_size=2)
            if req["action"] == "layout":
                result.update(status="trial", target={"tp": 1}, local_checks=True,
                              config={"tp": 1, "gbs": 8}, comparison={"kind":"combined"},
                              batch_evidence="claimed")
            return result
        with self.assertRaisesRegex(ValueError, "frozen gbs"):
            run(self.root, dict(self.sim.policy, sequence_length=5, padded_global_batch_size=2), 4, adapter)

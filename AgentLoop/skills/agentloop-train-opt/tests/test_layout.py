import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from layout import comparison, actual_comparison


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.spec = dict(kind="single_axis", axis="ep", derived_axes=["ep_fsdp"],
                         baseline="simple", offload="states", chunking="chunks", hypothesis="less AG")
        self.before = dict(mesh=dict(ep=1, ep_fsdp=32, sp=1))
        self.after = dict(mesh=dict(ep=8, ep_fsdp=4, sp=1))

    def test_declared_consequence_of_ep(self):
        s = comparison(dict(comparison=self.spec, config=dict(ep_size=8)), dict(ep_size=1))
        self.assertEqual(s["override"], "ep_size")
        result = actual_comparison(s, self.before, self.after)
        self.assertTrue(result["axis_observed"])
        self.assertEqual(result["extra_axes"], [])
        self.assertEqual(result["missing_axes"], [])
        self.after["mesh"]["sp"] = 2
        self.assertEqual(actual_comparison(s, self.before, self.after)["extra_axes"], ["sp"])

    def test_missing_or_unchanged_runtime_axis(self):
        for before in (self.after, dict(mesh_sp=1), dict(mesh={"ep": None})):
            self.assertFalse(actual_comparison(self.spec, before, self.after)["axis_observed"])
        del self.after["mesh"]["ep_fsdp"]
        self.assertEqual(actual_comparison(self.spec, self.before, self.after)["missing_axes"], ["ep_fsdp"])

    def test_invalid_contrasts(self):
        for override in (dict(offload=" "), dict(chunking=None), dict(derived_axes="ep_fsdp"),
                         dict(derived_axes=["ep"]), dict(kind="guess")):
            with self.subTest(override=override), self.assertRaises(ValueError):
                comparison(dict(comparison=dict(self.spec, **override), config={"ep": 8}), {})
        with self.assertRaises(ValueError):
            comparison(dict(comparison=self.spec, config={"ep": 8, "sp": 2}), {})
        combo = dict(kind="combined")
        self.assertEqual(comparison(dict(comparison=combo, config={"ep": 8, "sp": 2}), {}), combo)

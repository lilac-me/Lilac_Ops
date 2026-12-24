import sys
import unittest
from unittest.mock import patch
from pathlib import Path

# The profile collector also ships a module named _common. Keep this import local.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]), patch.dict(sys.modules):
    sys.modules.pop("_common", None)
    from _common import select_devices


class DeviceVisibilityTests(unittest.TestCase):
    def test_unknown_product_does_not_double_visible_devices(self):
        info = {'devices': [0, 1], 'free': [0, 1], 'busy': {}}
        devices, error = select_devices(info, requested_devices='0,1,2,3', tp=4)
        self.assertIsNone(devices)
        self.assertIn('[2, 3]', error)

    def test_known_product_does_not_override_container_allocation(self):
        info = {'devices': [0, 1], 'free': [0, 1], 'busy': {}}
        devices, error = select_devices(info, requested_devices='7', tp=1, machine_type='A5')
        self.assertIsNone(devices)
        self.assertIn('observed devices=[0, 1]', error)

    def test_observed_logical_ids_support_two_die_boards(self):
        info = {'devices': [0, 1], 'vllm_devices': [0, 1, 2, 3],
                'free': [0, 1, 2, 3], 'busy': {}}
        devices, error = select_devices(info, requested_devices='2,3', tp=2, machine_type='A3')
        self.assertEqual(devices, '2,3')
        self.assertIsNone(error)

    def test_failed_probe_does_not_offer_phantom_devices(self):
        devices, error = select_devices({}, requested_devices='0', tp=1)
        self.assertIsNone(devices)
        self.assertIn('observed devices=[]', error)

    def test_busy_devices_still_rejected(self):
        info = {'devices': [0, 1], 'free': [0], 'busy': {'1': [{'pid': 123}]}}
        devices, error = select_devices(info, requested_devices='1', tp=1)
        self.assertIsNone(devices)
        self.assertIn('busy', error)


if __name__ == '__main__':
    unittest.main()

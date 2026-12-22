import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[1] / "controller" / "bluestacks_controller.py"
SPEC = importlib.util.spec_from_file_location("patched_bluestacks_controller", MODULE_PATH)
controller_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(controller_module)


class ControllerTests(unittest.TestCase):
    def test_default_is_dry_run_and_sends_no_adb_command(self):
        controller = controller_module.BlueStacksController()
        with patch.object(controller_module.subprocess, "run") as run_mock:
            controller.tap_sequence([(280, 1410), (500, 900)])
        run_mock.assert_not_called()

    def test_two_taps_use_one_adb_shell_process(self):
        controller = controller_module.BlueStacksController(dry_run=False)
        with patch.object(controller_module.subprocess, "run") as run_mock:
            controller.tap_sequence([(280, 1410), (500, 900)], interval=0.15)
        run_mock.assert_called_once()
        command = run_mock.call_args.args[0]
        self.assertEqual(command[:4], [controller_module.ADB, "-s", controller_module.DEVICE, "shell"])
        self.assertIn("input tap 280 1410", command[4])
        self.assertIn("sleep 0.15", command[4])
        self.assertIn("input tap 500 900", command[4])

    def test_out_of_bounds_tap_is_rejected_before_adb(self):
        controller = controller_module.BlueStacksController(dry_run=False)
        with patch.object(controller_module.subprocess, "run") as run_mock:
            with self.assertRaises(ValueError):
                controller.tap(900, 1600)
        run_mock.assert_not_called()

    def test_invalid_gap_is_rejected(self):
        controller = controller_module.BlueStacksController(dry_run=False)
        with self.assertRaises(ValueError):
            controller.tap_sequence([(10, 10), (20, 20)], interval=5)


if __name__ == "__main__":
    unittest.main()

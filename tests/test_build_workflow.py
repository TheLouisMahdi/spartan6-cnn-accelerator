"""Validate 50 MHz routing claims and programming inputs without opening hardware."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import windows_fpga


class BuildWorkflowTests(unittest.TestCase):
    def test_timing_requires_a_met_20_ns_board_constraint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for target, actual, errors, passed in (
                (20, 19.421, 0, True), (25, 19.421, 0, False),
                (20, 20.1, 0, False), (20, 19.421, 1, False),
            ):
                with self.subTest(target=target, actual=actual, errors=errors):
                    (root/"stream_top.twr").write_text(
                        f'Timing constraint: TS_board_clock = PERIOD TIMEGRP "board_clock" {target} ns HIGH 50%\n'
                        f'{errors} timing errors detected.\n Minimum period is {actual}ns.\nAll constraints were met.\n')
                    self.assertEqual(windows_fpga.utilization(root, "stream_top")["timing_met"], passed)

    def test_modified_programming_artifact_is_rejected_before_xsdb(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            files = ("eye_top.bit", "eye_top.svf", "program.tcl", "play_ise_svf.tcl", "board_pins.ucf", "owner_build.tcl")
            for name in files:
                (root/name).write_bytes(b"original")
            recorded = dict.fromkeys(files, hashlib.sha256(b"original").hexdigest())
            (root/"build.json").write_text(json.dumps(dict(status="PASS", timing_met=True, lanes=8, sha256=recorded)))
            (root/"eye_top.bit").write_bytes(b"changed")
            with patch.object(windows_fpga, "invoke") as tool:
                with self.assertRaisesRegex(ValueError, "Build artifact changed: eye_top.bit"):
                    windows_fpga.program(SimpleNamespace(output=root, xsdb=None))
                tool.assert_not_called()


if __name__ == "__main__":
    unittest.main()

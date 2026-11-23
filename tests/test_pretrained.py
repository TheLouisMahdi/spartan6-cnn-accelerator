"""Pretrained deployment contracts; no network download, camera or fitting."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "PC"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prepare_inputs
from pretrained_eye import PretrainedEye, read_model, input_pixels, prepare, DIRECTORY, canonical_logits, fixed_layers, network, OUTPUT_CONTRACT


class PretrainedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = PretrainedEye()

    def test_rejects_changed_official_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "model.onnx").write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_model(temporary)

    def test_setup_repairs_verified_runtime_assets_and_preserves_personal_deployment(self):
        project = Path(__file__).resolve().parents[1]
        manifest = Path("open-closed-eye-0001/deployment.json")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for relative in (Path("assets") / manifest, Path("licenses/Apache-2.0-OpenVINO.txt"),
                             Path("tests/fixtures/inputs.hex"), Path("tests/fixtures/hashes.json")):
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_bytes((project / relative).read_bytes())
            current = root / "RESULTS/models" / manifest
            current.parent.mkdir(parents=True)
            current.write_text(json.dumps({"rtl_files_sha256": {"retired.hex": "stale"}}))
            private = root / "RESULTS/personal/deployment.json"
            private.parent.mkdir(parents=True)
            private.write_bytes(b"existing deployment")
            model = current.with_name("model.onnx")
            replay = root / "RESULTS/fixtures/replay.npz"
            model.write_bytes(b"bad model")
            replay.parent.mkdir(parents=True)
            replay.write_bytes(b"bad replay")
            with patch.object(prepare_inputs, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    prepare_inputs.prepare(offline=True, cache=private)
                self.assertEqual(model.read_bytes(), b"bad model")
                trusted = project / "RESULTS/models/open-closed-eye-0001/model.onnx"
                prepare_inputs.prepare(offline=True, cache=trusted)
                self.assertEqual(model.read_bytes(), trusted.read_bytes())
                self.assertEqual(replay.read_bytes(), (project / "RESULTS/fixtures/replay.npz").read_bytes())
                with patch.object(prepare_inputs, "publish", wraps=prepare_inputs.publish) as publish:
                    prepare_inputs.prepare(offline=True)
                    self.assertNotIn(model, [call.args[0] for call in publish.call_args_list])
                    self.assertNotIn(replay, [call.args[0] for call in publish.call_args_list])
            self.assertEqual(current.read_bytes(), (root / "assets" / manifest).read_bytes())
            self.assertEqual(private.read_bytes(), b"existing deployment")
            self.assertFalse((root / "tests/fixtures/replay.npz").exists())

    def test_explicit_prepare_repairs_corruption_only_after_checksum_passes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "FPGA/generated").mkdir(parents=True)
            directory = root / "models"
            directory.mkdir()
            (directory / "model.onnx").write_bytes(b"corrupt cache")
            (directory / "LICENSE").write_bytes((DIRECTORY / "LICENSE").read_bytes())
            with patch("pretrained_eye.ROOT",root), patch("pretrained_eye.urllib.request.urlopen",return_value=io.BytesIO(b"bad download")):
                with self.assertRaisesRegex(ValueError,"SHA384"):
                    prepare(directory)
            self.assertEqual((directory / "model.onnx").read_bytes(),b"corrupt cache")
            raw = read_model()
            with patch("pretrained_eye.ROOT",root), patch("pretrained_eye.urllib.request.urlopen",return_value=io.BytesIO(raw)):
                prepare(directory)
            self.assertEqual(read_model(directory),raw)

    def test_color_order_and_normalization_contract(self):
        roi = np.full((32,32,3), [0,127,255], np.uint8)
        pixels = input_pixels(roi)
        self.assertEqual(pixels[:,0,0].tolist(), [0,127,255])
        for invalid in (np.zeros((16,32),np.uint8), np.zeros((32,32,3),np.float32)):
            with self.assertRaises(ValueError):
                input_pixels(invalid)

    def test_parallel_cpu_nets_match_and_keep_fractional_scores(self):
        roi = np.full((32,32,3),127,np.uint8)
        expected = self.model.predict(roi)
        self.assertTrue(np.any(expected != expected.astype(np.int32)))
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(self.model.predict, roi) for _ in range(4)]
            for future in futures:
                np.testing.assert_array_equal(future.result(), expected)
    def test_fixed_conversion_tracks_original_decision(self):
        for value in (0,127,255):
            roi = np.full((32,32,3),value,np.uint8)
            floating = self.model.predict(roi)
            fixed = self.model.predict(roi,fixed=True)
            self.assertEqual(np.argmax(floating),np.argmax(fixed))
            np.testing.assert_allclose(fixed/16384,floating,atol=.004,rtol=0)

    def test_native_channels_are_canonicalized_only_at_the_host_boundary(self):
        self.assertEqual(OUTPUT_CONTRACT["native_classes"],["CLOSED","OPEN"])
        self.assertEqual(OUTPUT_CONTRACT["classes"],["OPEN","CLOSED"])
        for dtype in (np.float32,np.int32):
            np.testing.assert_array_equal(canonical_logits(np.array([10,-3],dtype)),[-3,10])
        roi = np.arange(3072,dtype=np.uint8).reshape(32,32,3)
        pixels = input_pixels(roi)
        native_fixed = fixed_layers(pixels,self.model.params,self.model.shifts)[-1]
        np.testing.assert_array_equal(self.model.predict(roi,fixed=True),native_fixed[[1,0]])
        raw = network(self.model.raw)
        raw.setInput(((pixels.astype(np.float32)-127)/255)[None])
        native_probability = raw.forward().reshape(2)
        self.assertEqual(int(self.model.predict(roi).argmax()),1-int(native_probability.argmax()))

if __name__ == "__main__":
    unittest.main()

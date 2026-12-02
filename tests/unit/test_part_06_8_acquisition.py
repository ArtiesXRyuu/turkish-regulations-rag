import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/acquire_part_06_7_models.py"
_SPEC = importlib.util.spec_from_file_location("part_06_8_acquisition", _SCRIPT)
acquisition = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(acquisition)


class ModelAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.raw = {"config.json": b"{}", "model.safetensors": b"synthetic bytes only"}
        self.model = {
            "id": "example/synthetic-test", "license": "MIT", "revision": "a" * 40,
            "files": {name: (len(raw), hashlib.sha256(raw).hexdigest()) for name, raw in self.raw.items()},
        }
        self.mapping = patch.object(acquisition, "MODELS", {"test": self.model})
        self.mapping.start()
        self.addCleanup(self.mapping.stop)

    def acquire(self, root):
        def copy(url, target, size, digest, transfer):
            target.write_bytes(self.raw[url.rsplit("/", 1)[1]])
            transfer.received(size)

        with patch.object(acquisition, "_download", side_effect=copy):
            return acquisition.acquire(root, ["test"])[0]

    def test_atomic_publication_and_verified_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = self.acquire(root)
            self.assertFalse(record["reused"])
            self.assertEqual(record["transfer_bytes"], sum(map(len, self.raw.values())))
            with patch.object(acquisition, "_download", side_effect=AssertionError("Unexpected download")):
                self.assertTrue(acquisition.acquire(root, ["test"])[0]["reused"])
            snapshot = root / (record["descriptor_sha256"] + "-snapshot")
            (snapshot / "model.safetensors").write_bytes(b"x" * len(self.raw["model.safetensors"]))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.acquire(root)

    def test_corrupt_or_incomplete_snapshot_and_descriptor_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = self.acquire(root)
            snapshot = root / (record["descriptor_sha256"] + "-snapshot")
            path = snapshot / "config.json"
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.acquire(root)
            path.write_bytes(b"longer")
            with self.assertRaisesRegex(ValueError, "size"):
                self.acquire(root)
            path.write_bytes(b"{}")
            self.model["revision"] = "b" * 40
            with self.assertRaisesRegex(ValueError, "descriptor"):
                self.acquire(root)

    def test_incomplete_download_has_no_snapshot_or_descriptor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def interrupt(url, target, size, digest, transfer):
                target.write_bytes(b"partial")
                raise OSError("interrupted")

            with patch.object(acquisition, "_download", side_effect=interrupt):
                with self.assertRaises(OSError):
                    acquisition.acquire(root, ["test"])
            self.assertEqual(list(root.iterdir()), [])

    def test_rejects_unsafe_format_paths_and_redirects(self):
        self.model["files"]["pytorch_model.bin"] = (1, "0" * 64)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "inventory"):
                self.acquire(Path(directory))
        for url in ("http://huggingface.co/file", "https://elsewhere.invalid/file",
                    "https://huggingface.co.evil.invalid/file", "https://someone@huggingface.co/file",
                    "https://huggingface.co:444/file"):
            with self.subTest(url=url):
                with self.assertRaisesRegex(ValueError, "redirect"):
                    acquisition._official(url)
        self.assertEqual(acquisition._official("https://us.aws.cdn.hf.co/artifact"), "us.aws.cdn.hf.co")

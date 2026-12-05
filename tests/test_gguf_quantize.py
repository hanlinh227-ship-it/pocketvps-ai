import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

from tools.gguf_quantize import resolve_executable, sha256_file


class GgufQuantizeTests(unittest.TestCase):
    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.gguf"
            path.write_bytes(b"GGUF-test-payload")
            expected = hashlib.sha256(b"GGUF-test-payload").hexdigest()
            self.assertEqual(sha256_file(path), expected)

    def test_resolve_python_executable(self):
        resolved = resolve_executable(sys.executable)
        self.assertTrue(Path(resolved).is_file())


if __name__ == "__main__":
    unittest.main()

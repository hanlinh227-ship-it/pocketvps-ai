import unittest

from tools.coverage_audit import audit


class CoverageAuditTests(unittest.TestCase):
    def setUp(self):
        self.source = {
            "tensors": [
                {"name": "model.embed", "shape": [4, 8]},
                {"name": "model.expert.0.up", "shape": [8, 16], "expert_id": 0},
                {"name": "model.expert.1.up", "shape": [8, 16], "expert_id": 1},
            ]
        }
        self.encoded = {
            "tensors": [
                {
                    "source_name": "model.embed",
                    "logical_shape": [4, 8],
                    "represented_elements": 32,
                    "storage_tensors": ["packed.embed"],
                    "encoding": "Q4",
                },
                {
                    "source_name": "model.expert.0.up",
                    "logical_shape": [8, 16],
                    "represented_elements": 128,
                    "storage_tensors": ["packed.expert0.up"],
                    "encoding": "Q4",
                    "expert_id": 0,
                },
                {
                    "source_name": "model.expert.1.up",
                    "logical_shape": [8, 16],
                    "represented_elements": 128,
                    "storage_tensors": ["packed.expert1.up"],
                    "encoding": "Q4",
                    "expert_id": 1,
                },
            ]
        }

    def test_complete_coverage_passes(self):
        result = audit(self.source, self.encoded)
        self.assertTrue(result["passed"])
        self.assertEqual(result["tensor_coverage"], 1.0)
        self.assertEqual(result["element_coverage"], 1.0)

    def test_missing_expert_fails(self):
        self.encoded["tensors"].pop()
        result = audit(self.source, self.encoded)
        self.assertFalse(result["passed"])
        self.assertIn("model.expert.1.up", result["missing_source_tensors"])

    def test_shape_mismatch_fails(self):
        self.encoded["tensors"][0]["logical_shape"] = [8, 4]
        result = audit(self.source, self.encoded)
        self.assertFalse(result["passed"])
        self.assertIn("model.embed", result["logical_shape_mismatches"])


if __name__ == "__main__":
    unittest.main()

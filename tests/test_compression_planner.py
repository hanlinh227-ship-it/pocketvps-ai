import unittest

from tools.compression_planner import (
    allocate_bits,
    estimate_memory,
    kv_cache_bytes,
    quantized_weight_bytes,
)


class CompressionPlannerTests(unittest.TestCase):
    def test_weight_bytes_include_group_scales(self):
        actual = quantized_weight_bytes(1024, 4, group_size=128, scale_bytes=2)
        self.assertEqual(actual, 512 + 8 * 2)

    def test_kv_cache_formula(self):
        self.assertEqual(
            kv_cache_bytes(layers=2, context=10, kv_heads=4, head_dim=8, bytes_per_value=2),
            2 * 2 * 10 * 4 * 8 * 2,
        )

    def test_total_memory(self):
        result = estimate_memory(100, 200, 10, 20, 30)
        self.assertEqual(result["total"], 360)

    def test_mixed_precision_spends_bits_on_sensitive_layer(self):
        layers = [
            {
                "name": "sensitive",
                "params": 2_000_000,
                "importance": 10.0,
                "distortion_by_bits": {"2": 0.20, "4": 0.05, "8": 0.005},
            },
            {
                "name": "robust",
                "params": 2_000_000,
                "importance": 1.0,
                "distortion_by_bits": {"2": 0.10, "4": 0.07, "8": 0.04},
            },
        ]
        result = allocate_bits(
            layers,
            budget_bytes=int(2.8 * 1024 * 1024),
            group_size=128,
            allowed_bits=(2, 4, 8),
        )
        chosen = {item["name"]: item["bits"] for item in result["layers"]}
        self.assertEqual(chosen["sensitive"], 8)
        self.assertEqual(chosen["robust"], 2)


if __name__ == "__main__":
    unittest.main()

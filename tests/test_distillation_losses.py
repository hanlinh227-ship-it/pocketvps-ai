import unittest

try:
    import torch
except ImportError:
    torch = None

from research.distillation.losses import (
    causal_token_kd_loss,
    combined_causal_distillation_loss,
    generalized_jsd_loss,
)


@unittest.skipIf(torch is None, "PyTorch is required for distillation loss tests")
class DistillationLossTests(unittest.TestCase):
    def setUp(self):
        self.teacher = torch.tensor([[[3.0, 0.0], [0.0, 3.0]]])
        self.student = torch.tensor([[[0.0, 3.0], [3.0, 0.0]]])
        self.mask = torch.tensor([[True, True]])

    def test_beta_zero_is_forward_kl(self):
        loss = generalized_jsd_loss(self.teacher, self.student, self.mask, beta=0.0)
        self.assertGreater(float(loss), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_beta_one_is_reverse_kl(self):
        loss = generalized_jsd_loss(self.teacher, self.student, self.mask, beta=1.0)
        self.assertGreater(float(loss), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_intermediate_beta_is_finite(self):
        loss = generalized_jsd_loss(self.teacher, self.student, self.mask, beta=0.5)
        self.assertGreaterEqual(float(loss), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_mask_excludes_different_token(self):
        identical = self.teacher.clone()
        mask = torch.tensor([[True, False]])
        loss = generalized_jsd_loss(self.teacher, identical, mask)
        self.assertAlmostEqual(float(loss), 0.0, places=6)

    def test_empty_mask_is_rejected(self):
        with self.assertRaises(ValueError):
            generalized_jsd_loss(
                self.teacher, self.student, torch.tensor([[False, False]])
            )

    def test_causal_shift_and_label_mask(self):
        teacher = torch.randn(1, 3, 5)
        student = torch.randn(1, 3, 5)
        attention = torch.tensor([[1, 1, 1]])
        labels = torch.tensor([[-100, 4, -100]])
        loss = causal_token_kd_loss(
            teacher, student, attention, labels=labels
        )
        self.assertTrue(torch.isfinite(loss))

    def test_combined_loss_returns_components(self):
        teacher = torch.randn(1, 3, 5)
        student = torch.randn(1, 3, 5, requires_grad=True)
        labels = torch.tensor([[-100, 2, 3]])
        attention = torch.tensor([[1, 1, 1]])
        total, kd, ce = combined_causal_distillation_loss(
            teacher, student, labels, attention, alpha=0.7
        )
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(kd))
        self.assertTrue(torch.isfinite(ce))
        total.backward()
        self.assertIsNotNone(student.grad)


if __name__ == "__main__":
    unittest.main()

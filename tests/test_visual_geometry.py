import unittest

import torch

from main import setup_cfg
from models.pcdmoe import base_visual_geometry_loss


class BaseVisualGeometryTests(unittest.TestCase):
    def test_loss_preserves_pairwise_geometry_and_only_updates_student(self):
        reference = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], requires_grad=True)
        rotated = reference.detach().flip(1)
        self.assertLess(base_visual_geometry_loss(rotated, reference).item(), 1e-12)

        student = torch.tensor([[1., .2], [0., 1.], [0., -1.]], requires_grad=True)
        loss = base_visual_geometry_loss(student, reference)
        self.assertGreater(loss.item(), 0.)
        loss.backward()
        self.assertIsNone(reference.grad)
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertGreater(student.grad.abs().sum().item(), 0.)

    def test_cub200_profile_uses_recorded_geometry_policy(self):
        from engine.engine import Runner

        cfg = setup_cfg("configs/datasets/cub200.yaml", "configs/trainers/pcdmoe_cub200_geometry.yaml")
        settings = cfg.TRAINER.BiMC
        self.assertEqual(cfg.SEED, 1)
        self.assertEqual(cfg.DATASET.NUM_INC_SHOT, 5)
        self.assertTrue(settings.PCDMOE.BASE_TRANSFER_ENABLE)
        self.assertEqual(settings.PCDMOE.BASE_TRANSFER_TEXT_WEIGHT, 0.5)
        self.assertTrue(settings.PERFORMANCE_ACCEPTANCE.ENABLE)
        self.assertEqual(settings.CHECKPOINT.DIR, "checkpoints/pcmoe_cub200_bimc")
        self.assertTrue(settings.VISUAL_MOE.BILEVEL_CALIBRATION)
        runner = Runner.__new__(Runner)
        runner.cfg = cfg
        runner.data_manager = None
        from unittest.mock import patch
        with patch.object(runner, "_class_heldout_recipe", return_value=None):
            self.assertEqual(runner._expansion_policy()["pcdmoe"]["BASE_VISUAL_GEOMETRY_WEIGHT"], 1.0)

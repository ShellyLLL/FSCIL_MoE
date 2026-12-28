"""Checks for the shared, opt-in prompt correction and reporting gates."""
import unittest
from contextlib import redirect_stdout
from io import StringIO

import torch
import torch.nn.functional as F

from engine.engine import Runner
from main import setup_cfg
from models.session_bank import prompt_contrast, _tangent_basis
from utils.evaluator import report_fscil_goals


class PromptCalibrationTests(unittest.TestCase):
    def test_dual_transport_preserves_centered_contrasts(self):
        rng = torch.Generator().manual_seed(123)
        base, prompts, x, matrix = [torch.randn(k, 6, generator=rng, dtype=torch.double)
                                    for k in (5, 3, 12, 6)]
        axis = F.normalize(x[0], dim=0) * .8
        direction = prompt_contrast(base, prompts, matrix, axis)
        linear = x @ matrix
        projected = linear - (linear @ axis[:, None]) * axis
        expected = x @ (F.normalize(prompts) - F.normalize(base).mean(0)).T
        torch.testing.assert_close(F.normalize(projected @ direction.T), F.normalize(expected))
        torch.testing.assert_close(direction.flip(0), prompt_contrast(base.flip(0), prompts.flip(0), matrix, axis))
        nodes = F.normalize(x.reshape(4, 3, 6), dim=-1)
        tangent = _tangent_basis(nodes, F.normalize(base), 100., direction)
        torch.testing.assert_close(tangent[..., :3], _tangent_basis(nodes, F.normalize(base), 100.))
        torch.testing.assert_close((nodes * tangent[..., 3]).sum(-1), torch.zeros_like(nodes[..., 0]))
        with self.assertRaisesRegex(ValueError, "prompt direction"):
            _tangent_basis(nodes, base, 100., direction[:2])

    def test_shared_policy_differs_only_in_relation_version(self):
        r = Runner.__new__(Runner)
        for dataset in ("cifar100", "miniimagenet", "cub200"):
            name = dataset + ("_5shot" if dataset == "cub200" else "")
            paths = (f"configs/datasets/{dataset}.yaml", f"configs/trainers/pcdmoe_{name}.yaml")
            r.cfg = setup_cfg(*paths)
            previous = r._expansion_policy()
            self.assertEqual(previous["semantic_relation_transfer"]["version"], 12)
            r.cfg = setup_cfg(*paths, ["TRAINER.BiMC.PCDMOE.PROMPT_TANGENT", "True"])
            previous["semantic_relation_transfer"]["version"] = 13
            self.assertEqual(previous, r._expansion_policy())
            self.assertFalse(r._pcdmoe().RD_CALIBRATION_FOLDS)
            self.assertFalse(r._pcdmoe().SEMANTIC_EPISODES)
            self.assertTrue(r._visual_moe_cfg().ENABLE)

    def test_goals_reject_lower_s0_base_and_legacy_cub_target(self):
        for name, curve, base, failed in (
            ("cifar100", [90.] * 8 + [82.], 88.45, "S0"),
            ("miniimagenet", [97.37] * 8 + [92.37], 95.4, "Base"),
            ("cub200", [87.57] + [78.] * 9 + [77.65], 84.95, "PD,AA"),
            ("cub200", [87.57] * 10 + [77.86], 84.95, "none"),
        ):
            out = StringIO()
            with redirect_stdout(out):
                report_fscil_goals(name, curve, base, version=13)
            self.assertIn(f"missed={failed} ", out.getvalue())

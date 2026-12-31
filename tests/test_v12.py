"""Real-session visual calibration. No data files, text scoring or simulated tasks."""
import unittest

import torch
import torch.nn.functional as F

from models.session_bank import SessionBank, fit_visual_residual


class VisualCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.old = torch.eye(3)[:2]
        self.z = F.normalize(torch.tensor([[.15, 0., 1.], [0., .15, -1.]]), dim=1)
        self.x = F.normalize(torch.tensor([[.84, 0., .54], [.86, 0., .5],
                                           [0., .84, -.54], [0., .86, -.5]]), dim=1)
        self.y = torch.tensor([2, 2, 3, 3])
        self.args = [self.old, self.z, self.z.expand(4, -1, -1), self.x, self.y,
                     self.old.clone(), torch.arange(2), 100.]

    def test_unchanged_history_and_shared_correction(self):
        history, original = self.old.clone(), self.z.clone()
        adjusted, report = fit_visual_residual(*self.args)
        self.assertTrue(report["updated"])
        self.assertLess(report["objective_after"], report["objective_before"])
        self.assertLess(report["support_ce_after"], report["support_ce_before"])
        self.assertEqual(report["protected_anchors"], 2)
        self.assertTrue(torch.equal(self.old, history))
        self.assertTrue(torch.equal(self.z, original))
        torch.testing.assert_close(adjusted.norm(dim=1), torch.ones(2))
        bank = torch.cat((history, adjusted))
        self.assertTrue(torch.equal((history @ bank.T).argmax(1), torch.arange(2)))
        logits = 100. * self.x @ bank.T
        self.assertAlmostEqual(float(F.cross_entropy(logits, self.y)), report["support_ce_after"], places=4)
        self.assertEqual(int((logits.argmax(1) == self.y).sum()), report["correct_after"])
        self.assertGreaterEqual(report["correct_after"], report["correct_before"])

    def test_permutation_and_extra_sources_do_not_reweight_a_class(self):
        expected, _ = fit_visual_residual(*self.args)
        ix = torch.tensor([3, 0, 0, 2, 1, 1])
        permuted, _ = fit_visual_residual(self.old.flip(0), self.z.flip(0), self.args[2][ix].flip(1),
                                          self.x[ix], 5 - self.y[ix], self.old, torch.tensor([1, 0]), 100.)
        torch.testing.assert_close(permuted.flip(0), expected)

    def test_no_improvement_restores_exact_rows(self):
        one = self.old[:1]
        result, report = fit_visual_residual(one, one, one[None], one, torch.tensor([1]),
                                             one, torch.tensor([0]), 100.)
        self.assertFalse(report["updated"])
        self.assertTrue(torch.equal(result, one))

    def test_invalid_training_data(self):
        self.args[6] = torch.zeros(2, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "cover"):
            fit_visual_residual(*self.args)
        self.args[6] = torch.arange(2)
        self.x[0, 0] = torch.nan
        with self.assertRaisesRegex(FloatingPointError, "Non-finite"):
            fit_visual_residual(*self.args)

    def test_reference_margin_excludes_incoming_class(self):
        graph = SessionBank.__new__(SessionBank)
        graph.old_centers = self.old
        graph.ids = torch.tensor([42, 8, 99])
        graph.project = lambda x: x
        history = self.old[:1]
        full = torch.cat((self.old, torch.tensor([[.8, 0., .6]])))
        keep, loss = graph.anchor_loss(history, history, torch.tensor([42]), {"global_full": full}, 10.)
        self.assertEqual(float(keep), 0.)
        expected = F.cross_entropy(10 * history @ full.T, torch.tensor([0])) + 8.
        torch.testing.assert_close(loss, expected)

    def test_goals_use_archived_runs_and_require_complete_curve(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from utils.evaluator import report_fscil_goals
        out = StringIO()
        with redirect_stdout(out):
            report_fscil_goals("CUB200", [87.57] * 9 + [78.], 84.95, version=12)
            self.assertFalse(out.getvalue())
            report_fscil_goals("CUB200", [87.57] * 10 + [77.65], 84.95, version=12)
        self.assertIn("final_delta_pp=+0.41 base_delta_pp=+0.00 pd_delta_pp=-0.41", out.getvalue())
        self.assertIn("[V12-Goals]", out.getvalue())
        self.assertIn("missed=none", out.getvalue())

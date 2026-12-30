"""Conditional node estimation and end-to-end readout invariants."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.nn.functional as F

from engine.engine import Runner
from main import run_training, setup_cfg
from models.pcdmoe import _base_logits, metric_unit, transfer_visual_prototypes
from models.prototype_statistics import _semantic_weights, estimate_visual_nodes, fit_prototype_statistics
from models.prototype_statistics import fit_joint_visual_rows, joint_visual_features


class ConditionalStatisticsTests(TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(7)
        self.text = torch.randn(5, 4, generator=rng)
        self.y = torch.tensor([0, 0, 0, 1, 2, 2, 3, 3, 4, 4])
        self.x = F.normalize(torch.randn(len(self.y), 12, generator=rng), dim=1)
        self.p = torch.stack([self.x[self.y == i].mean(0) for i in range(5)])
        self.metric = {"center": torch.zeros(12), "matrix": torch.diag(torch.linspace(.2, 1., 12))}

    def test_nearest_projection_is_shared_by_support_and_queries(self):
        centers = torch.eye(5)
        rows, metric = fit_joint_visual_rows(centers, self.x, self.y, centers, self.p, nearest=True)
        saved = rows.clone()
        query = F.normalize(torch.tensor([[1., 1., 0., 0., 0.], [-1., 0., 0., 0., 0.]]), dim=1)
        pair = joint_visual_features(query, self.x[:2], metric)
        self.assertEqual(pair.shape, (2, 17))
        torch.testing.assert_close(pair[:, :5].square().sum(1), torch.tensor([.5, 0.]))
        torch.testing.assert_close(pair.norm(dim=1), torch.ones(2))
        torch.testing.assert_close(pair[:1], joint_visual_features(query[:1], self.x[:1], metric))
        incoming, _ = fit_joint_visual_rows(query, self.x[:2], torch.zeros(2, dtype=torch.long),
                                            query[:1], self.p[:1], metric=metric)
        torch.testing.assert_close(incoming[:, :5].square().sum(1), torch.tensor([.25]))
        torch.testing.assert_close(rows, saved)
        torch.testing.assert_close(metric["base_centers"], centers)

    def test_leave_one_class_out_is_exactly_the_reduced_kernel_fit(self):
        w = _semantic_weights(self.text)
        torch.testing.assert_close(w.sum(1), torch.ones(5).double())
        self.assertTrue(torch.equal(w.diag(), torch.zeros(5).double()))
        for i in range(5):
            other = torch.arange(5) != i
            reduced = _semantic_weights(self.text[other], self.text[i:i+1])
            torch.testing.assert_close(w[i, other], reduced[0])

    def test_full_pooled_covariance_and_rank_deficient_features(self):
        stats = fit_prototype_statistics(self.x, self.y, self.p, self.text, self.metric)
        r = (self.x - self.p[self.y]) @ self.metric["matrix"]
        torch.testing.assert_close(stats["within"], r.T @ r / (len(self.x) - 5))
        self.assertGreaterEqual(torch.linalg.eigvalsh(stats["between"]).min().item(), -1e-6)
        self.assertEqual(stats["means"].shape, (5, 12))
        result = estimate_visual_nodes(self.p[:2], torch.tensor([1, 5]), self.text[:2],
                                       self.text, stats, self.metric)
        torch.testing.assert_close(result.norm(dim=1), torch.ones(2))

    def test_posterior_matches_nondiagonal_gaussian_solution(self):
        b = torch.tensor([[.5, .2], [.2, .7]])
        w = torch.tensor([[.2, -.1], [-.1, .4]])
        stats = dict(means=self.p[:, :2], within=w, between=b)
        x = self.p[2:4, :2]
        m = torch.tensor([[.6, .2], [.2, .9]])
        prior = _semantic_weights(self.text, self.text[:2]).float() @ stats["means"]
        counts = torch.tensor([2, 5])
        result = estimate_visual_nodes(x, counts, self.text[:2], self.text, stats, {"matrix": m})
        expected = []
        for mean, u, n in zip(x, prior, counts):
            delta = b @ torch.linalg.solve(b + w/n, m @ (mean-u))
            expected.append(u + torch.linalg.solve(m, delta))
        torch.testing.assert_close(result, F.normalize(torch.stack(expected), dim=1))
        stats["within"].zero_()
        torch.testing.assert_close(estimate_visual_nodes(x, counts, self.text[:2], self.text,
                                                        stats, {"matrix": m}), F.normalize(x, dim=1))

    def test_ids_permutation_and_independence_of_other_novel_nodes(self):
        stats = fit_prototype_statistics(self.x, self.y, self.p, self.text, self.metric)
        x, text, counts = self.p[:2], self.text[1:3], torch.tensor([5, 5])
        both = estimate_visual_nodes(x, counts, text, self.text, stats, self.metric)
        stats["means"] = stats["means"].flip(0)
        first = estimate_visual_nodes(x[:1], counts[:1], text[:1], self.text.flip(0), stats, self.metric)
        torch.testing.assert_close(first[0], both[0])
        for invalid in ([1, 0], [2, 1.5], [2], [2, float("inf")]):
            with self.assertRaisesRegex(ValueError, "original-image"):
                estimate_visual_nodes(x, torch.tensor(invalid), text, self.text, stats, self.metric)

    def test_template_classifies_against_unchanged_full_bank(self):
        query = self.x[5:].clone().requires_grad_()
        bank = metric_unit(self.p, self.metric)
        logits = _base_logits(torch.nn.Identity(), {}, query, bank, self.metric, None)
        expected = 100 * metric_unit(query, self.metric) @ bank.T
        torch.testing.assert_close(logits, expected)
        logits.sum().backward()
        self.assertGreater(float(query.grad.abs().sum()), 0)

    def test_unified_profiles_and_replay_do_not_change_training_defaults(self):
        settings = []
        for name in ("cub200", "cifar100", "miniimagenet"):
            trainer = name + ("_5shot" if name == "cub200" else "")
            cfg = setup_cfg(f"configs/datasets/{name}.yaml", f"configs/trainers/pcdmoe_{trainer}.yaml")
            t = cfg.TRAINER.BiMC
            settings.append((t.PCDMOE, t.VISUAL_MOE, t.INCREMENTAL, t.OPTIM, t.LOSS))
            self.assertTrue(t.PCDMOE.CONDITIONAL_PROTOTYPES)
            self.assertFalse(t.PCDMOE.BASE_TRANSFER_ENABLE)
            self.assertEqual(t.OPTIM.LR_BASE_MOE, 1e-4)
            self.assertEqual(t.PCDMOE.BASE_SEMANTIC_CE_WEIGHT, .5)
            self.assertTrue(t.CHECKPOINT.DIR.endswith("_v14" if name == "cifar100" else "_v13"))
        self.assertEqual(settings[0], settings[1])
        self.assertEqual(settings[1], settings[2])
        with patch("engine.engine.Runner") as ctor, patch("main.set_seed"), patch("main.set_gpu"):
            run_training(cfg, replay_v7="frozen")
            saved = ctor.call_args.args[0]
            self.assertFalse(saved.TRAINER.BiMC.PCDMOE.CONDITIONAL_PROTOTYPES)
            self.assertFalse(saved.TRAINER.BiMC.CHECKPOINT.ENABLE)
            self.assertFalse(saved.DATASET.SUPPORT_MANIFEST_AUTO_SAVE)
            ctor.return_value.replay_checkpoints.assert_called_once_with(Path("frozen"), cfg, source_version=7)
            ctor.return_value.run.assert_not_called()

    def test_complete_pd_summary_separates_base_and_incremental_gap(self):
        rows = [dict(v7_acc=80., v8_acc=82.),
                dict(v7_acc=70., v8_acc=72., task_sizes=[6, 3, 1],
                     v7_task_acc=[75., 50., 100.], final_task_acc=[80., 60., 60.])]
        with patch("builtins.print") as report:
            Runner._report_paired_curves("Replay", rows)
        report.assert_any_call("=> [Replay-PD][v8] final_base=80.00 final_incremental_micro=60.00 "
                               "base_drop_pp=2.000 weighted_gap_pp=8.000")

    def test_fitted_metric_does_not_increase_base_training_risk(self):
        from models.prototype_statistics import fit_direction_strength
        from models.pcdmoe import deployment_unit
        centers = F.normalize(self.p, dim=1)
        m = centers.mean(0)
        strength = fit_direction_strength(self.x, self.y, centers, m)
        self.assertTrue(0 <= strength <= 1)

        def risk(a):
            d = m * (a ** .5)
            return float(F.cross_entropy(100 * deployment_unit(self.x, d)
                                         @ deployment_unit(centers, d).T, self.y))

        self.assertLessEqual(risk(strength), min(risk(0), risk(1)) + 1e-5)
        self.assertEqual(fit_direction_strength(self.x, self.y, centers, torch.zeros_like(m)), 0.)

    def test_legacy_policy_compatibility_is_exact(self):
        cfg = setup_cfg("configs/datasets/cifar100.yaml", "configs/trainers/pcdmoe_cifar100.yaml")
        r = Runner.__new__(Runner)
        r.cfg = cfg
        current = r._expansion_policy()
        cfg.defrost()
        t = cfg.TRAINER.BiMC
        t.PCDMOE.BASE_TRANSFER_ENABLE = False
        t.OPTIM.LR_BASE_MOE = 1e-4
        t.INCREMENTAL.LAYER_FEATURE_PRESERVATION_WEIGHT = 1.
        t.INCREMENTAL.ROUTING_PRESERVATION_WEIGHT = 1.
        t.VISUAL_MOE.SEMANTIC_TEMPERATURE = .07
        previous = r._expansion_policy()
        self.assertTrue(r._matches_previous_training_profile(previous, current))
        previous["data"]["incremental_shot"] += 1
        self.assertFalse(r._matches_previous_training_profile(previous, current))

    def test_birth_rows_use_the_complete_graph_including_historical_nodes(self):
        from models.pcdmoe import semantic_relation_graph
        graph = semantic_relation_graph(self.text)
        w = torch.eye(12) * .02
        new = transfer_visual_prototypes(self.p, graph, w, self.metric, start=3)
        expected = transfer_visual_prototypes(self.p, graph, w, self.metric)[3:]
        torch.testing.assert_close(new, expected)
        changed = self.p.clone()
        changed[:3].neg_()
        self.assertFalse(torch.allclose(
            new, transfer_visual_prototypes(changed, graph, w, self.metric, start=3)))

    def test_v9_replay_uses_source_policy_without_writing_checkpoints(self):
        cfg = setup_cfg("configs/datasets/cifar100.yaml", "configs/trainers/pcdmoe_cifar100.yaml")
        with patch("engine.engine.Runner") as ctor, patch("main.set_seed"), patch("main.set_gpu"):
            run_training(cfg, replay_v9="frozen")
            saved = ctor.call_args.args[0]
            self.assertTrue(saved.TRAINER.BiMC.PCDMOE.CONDITIONAL_PROTOTYPES)
            self.assertFalse(saved.TRAINER.BiMC.CHECKPOINT.ENABLE)
            self.assertFalse(saved.DATASET.SUPPORT_MANIFEST_AUTO_SAVE)
            self.assertTrue(ctor.call_args.kwargs["replay_v9"])
            ctor.return_value.replay_checkpoints.assert_called_once_with(Path("frozen"), cfg, source_version=9)
            ctor.return_value.run.assert_not_called()

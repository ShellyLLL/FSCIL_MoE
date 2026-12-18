"""Deployment-only PC-MoE readout, paired scoring and birth-state isolation."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import torch
import torch.nn.functional as F

from engine.engine import Runner
from main import setup_cfg
from models.bimc import BiMC
from models.clip.model import VisionTransformer, VisualMoEAdapter
from models.pcdmoe import (base_visual_direction, deployment_metric, metric_unit,
                           shared_visual_metric, transfer_visual_prototypes)


class ReadoutTests(TestCase):
    def test_metric_factor_applies_dispersion_once_and_bounds_graph(self):
        gen = torch.Generator().manual_seed(71)
        x = F.normalize(torch.randn(60, 12, generator=gen) + 2, dim=-1)
        ids = torch.arange(6).repeat_interleave(10)
        centers = F.normalize(x.reshape(6, 10, 12).mean(1), dim=-1)
        old = shared_visual_metric(x, ids, .5, 1., 0.)
        mean = base_visual_direction(centers, old)
        m = old["matrix"]
        metric = deployment_metric(x, ids, centers)
        new = metric["matrix"]
        expected = m @ (torch.eye(12) - mean.outer(mean)) @ m.T
        torch.testing.assert_close(new @ new.T, expected)
        graph = transfer_visual_prototypes(centers, torch.eye(6), 20 * torch.eye(12), metric)
        cos = (metric_unit(centers, metric) * metric_unit(graph, metric)).sum(1)
        self.assertGreaterEqual(cos.min().item(), (1 - .05**2)**.5 - 1e-6)

    @torch.no_grad()
    def test_hidden_uses_same_adapted_pass_and_keeps_projected_reference(self):
        visual = VisionTransformer(4, 2, 8, 1, 1, 4)
        owner = SimpleNamespace(device="cpu", clip_model=SimpleNamespace(visual=visual, dtype=torch.float))
        images = torch.randn(3, 3, 4, 4)
        for adapter in (None, VisualMoEAdapter(8, num_experts=2, reduction=2, descriptor_dim=2)):
            visual.transformer.resblocks[0].moe_adapter = adapter
            visual.eval()
            out, hidden = visual(images, return_cls=True)
            torch.testing.assert_close(hidden @ visual.proj, visual(images))
            torch.testing.assert_close(out, visual(images))
            mirror, flipped = visual(images.flip(-1), return_cls=True)
            feature, ref = BiMC.visual_readout(owner, images, 2, "hidden")
            torch.testing.assert_close(feature, F.normalize(F.normalize(hidden) + F.normalize(flipped)))
            torch.testing.assert_close(ref, F.normalize(out) + F.normalize(mirror))

    def test_multiscale_preserves_context_and_counts_one_source_per_image(self):
        images = torch.randn(3, 3, 14, 14)
        owner = SimpleNamespace(device="cpu", extract_img_feature=Mock(side_effect=lambda x: x.flatten(1)))
        out, ref = BiMC.visual_readout(owner, images, 2, "multiscale")
        zoom = F.interpolate(images[:, :, 2:12, 2:12], size=(14, 14), mode="bicubic", align_corners=False)
        def pair(x):
            return F.normalize(x.flatten(1)) + F.normalize(x.flip(-1).flatten(1))
        torch.testing.assert_close(ref, pair(images))
        torch.testing.assert_close(out, F.normalize(pair(images) + pair(zoom)))
        self.assertEqual(owner.extract_img_feature.call_count, 4)

    def setUp(self):
        runner = Runner.__new__(Runner)
        runner.cfg = setup_cfg("configs/datasets/cub200.yaml", "configs/trainers/pcdmoe_cub200_5shot.yaml",
                               ["TRAINER.BiMC.PCDMOE.RELATION_EPOCHS", "1"])
        runner.device = "cpu"
        runner.model = Mock()
        runner.model_without_dp = SimpleNamespace(visual_readout=lambda x, *_: (F.normalize(x), x))
        runner.parse_batch = lambda batch: (batch["image"], batch["label"])
        self.data = dict(image=torch.rand(6, 4), label=torch.tensor([2, 9, 2, 9, 2, 9]), source_id=torch.arange(6))
        runner.data_manager = SimpleNamespace(
            get_support_manifest=lambda: {"sessions": {"0": {"2": [0, 2, 4], "9": [1, 3, 5]},
                                                       "1": {"4": [6, 7]}}},
            get_dataloader=Mock(return_value=[self.data]))
        self.runner = runner
        self.base = dict(class_ids=torch.tensor([9, 2]), image_proto=torch.eye(4)[:2],
                         text_features=torch.eye(4)[:2], support_count=torch.tensor([3, 3]),
                         visual_relation_weight=torch.zeros(4, 4),
                         base_metric=dict(matrix=torch.eye(4), center=torch.zeros(4)),
                         final_feature_anchors=dict(labels=self.data["label"][:4], source_ids=torch.arange(4),
                                                    final_features=self.data["image"][:4]))

    def test_once_per_birth_and_no_effect_on_optimizer_rng_or_raw_centers(self):
        runner, base = self.runner, self.base
        rng = torch.get_rng_state()
        bank = runner._deployment_classifier([base])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(base["image_proto"], torch.eye(4)[:2]))
        self.assertTrue(torch.equal(bank["class_ids"], torch.tensor([2, 9])))
        expected = F.normalize(F.normalize(self.data["image"][1::2]).mean(0), dim=0)
        torch.testing.assert_close(base["deployment"]["image_proto"][0], expected)
        original = base["deployment"]["image_proto"].clone()
        inc = dict(class_ids=torch.tensor([4]), text_features=torch.eye(4)[2:3],
                   image_proto=torch.eye(4)[2:3], support_count=torch.tensor([2]))
        runner.data_manager.get_dataloader.return_value = [
            dict(image=torch.rand(2, 4), label=torch.tensor([4, 4]), source_id=torch.tensor([6, 7]))]
        bank = runner._deployment_classifier([base, inc])
        runner._deployment_classifier([base, inc])
        self.assertEqual(runner.data_manager.get_dataloader.call_count, 2)
        runner.data_manager.get_dataloader.assert_called_with(1, source="train", mode="test", accumulate_past=False)
        self.assertTrue(torch.equal(original, base["deployment"]["image_proto"]))
        self.assertTrue(torch.equal(bank["class_ids"], torch.tensor([2, 4, 9])))
        base["deployment"]["base_metric"]["matrix"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "metric"):
            runner._validate_deployment(base, 0)

    def test_manifest_mismatch_fails_before_scoring_and_restores_rng(self):
        self.data["source_id"][0] = 7
        rng = torch.get_rng_state()
        with self.assertRaisesRegex(ValueError, "outside its support manifest"):
            self.runner._deployment_classifier([self.base])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertNotIn("deployment", self.base)

    def test_diagnostics_never_select_the_better_reference_classifier(self):
        from utils.evaluator import AccuracyEvaluator
        runner = self.runner
        groups = [[9], [2]]
        runner.evaluator = AccuracyEvaluator(groups)
        runner.data_manager.class_index_in_task = groups
        runner.data_manager.get_dataloader.return_value = [
            {"image": torch.eye(2), "label": torch.tensor([9, 2])}]
        runner.model_without_dp.visual_readout = lambda x, *_: (x.flip(0), x)
        ids = torch.tensor([9, 2])
        bank = dict(image_proto=torch.eye(2), class_ids=ids, diagnostic_raw_centers=torch.eye(2),
                    relation_geometry={}, readout="multiscale", prototype_views=1,
                    reference=dict(image_proto=torch.eye(2), class_ids=ids, base_metric=None,
                                   base_direction=torch.zeros(2)))
        result = runner.inference_task_bilevel(1, bank)
        diag = result["relation_diagnostics"]
        self.assertEqual((diag["v5_acc"], diag["v6_acc"], diag["v7_acc"]), (100., 100., 0.))
        self.assertEqual(result["mean_acc"], 0.)
        self.assertEqual(diag["shot_delta_pp"], 0.)
        self.assertEqual(diag["net_vs_v6_by_task"], [-1, -1])
        self.assertEqual(diag["net_correct_by_task"], [-1, -1])

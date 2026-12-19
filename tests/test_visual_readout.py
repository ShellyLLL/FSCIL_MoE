"""Deployment-only PC-MoE readout, paired scoring and birth-state isolation."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from engine.engine import Runner
from main import setup_cfg
from models.bimc import BiMC
from models.clip.model import VisionTransformer, VisualMoEAdapter
from models.pcdmoe import metric_unit, shared_visual_metric, transfer_visual_prototypes


class ReadoutTests(TestCase):
    def test_all_profiles_share_one_readout_and_metric(self):
        for name in ("cub200", "cifar100", "miniimagenet"):
            suffix = name + ("_5shot" if name == "cub200" else "")
            cfg = setup_cfg(f"configs/datasets/{name}.yaml", f"configs/trainers/pcdmoe_{suffix}.yaml")
            runner = Runner.__new__(Runner)
            runner.cfg = cfg
            runner._validate_semantic_relation_config()
            self.assertEqual(runner._readout(), "multiscale")
            self.assertEqual(runner._pcdmoe().PROTOTYPE_VIEWS, 2)
            self.assertFalse(runner._pcdmoe().BASE_DIRECTION_METRIC)
            cfg.defrost()
            cfg.TRAINER.BiMC.PCDMOE.VISUAL_READOUT = "hidden"
            with self.assertRaisesRegex(ValueError, "multiscale"):
                runner._validate_semantic_relation_config()

    def test_shared_profile_keeps_dataset_and_cli_precedence(self):
        cfg = setup_cfg("configs/datasets/cifar100.yaml", "configs/trainers/pcdmoe_cifar100.yaml",
                        ["DATASET.ROOT", "custom/path", "TRAINER.BiMC.PCDMOE.RELATION_EPOCHS", "3"])
        self.assertEqual(cfg.DATASET.ROOT, "custom/path")
        self.assertEqual(cfg.DATASET.NUM_INIT_CLS, 60)
        self.assertEqual(cfg.TRAINER.BiMC.PCDMOE.RELATION_EPOCHS, 3)
        self.assertEqual(cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.SESSION_BASELINE, [])
        self.assertNotIn("_BASE_", cfg)
        self.assertTrue(cfg.is_frozen())

    def test_rejects_projection_mismatch_before_scoring(self):
        self.runner._deployment_classifier([self.base])
        self.base["deployment"]["image_proto"] = torch.eye(6)[:2]
        with self.assertRaisesRegex(ValueError, "deployment center"):
            self.runner._validate_deployment(self.base, 0)

    def test_bounded_graph_in_whitened_coordinates(self):
        x = F.normalize(torch.randn(60, 12, generator=torch.Generator().manual_seed(71)) + 2, dim=-1)
        ids = torch.arange(6).repeat_interleave(10)
        centers = F.normalize(x.reshape(6, 10, 12).mean(1), dim=-1)
        metric = shared_visual_metric(x, ids, .5, 1., 0.)
        graph = transfer_visual_prototypes(centers, torch.eye(6), 20 * torch.eye(12), metric)
        cos = (metric_unit(centers, metric) * metric_unit(graph, metric)).sum(1)
        self.assertGreaterEqual(cos.min().item(), (1 - .05**2)**.5 - 1e-6)

    @torch.no_grad()
    def test_exact_original_multiscale_order_with_adapters(self):
        visual = VisionTransformer(8, 2, 8, 1, 1, 4)
        visual.transformer.resblocks[0].moe_adapter = VisualMoEAdapter(8, num_experts=2, reduction=2, descriptor_dim=2)
        visual.eval()
        owner = SimpleNamespace(device="cpu", extract_img_feature=visual)
        images = torch.randn(3, 3, 8, 8)
        crop = F.interpolate(images[..., 1:7, 1:7], size=(8, 8), mode="bicubic", align_corners=False)
        pool = None
        for i, view in enumerate((images, images.flip(-1), crop, crop.flip(-1))):
            x = F.normalize(visual(view).float(), dim=-1)
            pool = x if pool is None else pool + x
            if i == 1:
                original = pool
        feature, ref = BiMC.visual_readout(owner, images)
        self.assertTrue(torch.equal(feature, F.normalize(pool, dim=-1)))
        self.assertTrue(torch.equal(original, ref))

    def test_multiscale_preserves_context_and_counts_one_source_per_image(self):
        images = torch.randn(3, 3, 14, 14)
        owner = SimpleNamespace(device="cpu", extract_img_feature=Mock(side_effect=lambda x: x.flatten(1)))
        out, ref = BiMC.visual_readout(owner, images)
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

    def test_validate_exact_cpu_snapshot_before_publishing(self):
        r = self.runner
        with patch.object(r, "_validate_deployment", wraps=r._validate_deployment) as validate:
            r._fit_deployment([self.base])
        checked = validate.call_args.args[0]["deployment"]
        self.assertIs(checked, self.base["deployment"])
        for tensor in (checked["image_proto"], checked["statistics"]["means"],
                       checked["base_metric"]["matrix"], checked["final_feature_anchors"]["labels"]):
            self.assertEqual(tensor.device.type, "cpu")
        with patch.object(r, "_validate_deployment", side_effect=ValueError("bad snapshot")):
            with self.assertRaisesRegex(ValueError, "bad snapshot"):
                r._fit_deployment([self.base])
        self.assertIs(self.base["deployment"], checked)

    def test_cross_dtype_statistics_still_detect_wrong_centers(self):
        self.runner._fit_deployment([self.base])
        bank = self.base["deployment"]
        bank["image_proto"] = bank["image_proto"].double()
        self.runner._validate_deployment(self.base, 0)
        bank["image_proto"][0].neg_()
        with self.assertRaisesRegex(ValueError, "conditional prototype statistics"):
            self.runner._validate_deployment(self.base, 0)

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_base_incremental_and_replay(self):
        r = self.runner
        r.device = torch.device("cuda")
        r.parse_batch = lambda batch: (batch["image"].to(r.device), batch["label"].to(r.device))
        base = self.base
        bank = r._deployment_classifier([base])
        self.assertTrue(bank["image_proto"].is_cuda)
        self.assertFalse(base["deployment"]["statistics"]["means"].is_cuda)
        saved = dict(base["deployment"])
        del saved["statistics"], saved["axis_strength"], saved["score_centers"]
        r._fit_deployment([base], saved=saved)
        r._validate_deployment(base, 0)
        inc = dict(class_ids=torch.tensor([4]), text_features=torch.eye(4)[2:3],
                   image_proto=torch.eye(4)[2:3], support_count=torch.tensor([2]))
        r.data_manager.get_dataloader.return_value = [
            dict(image=torch.rand(2, 4), label=torch.tensor([4, 4]), source_id=torch.tensor([6, 7]))]
        full = r._deployment_classifier([base, inc])
        self.assertTrue(full["image_proto"].is_cuda)
        self.assertTrue(full["score_centers"].is_cuda)
        self.assertFalse(inc["deployment"]["score_centers"].is_cuda)
        self.assertFalse(inc["deployment"]["estimated_proto"].is_cuda)
        r._validate_deployment(inc, 1)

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

    def test_paired_summary_never_splices_incomplete_checkpoint_curves(self):
        rows = [dict(v7_acc=82., before_direction_acc=83., v5_acc=82.),
                dict(v7_acc=78., before_direction_acc=75.)]
        with patch("builtins.print") as report:
            Runner._report_paired_curves("Paired", rows)
        self.assertEqual(report.call_count, 2)
        report.assert_any_call("=> [Paired][before_direction] accuracy=[83.0, 75.0] AA=79.000 PD=8.000")
        report.assert_any_call("=> [Paired][v7] accuracy=[82.0, 78.0] AA=80.000 PD=4.000")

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

    def test_conditional_scoring_is_fixed_even_when_v7_classifies_every_example(self):
        from utils.evaluator import AccuracyEvaluator
        r = self.runner
        groups = [[9], [2]]
        r.evaluator = AccuracyEvaluator(groups)
        r.data_manager.class_index_in_task = groups
        r.data_manager.get_dataloader.return_value = [{"image": torch.eye(2), "label": torch.tensor([9, 2])}]
        r.model_without_dp.visual_readout = Mock(return_value=(torch.eye(2), torch.eye(2)))
        ids = torch.tensor([9, 2])
        bank = dict(image_proto=torch.eye(2).flip(0), class_ids=ids, diagnostic_raw_centers=torch.eye(2),
                    diagnostic_v7_centers=torch.eye(2), axis_strength=.25,
                    relation_geometry={}, readout="multiscale", base_direction=torch.zeros(2),
                    reference=dict(image_proto=torch.eye(2), class_ids=ids, base_metric=None,
                                   base_direction=torch.zeros(2)))
        result = r.inference_task_bilevel(1, bank)
        diag = result["relation_diagnostics"]
        self.assertEqual(diag["v7_acc"], 100.)
        self.assertEqual(diag["v8_acc"], 0.)
        self.assertEqual(diag["lost_vs_v7_by_task"], [1, 1])
        self.assertEqual(result["mean_acc"], 0.)
        self.assertEqual(diag["deployed"], "v8")
        r.model_without_dp.visual_readout.assert_called_once()

    def test_v8_rejects_corrupt_base_statistics(self):
        self.runner._deployment_classifier([self.base])
        deployment = self.base["deployment"]
        deployment["statistics"]["between"][0, 1] = float("nan")
        with self.assertRaisesRegex(ValueError, "conditional prototype"):
            self.runner._validate_deployment(self.base, 0)

    def test_v9_keeps_exact_v7_base_and_all_earlier_scoring_rows(self):
        from models.pcdmoe import deployment_unit
        from utils.evaluator import AccuracyEvaluator
        r = self.runner
        base = self.base
        cfg = r.cfg.clone()
        cfg.defrost()
        cfg.TRAINER.BiMC.PCDMOE.CONDITIONAL_PROTOTYPES = False
        original = r.cfg
        r.cfg = cfg
        try:
            v7 = r._deployment_classifier([base])
            saved = base.pop("deployment")
            expected = deployment_unit(metric_unit(v7["image_proto"], v7["base_metric"]), v7["base_direction"])
        finally:
            r.cfg = original
        r._base_deployment_source = saved
        with patch.object(r, "_fit_relation_space", side_effect=AssertionError("must preserve fitted Base")):
            restored = r._deployment_classifier([base])
        self.assertTrue(torch.equal(restored["score_centers"], expected))
        self.assertIsNone(r._base_deployment_source)
        groups = [[9, 2], [4], [1]]
        r.data_manager.class_index_in_task = groups
        r.evaluator = AccuracyEvaluator(groups)
        session = r.inference_task_bilevel(0, restored)["relation_diagnostics"]
        self.assertEqual(session["v7_acc"], session["v9_acc"])
        states = [base]
        manifest = r.data_manager.get_support_manifest()
        r.data_manager.get_support_manifest = lambda: manifest
        for t, cid in enumerate((4, 1), 1):
            sources = torch.arange(t * 5 + 1, t * 5 + 6)
            manifest["sessions"][str(t)] = {str(cid): sources.tolist()}
            labels = torch.full((5,), cid)
            z = F.normalize(torch.randn(5, 4, generator=torch.Generator().manual_seed(t)))
            r.data_manager.get_dataloader.return_value = [dict(image=z, label=labels, source_id=sources)]
            states.append(dict(class_ids=torch.tensor([cid]), text_features=z[:1],
                               image_proto=z[:1], support_count=torch.tensor([5]),
                               final_feature_anchors=dict(labels=labels[:2], source_ids=sources[:2])))
            previous_rows = restored["score_centers"].clone()
            previous_ids = restored["class_ids"]
            restored = r._deployment_classifier(states)
            rows = r._targets_to_columns(previous_ids, restored)
            self.assertTrue(torch.equal(previous_rows, restored["score_centers"][rows]))
            r._validate_deployment(states[-1], t)
            self.assertTrue(torch.equal(r._deployment_classifier(states)["score_centers"],
                                        restored["score_centers"]))
        states[-1]["deployment"]["score_centers"].zero_()
        with self.assertRaisesRegex(ValueError, "scoring centers"):
            r._validate_deployment(states[-1], 2)

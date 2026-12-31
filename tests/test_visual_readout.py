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

    def test_cifar_views_use_one_clip_and_one_vote_per_source(self):
        def encode(x, return_reference):
            self.assertTrue(return_reference)
            return x.mean((2, 3)), x.square().mean((2, 3))

        owner = SimpleNamespace(device="cpu", cfg=SimpleNamespace(DATASET=SimpleNamespace(NAME="CIFAR100")),
                                clip_model=SimpleNamespace(encode_image=Mock(side_effect=encode)),
                                low_resolution_views=BiMC.low_resolution_views)
        owner.visual_readout = lambda x: (F.normalize(x.mean((2, 3))), x.mean((2, 3)))
        images = torch.randn(2, 3, 224, 224)
        views = BiMC.low_resolution_views(images)
        torch.testing.assert_close(views[0].flip(-1), views[1])
        torch.testing.assert_close(views[2].flip(-1), views[3])
        for view in BiMC.low_resolution_views(torch.ones_like(images)):
            torch.testing.assert_close(view, torch.ones_like(view))
        pair, original, frozen = BiMC.paired_visual_readout(owner, images)
        self.assertEqual(owner.clip_model.encode_image.call_count, 4)
        torch.testing.assert_close(pair, owner.visual_readout(images)[0])
        torch.testing.assert_close(original, images.mean((2, 3)))
        for block in (pair, frozen):
            self.assertEqual(block.shape, (2, 3))
            torch.testing.assert_close(block.norm(dim=1), torch.ones(2))
        separate = BiMC.paired_visual_readout(owner, images[:1])
        torch.testing.assert_close(pair[:1], separate[0])
        torch.testing.assert_close(frozen[:1], separate[2])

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
        runner.model_without_dp.paired_visual_readout = lambda x: (F.normalize(x), x, F.normalize(x))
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
                   image_proto=torch.eye(4)[2:3], support_count=torch.tensor([2]),
                   final_feature_anchors=dict(labels=torch.tensor([4, 4]), source_ids=torch.tensor([6, 7])))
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
                   image_proto=torch.eye(4)[2:3], support_count=torch.tensor([2]),
                   final_feature_anchors=dict(labels=torch.tensor([4, 4]), source_ids=torch.tensor([6, 7])))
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

    def test_v12_keeps_exact_v7_base_and_all_earlier_scoring_rows(self):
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
        self.assertEqual(session["v7_acc"], session["v11_acc"])
        self.assertEqual(session["v11_acc"], session["v12_acc"])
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
            previous_joint = restored["joint_centers"].clone()
            previous_ids = restored["class_ids"]
            restored = r._deployment_classifier(states)
            rows = r._targets_to_columns(previous_ids, restored)
            self.assertTrue(torch.equal(previous_rows, restored["score_centers"][rows]))
            self.assertTrue(torch.equal(previous_joint, restored["joint_centers"][rows]))
            torch.testing.assert_close(restored["joint_centers"].norm(dim=1), torch.ones(len(rows) + 1))
            r._validate_deployment(states[-1], t)
            self.assertTrue(torch.equal(r._deployment_classifier(states)["score_centers"],
                                        restored["score_centers"]))
        states[-1]["deployment"]["score_centers"].zero_()
        with self.assertRaisesRegex(ValueError, "scoring centers"):
            r._validate_deployment(states[-1], 2)

    def test_metric_leaves_base_order_and_handles_dependent_rows(self):
        from models.prototype_statistics import base_span, competition_unit, fit_competition_scale
        rows = torch.eye(5)[:3]
        base = torch.cat([rows[:2], rows[:1]])
        q = base_span(base).float()
        self.assertEqual(q.shape, (5, 2))
        x = F.normalize(torch.randn(30, 5, generator=torch.Generator().manual_seed(8)))
        self.assertIs(competition_unit(x, None, 1.), x)
        for scale in (.4, 2.5):
            transformed = competition_unit(x, q, scale)
            torch.testing.assert_close(competition_unit(base, q, scale), base)
            self.assertTrue(torch.equal((x @ base.T).argmax(1), (transformed @ base.T).argmax(1)))
        y = torch.arange(3)
        self.assertEqual(fit_competition_scale(rows, 2, rows[:2], y[:2], rows[:2], 100.), 1.)
        # Source-excluded novel features share Base components. The learned
        # metric can correct this confusion with a single global transform.
        x = rows.clone()
        x[2] = F.normalize(torch.tensor([1., 0., .7, 0., 0.]), dim=0)
        with torch.no_grad():
            scale = fit_competition_scale(rows, 2, x, y, rows, 100.)
        self.assertGreater(scale, 1.)
        self.assertEqual(int((competition_unit(x, q, scale) @ rows.T)[2].argmax()), 2)
        dup = torch.tensor([0, 0, 2, 1])
        self.assertAlmostEqual(fit_competition_scale(rows, 2, x[dup], y[dup], rows[dup], 100.), scale)

    def test_excluded_graph_rows_match_independent_recomputation(self):
        from models.pcdmoe import replaced_graph_rows, semantic_relation_graph
        rng = torch.Generator().manual_seed(27)
        nodes = torch.randn(7, 8, generator=rng)
        graph = semantic_relation_graph(torch.randn(7, 8, generator=rng))
        metric = dict(matrix=torch.randn(8, 8, generator=rng))
        weight = torch.randn(8, 8, generator=rng)
        rows = torch.tensor([6, 6, 1, 2])
        excluded = torch.randn(4, 8, generator=rng)
        expected = []
        for row, replacement in zip(rows, excluded):
            modified = nodes.clone()
            modified[row] = replacement
            expected.append(transfer_visual_prototypes(modified, graph, weight, metric)[row])
        got = replaced_graph_rows(nodes, graph, weight, metric, rows, excluded)
        torch.testing.assert_close(got, torch.stack(expected))

    def test_v11_frozen_replay_preserves_sources_and_scores(self):
        import copy
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from utils.evaluator import AccuracyEvaluator

        r = self.runner
        r._reading_v11 = True
        groups = [[9, 2], [4]]
        r.data_manager.class_index_in_task = groups
        r.data_manager.num_tasks = 2
        r.evaluator = AccuracyEvaluator(groups)
        b = r._deployment_classifier([self.base])
        a0 = r.inference_task_bilevel(0, b)["mean_acc"]
        batch = dict(image=torch.eye(4)[2:], label=torch.tensor([4, 4]), source_id=torch.tensor([6, 7]))
        inc = dict(class_ids=torch.tensor([4]), text_features=torch.eye(4)[2:3],
                   image_proto=torch.eye(4)[2:3], support_count=torch.tensor([2]),
                   final_feature_anchors=dict(labels=batch["label"], source_ids=batch["source_id"]))
        test = {key: torch.cat((self.data[key], batch[key])) for key in ("image", "label")}
        r.data_manager.get_dataloader.side_effect = lambda i, source, **kw: [
            (batch if source == "train" else test) if i else self.data]
        bank = r._deployment_classifier([self.base, inc])
        a1 = r.inference_task_bilevel(1, bank)["mean_acc"]
        cfg = r.cfg.clone()
        r.cfg.defrost()
        r.cfg.TRAINER.BiMC.CHECKPOINT.ENABLE = False
        r.cfg.freeze()
        r._resume_completed_session = 0
        r._resume_state_dict_list = [copy.deepcopy(self.base)]
        r.acc_list = [a0]

        def load():
            self.assertTrue(r._reading_v11)
            r._validate_deployment(inc, 1)
            r._resume_completed_session = 1
            r._resume_state_dict_list = copy.deepcopy([self.base, inc])
            r.acc_list = [a0, a1]

        r._load_resume_checkpoint_if_requested = load
        with TemporaryDirectory() as root, patch.object(r, "_fit_relation_space", side_effect=AssertionError):
            path = Path(root) / "session_01.pth"
            path.write_bytes(b"readonly")
            with patch.object(r, "_report_paired_curves") as curves:
                scores = r.replay_checkpoints(Path(root), cfg, source_version=11)
            records = curves.call_args.args[1]
            self.assertEqual([row["v11_acc"] for row in records], [a0, a1])
            self.assertEqual([row["v13_acc"] for row in records], scores)
            self.assertEqual(path.read_bytes(), b"readonly")
        self.assertEqual(len(scores), 2)
        self.assertNotIn("initial_centers", inc["deployment"])
        restored = r._resume_state_dict_list[-1]
        updated = restored["deployment"]
        self.assertTrue(torch.equal(updated["initial_centers"], inc["deployment"]["score_centers"]))
        self.assertTrue(torch.equal(updated["final_feature_anchors"]["final_features"], batch["image"]))
        r._reading_v11 = False
        r._validate_deployment(restored, 1)
        updated["final_feature_anchors"]["source_ids"] = torch.tensor([7, 6])
        with self.assertRaisesRegex(ValueError, "incremental training anchors"):
            r._validate_deployment(restored, 1)

    def test_v9_replay_preserves_original_rows_and_rebuilds_only_incremental_anchors(self):
        import copy
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from utils.evaluator import AccuracyEvaluator

        r = self.runner
        r._legacy_comparison = True
        groups = [[9, 2], [4]]
        r.data_manager.class_index_in_task = groups
        r.data_manager.num_tasks = 2
        r.evaluator = AccuracyEvaluator(groups)
        r._deployment_classifier([self.base])
        batch = dict(image=torch.eye(4)[2:], label=torch.tensor([4, 4]), source_id=torch.tensor([6, 7]))
        inc = dict(class_ids=torch.tensor([4]), text_features=torch.eye(4)[2:3],
                   image_proto=torch.eye(4)[2:3], support_count=torch.tensor([2]),
                   final_feature_anchors=dict(labels=batch["label"], source_ids=batch["source_id"]))
        r.data_manager.get_dataloader.return_value = [batch]
        bank = r._deployment_classifier([self.base, inc])
        training = inc["deployment"].pop("competition")
        r._reading_v9 = True
        r._validate_deployment(inc, 1)
        cfg = r.cfg.clone()
        r.cfg = cfg.clone()
        r.cfg.defrost()
        r.cfg.TRAINER.BiMC.CHECKPOINT.ENABLE = False
        r.cfg.freeze()
        r._resume_completed_session = 0
        r._resume_state_dict_list = [copy.deepcopy(self.base)]
        r.acc_list = [50.]
        test = {key: torch.cat((self.data[key], batch[key])) for key in ("image", "label")}

        def load():
            self.assertTrue(r._reading_v9)
            r._resume_completed_session = 1
            r._resume_state_dict_list = copy.deepcopy([self.base, inc])
            r.acc_list = [50., 50.]

        r._load_resume_checkpoint_if_requested = load
        r.data_manager.get_dataloader.side_effect = lambda i, source, **kw: [
            batch if source == "train" else (test if i else self.data)]
        with TemporaryDirectory() as root, patch.object(r, "_fit_relation_space", side_effect=AssertionError):
            (Path(root) / "session_01.pth").touch()
            scores = r.replay_checkpoints(Path(root), cfg, source_version=9)
        self.assertEqual(len(scores), 2)
        restored = r._resume_state_dict_list[-1]
        self.assertNotIn("competition", inc["deployment"])
        self.assertAlmostEqual(training["scale"], restored["deployment"]["competition"]["scale"])
        torch.testing.assert_close(training["positive"], restored["deployment"]["competition"]["positive"])
        self.assertTrue(torch.equal(bank["score_centers"], r._deployment_classifier(
            r._resume_state_dict_list)["score_centers"]))
        r._reading_v9 = False
        restored["deployment"]["competition"]["scale"] = float("nan")
        with self.assertRaisesRegex(ValueError, "competition"):
            r._validate_deployment(restored, 1)

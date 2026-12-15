import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from models.bimc import BiMC
from models.clip.model import VisionTransformer, VisualMoEAdapter
from models.pcdmoe import capture_birth_targets, fit_expert_template, replay_birth_loss, session_threshold
from models.pcdmoe import fit_visual_relation_weight, semantic_relation_graph, transfer_visual_prototypes


class PCDMoETests(unittest.TestCase):
    def test_semantic_graph_projects_visual_nodes_with_signed_cosines(self):
        text = torch.tensor([[2., 0.], [-3., 4.]])
        expected_graph = torch.tensor([[2., -.6], [-.6, 2.]]) / 1.4
        graph = semantic_relation_graph(text)
        torch.testing.assert_close(graph, expected_graph)
        visual = torch.tensor([[1., 0., 0.], [0., 0., 1.]])
        weight = torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 1., 1.]])
        expected = visual + torch.tensor([[0., 0., -.1], [0., 0., .1]])
        torch.testing.assert_close(transfer_visual_prototypes(visual, graph, weight), expected)

        signed_text = torch.tensor([[1., 0.], [-1., 0.], [-1., 0.], [-1., 0.]])
        signed = semantic_relation_graph(signed_text)
        self.assertTrue(torch.isfinite(signed).all())
        torch.testing.assert_close(signed, signed.T)

    def test_dense_relation_preserves_signed_centers_as_classes_arrive(self):
        generator = torch.Generator().manual_seed(17)
        shared = torch.randn(1, 64, generator=generator)
        visual = F.normalize(shared + torch.randn(200, 64, generator=generator), dim=-1)
        text = shared + .03 * torch.randn(200, 64, generator=generator)
        weight = 100 * torch.randn(64, 64, generator=generator)
        for count in (100, 110, 200):
            graph = semantic_relation_graph(text[:count])
            raw = visual[:count]
            torch.testing.assert_close(transfer_visual_prototypes(raw, graph, weight * 0), raw)
            bank = transfer_visual_prototypes(raw, graph, weight)
            self.assertLessEqual(float((bank - raw).norm(dim=1).max()), .10001)
            self.assertTrue(torch.equal((raw @ F.normalize(bank, dim=-1).T).argmax(1), torch.arange(count)))
            metric = {"matrix": torch.diag(torch.logspace(-1, 1, 64)), "center": torch.zeros(64)}
            projected = transfer_visual_prototypes(raw, graph, weight, metric)
            cosine = F.cosine_similarity(raw @ metric["matrix"], projected @ metric["matrix"], dim=-1)
            self.assertGreaterEqual(float(cosine.min()), (1 - .05**2)**.5 - 1e-6)

    def test_relation_weight_learns_using_base_visual_training_labels(self):
        text = torch.tensor([[1., 0.], [.8, .6]])
        visual = torch.eye(2)
        features = torch.tensor([[1., .2], [.3, 1.], [1., .3], [.25, 1.]])
        labels = torch.tensor([0, 1, 0, 1])
        graph = semantic_relation_graph(text)

        def loss(weight):
            bank = transfer_visual_prototypes(visual, graph, weight)
            return F.cross_entropy(5.0 * (F.normalize(features, dim=-1) @ F.normalize(bank, dim=-1).T), labels)

        weight = fit_visual_relation_weight(features, labels, visual, text, epochs=6,
                                           lr=.1, batch_size=4, scale=5.0)
        self.assertFalse(weight.requires_grad)
        self.assertLess(float(loss(weight)), float(loss(torch.zeros_like(weight))))

    def test_one_outlier_cannot_trigger_five_shot_but_one_shot_can(self):
        class Adapter:
            num_experts = 2

            def assert_descriptors_ready(self):
                pass

            def get_expansion_threshold(self):
                return 2.0

            def descriptor_scores(self, values, require_ready=True):
                return torch.cat((values, values + 1), dim=1)

        settings = SimpleNamespace(ROBUST_RD=True)
        owner = SimpleNamespace(
            device=torch.device('cpu'),
            clip_model=SimpleNamespace(visual=SimpleNamespace(transformer=SimpleNamespace(
                resblocks=[SimpleNamespace(moe_adapter=Adapter())],
            ))),
            cfg=SimpleNamespace(TRAINER=SimpleNamespace(BiMC=SimpleNamespace(PCDMOE=settings))),
        )
        for scores, expected in (([4, 0, 0, 0, 0], False), ([4, 4, 4, 0, 0], True), ([4], True)):
            values = torch.tensor(scores, dtype=torch.float32).reshape(-1, 1)
            item = {"cls_in": values, "labels": torch.zeros(len(scores), dtype=torch.long),
                    "source_ids": torch.arange(len(scores))}
            result = BiMC.plan_layer_expansion(owner, 0, {0: item}, [0])
            self.assertEqual(result.expand, expected)
            self.assertEqual(result.session_score, float(values.quantile(.5)))
            self.assertEqual(result.max_best_z, 4.)
            if expected:
                self.assertEqual(result.triggering_source_ids,
                                 tuple(i for i, score in enumerate(scores) if score > 2))

    def test_covered_session_threshold_respects_shot_and_is_reproducible(self):
        scores = torch.tensor([8., 0., 0.] * 3)
        labels = torch.arange(3).repeat_interleave(3)
        args = (scores, labels)
        self.assertEqual(session_threshold(*args, 3, 2, 1, 0.95), 0.)
        self.assertEqual(session_threshold(*args, 1, 2, 1, 0.95), 8.)

    def test_relation_rd_requires_a_single_detector_to_cover_the_class(self):
        scores = torch.tensor([[0., 4., 4.], [0., 4., 4.], [4., 0., 4.], [4., 0., 4.], [4., 4., 0.]])
        adapter = SimpleNamespace(num_experts=3, assert_descriptors_ready=lambda: None,
                                  get_expansion_threshold=lambda: 2.,
                                  descriptor_scores=lambda values, require_ready: values)
        owner = SimpleNamespace(
            device="cpu",
            clip_model=SimpleNamespace(visual=SimpleNamespace(transformer=SimpleNamespace(
                resblocks=[SimpleNamespace(moe_adapter=adapter)]))),
            cfg=SimpleNamespace(TRAINER=SimpleNamespace(BiMC=SimpleNamespace(PCDMOE=SimpleNamespace(
                ROBUST_RD=True, SEMANTIC_RELATION_TRANSFER=True)))),
        )
        item = {"cls_in": scores, "labels": torch.zeros(5, dtype=torch.long), "source_ids": torch.arange(5)}
        decision = BiMC.plan_layer_expansion(owner, 0, {0: item}, [0])
        self.assertTrue(decision.expand)
        self.assertEqual(decision.max_best_z, 0.)
        self.assertEqual(decision.session_score, 4.)
        self.assertEqual(decision.triggered_sample_count, 5)
        scores[-1] = scores[0]
        self.assertFalse(BiMC.plan_layer_expansion(owner, 0, {0: item}, [0]).expand)

    def test_meta_restores_topology_and_birth_replay_reaches_new_router(self):
        visual = VisionTransformer(4, 2, 8, 1, 1, 4)
        visual.transformer.resblocks[0].moe_adapter = VisualMoEAdapter(8, num_experts=2, reduction=2, descriptor_dim=2)
        visual.eval()
        block = visual.transformer.resblocks[0]
        adapter = block.moe_adapter
        for descriptor in adapter.descriptors:
            descriptor.update_reference(torch.tensor([0.1, 0.11, 0.09, 0.1]))
        for parameter in visual.parameters():
            parameter.requires_grad_(False)
        prefixes = torch.randn(3, 2, 5, 8)
        bank = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
        before = {name: value.detach().clone() for name, value in visual.state_dict().items()}
        template = fit_expert_template(
            visual, 0, adapter, prefixes, torch.randn_like(prefixes), bank,
            shot=1, way=2, episodes=2, inner_lr=0.1, outer_lr=0.001, seed=5,
        )
        self.assertEqual(adapter.num_experts, 2)
        for name, value in visual.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        self.assertTrue(any(not torch.equal(value, adapter.experts[0].state_dict()[name])
                            for name, value in template.items()))
        rows = prefixes[0]
        record = {"anchor_count": len(rows), "prefix_tokens": rows,
                  "birth_targets": capture_birth_targets(visual, rows)}
        adapter.add_expert(1, anchor_expert_id=0)
        adapter.set_newest_trainable(descriptor=False)
        feature, route = replay_birth_loss(visual, [record], 0, 2, rows.device)
        self.assertGreater(float(route), 0.)
        (feature + route).backward()
        self.assertIsNotNone(adapter.router.columns[-1].bias.grad)
        self.assertIsNone(adapter.router.columns[0].bias.grad)


class AdmissionTests(unittest.TestCase):
    def run_gate(self, required_bias_reduction, support_gain=None):
        from engine.engine import Runner

        adapter = VisualMoEAdapter(8, num_experts=2, reduction=2, descriptor_dim=2)
        for descriptor in adapter.descriptors:
            descriptor.update_reference(torch.tensor([0.1, 0.11, 0.09, 0.1]))
        old = {name: value.detach().clone() for name, value in adapter.router.state_dict().items()}
        adapter.add_expert(1, anchor_expert_id=0)
        adapter.freeze_all()
        candidate_bias = adapter.router.columns[-1].bias
        initial_bias = float(candidate_bias.item())

        def base_check(_):
            passes = initial_bias - float(candidate_bias.item()) >= required_bias_reduction
            return {"available": True, "within_target": passes,
                    "base_reference_accuracy_drop": 0.0 if passes else 0.2,
                    "prototype_cosine_min": 0.99}

        runner = SimpleNamespace(
            _base_reference_feature_diagnostics=base_check,
            _historical_feature_anchor_diagnostics=lambda _: {"available": True, "within_target": True},
        )
        options = {} if support_gain is None else {"support_margin": lambda: 1.0 + support_gain,
                                                   "previous_margin": 1.0}
        result = Runner._admit_incremental_expert(runner, 0, adapter, [{}], **options)
        for name, value in old.items():
            self.assertTrue(torch.equal(adapter.router.state_dict()[name], value))
        return result, adapter.num_experts

    def test_attenuates_only_new_router_column(self):
        result, number = self.run_gate(required_bias_reduction=0.6)
        self.assertTrue(result["accepted"])
        self.assertEqual(number, 3)
        self.assertEqual(result["trials"][-1]["bias_reduction"], 0.7)

    def test_unsafe_candidate_is_removed(self):
        result, number = self.run_gate(required_bias_reduction=10.0)
        self.assertFalse(result["accepted"])
        self.assertEqual(number, 2)

    def test_candidate_needs_a_novel_margin_gain_after_router_backoff(self):
        result, number = self.run_gate(required_bias_reduction=0.6, support_gain=0.0)
        self.assertFalse(result["accepted"])
        self.assertEqual(number, 2)
        self.assertEqual(result["trials"][-1]["support_margin_gain"], 0.0)
        result, number = self.run_gate(required_bias_reduction=0.6, support_gain=0.2)
        self.assertTrue(result["accepted"])
        self.assertEqual(number, 3)
        self.assertAlmostEqual(result["trials"][-1]["support_margin_gain"], 0.2)


class BaseBankTests(unittest.TestCase):
    def test_shared_whitening_keeps_one_logit_per_class(self):
        from models.pcdmoe import build_base_bank, metric_unit

        x = torch.tensor([[1., .1], [.9, -.1], [.1, 1.], [-.1, .9]])
        labels = torch.tensor([0, 0, 1, 1])
        semantics = torch.eye(2)
        directions, metric = build_base_bank(x, labels, semantics, "whiten", 1., .3)
        self.assertTrue(torch.allclose(directions.norm(dim=1), torch.ones(2)))
        prediction = (metric_unit(x, metric) @ metric_unit(directions, metric).T).argmax(1)
        self.assertTrue(torch.equal(prediction, labels))



class FullSupportProtocolTests(unittest.TestCase):
    def test_source_views_share_one_vote_in_full_support_prototype(self):
        from models.bimc import build_support_cache_from_embeddings
        features = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [-1., 0.]])
        result = build_support_cache_from_embeddings(features, torch.tensor([7, 7, 7, 9]),
                                                      torch.tensor([10, 10, 11, 12]), [9, 7])
        expected = torch.nn.functional.normalize(torch.tensor([1., 1.]), dim=0)
        torch.testing.assert_close(result["visual_prototypes"][1], expected)
        self.assertEqual(result["support_count"].tolist(), [1, 2])
        with self.assertRaises(ValueError):
            build_support_cache_from_embeddings(features[:2], torch.tensor([7, 9]),
                                                 torch.tensor([10, 10]))

    def test_relation_training_rebuilds_the_whole_graph_without_each_query_source(self):
        from engine.engine import Runner
        from models.bimc import build_support_cache_from_embeddings
        from models.pcdmoe import metric_unit

        features = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [-1., 0.]])
        labels, sources = torch.tensor([7, 7, 7, 9]), torch.tensor([10, 10, 11, 12])
        cache = build_support_cache_from_embeddings(features, labels, sources, [9, 7])
        torch.testing.assert_close(cache["leave_one_out"], features[[2, 2, 0, 3]])
        runner = Runner.__new__(Runner)
        runner.device = torch.device("cpu")
        runner.model_without_dp = SimpleNamespace(build_support_prototypes=lambda *_: cache,
                                                   extract_img_feature_train=lambda images: (images, None))
        metric = {"matrix": torch.diag(torch.tensor([2., 1.])), "center": torch.zeros(2)}
        weight = torch.tensor([[0., 0.3], [-0.3, 0.]])
        graph = semantic_relation_graph(torch.tensor([[1., 0.5], [.2, 1.], [1., .7]]))
        bank = runner._build_incremental_bank([], [9, 7], [
            {"image_proto": torch.tensor([[1., 0.]]), "class_ids": torch.tensor([3]),
             "base_metric": metric, "visual_relation_weight": weight}], relation_graph=graph)
        rows = torch.tensor([0, 2, 3])
        logits, targets = runner._global_incremental_logits(features[rows], labels[rows], sources[rows], bank, 10.)
        expected = []
        for row, target in zip(rows, targets):
            raw = bank["relation_support"][0].clone()
            raw[target] = cache["leave_one_out"][row]
            prototypes = metric_unit(transfer_visual_prototypes(raw, graph, weight, metric), metric)
            expected.append(10 * (metric_unit(features[row], metric) @ prototypes.T))
        torch.testing.assert_close(logits, torch.stack(expected))

    def test_one_shot_training_uses_full_visual_prototype_without_semantics(self):
        from engine.engine import Runner
        from models.bimc import build_support_cache_from_embeddings

        cache = build_support_cache_from_embeddings(torch.tensor([[0., 1.]]),
                                                     torch.tensor([8]), torch.tensor([20]), [8])
        runner = Runner.__new__(Runner)
        runner.device = torch.device("cpu")
        class Model:
            def build_support_prototypes(self, loader, class_index):
                return cache
            def extract_img_feature_train(self, images):
                return images, None
        runner.model_without_dp = Model()
        bank = runner._build_incremental_bank([], [8], [
            {"image_proto": torch.tensor([[1., 0.]]), "class_ids": torch.tensor([3])}])
        bank["encoder_step"] = 0
        x = torch.tensor([[0., 1.]], requires_grad=True)
        logits, targets = runner._global_incremental_logits(x, torch.tensor([8]),
                                                            torch.tensor([20]), bank, 10., 0)
        self.assertEqual(targets.tolist(), [1])
        torch.testing.assert_close(logits, torch.tensor([[0., 10.]]))
        logits.sum().backward()
        self.assertIsNotNone(x.grad)
        with self.assertRaises(RuntimeError):
            runner._global_incremental_logits(x, torch.tensor([8]), torch.tensor([20]), bank, 10., 1)

    def test_meta_metric_and_calibration_preserve_historical_modules(self):
        # Exercise the normal meta entry with a non-identity metric and
        # multi-step adaptation, as used by the shared cosine classifier.
        visual = VisionTransformer(4, 2, 8, 1, 1, 4)
        adapter = VisualMoEAdapter(8, num_experts=2, reduction=2, descriptor_dim=2)
        visual.transformer.resblocks[0].moe_adapter = adapter
        visual.eval()
        for descriptor in adapter.descriptors:
            descriptor.update_reference(torch.tensor([.09, .1, .11, .12]))
        for parameter in visual.parameters():
            parameter.requires_grad_(False)
        before = {k: v.detach().clone() for k, v in visual.state_dict().items()}
        prefix = torch.randn(3, 2, 5, 8)
        bank = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
        result = fit_expert_template(visual, 0, adapter, prefix, torch.randn_like(prefix), bank,
                                    shot=1, way=2, episodes=2, inner_lr=.1, outer_lr=.001, seed=9,
                                    metric=torch.diag(torch.tensor([1., 2., 3., 4.])),
                                    inner_steps=2, semantic=bank, visual_prior=bank, alpha=.2)
        self.assertTrue(all(torch.isfinite(v).all() for v in result.values()))
        for k, v in visual.state_dict().items():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)

class ActivationTests(unittest.TestCase):
    def test_only_under_target_gates_receive_activation_gradient(self):
        from models.pcdmoe import new_expert_activation_loss
        logits = torch.tensor([[0., -4.], [0., 0.]], requires_grad=True)
        loss = new_expert_activation_loss(logits, 1, .1)
        loss.backward()
        self.assertLess(float(logits.grad[0, 1]), 0)
        self.assertEqual(float(logits.grad[1, 1]), 0)
        with self.assertRaises(ValueError):
            new_expert_activation_loss(logits, 1, 1.0)



class RDCalibrationTests(unittest.TestCase):
    def test_reference_threshold_uses_minimum_detector_median_per_class(self):
        from engine.engine import Runner
        from main import setup_cfg
        runner = Runner.__new__(Runner)
        runner.cfg = setup_cfg("configs/datasets/cub200.yaml", "configs/trainers/pcdmoe_cub200_5shot.yaml")
        thresholds = []
        adapter = SimpleNamespace(descriptor_scores=lambda x, require_ready: x,
                                  set_expansion_threshold=thresholds.append)
        labels = torch.arange(100).repeat_interleave(3)
        scores = labels.float().reshape(-1, 1).repeat(1, 2)
        scores[0, 0] = 10000.
        # Every source in this class is covered, but no single detector
        # explains a majority of its sources.
        scores[-3:] = torch.tensor([[0., 99.], [99., 0.], [99., 99.]])
        runner._set_base_threshold(8, adapter, scores, labels)
        self.assertAlmostEqual(thresholds[0], float(torch.arange(100.).quantile(.95)), places=5)

    def test_relation_threshold_uses_only_reserved_base_support_sources(self):
        from engine.engine import Runner
        from main import setup_cfg

        runner = Runner.__new__(Runner)
        runner.device = "cpu"
        runner.cfg = setup_cfg("configs/datasets/cub200.yaml", "configs/trainers/pcdmoe_cub200_5shot.yaml")
        ids = torch.arange(10, 20)
        labels = torch.arange(2).repeat_interleave(5)
        runner.base_semantic_validation_split = {
            "support_source_ids": ids.tolist(), "support_shot": 5, "class_ids": [0, 1],
        }
        scores = torch.stack((labels.float(), labels.float() + 1), dim=1)
        rows = {"source_ids": ids, "labels": labels, "expert_in": scores}
        support, query, fit = object(), object(), object()

        def scan(loader):
            self.assertIs(loader, support)
            return {8: rows}

        runner.model_without_dp = SimpleNamespace(collect_blockwise_cls_features=scan)
        thresholds = []
        adapter = SimpleNamespace(descriptor_scores=lambda x, require_ready: x,
                                  set_expansion_threshold=thresholds.append,
                                  get_expansion_threshold=lambda: thresholds[-1])
        runner._moe_adapters = lambda: [(8, adapter)]
        report = runner._base_pcdmoe_thresholds(support, query, fit)
        self.assertAlmostEqual(report["thresholds"][8], .95)
        self.assertEqual(report["threshold_shots"], 5)
        rows["source_ids"] = ids.flip(0)
        with self.assertRaisesRegex(ValueError, "reserved Base source IDs"):
            runner._base_pcdmoe_thresholds(support, query, fit)

    def test_pcmoe_profiles_keep_base_holdout_thresholds_without_fold_data(self):
        from engine.engine import Runner
        from main import setup_cfg

        for dataset, trainer in (("cub200", "pcdmoe"), ("cub200", "pcdmoe_cub200_5shot"),
                                 ("cifar100", "pcdmoe_cifar100"), ("miniimagenet", "pcdmoe_miniimagenet")):
            with self.subTest(trainer=trainer):
                runner = Runner.__new__(Runner)
                runner.cfg = setup_cfg(f"configs/datasets/{dataset}.yaml", f"configs/trainers/{trainer}.yaml")
                runner._moe_adapters = lambda: [(8, SimpleNamespace(get_expansion_threshold=lambda: 1.75))]
                policy = runner._expansion_policy()
                self.assertEqual(policy["session_statistic"], "max_class_min_historical_rd_median_z")
                self.assertEqual(policy["expert_initialization"], "base_fomaml_layer_template")
                self.assertEqual(policy["rd_validation"], "source_exclusive_base_support_class_medians")
                self.assertEqual(policy["semantic_relation_transfer"]["version"], 4)
                report = runner._base_pcdmoe_thresholds(None, None, None)
                self.assertEqual(report["thresholds"], {8: 1.75})
                self.assertEqual(report["fold_calibration"], "disabled")
                runner.cfg.defrost()
                runner.cfg.TRAINER.BiMC.PCDMOE.RD_CALIBRATION_FOLDS = 3
                with self.assertRaisesRegex(ValueError, "RD_CALIBRATION_FOLDS"):
                    runner._expansion_policy()

    def test_class_holdout_fits_only_temporary_descriptors(self):
        from engine.engine import Runner

        rows = {"cls_in": torch.arange(4, dtype=torch.float32).reshape(-1, 1),
                "labels": torch.arange(4)}
        class Adapter:
            num_experts = 1
            def __init__(self):
                self.seen = torch.arange(4)
                self.threshold = None
            def freeze_all(self):
                pass
            def routing_outputs(self, values):
                logits = torch.zeros(values.size(0), 1)
                return logits, torch.ones_like(logits)
            def descriptor_scores(self, values, require_ready=True):
                return torch.where(torch.isin(values[:, 0].long(), self.seen), 1., 5.)[:, None]
            def set_expansion_threshold(self, threshold):
                self.threshold = threshold

        adapter = Adapter()
        trained = []
        runner = Runner.__new__(Runner)
        runner.device = "cpu"
        settings = SimpleNamespace(ROBUST_RD=True, RD_CALIBRATION_FOLDS=2,
                                   RD_MAX_FALSE_TRIGGER_RATE=.1)
        runner.cfg = SimpleNamespace(SEED=1, DATASET=SimpleNamespace(NUM_INC_SHOT=1, NUM_INC_CLS=1),
            TRAINER=SimpleNamespace(BiMC=SimpleNamespace(PCDMOE=settings,
                OPTIM=SimpleNamespace(BASE_DESCRIPTOR_EPOCHS=1))))
        runner.model_without_dp = SimpleNamespace(collect_blockwise_cls_features=lambda _: {0: rows})
        runner._moe_adapters = lambda: [(0, adapter)]
        def fit(clone, expert_id, values, epochs, sample_weights, calibration_values, calibration_weights):
            torch.testing.assert_close(calibration_weights, torch.ones(len(calibration_values)))
            self.assertIsNot(clone, adapter)
            clone.seen = values[:, 0].long()
            self.assertEqual(len(clone.seen), 3)
            self.assertTrue(torch.isin(calibration_values[:, 0].long(), clone.seen).all())
            trained.append(clone.seen.tolist())
        runner._train_descriptor = fit
        report = runner._base_pcdmoe_thresholds([], [], [])
        self.assertEqual(len(trained), 2)
        self.assertEqual(adapter.seen.tolist(), [0, 1, 2, 3])
        self.assertEqual(adapter.threshold, 1.)
        self.assertEqual(report[0]["selected"]["heldout_trigger_rate"], 1.)


class PerformanceAcceptanceTests(unittest.TestCase):
    def test_cub_target_includes_an_exact_match(self):
        from engine.engine import Runner
        from main import setup_cfg
        runner = Runner.__new__(Runner)
        runner.cfg = setup_cfg("configs/datasets/cub200.yaml", "configs/trainers/pcdmoe_cub200_5shot.yaml")
        settings = runner.cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE
        scores = settings.SESSION_BASELINE
        for index, score in enumerate(scores):
            acceptance = runner._report_performance_acceptance(index, {
                "mean_acc": score, "performance_drop": scores[0] - score,
                "average_accuracy": sum(scores[:index+1]) / (index+1),
                "task_acc": settings.TASK_BASELINE[index],
            })
            self.assertTrue(acceptance["passed"])
            self.assertEqual(acceptance["task_delta_pp"], [0.] * (index + 1))

    def test_reports_strict_current_and_final_pd_targets_without_raising(self):
        from engine.engine import Runner
        runner = Runner.__new__(Runner)
        settings = SimpleNamespace(ENABLE=True, SESSION_BASELINE=[86.35, 76.86],
                                   MAX_FINAL_PD=8., MIN_FINAL_AA=78.)
        runner.cfg = SimpleNamespace(TRAINER=SimpleNamespace(BiMC=SimpleNamespace(
            PERFORMANCE_ACCEPTANCE=settings)))
        cases = [
            (0, 86.35, 0., 86.35, ["Current"]),
            (0, 86.36, 0., 86.36, []),
            (1, 78.5, 8., 82., ["PD"]),
            (1, 77., 7.9, 77.9, ["AA"]),
            (1, 79., 7.36, 82., []),
        ]
        for session, current, pd, aa, missed in cases:
            with self.subTest(current=current, pd=pd, aa=aa):
                result = runner._report_performance_acceptance(session, {
                    "mean_acc": current, "performance_drop": pd, "average_accuracy": aa,
                })
                self.assertEqual(result["failed_targets"], missed)
                self.assertEqual(result["passed"], not missed)

        settings.CHECK_FINAL_PD = False
        result = runner._report_performance_acceptance(1, {
            "mean_acc": 77., "performance_drop": 10., "average_accuracy": 80.,
        })
        self.assertTrue(result["passed"])


class RDResponsibilityTests(unittest.TestCase):
    def test_fit_and_reference_weights_use_the_same_local_distribution(self):
        from models.pcdmoe import rd_responsibilities
        class Router:
            def routing_outputs(self, values):
                return values, values.softmax(-1)
        scores = torch.tensor([[3., 0.], [0., 3.]])
        weights = rd_responsibilities(Router(), scores, .5)
        torch.testing.assert_close(weights.sum(1), torch.ones(2))
        self.assertGreater(float(weights[0,0]), .99)
        self.assertGreater(float(weights[1,1]), .99)
        with self.assertRaises(ValueError):
            rd_responsibilities(Router(), scores, 0.)


class AuditedInitializationTests(unittest.TestCase):
    def test_imports_only_base_functional_parameters_and_checks_frozen_backbone(self):
        import copy
        import tempfile
        from pathlib import Path
        from engine.engine import Runner
        from test_risk_guided_moe import ready_adapter, make_bimc
        adapter = ready_adapter()
        model = make_bimc(adapter)
        model.register_parameter("backbone_weight", torch.nn.Parameter(torch.ones(1), requires_grad=False))
        runner = Runner.__new__(Runner)
        runner.model_without_dp = model
        runner._moe_adapters = lambda: [(0, adapter)]
        manifest = {"sessions": {"0": {}}}
        runner.data_manager = SimpleNamespace(get_support_manifest=lambda: manifest)
        state = copy.deepcopy(model.state_dict())
        key = "clip_model.visual.transformer.resblocks.0.moe_adapter.router.columns.0.bias"
        state[key].fill_(2.)
        descriptor_before = copy.deepcopy(adapter.descriptors[0].state_dict())
        payload = {"completed_session": 0, "support_manifest": manifest, "model_state": state}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pth"
            torch.save(payload, path)
            metadata = runner._initialize_base_adapters(path)
            self.assertEqual(len(metadata["sha256"]), 64)
            self.assertFalse(metadata["pseudo_query_independent_of_pretraining"])
            torch.testing.assert_close(adapter.router.columns[0].bias, torch.tensor([2.]))
            for name, value in adapter.descriptors[0].state_dict().items():
                torch.testing.assert_close(value, descriptor_before[name])
            payload["model_state"]["backbone_weight"].add_(1.)
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "Frozen CLIP differs"):
                runner._initialize_base_adapters(path)

    def test_shared_center_and_metric_match_manual_cosine_geometry(self):
        from models.pcdmoe import metric_unit
        x = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        metric = {"center": torch.tensor([.1, .2]), "matrix": torch.diag(torch.tensor([2., 3.])),
                  "version": 1}
        expected = torch.nn.functional.normalize(
            (torch.nn.functional.normalize(x, dim=-1) - metric["center"]) @ metric["matrix"], dim=-1)
        torch.testing.assert_close(metric_unit(x, metric), expected)
        metric_unit(x, metric).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


class BaseTransferTests(unittest.TestCase):
    def test_full_support_view_pooling_keeps_source_counts_and_meta_freezing(self):
        from models.pcdmoe import pool_source_views
        from test_risk_guided_moe import ready_adapter,make_bimc
        model=make_bimc(ready_adapter())
        model.clip_model.encode_image=lambda images:images
        model.cfg=SimpleNamespace(TRAINER=SimpleNamespace(BiMC=SimpleNamespace(
            PCDMOE=SimpleNamespace(PROTOTYPE_VIEWS=2))))
        inputs=torch.randn(4,8)
        batch={'image':inputs,'label':torch.tensor([0,0,1,1]),'source_ids':torch.arange(4)}
        cache=model.build_support_prototypes([batch],[0,1])
        self.assertEqual(cache['support_count'].tolist(),[2,2])
        with torch.no_grad():
            expected=pool_source_views(torch.stack((model.clip_model.encode_image(inputs),
                model.clip_model.encode_image(inputs.flip(-1))),dim=1))
        torch.testing.assert_close(cache['features'],expected)

        visual=VisionTransformer(4,2,8,1,1,4)
        adapter=VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=2)
        visual.transformer.resblocks[0].moe_adapter=adapter
        for d in adapter.descriptors:d.update_reference(torch.tensor([.09,.1,.11,.12]))
        for p in visual.parameters():p.requires_grad_(False)
        visual.eval()
        before={k:v.detach().clone() for k,v in visual.state_dict().items()}
        support=torch.randn(3,2,2,5,8)
        query=torch.randn(3,2,5,8)
        bank=torch.nn.functional.normalize(torch.randn(3,4),dim=-1)
        template=fit_expert_template(visual,0,adapter,support,query,bank,
            shot=1,way=2,episodes=2,inner_lr=.1,outer_lr=.001,seed=9,inner_steps=2)
        self.assertTrue(all(torch.isfinite(v).all() for v in template.values()))
        for k,v in visual.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)

    def test_layer_preservation_measures_softmax_mixture_change(self):
        adapter=VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=2)
        with torch.no_grad():
            for expert in adapter.experts:
                expert.c_proj.weight.zero_();expert.c_proj.bias.fill_(1.)
            for d in adapter.descriptors:d.update_reference(torch.tensor([.09,.1,.11,.12]))
        adapter.add_expert(1,anchor_expert_id=0,gate_bias_init=0.)
        means=torch.randn(3,8);variances=torch.ones_like(means)*.1
        # Identical nonzero experts change neither the historical mixture nor the feature.
        loss=adapter.old_feature_preservation_loss(means,variances,means,variances)
        self.assertLess(abs(float(loss)),1e-12)
        with torch.no_grad():adapter.experts[-1].c_proj.bias.zero_()
        # A zero-output new expert still steals historical mass through the denominator.
        loss=adapter.old_feature_preservation_loss(means,variances,means,variances)
        self.assertGreater(float(loss),0.)
        loss.backward()
        self.assertIsNotNone(adapter.experts[-1].c_proj.bias.grad)
        self.assertTrue(all(p.grad is None for p in adapter.experts[0].parameters()))

    def test_historical_classification_replays_all_seen_classes_and_detaches_bank(self):
        from models.pcdmoe import global_anchor_objective
        x=torch.tensor([[1.,.2],[.2,1.]],requires_grad=True)
        target=x.detach().clone().requires_grad_(True)
        bank=torch.tensor([[1.,0.],[0.,1.],[1.,1.]],requires_grad=True)
        ids=torch.tensor([3,7,11])
        keep,ce=global_anchor_objective(x,target,torch.tensor([3,7]),bank,ids,None,10.)
        (keep+ce).backward()
        self.assertGreater(float(x.grad.norm()),0.)
        self.assertIsNone(target.grad)
        self.assertIsNone(bank.grad)
        with self.assertRaises(ValueError):
            global_anchor_objective(x,target,torch.tensor([3,99]),bank,ids,None,10.)

    def test_final_refit_uses_full_base_sources_only_after_recipe_freezes(self):
        from engine.engine import Runner
        r=Runner.__new__(Runner)
        r.device='cpu'
        settings=SimpleNamespace(BASE_BANK_REFINEMENT=True,PURE_VISUAL_BANK=True,
                                 BASE_FINAL_REFIT_FULL_SUPPORT=True)
        r.cfg=SimpleNamespace(TRAINER=SimpleNamespace(BiMC=SimpleNamespace(PCDMOE=settings,PREC='fp32')))
        r.model_without_dp=SimpleNamespace(extract_img_feature=lambda x:x)
        r.parse_batch=lambda batch:batch
        r._class_heldout_recipe=lambda:{'selected':{'power':.5,'penalty':3.,'centering':1.},'recipe_sha256':'abc'}
        state={'class_ids':torch.arange(2),'class_index':torch.arange(2),
               'text_features':torch.eye(2),'description_proto':torch.eye(2)}
        extract=[(torch.tensor([[1.,.1],[1.,.2],[.1,1.],[.2,1.]]),torch.tensor([0,0,1,1]))]
        support=[(torch.tensor([[1.,.3],[.3,1.]]),torch.arange(2))]
        query=[(torch.tensor([[1.,.4],[.4,1.]]),torch.arange(2))]
        r._refine_base_bank(state,extract,support,query)
        self.assertEqual(state['support_count'].tolist(),[4,4])
        self.assertEqual(state['base_final_refit']['classifier_sources'],8)
        self.assertFalse(state['base_final_refit']['episodic_query_disjoint_from_final_base_training'])
        r._class_heldout_recipe=lambda:None
        with self.assertRaisesRegex(ValueError,'frozen class-heldout'):
            r._refine_base_bank(state,extract,support,query)

    def test_class_holdout_resets_rd_weights_without_touching_live_pool(self):
        import copy
        from models.pcdmoe import reset_validation_descriptors
        adapter = VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=2)
        before = {k:v.detach().clone() for k,v in adapter.state_dict().items()}
        for d in adapter.descriptors:d.update_reference(torch.tensor([.09,.1,.11,.12]))
        clone = copy.deepcopy(adapter)
        reset_validation_descriptors(clone)
        for d in clone.descriptors:self.assertFalse(d.is_ready())
        for index,d in enumerate(adapter.descriptors):
            self.assertTrue(d.is_ready())
            self.assertFalse(torch.equal(d.basis,clone.descriptors[index].basis))
        for key,value in before.items():
            if not key.startswith('descriptors.'):
                torch.testing.assert_close(adapter.state_dict()[key],value,rtol=0,atol=0)

    def test_base_transfer_trains_only_student_features_and_router(self):
        from models.pcdmoe import base_transfer_objective
        x = torch.randn(4,6,requires_grad=True)
        reference = torch.randn(4,6,requires_grad=True)
        bank = torch.randn(3,6,requires_grad=True)
        semantic = torch.randn(3,6,requires_grad=True)
        logits = torch.randn(4,2,requires_grad=True)
        loss,parts = base_transfer_objective(x,reference,bank,semantic,torch.tensor([0,1,2,0]),
            [{"logits":logits}],torch.tensor([0,1,0]),text_weight=.5,kd_weight=.5,routing_weight=.1)
        loss.backward()
        self.assertGreater(float(x.grad.norm()),0.)
        self.assertGreater(float(logits.grad.norm()),0.)
        for teacher in (reference,bank,semantic):self.assertIsNone(teacher.grad)
        self.assertEqual(set(parts),{"ce","kd","routing"})
        with self.assertRaises(ValueError):
            base_transfer_objective(x,reference,bank,semantic,torch.tensor([0,1,2,0]),[],None,
                                    text_weight=2.,kd_weight=.5,routing_weight=0.)


class FrozenRecipeTests(unittest.TestCase):
    def test_resume_checks_frozen_recipe_instead_of_legacy_query_fields(self):
        import copy
        from engine.engine import Runner
        r=Runner.__new__(Runner)
        r.cfg=SimpleNamespace(DATASET=SimpleNamespace(NUM_INC_SHOT=5))
        recipe={'recipe_sha256':'validated-source-recipe','selected':{'calibration':{'alpha':.2}}}
        validation={'method':'supervised_class_heldout_frozen_recipe','recipe':recipe,'deployment_shot':5}
        r._validate_frozen_calibration_resume(validation,.2,recipe)
        for key,value in [('deployment_shot',1),('method','legacy'),('recipe',{})]:
            invalid=copy.deepcopy(validation);invalid[key]=value
            with self.assertRaises(ValueError):r._validate_frozen_calibration_resume(invalid,.2,recipe)
        with self.assertRaises(ValueError):r._validate_frozen_calibration_resume(validation,.3,recipe)

    def test_recipe_rejects_wrong_shot_sources_and_supervised_overlap(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from models.pcdmoe import load_class_heldout_recipe
        manifest = {"sessions": {"0": [1, 2]}}
        payload = {"selected": {"power": .5, "penalty": 3., "centering": 1.,
            "proxy_query_independent_of_supervised_base_classes": True,
            "calibration": {"mode": "mixture", "alpha": .2, "temperature": .15, "top_k": 1}},
            "provenance": {"shot": 5, "official_test_used": False,
                "known_classes": [0, 1], "held_classes": [2],
                "manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recipe.json"
            path.write_text(json.dumps(payload))
            result = load_class_heldout_recipe(path, 5, manifest)
            self.assertEqual(result["selected"]["calibration"]["alpha"], .2)
            self.assertEqual(len(result["recipe_sha256"]), 64)
            with self.assertRaises(ValueError):
                load_class_heldout_recipe(path,5,manifest,prototype_views=2)
            for shot, sources in [(1, manifest), (5, {})]:
                with self.assertRaises(ValueError):
                    load_class_heldout_recipe(path, shot, sources)
            for key, value in [("held_classes", [1]), ("official_test_used", True)]:
                invalid = {**payload, "provenance": {**payload["provenance"], key: value}}
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    load_class_heldout_recipe(path, 5, manifest)


class DeploymentFusionTests(unittest.TestCase):
    def test_equal_deployment_fusion_preserves_the_base_training_alpha(self):
        from engine.engine import Runner

        runner = Runner.__new__(Runner)
        runner.device = "cpu"
        runner._semantic_retrieval_prior = lambda *_: (
            torch.tensor([[0.0, 1.0]]), torch.ones(1), torch.zeros(1, 1), torch.ones(1, 1),
        )
        support = torch.tensor([[1.0, 0.0]])
        base = {"image_proto": torch.eye(2), "description_proto": torch.eye(2),
                "semantic_calibration_alpha": 0.2}
        deployed, metadata = runner._semantic_guided_visual_prototype_calibration(
            support, support, [5], [base], deployment_prior_weight=0.5)
        original, default_metadata = runner._semantic_guided_visual_prototype_calibration(
            support, support, [5], [base])
        torch.testing.assert_close(deployed, torch.nn.functional.normalize(torch.tensor([[0.5, 0.5]])))
        torch.testing.assert_close(original, torch.nn.functional.normalize(torch.tensor([[0.8, 0.2]])))
        torch.testing.assert_close(metadata["alpha"], torch.tensor([0.5]))
        torch.testing.assert_close(default_metadata["alpha"], torch.tensor([0.2]))
        self.assertEqual(base["semantic_calibration_alpha"], 0.2)


class BilevelPrototypeTests(unittest.TestCase):
    def test_legacy_mixture_recovery_preserves_full_support_center(self):
        from models.bimc import recover_visual_center

        support = torch.nn.functional.normalize(torch.tensor([[1., 2., 0.], [0., 2., 1.]]), dim=-1)
        prior = torch.nn.functional.normalize(torch.tensor([[0., 1., 1.], [-2., 0., 1.]]), dim=-1)
        weights = torch.tensor([0.2, 0.1])
        mixed = torch.nn.functional.normalize(torch.lerp(support, prior, weights[:, None]), dim=-1)
        torch.testing.assert_close(recover_visual_center(mixed, prior, weights), support)

    def test_paired_anchor_delta_preserves_the_birth_center_when_encoder_is_unchanged(self):
        from models.bimc import align_visual_centers

        centers = torch.tensor([[0.6, 0.8, 0.], [0., 0., 1.]])
        original = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
        changed = torch.nn.functional.normalize(torch.tensor([[1., 0., 0.25], [0., 1., 0.]]), dim=-1)
        ids = torch.tensor([8, 3])
        torch.testing.assert_close(align_visual_centers(centers, ids, ids, original, original), centers)
        expected = torch.nn.functional.normalize(centers + changed - original, dim=-1)
        torch.testing.assert_close(align_visual_centers(centers, ids, ids, original, changed), expected)
        self.assertTrue(torch.equal(centers[0], torch.tensor([0.6, 0.8, 0.])))

    def test_bilevel_calibrates_visual_novel_centers_then_fuses_text_by_class(self):
        from models.bimc import bilevel_prototypes

        normalize = lambda x: torch.nn.functional.normalize(x, dim=-1)
        visual = normalize(torch.tensor([[1., 0., 0.], [0., 1., 0.], [0.2, 1., 0.3]]))
        prompt = normalize(visual.flip(-1))
        description = normalize(visual.roll(1, dims=-1))
        base = visual[:2]
        weights = (16 * (visual[2] @ base.T)).softmax(dim=-1)
        expected_visual = normalize(torch.cat(
            (base, (0.9 * visual[2] + 0.1 * (weights @ base)).unsqueeze(0))))
        expected_text = normalize(0.5 * prompt + 0.5 * description)
        actual = bilevel_prototypes(visual, prompt, description, base, torch.tensor([False, False, True]),
                                    visual_weight=0.1, text_weight=0.5, cross_modal_weight=0.3,
                                    similarity_scale=16.)
        torch.testing.assert_close(actual, normalize(0.7 * expected_visual + 0.3 * expected_text))


if __name__ == "__main__":
    unittest.main()


"""Contract tests for the shared readout, without benchmark data or pretrained weights."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from engine.engine import Runner
from models.bimc import BiMC
from models.clip.model import VisionTransformer, VisualMoEAdapter
from models.prototype_statistics import ConditionalVisualMap, fit_base_prior
from models.session_bank import SessionBank


class JointReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(82)
        self.t = F.normalize(torch.rand(4, 6), dim=1)
        self.prompt = F.normalize(torch.rand(2, 6), dim=1)
        self.base = F.normalize(torch.randn(4, 6), dim=1)
        self.metric = dict(matrix=self.spd(), center=torch.zeros(6))
        self.stats = dict(means=self.base, between=self.spd(), within=self.spd(), semantic_mix=.57)
        self.history = [dict(class_ids=[14, 8, 20, 17], text_features=self.t,
                             deployment=dict(image_proto=self.base, score_centers=self.base.clone(),
                                             base_metric=self.metric, statistics=self.stats,
                                             visual_relation_weight=torch.randn(6, 6) * .01))]

    @staticmethod
    def spd():
        x = torch.randn(6, 6)
        return x.T @ x + torch.eye(6)

    def test_compiled_map_matches_direct_noncommuting_covariances(self):
        mapper = ConditionalVisualMap(self.t, self.prompt, self.stats, self.metric)
        means = torch.rand(3, 6)
        counts = torch.tensor([2, 8, 4])
        rows = torch.tensor([1, 0, 1])
        m = self.metric["matrix"].double()
        expected = []
        for p, n, c in zip(means.double(), counts, rows):
            w = self.stats["within"].double() / n
            b = self.stats["between"].double() * mapper.variance[c]
            delta = (p - mapper.prior[c]) @ m @ torch.linalg.solve(b + w, w)
            expected.append(p - delta @ m.inverse())
        torch.testing.assert_close(mapper(means, counts, rows),
                                   F.normalize(torch.stack(expected).float(), dim=1), atol=2e-6, rtol=2e-5)

    def test_repeated_source_affects_neither_positive_nor_competitors(self):
        session = SessionBank(self.history, [7, 3], self.prompt)
        cache = dict(classes=torch.tensor([7, 3]), features=torch.randn(7, 6),
                     source_ids=torch.tensor([2, 18, 1, 5, 18, 4, 33]),
                     labels=torch.tensor([7, 3, 7, 3, 3, 3, 7]))
        bank = session.refresh(cache)
        self.assertEqual(len(bank["source_ids"]), 6)
        for i, source in enumerate(bank["source_ids"]):
            keep = cache["source_ids"] != source
            smaller = {k: v if k == "classes" else v[keep] for k, v in cache.items()}
            reduced = session.refresh(smaller)
            torch.testing.assert_close(bank["exclusive_centers"][i], reduced["global_full"][-2:])
        cache["labels"][4] = 7
        with self.assertRaisesRegex(ValueError, "conflicting"):
            session.refresh(cache)

    @staticmethod
    def make_vit():
        model = BiMC.__new__(BiMC)
        nn.Module.__init__(model)
        model.device = torch.device("cpu")
        clip = model.clip_model = nn.Module()
        vit = clip.visual = VisionTransformer(8, 4, 8, 3, 2, 6)
        adapter = VisualMoEAdapter(8, num_experts=2, reduction=2, descriptor_dim=4)
        for d in adapter.descriptors:
            d.update_reference(torch.tensor([.1, .11, .09, .1]))
        vit.transformer.resblocks[1].moe_adapter = adapter
        clip.encode_image = vit.forward
        clip.extract_reference_prefix_tokens = vit.reference_prefix_tokens
        clip.extract_img_feature_from_reference_prefix = vit.forward_from_reference_prefix
        model.requires_grad_(False)
        return model, adapter

    def test_vit_prefix_training_matches_deployment_and_only_new_parameters_learn(self):
        model, adapter = self.make_vit()
        adapter.add_expert(1, anchor_expert_id=0)
        adapter.set_newest_trainable(descriptor=False)
        model.eval()
        images = torch.randn(6, 3, 8, 8)
        labels, ids = torch.tensor([7, 3, 3, 7, 7, 3]), torch.arange(6)
        inputs = [dict(image=images, label=labels, source_id=ids)]
        session = SessionBank(self.history, [7, 3], self.prompt)
        cache = model.cache_support_prefixes(inputs, multiscale=True)
        self.assertEqual(len(cache[0].views), 4)
        bank = session.refresh(model.build_support_prototypes(cache, [7, 3]))
        current = model.training_readout(images)
        direct, _ = model.visual_readout(images)
        torch.testing.assert_close(current, direct)
        torch.testing.assert_close(bank["support_features"], direct)
        means = torch.stack([direct[labels == c].mean(0) for c in [7, 3]])
        deployment = dict(image_proto=F.normalize(means, dim=1),
                          estimated_proto=session.mapping(means, torch.tensor([3, 3]), torch.arange(2)))
        runner = Runner.__new__(Runner)
        runner._pcdmoe = lambda: SimpleNamespace(CONDITIONAL_PROTOTYPES=True, VISUAL_READOUT="multiscale")
        states = self.history + [dict(class_ids=[7, 3], text_features=self.prompt)]
        runner._freeze_scoring_rows(states, deployment, direct, labels, ids, means)
        torch.testing.assert_close(bank["global_full"][4:], deployment["score_centers"])
        torch.testing.assert_close(bank["global_full"][:4], self.base)
        logits = session.scores(current, bank, ids)
        F.cross_entropy(100 * logits, labels.eq(3).long() + 4).backward()
        for group in (adapter.experts[-1], adapter.router.columns[-1]):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in group.parameters()), 0.)
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))

    def test_prior_is_invariant_to_base_row_order_and_duplicate_prompts_are_safe(self):
        counts = torch.tensor([40, 31, 16, 26])
        self.t[1] = self.t[0]
        idx = torch.tensor([3, 0, 2, 1])

        def estimate(rows):
            stats = fit_base_prior(self.base[rows], counts[rows], self.t[rows],
                                   self.stats["within"], self.metric)
            return ConditionalVisualMap(self.t[rows], self.prompt, stats, self.metric)

        a, b = estimate(torch.arange(4)), estimate(idx)
        torch.testing.assert_close(a.prior, b.prior)
        torch.testing.assert_close(a.variance, b.variance)
        self.assertTrue(torch.isfinite(a.noise).all())

    def test_migration_refits_only_template_with_base_images(self):
        model, _ = self.make_vit()
        model.eval()
        model.base_enhanced_visual_prototype = self.base
        runner = Runner.__new__(Runner)
        runner.model = runner.model_without_dp = model
        runner.device = model.device
        options = SimpleNamespace(SEMANTIC_RELATION_TRANSFER=True, CONDITIONAL_PROTOTYPES=True,
                                  VISUAL_READOUT="multiscale", PROTOTYPE_VIEWS=2, META_EPISODES=2,
                                  META_INNER_STEPS=2, META_INNER_LR=.1, META_OUTER_LR=.0003,
                                  RELATION_EPOCHS=1, RELATION_LR=.001)
        trainer = SimpleNamespace(PREC="amp", PCDMOE=options, INCREMENTAL=SimpleNamespace(LOGIT_SCALE=100))
        runner.cfg = model.cfg = SimpleNamespace(SEED=1, TRAINER=SimpleNamespace(BiMC=trainer),
            DATALOADER=SimpleNamespace(TRAIN=SimpleNamespace(BATCH_SIZE_BASE=6)))
        state = self.history[0]
        state["class_ids"] = torch.tensor(state["class_ids"])
        runner._resume_state_dict_list = [state]
        runner.base_semantic_validation_split = dict(base_train_source_ids=range(16),
                                                    support_source_ids=range(16, 28), query_source_ids=range(28, 44))
        images = torch.randn(44, 3, 8, 8)
        runner.data_manager = SimpleNamespace(get_base_source_dataloader=lambda ids: [
            dict(image=images[ids], label=state["class_ids"][torch.tensor(list(ids)) % 4])])
        before = {k: v.clone() for k, v in model.state_dict().items()}
        runner._refresh_base_templates()
        runner._assert_moe_frozen("completed migration")
        self.assertIs(model.base_enhanced_visual_prototype, self.base)
        self.assertIn(1, state["pcdmoe_expert_templates"])
        torch.testing.assert_close(model.state_dict(), before)
        torch.testing.assert_close(state["deployment"]["score_centers"], self.base)

    def test_unidentifiable_between_class_signal_preserves_observations(self):
        self.stats["between"].zero_()
        mapper = ConditionalVisualMap(self.t, self.prompt, self.stats, self.metric)
        observed = torch.randn(2, 6)
        result = mapper(observed, torch.tensor([1, 5]), torch.arange(2))
        torch.testing.assert_close(result, F.normalize(observed, dim=1))

    def test_cifar_goal_tracks_actual_start_and_both_base_floors(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from utils.evaluator import report_fscil_goals
        out = StringIO()
        with redirect_stdout(out):
            report_fscil_goals("CIFAR100", [93.55] * 8 + [84.54], 92., version=14)
            report_fscil_goals("CIFAR100", [90.91] * 8 + [82.], 88.74, version=14)
            report_fscil_goals("CIFAR100", [93.55] * 8 + [84.55], 88.75, version=14)
        lines = out.getvalue().splitlines()
        self.assertIn("missed=final,PD ", lines[0])
        self.assertIn("missed=S0,Base ", lines[1])
        self.assertIn("missed=none ", lines[2])

    def test_goal_reporting_flags_lower_start_and_separates_base_regression(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from utils.evaluator import report_fscil_goals
        out = StringIO()
        with redirect_stdout(out):
            report_fscil_goals("CIFAR100", [86.] * 8 + [79.], 84.45)
            report_fscil_goals("MiniImagenet", [97.37] * 8 + [92.37], 95.67)
            report_fscil_goals("CUB200", [87.57] * 10 + [77.24], 82.16)
        lines = out.getvalue().splitlines()
        self.assertIn("missed=final,S0 ", lines[0])
        self.assertIn("base_regression=True", lines[0])
        self.assertIn("missed=none", lines[1])
        self.assertIn("missed=final ", lines[2])

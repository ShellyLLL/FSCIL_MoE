"""Synthetic integration test for the complete Base-to-Session-1 MoE lifecycle."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.engine import Runner
from models.bimc import BiMC, LayerExpansionDecision
from models.clip.model import VisualMoEAdapter


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.moe_adapter = VisualMoEAdapter(
            8, num_experts=2, reduction=2, descriptor_dim=1,
            descriptor_buffer_size=32, incremental_gate_bias_init=-1.0,
        )
        with torch.no_grad():
            for expert in self.moe_adapter.experts:
                expert.c_proj.weight.zero_()
                expert.c_proj.bias.zero_()

    def forward_dual(self, adapted, reference):
        residual, aux = self.moe_adapter(adapted, route_input=reference)
        return adapted + residual, reference, aux


class TinyCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Module()
        self.visual.transformer = nn.Module()
        self.visual.transformer.resblocks = nn.ModuleList([TinyBlock(), TinyBlock()])

    def extract_reference_prefix_tokens(self, images):
        return images.detach().unsqueeze(1)

    def extract_img_feature_from_reference_prefix(self, prefix, return_moe_aux=False):
        return self.encode_image(prefix[:, 0, :], return_moe_aux=return_moe_aux)

    def encode_image(self, images, return_moe_aux=False, return_reference=False):
        tokens = torch.stack([images.float(), images.float().roll(1, dims=-1)], dim=0)
        reference = tokens.detach()
        aux = []
        for block in self.visual.transformer.resblocks:
            tokens, reference, item = block.forward_dual(tokens, reference)
            aux.append(item)
        adapted = F.normalize(tokens[0], dim=-1)
        reference_feature = F.normalize(reference[0], dim=-1)
        if return_reference and return_moe_aux:
            return adapted, reference_feature, aux
        if return_reference:
            return adapted, reference_feature
        if return_moe_aux:
            return adapted, aux
        return adapted


def make_batch(class_id, vector, source, count=8):
    generator = torch.Generator().manual_seed(source)
    images = vector.reshape(1, 8).repeat(count, 1)
    images = images + torch.randn(images.shape, generator=generator) * 0.03
    return {
        "image": images,
        "label": torch.full((count,), class_id, dtype=torch.long),
        "source_ids": torch.arange(source * 100, source * 100 + count),
    }


class CheckpointSourceIdentityTests(unittest.TestCase):
    def test_base_reference_subset_and_feature_anchors_validate_against_full_manifest(self):
        # Base RD calibration intentionally retains only a balanced holdout
        # subset, while final-feature anchors are selected from all Base
        # support sources. Both sets must belong to the manifest, but need
        # not be subsets of one another.
        source_to_class = {10: 0, 11: 0, 20: 1, 21: 1}
        reference_sources = Runner._validate_checkpoint_source_rows(
            0, source_to_class, torch.tensor([10, 20]), torch.tensor([0, 1]),
            "reference CLS cache",
        )
        anchor_sources = Runner._validate_checkpoint_source_rows(
            0, source_to_class, torch.tensor([11, 21]), torch.tensor([0, 1]),
            "final feature anchors",
        )
        self.assertEqual(reference_sources, {10, 20})
        self.assertEqual(anchor_sources, {11, 21})
        self.assertTrue(reference_sources.isdisjoint(anchor_sources))
        with self.assertRaisesRegex(ValueError, "outside its support manifest"):
            Runner._validate_checkpoint_source_rows(
                0, source_to_class, torch.tensor([10, 99]), torch.tensor([0, 0]),
                "Base reference CLS cache",
            )

    def test_rejects_anchor_sources_outside_manifest(self):
        source_to_class = {10: 0, 20: 1}
        with self.assertRaisesRegex(ValueError, "outside its support manifest"):
            Runner._validate_checkpoint_source_rows(
                0, source_to_class, torch.tensor([10, 99]), torch.tensor([0, 1]),
                "final feature anchors",
            )

    def test_rejects_source_label_mismatch_against_manifest(self):
        source_to_class = {10: 0, 20: 1}
        with self.assertRaisesRegex(ValueError, "labels disagree"):
            Runner._validate_checkpoint_source_rows(
                0, source_to_class, torch.tensor([10, 20]), torch.tensor([1, 0]),
                "reference CLS cache",
            )


class SessionLifecycleTests(unittest.TestCase):
    def test_relation_diagnostics_share_features_and_never_select_using_test_accuracy(self):
        from utils.evaluator import AccuracyEvaluator

        runner = Runner.__new__(Runner)
        runner.device = "cpu"
        runner.evaluator = AccuracyEvaluator([[7, 3]])
        images = torch.eye(2)
        batch = {"image": images, "label": torch.tensor([7, 3])}
        runner.data_manager = SimpleNamespace(get_dataloader=lambda *args, **kwargs: [batch])
        encoded = []

        def encode(values):
            encoded.append(values)
            return values

        runner.model_without_dp = SimpleNamespace(extract_img_feature=encode)
        result = runner.inference_task_bilevel(0, {
            "class_ids": torch.tensor([7, 3]), "image_proto": images.flip(0),
            "diagnostic_raw_centers": images, "relation_geometry": {},
        })
        self.assertEqual(len(encoded), 1)
        self.assertEqual(result["relation_diagnostics"]["raw_acc"], 100.)
        self.assertEqual(result["relation_diagnostics"]["delta_pp"], -100.)
        self.assertEqual(result["mean_acc"], 0.)

    def test_base_training_fits_relation_weight_with_frozen_moe(self):
        settings = SimpleNamespace(SEMANTIC_RELATION_TRANSFER=True, BASE_SEMANTIC_CE_WEIGHT=.5,
                                   BASE_VISUAL_GEOMETRY_WEIGHT=1.0, RELATION_EPOCHS=2,
                                   RELATION_LR=.03, PROTOTYPE_VIEWS=2)
        cfg = SimpleNamespace(
            TRAINER=SimpleNamespace(BiMC=SimpleNamespace(
                VISUAL_MOE=SimpleNamespace(ENABLE=True, NUM_BASE_EXPERTS=2), PCDMOE=settings,
                OPTIM=SimpleNamespace(BASE_EPOCHS=1), LOSS=SimpleNamespace(),
                INCREMENTAL=SimpleNamespace(LOGIT_SCALE=5.0))),
            DATALOADER=SimpleNamespace(TRAIN=SimpleNamespace(BATCH_SIZE_BASE=8)),
        )
        model = BiMC.__new__(BiMC)
        nn.Module.__init__(model)
        model.cfg, model.device, model.clip_model = cfg, torch.device("cpu"), TinyCLIP()
        model.clip_model.logit_scale = nn.Parameter(torch.tensor(2.0))
        model._apply_freeze_policy()
        runner = Runner.__new__(Runner)
        runner.cfg, runner.device = cfg, model.device
        runner.model = runner.model_without_dp = model
        support = [make_batch(0, torch.eye(8)[0], 10), make_batch(1, torch.eye(8)[1], 20)]
        state = {"class_ids": torch.arange(2), "reference_image_proto": torch.eye(8)[:2],
                 "text_features": F.normalize(torch.eye(8)[:2] + .3, dim=-1)}
        # RD training has its own lifecycle coverage below.
        runner._train_base_descriptors = lambda *args: None
        runner.train_base_task(state, support, support)
        model.eval()
        runner._refine_base_bank(state, support, None, None)
        self.assertEqual(state["support_count"].tolist(), [8, 8])
        self.assertEqual(state["prototype_calibration"], "semantic_relation_transfer")
        self.assertEqual(state["base_bank_refinement"]["family"], "shared_visual")
        self.assertTrue(torch.linalg.eigvalsh(state["base_metric"]["matrix"]).gt(0).all())
        self.assertFalse(state["visual_relation_weight"].requires_grad)
        self.assertFalse(torch.equal(state["visual_relation_weight"], torch.eye(8)))
        self.assertIsNone(model.clip_model.logit_scale.grad)

    def test_large_base_anchor_selection_is_bounded_and_uses_same_hash_rule(self):
        import numpy as np
        import hashlib
        from torch.utils.data import DataLoader,Dataset
        class Large(Dataset):
            source_ids=np.arange(5000)
            labels=np.repeat([0,1],2500)
            def __len__(self):return len(self.labels)
            def __getitem__(self,i):
                return {'image':torch.arange(8).float()+i/5000.,'label':int(self.labels[i]),'source_ids':i}
        cfg=SimpleNamespace(TRAINER=SimpleNamespace(BiMC=SimpleNamespace(
            VISUAL_MOE=SimpleNamespace(ENABLE=True,FEATURE_SPACE_ANCHORS_PER_CLASS=2))))
        model=BiMC.__new__(BiMC);nn.Module.__init__(model)
        model.cfg=cfg;model.device='cpu';model.clip_model=TinyCLIP()
        runner=Runner.__new__(Runner);runner.cfg=cfg;runner.device='cpu'
        runner.model=runner.model_without_dp=model
        count=[];original=model.extract_reference_prefix_tokens
        def encoded(images):count.append(len(images));return original(images)
        model.extract_reference_prefix_tokens=encoded
        data=Large();record=runner._collect_final_feature_anchors(DataLoader(data,batch_size=64),0)
        expected=[]
        for cid in [0,1]:
            rows=np.flatnonzero(data.labels==cid).tolist()
            rows.sort(key=lambda row:hashlib.sha256(f'fscil-feature-anchor:0:{cid}:{row}'.encode()).digest())
            expected.extend(rows[:2])
        self.assertEqual(record['source_ids'].tolist(),expected)
        self.assertEqual(sum(count),4)

    def test_base_to_incremental_session_trains_migrated_experts_and_freezes(self):
        for use_relation in (False, True):
            with self.subTest(semantic_relation_transfer=use_relation):
                self._check_base_to_incremental_session(use_relation)

    def _check_base_to_incremental_session(self, use_relation):
        torch.manual_seed(23)
        optim = SimpleNamespace(
            BASE_DESCRIPTOR_EPOCHS=8, LR_DESCRIPTOR=0.01,
            LR_INCREMENTAL_EXPERT=0.01, LR_INCREMENTAL_ROUTER=0.01,
            WEIGHT_DECAY=0.0,
        )
        inc = SimpleNamespace(
            EPOCHS=2, LOGIT_SCALE=20.0, L2SP_WEIGHT=1e-3,
            FEATURE_SPACE_PRESERVATION_WEIGHT=1.0, RD_WEIGHT=1.0, HISTORICAL_CE_WEIGHT=1.0,
        )
        moe = SimpleNamespace(
            ENABLE=True, NUM_BASE_EXPERTS=2, DESCRIPTOR_RESIDUAL_RANK=2,
            DESCRIPTOR_DENOISE_SCALE=0.02, DESCRIPTOR_RESIDUAL_WEIGHT=1e-3,
            INCREMENTAL_GATE_BIAS_INIT=-4.0, INCREMENTAL_DROPOUT=0.0,
            SEMANTIC_TEMPERATURE=0.07, SEMANTIC_CALIBRATION_MAX_ALPHA=0.5,
            PROTOTYPE_RELIABILITY_K=5.0, FEATURE_SPACE_ANCHORS_PER_CLASS=2,
            FEATURE_SPACE_ANCHOR_BATCH_SIZE=8, FEATURE_SPACE_MIN_COSINE=0.0,
            FEATURE_SPACE_MAX_ACCURACY_DROP=100.0,
        )
        cfg = SimpleNamespace(
            TRAINER=SimpleNamespace(BiMC=SimpleNamespace(
                VISUAL_MOE=moe, OPTIM=optim, INCREMENTAL=inc,
                PCDMOE=SimpleNamespace(SEMANTIC_RELATION_TRANSFER=use_relation),
            )),
            DATASET=SimpleNamespace(NUM_INC_CLS=2),
            SEED=1,
        )
        model = BiMC.__new__(BiMC)
        nn.Module.__init__(model)
        model.cfg, model.device, model.clip_model = cfg, torch.device("cpu"), TinyCLIP()
        model._apply_freeze_policy()

        runner = Runner.__new__(Runner)
        runner.cfg, runner.device = cfg, torch.device("cpu")
        runner.model = runner.model_without_dp = model
        runner._text_prototypes = lambda _names, ids: (
            F.normalize(torch.eye(8)[torch.as_tensor(ids, dtype=torch.long)], dim=-1),
            F.normalize(torch.eye(8)[torch.as_tensor(ids, dtype=torch.long)], dim=-1),
        )

        @torch.no_grad()
        def build_stats(names, loader, class_ids):
            _, labels, visual, reference = model.inference_all_img_feature(loader)
            ids = torch.as_tensor(class_ids, dtype=torch.long)
            semantic, _ = runner._text_prototypes(names, ids)
            counts = torch.stack([labels.eq(int(cid)).sum() for cid in ids])
            return {
                "class_ids": ids, "image_proto": visual,
                "reference_image_proto": reference, "text_features": semantic,
                "description_proto": semantic.clone(), "support_count": counts,
            }
        model.build_task_statistics = build_stats

        base = make_batch(0, torch.tensor([1.,0.,0.,0.,0.,0.,0.,0.]), 10)
        runner._train_base_descriptors([base], [base])
        with torch.no_grad():
            adapted, _, reference = model.extract_img_feature_train(
                base["image"], return_reference=True
            )
        semantic = F.normalize(torch.eye(8)[[0]], dim=-1)
        base_state = {
            "class_ids": torch.tensor([0]),
            "image_proto": F.normalize(adapted.mean(0, keepdim=True), dim=-1),
            "reference_image_proto": F.normalize(reference.mean(0, keepdim=True), dim=-1),
            "text_features": semantic, "description_proto": semantic,
            "support_count": torch.tensor([8]),
            # Production Base sessions set this after the independent
            # pseudo-incremental Support/Query calibration stage.
            "semantic_calibration_alpha": 0.0,
            "semantic_calibration_validation": {"available": True, "selected_alpha": 0.0},
            "anchor_by_block": runner._collect_class_anchors([base]),
            "final_feature_anchors": runner._collect_final_feature_anchors([base], 0),
            "creation_session": 0,
        }
        if use_relation:
            base_state["visual_relation_weight"] = torch.eye(8)

            def build_frozen_stats(names, loader, class_ids):
                runner._assert_moe_frozen("test Support feature extraction")
                self.assertFalse(model.training)
                return build_stats(names, loader, class_ids)

            model.build_task_statistics = build_frozen_stats

        def check_graph(result, historical_states, class_ids, support):
            if not use_relation:
                return
            state = result["task_state"]
            self.assertEqual(state["prototype_calibration"], "semantic_relation_transfer")
            self.assertIsNone(result["semantic_prototype"])
            expected = model.build_support_prototypes(support, class_ids)["visual_prototypes"]
            torch.testing.assert_close(state["image_proto"], expected)
            merged = runner._semantic_relation_classifier(historical_states + [state])
            all_ids = torch.cat([item["class_ids"] for item in historical_states] + [state["class_ids"]])
            torch.testing.assert_close(merged["class_ids"], all_ids.sort().values)
            raw = torch.cat([item["image_proto"] for item in historical_states] + [expected])
            torch.testing.assert_close(merged["diagnostic_raw_centers"], raw)
            self.assertLessEqual(float((merged["image_proto"] - raw).norm(dim=1).max()), .10001)
            self.assertNotIn("text_features", merged)

        # A REUSE-only Session must preserve the original five-shot prototype
        # exactly; it must not replace it with the compact feature-anchor mean.
        original_base_prototype = base_state["image_proto"].clone()
        def force_reuse(_self, block_idx, feature_map, class_ids):
            count = int(feature_map[int(block_idx)]["cls_in"].size(0))
            return LayerExpansionDecision(int(block_idx), False, 0.2, 1.0, 0, count)
        model.plan_layer_expansion = force_reuse.__get__(model, BiMC)
        support = [make_batch(1, torch.tensor([0.,1.,0.,0.,0.,0.,0.,0.]), 20),
                   make_batch(2, torch.tensor([0.,0.,1.,0.,0.,0.,0.,0.]), 30)]
        def unused_training_batches():
            self.fail("A reuse-only Session requested augmented RD fitting data")
            yield

        reuse_result = runner.train_incremental_task(
            1, unused_training_batches(), support, [1,2], ["novel_a", "novel_b"], [base_state],
        )
        self.assertEqual(len(reuse_result["expanded"]), 0)
        self.assertEqual(len(reuse_result["reused"]), 2)
        torch.testing.assert_close(base_state["image_proto"], original_base_prototype, rtol=0, atol=0)
        self.assertNotIn("refreshed_old_states", reuse_result)
        check_graph(reuse_result, [base_state], [1, 2], support)

        # Force the two layer decisions only in this integration test; the
        # numeric Session-mean Z boundary is independently tested in unit tests.
        sequential_checks = []
        def force_expand(_self, block_idx, feature_map, class_ids):
            if int(block_idx) == 1:
                previous = model.clip_model.visual.transformer.resblocks[0].moe_adapter
                self.assertEqual(previous.num_experts, 3)
                self.assertTrue(previous.descriptors[-1].is_ready())
                self.assertTrue(all(not parameter.requires_grad for parameter in previous.parameters()))
                sequential_checks.append("block0_trained_and_frozen_before_block1_decision")
            count = int(feature_map[int(block_idx)]["cls_in"].size(0))
            return LayerExpansionDecision(
                int(block_idx), True, 2.0, 1.0, 0, count,
                class_diagnostics={1: {"median_best_z": 2.0, "class_novelty_z": 2.0},
                                   2: {"median_best_z": 0.5, "class_novelty_z": 0.5}},
                session_score=2.0)
        model.plan_layer_expansion = force_expand.__get__(model, BiMC)

        cfg.TRAINER.BiMC.PCDMOE.ROBUST_RD = True
        cfg.TRAINER.BiMC.PCDMOE.ACTIVATION_WEIGHT = 0.05
        cfg.TRAINER.BiMC.PCDMOE.ACTIVATION_TARGET_MASS = 0.1
        train_descriptor = runner._train_descriptor

        def check_rd_phase(adapter, expert_id, *args, **kwargs):
            self.assertFalse(any(p.requires_grad for p in adapter.experts.parameters()))
            self.assertFalse(any(p.requires_grad for p in adapter.router.parameters()))
            return train_descriptor(adapter, expert_id, *args, **kwargs)

        runner._train_descriptor = check_rd_phase
        historical = {name: p.detach().clone() for name, p in model.named_parameters()}
        moe.FEATURE_SPACE_HARD_ADMISSION = False
        runner.data_manager = SimpleNamespace(get_base_source_dataloader=lambda: None)
        runner._base_reference_feature_diagnostics = lambda _: {
            "available": True, "within_target": False,
        }
        runner._historical_feature_anchor_diagnostics = lambda _, entry_features=None: {
            "available": True, "within_target": False,
        }

        def unexpected_admission(*args, **kwargs):
            self.fail("Diagnostic-only drift must leave the trained expert deployed.")

        runner._admit_incremental_expert = unexpected_admission
        if use_relation:
            settings = cfg.TRAINER.BiMC.PCDMOE
            settings.CONDITIONAL_PROTOTYPES = True
            settings.VISUAL_READOUT = "multiscale"
            settings.BASE_SEMANTIC_CE_WEIGHT = .5
            model.template = ["a photo of a {}."]
            model.inference_text_feature = lambda names, template, first: (
                F.normalize(torch.ones(len(names), 8) + .1 * torch.eye(8)[first:first+len(names)], dim=1), None)
            base_state["base_metric"] = dict(matrix=torch.eye(8), center=torch.zeros(8))
            # TinyCLIP consumes vectors. Exercise the real source-exclusive path
            # using four identity views and the same deployment schema.
            model.multiscale_views = lambda x: (x, x, x, x)
            base_state["deployment"] = dict(
                base_metric=base_state["base_metric"], visual_relation_weight=torch.eye(8),
                image_proto=base_state["image_proto"], score_centers=base_state["image_proto"],
                statistics=dict(means=base_state["image_proto"], between=torch.eye(8),
                                within=torch.eye(8), semantic_mix=0.))
        novel_a = make_batch(1, torch.tensor([0.,1.,0.,0.,0.,0.,0.,0.]), 20)
        novel_b = make_batch(2, torch.tensor([0.,0.,1.,0.,0.,0.,0.,0.]), 30)
        result = runner.train_incremental_task(
            1, [novel_a, novel_b], [novel_a, novel_b], [1,2],
            ["novel_a", "novel_b"], [base_state],
        )
        self.assertEqual(len(result["expanded"]), 2)
        if use_relation:
            for info in result["training"].values():
                self.assertTrue(all(value > 0 for value in info["semantic_ce_loss"]))
        self.assertFalse(result["feature_space_acceptance"]["within_target"])
        self.assertFalse(result["historical_feature_space_acceptance"]["within_target"])
        self.assertEqual(sequential_checks, ["block0_trained_and_frozen_before_block1_decision"])
        self.assertEqual(result["task_state"]["class_ids"].tolist(), [1,2])
        torch.testing.assert_close(base_state["image_proto"], original_base_prototype, rtol=0, atol=0)
        self.assertNotIn("refreshed_old_states", result)
        check_graph(result, [base_state], [1, 2], [novel_a, novel_b])
        for name, parameter in model.named_parameters():
            if name in historical:
                torch.testing.assert_close(parameter, historical[name], rtol=0, atol=0)
        self.assertTrue(all(
            item["expert_anchor_id"] == item["descriptor_anchor_id"]
            for item in result["expanded"]
        ))
        for _, adapter in runner._moe_adapters():
            self.assertEqual(adapter.num_experts, 3)
            self.assertTrue(all(not p.requires_grad for p in adapter.parameters()))
            with torch.no_grad():
                _, weights = adapter.routing_outputs(torch.zeros(1, adapter.router.dim))
            self.assertEqual(weights.shape, (1, 3))
            self.assertGreater(weights[0, 2].item(), 0.0)
        for history in result["training"].values():
            activation = history["triggered_class_activation"]
            self.assertEqual(activation["classes"], [1])
            self.assertGreater(activation["mean_after"], activation["mean_before"])
            self.assertEqual(history["classification_samples_per_epoch"], [16,16])
            self.assertEqual(len(history["l2sp_loss"]), 2)
            self.assertEqual(len(history["ce_loss"]), 2)
            self.assertEqual(len(history["feature_space_loss"]), 2)
            self.assertEqual(len(history["historical_ce_loss"]), 2)
            self.assertEqual(len(history["routing_preservation_loss"]), 2)
            self.assertEqual(len(history["layer_feature_preservation_loss"]), 2)
            self.assertEqual(
                history["prototype_refresh_policy"],
                "rebuild_source_exclusive_support_bank_before_every_optimizer_update",
            )
            self.assertEqual(history["prototype_feature_mode"], "deterministic_eval_with_query_gradients")
            self.assertEqual(history["prototype_refreshes_per_epoch"], [2,2])
            self.assertEqual(history["prototype_encoder_steps_per_epoch"], [[0,1],[2,3]])
            self.assertEqual(history["historical_anchor_source"], "replayed_current_upstream_adapters")
            self.assertEqual(history["historical_anchor_sample_count"], 2)
            self.assertNotIn("rd_loss", history)
            self.assertGreaterEqual(history["rd_effective_reference_count"], 1.0)

        # A second Session must detect and migrate from the already deployed
        # incremental generation, not assume that all anchors are Base experts.
        cfg.TRAINER.BiMC.PCDMOE.ACTIVATION_WEIGHT = 0.0
        def expand_from_generation_two(_self, block_idx, feature_map, class_ids):
            count = int(feature_map[int(block_idx)]["cls_in"].size(0))
            return LayerExpansionDecision(int(block_idx), True, 2.5, 1.0, 2, count)
        model.plan_layer_expansion = expand_from_generation_two.__get__(model, BiMC)
        novel_c = make_batch(3, torch.tensor([0.,0.,0.,1.,0.,0.,0.,0.]), 40)
        novel_d = make_batch(4, torch.tensor([0.,0.,0.,0.,1.,0.,0.,0.]), 50)
        if use_relation:
            # The session loop publishes scoring rows between training calls.
            first = result["task_state"]
            first["deployment"] = dict(image_proto=first["image_proto"],
                                       estimated_proto=first["image_proto"],
                                       score_centers=first["image_proto"])
        result2 = runner.train_incremental_task(
            2, [novel_c, novel_d], [novel_c, novel_d], [3,4],
            ["novel_c", "novel_d"], [base_state, result["task_state"]],
        )
        self.assertEqual(len(result2["expanded"]), 2)
        self.assertTrue(all(item["expert_anchor_id"] == 2 for item in result2["expanded"]))
        self.assertTrue(all(item["descriptor_anchor_id"] == 2 for item in result2["expanded"]))
        check_graph(result2, [base_state, result["task_state"]], [3, 4], [novel_c, novel_d])
        for history in result2["training"].values():
            self.assertEqual(history["historical_anchor_source"], "replayed_current_upstream_adapters")
            self.assertEqual(history["historical_anchor_sample_count"], 6)
        for _, adapter in runner._moe_adapters():
            self.assertEqual(adapter.num_experts, 4)
            self.assertTrue(all(not p.requires_grad for p in adapter.parameters()))


if __name__ == "__main__":
    unittest.main()

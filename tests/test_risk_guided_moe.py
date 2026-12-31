"""Regression tests for unified Softmax routing and sample-wise RD expansion."""
import unittest
import tempfile
import random
import copy
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
from utils.evaluator import AccuracyEvaluator
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets.data_manager import DatasetManager
from engine.engine import Runner
from main import setup_cfg
from models.bimc import BiMC
from models.clip.model import VisualMoEAdapter, VisionTransformer

def ready_adapter():
    a=VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=4)
    for d in a.descriptors: d.update_reference(torch.tensor([.1,.11,.09,.1]))
    return a

def make_bimc(adapter):
    m=BiMC.__new__(BiMC); nn.Module.__init__(m)
    block=nn.Module(); block.moe_adapter=adapter
    tr=nn.Module(); tr.resblocks=nn.ModuleList([block])
    vis=nn.Module(); vis.transformer=tr; vis.output_dim=8
    m.clip_model=nn.Module(); m.clip_model.visual=vis; m.device=torch.device("cpu")
    return m


def make_checkpoint_task_state(class_id, source_ids, session_id):
    class_ids=torch.tensor([int(class_id)],dtype=torch.long)
    labels=torch.full((len(source_ids),),int(class_id),dtype=torch.long)
    proto=F.normalize(torch.randn(1,8),dim=-1)
    semantic=F.normalize(torch.randn(1,8),dim=-1)
    route_mean=torch.randn(1,8)
    route_var=torch.rand(1,8)+0.1
    expert_mean=torch.randn(1,8)
    expert_var=torch.rand(1,8)+0.1
    sources=torch.tensor(source_ids,dtype=torch.long)
    return {
        "class_ids":class_ids,
        "image_proto":proto,
        "reference_image_proto":F.normalize(torch.randn(1,8),dim=-1),
        "text_features":semantic,
        "description_proto":semantic.clone(),
        "support_count":torch.tensor([len(source_ids)],dtype=torch.long),
        "semantic_calibration_alpha":0.2,
        "semantic_calibration_validation":{
            "available":True,"selected_alpha":0.2,"support_shot":1,"query_shot":1,
            "support_count":1,"query_count":1,"base_class_count":1,
            "validation_accuracy":0.5,
            "candidate_results":[
                {"alpha":0.0,"query_accuracy":0.4},
                {"alpha":0.2,"query_accuracy":0.5},
            ],
        },
        "calibration_alpha":torch.tensor([0.2]),
        "semantic_confidence":torch.tensor([0.5]),
        "encoder_version":0,
        "creation_session":int(session_id),
        "anchor_by_block":{0:{
            "class_ids":class_ids.clone(),
            "route_mean":route_mean,
            "route_var":route_var,
            "expert_mean":expert_mean,
            "expert_var":expert_var,
        }},
        "reference_cls_by_block":{0:{
            "cls_in":torch.randn(len(source_ids),8),
            "labels":labels.clone(),
            "source_ids":sources.clone(),
        }},
        "final_feature_anchors":{
            "prefix_tokens":torch.randn(len(source_ids),1,8),
            "final_features":F.normalize(torch.randn(len(source_ids),8),dim=-1),
            "source_ids":sources.clone(),
            "labels":labels.clone(),
            "class_ids":class_ids.clone(),
            "session_id":int(session_id),
        },
    }


def make_checkpoint_manifest():
    return {
        "version":1,"dataset_name":"cub200","seed":1,
        "sessions":{"0":{"0":[10,11,12,13]},"1":{"1":[20,21]}},
    }


class FakeCheckpointDataManager:
    def __init__(self, manifest=None):
        self.num_tasks=2
        self.class_index_in_task=[np.asarray([0]),np.asarray([1])]
        self.class_names=["base","novel"]
        self.support_manifest=manifest or make_checkpoint_manifest()

    def _validate_support_manifest(self, manifest):
        if manifest.get("version") != 1 or manifest.get("dataset_name") != "cub200":
            raise ValueError("invalid synthetic support manifest")
        expected=[{"0"},{"1"}]
        sessions=manifest.get("sessions",{})
        for index,classes in enumerate(expected):
            current=sessions.get(str(index))
            if not isinstance(current,dict) or set(current) != classes:
                raise ValueError("synthetic support manifest class mismatch")
        all_sources=[
            int(source)
            for session in sessions.values()
            for sources in session.values()
            for source in sources
        ]
        if len(all_sources) != len(set(all_sources)):
            raise ValueError("synthetic support manifest source reuse")

    def load_support_manifest(self, manifest):
        self._validate_support_manifest(manifest)
        self.support_manifest_seed=int(manifest.get("seed",1))
        self.support_manifest=manifest

    def get_support_manifest(self):
        return self.support_manifest

    def get_base_source_dataloader(self, source_ids):
        return []

    def build_base_semantic_validation_split(self, support_shot, query_shot):
        if int(support_shot) != 1 or int(query_shot) != 1:
            raise ValueError("synthetic checkpoint test expects one-shot Support and Query")
        return {
            "protocol_version":1,
            "support_shot":1,
            "query_shot":1,
            "class_ids":[0],
            "base_train_source_ids":[10,11],
            "support_source_ids":[12],
            "query_source_ids":[13],
        }

    def get_dataloader(self, *args, **kwargs):
        return []


class UnifiedDynamicMoETests(unittest.TestCase):
    def test_new_router_initialization_is_bounded_on_historical_anchors(self):
        adapter = ready_adapter()
        adapter.add_expert(session_id=1, anchor_expert_id=0, gate_bias_init=-4)
        adapter.freeze_all()
        historical = torch.eye(8)[:3]
        triggered = torch.ones(4, 8)
        old_logits, old_weights = adapter.routing_outputs(historical)
        before = adapter.routing_outputs(triggered)[1][:, -1]
        adapter.initialize_new_router(triggered, historical, 0.1)
        logits, weights = adapter.routing_outputs(historical)
        self.assertTrue(torch.equal(logits[:, :-1], old_logits[:, :-1]))
        self.assertTrue((weights[:, -1] <= old_weights[:, -1] + 1e-7).all())
        after = adapter.routing_outputs(triggered)[1][:, -1]
        self.assertTrue((after > before).all())
        torch.testing.assert_close(after, torch.full_like(after, 0.1))
        adapter.initialize_new_router(historical, historical, 0.1)
        self.assertTrue(torch.equal(adapter.routing_outputs(historical)[0], logits))
        self.assertFalse(any(p.requires_grad for p in adapter.parameters()))

    def test_single_sample_triggers_session_expansion(self):
        a=ready_adapter(); a.set_expansion_threshold(1.)
        scores=torch.tensor([[.2,1.4],[.4,1.6],[1.2,1.3],[.8,2.]])
        a.descriptor_scores=lambda x,require_ready=True:scores
        d=make_bimc(a).plan_layer_expansion(0,{0:{"cls_in":torch.randn(4,8),"labels":torch.tensor([7,7,8,8]),"source_ids":torch.tensor([1,2,3,4])}},[7,8])
        self.assertTrue(d.expand); self.assertEqual(d.triggered_sample_count,1)
        self.assertAlmostEqual(d.max_best_z,1.2); self.assertEqual(d.threshold,1.)

    def test_router_diagnostics_report_global_new_expert_activation(self):
        adapter=ready_adapter()
        adapter.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2)
        adapter.freeze_all()
        model=make_bimc(adapter)
        weights=torch.tensor([
            [0.7,0.2,0.1],
            [0.2,0.1,0.7],
            [0.1,0.8,0.1],
        ])
        model.extract_img_feature_train=lambda images:(
            torch.zeros(images.size(0),8),
            [{"route_weights":weights[:images.size(0)]}],
        )
        runner=Runner.__new__(Runner)
        runner.model=runner.model_without_dp=model
        runner.device=torch.device("cpu")
        batch={"image":torch.randn(3,8),"label":torch.tensor([0,1,2])}
        result=runner._routing_diagnostics([batch],"synthetic",current_task=1)[0]
        torch.testing.assert_close(
            result["global_top1_usage"],torch.tensor([1/3,1/3,1/3])
        )
        torch.testing.assert_close(
            result["base_conditional_top1_usage"],torch.tensor([2/3,1/3])
        )
        self.assertGreater(float(result["mean_weight"][-1]),0.0)

    def test_expansion_planning_scores_the_same_representation_used_to_train_rd(self):
        adapter=ready_adapter()
        adapter.set_expansion_threshold(1.0)
        expert_values=torch.tensor([[1.,0.,0.,0.,0.,0.,0.,0.],[0.,1.,0.,0.,0.,0.,0.,0.]])
        router_values=torch.full_like(expert_values,99.0)
        observed={}
        def scores(values,require_ready=True):
            observed["values"]=values.detach().clone()
            return torch.tensor([[0.2,0.3],[0.4,0.5]],device=values.device)
        adapter.descriptor_scores=scores
        model=make_bimc(adapter)
        model.plan_layer_expansion(0,{
            0:{
                "cls_in":router_values,
                "expert_in":expert_values,
                "labels":torch.tensor([7,8]),
                "source_ids":torch.tensor([1,2]),
            }
        },[7,8])
        torch.testing.assert_close(observed["values"],expert_values)

    def test_reuse_if_each_sample_is_covered_by_some_rd(self):
        a=ready_adapter(); a.set_expansion_threshold(1.)
        scores=torch.tensor([[1.4,.2],[1.6,.4],[1.8,.6],[2.,.8]])
        a.descriptor_scores=lambda x,require_ready=True:scores
        d=make_bimc(a).plan_layer_expansion(0,{0:{"cls_in":torch.randn(4,8),"labels":torch.tensor([1,1,2,2]),"source_ids":torch.tensor([1,2,3,4])}},[1,2])
        self.assertFalse(d.expand); self.assertEqual(d.triggered_sample_count,0)

    def test_expert_expansion_and_topology_rebuild_preserve_mixed_precision(self):
        source=ready_adapter()
        source.experts.half()
        source.router.half()
        source.add_expert(
            session_id=1,anchor_expert_id=0,descriptor_residual_rank=2,gate_bias_init=-4.
        )
        self.assertEqual(source.experts[-1].c_fc.weight.dtype,torch.float16)
        self.assertEqual(source.router.columns[-1].weight.dtype,torch.float16)
        self.assertEqual(source.experts[-1].c_proj.weight.dtype,torch.float16)
        topology=source.export_topology()
        state={key:value.detach().clone() for key,value in source.state_dict().items()}

        restored=VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=4)
        restored.experts.half()
        restored.router.half()
        restored.rebuild_topology(topology)
        restored.load_state_dict(state,strict=True)
        self.assertEqual(restored.experts[-1].c_fc.weight.dtype,torch.float16)
        self.assertEqual(restored.router.columns[-1].weight.dtype,torch.float16)
        self.assertEqual(restored.experts[-1].c_proj.weight.dtype,torch.float16)
        self.assertEqual(restored.router.columns[-1].bias.dtype,torch.float16)

    def test_blockwise_expansion_features_do_not_request_reference_stream(self):
        class AdaptedOnlyClip(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual=nn.Module()
                self.visual.transformer=nn.Module()
                block=nn.Module()
                block.moe_adapter=ready_adapter()
                self.visual.transformer.resblocks=nn.ModuleList([block])
            def encode_image(self,images,return_moe_aux=False,return_reference=False):
                if return_reference:
                    raise AssertionError("Expansion planning must not compute frozen-reference CLS diagnostics.")
                aux={
                    "cls_in":images.float(),
                    "expert_in":images.float(),
                    "reference_cls_in":None,
                    "route_weights":torch.ones(images.size(0),2)/2,
                    "logits":torch.zeros(images.size(0),2),
                }
                return F.normalize(images.float(),dim=-1),[aux]

        model=BiMC.__new__(BiMC)
        nn.Module.__init__(model)
        model.device=torch.device("cpu")
        model.clip_model=AdaptedOnlyClip()
        model.eval()
        batch={
            "image":torch.randn(4,8),
            "label":torch.tensor([0,0,1,1]),
            "source_ids":torch.tensor([10,11,20,21]),
        }
        features=model.collect_blockwise_cls_features([batch])
        self.assertEqual(features[0]["cls_in"].shape,(4,8))
        self.assertEqual(features[0]["expert_in"].shape,(4,8))
        self.assertNotIn("reference_cls_in",features[0])

    def test_incremental_support_bank_does_not_run_unused_reference_encoder(self):
        class AdaptedOnlyClip(nn.Module):
            def encode_image(self,images,return_reference=False):
                if return_reference:
                    raise AssertionError("Incremental Support bank must not compute unused reference features.")
                return F.normalize(images.float(),dim=-1)

        model=BiMC.__new__(BiMC)
        nn.Module.__init__(model)
        model.device=torch.device("cpu")
        model.clip_model=AdaptedOnlyClip()
        model.eval()
        batch={
            "image":torch.tensor([
                [1.,0.,0.],[.8,.6,0.],[0.,1.,0.],[0.,.8,.6],
            ]),
            "label":torch.tensor([0,0,1,1]),
            "source_ids":torch.tensor([10,11,20,21]),
        }
        cache=model.build_support_prototypes([batch],class_index=[0,1])
        self.assertEqual(cache["classes"].tolist(),[0,1])
        self.assertEqual(cache["source_ids"].tolist(),[10,11,20,21])
        self.assertEqual(cache["visual_prototypes"].shape,(2,3))
        self.assertNotIn("reference_features",cache)

    def test_vit_reference_stream_is_opt_in_and_adapted_features_match(self):
        torch.manual_seed(29)
        vit=VisionTransformer(
            input_resolution=8,patch_size=4,width=8,layers=2,heads=2,output_dim=6
        ).eval()
        frozen_reference=copy.deepcopy(vit).eval()
        for parameter in vit.parameters():
            parameter.requires_grad_(False)
        adapter=VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=4).eval()
        vit.transformer.resblocks[1].moe_adapter=adapter
        images=torch.randn(3,3,8,8)

        single=vit(images)
        prefix_calls = []
        hook = vit.transformer.resblocks[0].attn.register_forward_hook(
            lambda *args: prefix_calls.append(1))
        dual,reference=vit(images,return_reference=True)
        hook.remove()
        self.assertEqual(len(prefix_calls), 1)
        torch.testing.assert_close(single,dual,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(reference,frozen_reference(images),rtol=1e-5,atol=1e-6)

        aux_feature,aux_list=vit(images,return_moe_aux=True)
        torch.testing.assert_close(single,aux_feature,rtol=1e-5,atol=1e-6)
        self.assertEqual(len(aux_list),1)
        self.assertIsNone(aux_list[0]["reference_cls_in"])

        _,_,dual_aux=vit(images,return_reference=True,return_moe_aux=True)
        self.assertEqual(len(dual_aux),1)
        self.assertIsNotNone(dual_aux[0]["reference_cls_in"])

        prefix=vit.reference_prefix_tokens(images)
        replay=vit.forward_from_reference_prefix(prefix)
        torch.testing.assert_close(single,replay,rtol=1e-5,atol=1e-6)
        replay_with_aux,replay_aux=vit.forward_from_reference_prefix(prefix,return_moe_aux=True)
        torch.testing.assert_close(single,replay_with_aux,rtol=1e-5,atol=1e-6)
        self.assertEqual(len(replay_aux),1)
        self.assertIsNone(replay_aux[0]["reference_cls_in"])

    def test_cached_support_replays_latest_experts_for_both_views(self):
        torch.manual_seed(25)
        vit = VisionTransformer(8, 4, 8, 3, 2, 6)
        adapter = ready_adapter()
        vit.transformer.resblocks[1].moe_adapter = adapter
        vit.requires_grad_(False)
        model = make_bimc(adapter)
        model.clip_model.visual = vit
        model.clip_model.encode_image = vit.forward
        model.clip_model.extract_reference_prefix_tokens = vit.reference_prefix_tokens
        model.clip_model.extract_img_feature_from_reference_prefix = vit.forward_from_reference_prefix
        model.eval()
        loader = [{"image": torch.randn(4, 3, 8, 8), "label": torch.tensor([3, 7, 3, 7]),
                   "source_id": torch.tensor([11, 12, 13, 14])}]
        for views in (1, 2):
            with self.subTest(views=views):
                model._prototype_view_count = lambda: views
                cached = model.cache_support_prefixes(loader)
                before = model.build_support_prototypes(cached, [7, 3])
                with torch.no_grad():
                    adapter.experts[-1].c_proj.bias[0].add_(1.)
                after = model.build_support_prototypes(cached, [7, 3])
                direct = model.build_support_prototypes(loader, [7, 3])
                self.assertFalse(torch.allclose(before["features"], after["features"]))
                for key in direct:
                    torch.testing.assert_close(after[key], direct[key])

    def test_pretrained_clip_parameters_outside_visual_moe_are_always_frozen(self):
        adapter=ready_adapter()
        model=make_bimc(adapter)
        model.clip_model.visual.proj=nn.Linear(8,8)
        model.clip_model.visual.proj.requires_grad_(False)
        runner=Runner.__new__(Runner)
        runner.model=runner.model_without_dp=model
        runner._assert_pretrained_encoder_frozen("synthetic Base")
        model.clip_model.visual.proj.weight.requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError,"only explicitly inserted visual MoE adapters may be optimized"):
            runner._assert_pretrained_encoder_frozen("synthetic incremental")

    def test_runner_rejects_inference_mask_before_fscil_session(self):
        adapter=ready_adapter().eval()
        adapter.set_inference_expert_mask([1])
        model=make_bimc(adapter)
        runner=Runner.__new__(Runner)
        runner.model=runner.model_without_dp=model
        with self.assertRaisesRegex(RuntimeError,"Clear diagnostic masks"):
            runner._assert_inference_masks_clear("synthetic Session")
        adapter.clear_inference_expert_mask()
        runner._assert_inference_masks_clear("synthetic Session")

    def test_inference_expert_mask_rejects_gradient_enabled_forward(self):
        adapter=ready_adapter().eval()
        adapter.set_inference_expert_mask([0])
        tokens=torch.randn(3,2,8)
        with self.assertRaisesRegex(RuntimeError,"gradient-enabled forwards"):
            adapter(tokens)
        with torch.no_grad():
            residual,_=adapter(tokens)
        self.assertEqual(residual.shape,tokens.shape)
        adapter.clear_inference_expert_mask()

    def test_historical_layer_anchors_are_replayed_through_current_upstream_adapters(self):
        class ReplayModel:
            def collect_blockwise_cls_features_from_prefix(self, prefix_tokens, labels):
                self.prefix_tokens = torch.as_tensor(prefix_tokens)
                self.labels = torch.as_tensor(labels)
                return {
                    3: {
                        "cls_in": torch.tensor([[2.0, 0.0], [4.0, 0.0], [0.0, 2.0]]),
                        "expert_in": torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 3.0]]),
                        "labels": torch.tensor([5, 5, 6]),
                    }
                }

        runner = Runner.__new__(Runner)
        runner.model_without_dp = ReplayModel()
        runner.device = torch.device("cpu")
        old_states = [{
            "final_feature_anchors": {
                "prefix_tokens": torch.randn(3, 1, 2),
                "labels": torch.tensor([5, 5, 6]),
            },
            # Deliberately stale values: the replayed statistics must win.
            "anchor_by_block": {
                3: {
                    "route_mean": torch.full((2, 2), -9.0),
                    "route_var": torch.ones(2, 2),
                    "expert_mean": torch.full((2, 2), -8.0),
                    "expert_var": torch.ones(2, 2),
                }
            },
        }]
        anchors = runner._all_old_anchor_sets(old_states, 3)
        torch.testing.assert_close(anchors["route_mean"], torch.tensor([[3.0, 0.0], [0.0, 2.0]]))
        torch.testing.assert_close(anchors["expert_mean"], torch.tensor([[2.0, 0.0], [0.0, 3.0]]))
        self.assertEqual(anchors["anchor_source"], "replayed_current_upstream_adapters")
        self.assertEqual(anchors["anchor_sample_count"], 3)

    def test_historical_accuracy_gate_uses_global_cross_session_prototype_bank(self):
        runner=Runner.__new__(Runner)
        runner.device=torch.device("cpu")
        runner.model=nn.Module()
        target_features=torch.tensor([
            [0.9945219,0.1045285],  # class 0: 6 degrees
            [0.1045285,0.9945219],  # class 1: 84 degrees
            [0.9659258,0.2588190],  # class 2: 15 degrees
        ])
        current_features=torch.tensor([
            [0.9876883,0.1564345],  # class 0 drifts to 9 degrees
            [0.1045285,0.9945219],
            [0.9659258,0.2588190],
        ])
        runner.model_without_dp=SimpleNamespace(
            extract_img_feature_from_reference_prefix=lambda prefixes:
                current_features[prefixes[:,0,0].long()].to(prefixes.device)
        )
        runner._visual_moe_cfg=lambda:SimpleNamespace(
            FEATURE_SPACE_MIN_COSINE=0.98,FEATURE_SPACE_MAX_ACCURACY_DROP=0.0
        )
        state0={
            "class_ids":torch.tensor([0,1]),
            "image_proto":torch.eye(2),
            "final_feature_anchors":{
                "prefix_tokens":torch.tensor([[[0.]],[[1.]]]),
                "final_features":target_features[:2],
                "source_ids":torch.tensor([10,11]),
                "labels":torch.tensor([0,1]),
                "class_ids":torch.tensor([0,1]),
                "session_id":0,
            },
        }
        state1={
            "class_ids":torch.tensor([2]),
            "image_proto":target_features[2:],
            "final_feature_anchors":{
                "prefix_tokens":torch.tensor([[[2.]]]),
                "final_features":target_features[2:],
                "source_ids":torch.tensor([20]),
                "labels":torch.tensor([2]),
                "class_ids":torch.tensor([2]),
                "session_id":1,
            },
        }
        result=runner._historical_feature_anchor_diagnostics([state0,state1])
        self.assertTrue(result["within_cosine_target"])
        self.assertEqual(result["per_session"][0]["historical_prototype_baseline_accuracy"],100.0)
        self.assertEqual(result["per_session"][0]["historical_prototype_current_accuracy"],50.0)
        self.assertEqual(result["per_session"][0]["historical_prototype_accuracy_drop"],50.0)
        self.assertFalse(result["within_accuracy_target"])

    def test_historical_prototype_accuracy_gate_catches_boundary_flips_below_cosine_limit(self):
        runner=Runner.__new__(Runner)
        runner.device=torch.device("cpu")
        runner.model=nn.Module()
        target_features=torch.tensor([[0.71,0.704],[0.704,0.71]])
        current_features=torch.tensor([[0.66,0.75],[0.75,0.66]])
        runner.model_without_dp=SimpleNamespace(
            extract_img_feature_from_reference_prefix=lambda prefixes: current_features.to(prefixes.device)
        )
        runner._visual_moe_cfg=lambda:SimpleNamespace(
            FEATURE_SPACE_MIN_COSINE=0.98,FEATURE_SPACE_MAX_ACCURACY_DROP=0.0
        )
        state={
            "class_ids":torch.tensor([0,1]),
            "image_proto":torch.eye(2),
            "final_feature_anchors":{
                "prefix_tokens":torch.zeros(2,1,2),
                "final_features":target_features,
                "source_ids":torch.tensor([10,20]),
                "labels":torch.tensor([0,1]),
                "class_ids":torch.tensor([0,1]),
                "session_id":0,
            },
        }
        result=runner._historical_feature_anchor_diagnostics([state])
        self.assertTrue(result["within_cosine_target"])
        self.assertGreater(result["historical_prototype_accuracy_drop"],0.0)
        self.assertFalse(result["within_accuracy_target"])
        self.assertFalse(result["within_target"])

        stable=runner._historical_feature_anchor_diagnostics([state], entry_features=[current_features])
        self.assertTrue(stable["within_target"])
        self.assertEqual(stable["historical_prototype_accuracy_drop"],0.0)
        changed=runner._historical_feature_anchor_diagnostics([state], entry_features=[target_features])
        self.assertFalse(changed["within_target"])

    def test_expansion_requires_ready_descriptors_and_one_expert_per_session(self):
        uncalibrated=VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=4)
        with self.assertRaisesRegex(RuntimeError,"uncalibrated descriptors"):
            uncalibrated.set_expansion_threshold(1.0)

        adapter=ready_adapter()
        adapter.set_expansion_threshold(1.0)
        adapter.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2)
        with self.assertRaisesRegex(ValueError,"at most one incremental expert per Session"):
            adapter.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2)
        self.assertEqual(adapter.num_experts,3)
        adapter.freeze_all()
        with self.assertRaisesRegex(ValueError,"birth sessions must increase monotonically"):
            adapter.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2)

    def test_all_experts_share_one_softmax(self):
        a=ready_adapter(); x=torch.randn(5,8)
        _,w=a.routing_outputs(x); torch.testing.assert_close(w.sum(-1),torch.ones(5))
        a.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2,gate_bias_init=-4.)
        _,w=a.routing_outputs(x)
        self.assertEqual(w.shape,(5,3)); torch.testing.assert_close(w.sum(-1),torch.ones(5))

    def test_incremental_rd_split_limits_overlap_to_one_shot_classes(self):
        fit_labels=torch.tensor([1,2,2,2,3,3])
        fit_sources=torch.tensor([11,21,22,23,31,32])
        ref_sources=torch.tensor([32,11,23,21,31,22])
        label_by_source={11:1,21:2,22:2,23:2,31:3,32:3}
        ref_labels=torch.tensor([label_by_source[int(v)] for v in ref_sources])
        fit_mask,ref_mask,one_shot=Runner._incremental_rd_source_split(
            fit_labels,fit_sources,ref_labels,ref_sources,session_id=4
        )
        fit_ids=set(fit_sources[fit_mask].tolist())
        ref_ids=set(ref_sources[ref_mask].tolist())
        self.assertEqual(one_shot,[1])
        self.assertEqual(fit_ids & ref_ids,{11})
        self.assertEqual(len(ref_ids),3)
        self.assertEqual(set(fit_labels[fit_mask].tolist()),{1,2,3})
        self.assertEqual(set(ref_labels[ref_mask].tolist()),{1,2,3})

    def test_runner_checkpoint_persists_unified_topology_policy_and_base_split(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg=setup_cfg("./configs/datasets/cub200.yaml","./configs/trainers/bimc.yaml")
            cfg.defrost()
            cfg.TRAINER.BiMC.CHECKPOINT.ENABLE=True
            cfg.TRAINER.BiMC.CHECKPOINT.DIR=directory
            cfg.freeze()
            adapter=ready_adapter()
            adapter.set_expansion_threshold(0.875)
            adapter.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2)
            adapter.freeze_all()
            model=make_bimc(adapter)
            model.base_enhanced_visual_prototype=torch.randn(2,8)
            runner=Runner.__new__(Runner)
            runner.cfg=cfg
            runner.model_without_dp=model
            runner.data_manager=SimpleNamespace(get_support_manifest=lambda:{"sessions":{"0":{}}})
            runner.base_reference_source_ids=[10,11]
            runner.base_reference_cls_features={0:{
                "cls_in":torch.randn(2,8),"labels":torch.tensor([0,1]),
                "source_ids":torch.tensor([10,11]),
            }}
            runner.base_reference_prefix_cache=None
            runner.base_reference_feature_prototypes=None
            runner.base_reference_class_ids=None
            runner.base_reference_accuracy_baseline=None
            runner.base_semantic_validation_split={
                "protocol_version":1,"support_shot":5,"query_shot":5,
                "base_train_source_ids":[1,2],"support_source_ids":[3],"query_source_ids":[4],
            }
            runner.acc_list=[80.0]
            runner.task_acc_list=[[80.0]]
            runner.session_diagnostics=[]
            target=runner.save_checkpoint(1,[])
            payload=torch.load(target,map_location="cpu",weights_only=False)
            self.assertEqual(payload["schema_version"],44)
            self.assertEqual(payload["expansion_policy"]["version"],29)
            self.assertEqual(payload["base_semantic_validation_split"],runner.base_semantic_validation_split)
            restored=make_bimc(VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=4))
            restored.rebuild_moe_topology(payload["moe_topology"])
            restored.load_state_dict(payload["model_state"],strict=True)
            restored_adapter=restored.clip_model.visual.transformer.resblocks[0].moe_adapter
            self.assertAlmostEqual(restored_adapter.get_expansion_threshold(),0.875,places=6)
            self.assertEqual(restored_adapter.num_experts,3)
            _,weights=restored_adapter.routing_outputs(torch.randn(4,8))
            torch.testing.assert_close(weights.sum(-1),torch.ones(4))

    def test_expansion_policy_enforces_deterministic_incremental_feature_mode(self):
        cfg=setup_cfg("./configs/datasets/cub200.yaml","./configs/trainers/bimc.yaml")
        runner=Runner.__new__(Runner)
        runner.cfg=cfg
        policy=runner._expansion_policy()
        self.assertEqual(policy["version"],29)
        self.assertEqual(policy["incremental_dropout"],0.0)
        cfg.defrost()
        cfg.TRAINER.BiMC.VISUAL_MOE.INCREMENTAL_DROPOUT=0.1
        cfg.freeze()
        with self.assertRaisesRegex(ValueError,"INCREMENTAL_DROPOUT must be 0"):
            runner._expansion_policy()

    def test_runner_loads_checkpoint_and_runs_only_the_next_session(self):
        for use_relation in (False, True):
            with self.subTest(semantic_relation_transfer=use_relation):
                self._check_resume_next_session(use_relation)

    def _check_resume_next_session(self, use_relation):
        with tempfile.TemporaryDirectory() as directory:
            cfg=setup_cfg("./configs/datasets/cub200.yaml","./configs/trainers/bimc.yaml")
            cfg.defrost()
            cfg.TRAINER.BiMC.CHECKPOINT.ENABLE=True
            cfg.TRAINER.BiMC.CHECKPOINT.DIR=directory
            cfg.TRAINER.BiMC.CHECKPOINT.RESUME=""
            cfg.TRAINER.BiMC.END_SESSION=1
            cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.ENABLE=True
            cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.SESSION_BASELINE=[80.0,76.0]
            cfg.TRAINER.BiMC.VISUAL_MOE.BILEVEL_CALIBRATION=False
            cfg.TRAINER.BiMC.VISUAL_MOE.SEMANTIC_CALIBRATION_SUPPORT_SHOT=1
            cfg.TRAINER.BiMC.VISUAL_MOE.SEMANTIC_CALIBRATION_QUERY_SHOT=1
            if use_relation:
                cfg.TRAINER.BiMC.PCDMOE.SEMANTIC_RELATION_TRANSFER=True
                cfg.TRAINER.BiMC.PCDMOE.BASE_VISUAL_GEOMETRY_WEIGHT=1.0
            cfg.freeze()

            manifest=make_checkpoint_manifest()
            data_manager=FakeCheckpointDataManager(manifest)
            adapter=ready_adapter()
            adapter.set_expansion_threshold(0.875)
            adapter.freeze_all()
            model=make_bimc(adapter)
            base_state=make_checkpoint_task_state(0,[10,11],0)
            if use_relation:
                base_state["prototype_calibration"]="semantic_relation_transfer"
                base_state["visual_relation_weight"]=torch.eye(8)
                base_state["semantic_calibration_alpha"]=0.0
                base_state["support_count"]=torch.tensor([4])
                base_state["base_bank_refinement"]={"family": "shared_visual"}
                base_state["base_metric"]={"version": 1, "center": torch.zeros(8), "matrix": torch.eye(8)}
            model.base_enhanced_visual_prototype=base_state["image_proto"].clone()

            saver=Runner.__new__(Runner)
            saver.cfg=cfg
            saver.model=saver.model_without_dp=model
            saver.data_manager=data_manager
            saver.device=torch.device("cpu")
            saver.base_reference_source_ids=[10,11]
            saver.base_reference_cls_features=base_state["reference_cls_by_block"]
            saver.base_reference_prefix_cache={
                "prefix_tokens":torch.randn(2,1,8),
                "labels":torch.tensor([0,0]),
                "source_ids":torch.tensor([10,11]),
            }
            saver.base_reference_feature_prototypes=F.normalize(torch.randn(1,8),dim=-1)
            saver.base_reference_class_ids=torch.tensor([0])
            saver.base_reference_accuracy_baseline=80.0
            saver.base_semantic_validation_split=data_manager.build_base_semantic_validation_split(1,1)
            saver.acc_list=[80.0]
            saver.task_acc_list=[[80.0]]
            saver.session_diagnostics=[{"session":0}]
            random.seed(37)
            np.random.seed(37)
            torch.manual_seed(37)
            checkpoint=saver.save_checkpoint(0,[base_state])
            saved_payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
            expected_python_state=saved_payload["rng_state"]["python"]
            expected_numpy_state=saved_payload["rng_state"]["numpy"]
            expected_torch_state=saved_payload["rng_state"]["torch"]
            random.setstate(expected_python_state)
            expected_python_draw=random.random()
            np.random.set_state(expected_numpy_state)
            expected_numpy_draw=np.random.rand()
            torch.set_rng_state(expected_torch_state)
            expected_torch_draw=torch.rand(4)

            cfg.defrost()
            cfg.TRAINER.BiMC.CHECKPOINT.RESUME=str(checkpoint)
            cfg.freeze()
            restored_adapter=ready_adapter()
            restored_adapter.set_expansion_threshold(0.1)
            restored_adapter.freeze_all()
            restored_model=make_bimc(restored_adapter)
            runner=Runner.__new__(Runner)
            runner.cfg=cfg
            runner.model=runner.model_without_dp=restored_model
            runner.data_manager=FakeCheckpointDataManager()
            runner.device=torch.device("cpu")
            runner.acc_list=[]
            runner.task_acc_list=[]
            runner.session_diagnostics=[]
            runner.base_reference_source_ids=[]
            runner.base_reference_cls_features={}
            runner.base_reference_prefix_cache=None
            runner.base_reference_feature_prototypes=None
            runner.base_reference_class_ids=None
            runner.base_reference_accuracy_baseline=None
            runner.base_semantic_validation_split=None
            runner._resume_completed_session=-1
            runner._resume_state_dict_list=[]

            # Match real DatasetManager's deferred manifest on resume. Recipe
            # policy validation must observe the installed checkpoint sources.
            runner.data_manager.support_manifest=None
            original_policy=runner._expansion_policy
            def source_bound_policy():
                self.assertEqual(runner.data_manager.get_support_manifest(),manifest)
                return original_policy()
            runner._expansion_policy=source_bound_policy

            random.seed(999)
            np.random.seed(999)
            torch.manual_seed(999)
            runner._load_resume_checkpoint_if_requested()
            runner.base_semantic_validation_split=runner.data_manager.build_base_semantic_validation_split(
                support_shot=cfg.TRAINER.BiMC.VISUAL_MOE.SEMANTIC_CALIBRATION_SUPPORT_SHOT,
                query_shot=cfg.TRAINER.BiMC.VISUAL_MOE.SEMANTIC_CALIBRATION_QUERY_SHOT,
            )
            self.assertEqual(
                runner.base_semantic_validation_split,
                runner._resume_base_semantic_validation_split,
            )
            self.assertEqual(random.random(),expected_python_draw)
            self.assertEqual(np.random.rand(),expected_numpy_draw)
            torch.testing.assert_close(torch.rand(4),expected_torch_draw,rtol=0,atol=0)
            self.assertEqual(runner._resume_completed_session,0)
            self.assertEqual(len(runner._resume_state_dict_list),1)
            if use_relation:
                torch.testing.assert_close(runner._resume_state_dict_list[0]["visual_relation_weight"], torch.eye(8))
            self.assertEqual(runner.acc_list,[80.0])
            self.assertEqual(runner.task_acc_list,[[80.0]])
            self.assertEqual(runner.base_reference_source_ids,[10,11])
            self.assertEqual(runner.base_reference_prefix_cache["source_ids"].tolist(),[10,11])
            self.assertEqual(runner.base_reference_class_ids.tolist(),[0])
            self.assertAlmostEqual(runner.base_reference_accuracy_baseline,80.0,places=6)
            self.assertEqual(runner.base_reference_feature_prototypes.shape,(1,8))
            restored=runner._adapter_by_block(0)
            self.assertEqual(restored.num_experts,2)
            self.assertAlmostEqual(restored.get_expansion_threshold(),0.875,places=6)
            self.assertTrue(all(not p.requires_grad for p in restored.parameters()))

            calls=[]
            next_state=make_checkpoint_task_state(1,[20,21],1)
            if use_relation:
                next_state["prototype_calibration"]="semantic_relation_transfer"
            def train_next(task_id, train_loader, extract_loader, class_index, class_names, old_states):
                calls.append(int(task_id))
                self.assertEqual(len(old_states),1)
                self.assertEqual(old_states[0]["class_ids"].tolist(),[0])
                return {"task_state":next_state,"decisions":[],"expanded":[],"reused":[],"training":{}}
            runner._log_expert_topology=lambda *args,**kwargs:None
            runner._routing_diagnostics=lambda *args,**kwargs:{0:{"checked":True}}
            runner.train_incremental_task=train_next
            runner._base_reference_feature_diagnostics=lambda state:{}
            runner._historical_feature_anchor_diagnostics=lambda states:{}
            def evaluate(task_id, merged):
                if use_relation:
                    self.assertEqual(merged["prototype_calibration"], "semantic_relation_transfer")
                    self.assertEqual(merged["class_ids"].tolist(), [0, 1])
                    self.assertNotIn("text_features", merged)
                return {"mean_acc":75.0,"base_avg_acc":80.0,"inc_avg_acc":70.0,
                        "harmonic_acc":74.6667,"task_acc":[80.0,70.0]}
            runner.inference_task_bilevel=evaluate
            runner.run()
            self.assertEqual(calls,[1])
            self.assertEqual(runner.acc_list,[80.0,75.0])
            self.assertEqual(len(runner.task_acc_list),2)
            resumed_payload=torch.load(
                directory+"/session_01.pth",map_location="cpu",weights_only=False
            )
            self.assertEqual(resumed_payload["completed_session"],1)
            self.assertEqual(len(resumed_payload["task_states"]),2)
            self.assertEqual(len(resumed_payload["session_diagnostics"]),2)
            result=resumed_payload["session_diagnostics"][1]["classifier"]["performance_acceptance"]
            self.assertFalse(result["passed"])
            self.assertEqual(result["failed_targets"],["Current"])

            # A partial incremental reference cache must not pass merely
            # because its remaining rows are individually valid manifest rows.
            invalid_payload=copy.deepcopy(resumed_payload)
            cache=invalid_payload["task_states"][1]["reference_cls_by_block"][0]
            cache["cls_in"]=cache["cls_in"][:1]
            cache["labels"]=cache["labels"][:1]
            cache["source_ids"]=cache["source_ids"][:1]
            invalid_path=directory+"/invalid_reference_cache.pth"
            torch.save(invalid_payload,invalid_path)
            cfg.defrost()
            cfg.TRAINER.BiMC.CHECKPOINT.RESUME=invalid_path
            cfg.freeze()
            invalid_runner=Runner.__new__(Runner)
            invalid_runner.cfg=cfg
            invalid_runner.model=invalid_runner.model_without_dp=make_bimc(ready_adapter())
            invalid_runner.data_manager=FakeCheckpointDataManager()
            invalid_runner.device=torch.device("cpu")
            with self.assertRaisesRegex(ValueError,"reference CLS cache does not cover its exact source protocol"):
                invalid_runner._load_resume_checkpoint_if_requested()

            # The stored pseudo-incremental Support/Query split is part of
            # the Base calibration contract and must match its manifest seed.
            invalid_split_payload=copy.deepcopy(resumed_payload)
            invalid_split_payload["base_semantic_validation_split"]["query_source_ids"]=[12]
            invalid_split_path=directory+"/invalid_semantic_split.pth"
            torch.save(invalid_split_payload,invalid_split_path)
            cfg.defrost()
            cfg.TRAINER.BiMC.CHECKPOINT.RESUME=invalid_split_path
            cfg.freeze()
            invalid_split_runner=Runner.__new__(Runner)
            invalid_split_runner.cfg=cfg
            invalid_split_runner.model=invalid_split_runner.model_without_dp=make_bimc(ready_adapter())
            invalid_split_runner.data_manager=FakeCheckpointDataManager()
            invalid_split_runner.device=torch.device("cpu")
            with self.assertRaisesRegex(ValueError,"semantic-validation split does not match"):
                invalid_split_runner._load_resume_checkpoint_if_requested()

            invalid_calibration=copy.deepcopy(resumed_payload)
            if use_relation:
                invalid_calibration["task_states"][0]["visual_relation_weight"]=torch.eye(7)
                message="Base visual relation transform is invalid"
            else:
                invalid_calibration["task_states"][1]["calibration_alpha"]=torch.tensor([0.35])
                message="calibration alpha does not match the Base"
            invalid_calibration_path=directory+"/invalid_calibration.pth"
            torch.save(invalid_calibration,invalid_calibration_path)
            cfg.defrost()
            cfg.TRAINER.BiMC.CHECKPOINT.RESUME=invalid_calibration_path
            cfg.freeze()
            invalid_calibration_runner=Runner.__new__(Runner)
            invalid_calibration_runner.cfg=cfg
            invalid_calibration_runner.model=invalid_calibration_runner.model_without_dp=make_bimc(ready_adapter())
            invalid_calibration_runner.data_manager=FakeCheckpointDataManager()
            invalid_calibration_runner.device=torch.device("cpu")
            with self.assertRaisesRegex(ValueError,message):
                invalid_calibration_runner._load_resume_checkpoint_if_requested()

            if use_relation:
                # A serialized multiscale Base keeps the original deployment
                # directions and graph. Incremental checkpoints cannot migrate.
                for version in (7, 8, 9, 10, 11, 12):
                    target = cfg.clone()
                    target.defrost()
                    option = target.TRAINER.BiMC.PCDMOE
                    option.SHOT_AWARE_PROTOTYPES = True
                    option.PROTOTYPE_VIEWS = 2
                    option.VISUAL_READOUT = "multiscale"
                    option.CONDITIONAL_PROTOTYPES = True
                    target.TRAINER.BiMC.CHECKPOINT.RESUME = directory + f"/v{version}.pth"
                    target.TRAINER.BiMC.CHECKPOINT.DIR = directory + "/v13"
                    target.freeze()
                    restored = Runner.__new__(Runner)
                    restored.cfg, restored.device = target, torch.device("cpu")
                    restored.model = restored.model_without_dp = make_bimc(ready_adapter())
                    restored.data_manager = FakeCheckpointDataManager()
                    payload = copy.deepcopy(saved_payload)
                    policy = payload["expansion_policy"] = restored._expansion_policy()
                    policy["semantic_relation_transfer"]["version"] = version
                    state = payload["task_states"][0]
                    bank = state["deployment"] = {k: state[k] for k in (
                        "image_proto", "base_metric", "visual_relation_weight", "final_feature_anchors")}
                    if version in (9, 10, 11, 12):
                        dim = bank["image_proto"].shape[1]
                        bank.update(score_centers=bank["image_proto"].clone(), axis_strength=0.,
                                    statistics=dict(means=bank["image_proto"].clone(),
                                                    within=torch.eye(dim), between=torch.eye(dim)))
                    if version in (11, 12):
                        bank["statistics"]["semantic_mix"] = .3
                    torch.save(payload, target.TRAINER.BiMC.CHECKPOINT.RESUME)
                    restored._load_resume_checkpoint_if_requested()
                    self.assertTrue(restored._rescore_base)
                    self.assertEqual(restored._refresh_templates, version not in (11, 12))
                    if version in (9, 10, 11, 12):
                        self.assertTrue(torch.equal(restored._resume_state_dict_list[0]["deployment"]["score_centers"],
                                                    bank["score_centers"]))
                    else:
                        self.assertNotIn("deployment", restored._resume_state_dict_list[0])
                        for k in ("image_proto", "visual_relation_weight"):
                            self.assertTrue(torch.equal(restored._base_deployment_source[k], bank[k]))
                    payload = copy.deepcopy(resumed_payload)
                    payload["expansion_policy"] = policy
                    torch.save(payload, target.TRAINER.BiMC.CHECKPOINT.RESUME)
                    with self.assertRaisesRegex(ValueError, "session_00"):
                        restored._load_resume_checkpoint_if_requested()

                # The v5 policy accepts a v3 Base unchanged but must not mix
                # results from two different incremental classifiers.
                cfg.defrost()
                cfg.TRAINER.BiMC.PCDMOE.SHOT_AWARE_PROTOTYPES = True
                cfg.TRAINER.BiMC.CHECKPOINT.DIR = directory + "/v5"
                cfg.TRAINER.BiMC.CHECKPOINT.RESUME = str(checkpoint)
                cfg.freeze()
                migrated = Runner.__new__(Runner)
                migrated.cfg = cfg
                migrated.model = migrated.model_without_dp = make_bimc(ready_adapter())
                migrated.data_manager = FakeCheckpointDataManager()
                migrated.device = torch.device("cpu")
                migrated._load_resume_checkpoint_if_requested()
                self.assertEqual(migrated._resume_completed_session, 0)
                self.assertEqual(migrated.acc_list, [80.0])
                for key in ("image_proto", "visual_relation_weight", "support_count"):
                    self.assertTrue(torch.equal(migrated._resume_state_dict_list[0][key], base_state[key]))
                cfg.defrost()
                cfg.TRAINER.BiMC.CHECKPOINT.RESUME = directory + "/v3_inc.pth"
                torch.save(resumed_payload, cfg.TRAINER.BiMC.CHECKPOINT.RESUME)
                cfg.freeze()
                with self.assertRaisesRegex(ValueError, "session_00"):
                    migrated._load_resume_checkpoint_if_requested()

                # Re-evaluate the exact v3 Base and a v5 incremental snapshot
                # with real checkpoint validation and the normal inference path.
                cfg.defrost()
                cfg.TRAINER.BiMC.CHECKPOINT.RESUME = str(checkpoint)
                cfg.TRAINER.BiMC.CHECKPOINT.ENABLE = False
                cfg.freeze()
                v5 = copy.deepcopy(resumed_payload)
                v5["expansion_policy"]["semantic_relation_transfer"]["version"] = 5
                replay_dir = Path(directory) / "frozen"
                replay_dir.mkdir()
                torch.save(v5, replay_dir / "session_01.pth")
                scoring = cfg.clone()
                scoring.defrost()
                scoring.TRAINER.BiMC.PCDMOE.BASE_DIRECTION_METRIC = True
                scoring.freeze()
                migrated.cfg = cfg
                migrated._load_resume_checkpoint_if_requested()
                migrated.evaluator = AccuracyEvaluator(migrated.data_manager.class_index_in_task)
                rows = torch.cat([state["image_proto"] for state in v5["task_states"]])
                migrated.data_manager.get_dataloader = lambda t, **kw: [
                    {"image": rows[:t+1], "label": torch.arange(t+1)}]
                migrated.model.extract_img_feature = lambda x: x
                with patch.object(migrated, "save_checkpoint") as save:
                    scores = migrated.replay_v5(replay_dir, scoring)
                    save.assert_not_called()
                self.assertEqual(scores, [100., 100.])
                self.assertEqual(migrated.task_acc_list, [[100.], [100., 100.]])
                migrated.cfg = scoring
                migrated._load_resume_checkpoint_if_requested()
                self.assertTrue(migrated._rescore_base)
                scoring.defrost()
                scoring.TRAINER.BiMC.END_SESSION = 0
                scoring.freeze()
                before = torch.get_rng_state()
                migrated.run()
                self.assertEqual(migrated.acc_list, [100.])
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertEqual(migrated.session_diagnostics[0]["classifier"]["performance_drop"], 0.)

                # Version 1 weights only have meaning under the old transform.
                # Refit Base and discard the previous accuracy history.
                cfg.defrost()
                cfg.TRAINER.BiMC.CHECKPOINT.RESUME = directory + "/v1.pth"
                cfg.TRAINER.BiMC.CHECKPOINT.DIR = directory + "/refit"
                cfg.freeze()
                old_runner = Runner.__new__(Runner)
                old_runner.cfg = cfg
                old_runner.model = old_runner.model_without_dp = make_bimc(ready_adapter())
                old_runner.data_manager = FakeCheckpointDataManager()
                old_runner.device = torch.device("cpu")
                old_runner._resume_completed_session = -1
                old_runner.acc_list = []
                for version in (1, 2):
                    for current in (resumed_payload, saved_payload):
                        payload = copy.deepcopy(current)
                        policy = payload["expansion_policy"]
                        policy["semantic_relation_transfer"]["version"] = version
                        policy["semantic_relation_transfer"].pop("metric")
                        policy["semantic_relation_transfer"].pop("expert_admission")
                        policy["base_prototype"] = "base_training_visual_mean"
                        policy["base_lifecycle"] = "base_moe_then_rd_holdout_then_relation_fit_then_meta"
                        payload["task_states"][0]["support_count"] = torch.tensor([2])
                        torch.save(payload, cfg.TRAINER.BiMC.CHECKPOINT.RESUME)
                        if payload["completed_session"] > 0:
                            with self.assertRaisesRegex(ValueError, "session_00"):
                                old_runner._load_resume_checkpoint_if_requested()
                        else:
                            old_runner._load_resume_checkpoint_if_requested()
                            self.assertEqual(old_runner._resume_completed_session, -1)
                            self.assertEqual(old_runner.acc_list, [])
                            torch.testing.assert_close(old_runner._base_for_refit["image_proto"], base_state["image_proto"])

    def test_incremental_wrapper_rollback_restores_parameter_trainability(self):
        adapter=ready_adapter()
        adapter.freeze_all()
        first_name, first_parameter=next(iter(adapter.named_parameters()))
        first_parameter.requires_grad_(True)
        expected={name:parameter.requires_grad for name,parameter in adapter.named_parameters()}
        model=make_bimc(adapter)
        model.training=True
        model.clip_model.training=True
        adapter.train()
        expected_modes={
            name:module.training for name,module in model.named_modules()
        }
        runner=Runner.__new__(Runner)
        runner.model=runner.model_without_dp=model
        runner.device=torch.device("cpu")
        runner._build_session_semantic_prototype=lambda *args,**kwargs:None

        def fail_after_topology_mutation(*args,**kwargs):
            adapter.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2)
            adapter.freeze_all()
            raise RuntimeError("synthetic failure after expert expansion")

        runner._train_incremental_task_impl=fail_after_topology_mutation
        with self.assertRaisesRegex(RuntimeError,"synthetic failure"):
            runner.train_incremental_task(1,[],[],[7],["novel"],[])
        self.assertEqual(adapter.num_experts,2)
        self.assertEqual(
            {name:parameter.requires_grad for name,parameter in adapter.named_parameters()},
            expected,
        )
        self.assertEqual(adapter.export_topology()["version"],5)
        self.assertEqual(
            {name:module.training for name,module in model.named_modules()},
            expected_modes,
        )

    def test_transaction_rollback_restores_present_none_base_prototype(self):
        adapter=ready_adapter()
        adapter.freeze_all()
        model=make_bimc(adapter)
        model.base_enhanced_visual_prototype=None
        runner=Runner.__new__(Runner)
        runner.model=runner.model_without_dp=model
        runner.data_manager=FakeCheckpointDataManager()
        runner.device=torch.device("cpu")
        runner.base_reference_source_ids=[]
        runner.base_reference_cls_features={}
        runner.base_reference_prefix_cache=None
        runner.base_reference_feature_prototypes=None
        runner.base_reference_class_ids=None
        runner.base_reference_accuracy_baseline=None
        runner.acc_list=[]
        runner.task_acc_list=[]
        runner.session_diagnostics=[]
        state_list=[]
        snapshot=runner._snapshot_session_transaction(state_list)

        model.base_enhanced_visual_prototype=torch.randn(2,8)
        runner._restore_session_transaction(snapshot,state_list)
        self.assertTrue(hasattr(model,"base_enhanced_visual_prototype"))
        self.assertIsNone(model.base_enhanced_visual_prototype)

    def test_transaction_rollback_removes_new_prototype_and_restores_manifest(self):
        adapter=ready_adapter()
        adapter.set_expansion_threshold(0.625)
        adapter.freeze_all()
        first_parameter=next(adapter.parameters())
        first_parameter.requires_grad_(True)
        expected_trainability={name:parameter.requires_grad for name,parameter in adapter.named_parameters()}
        model=make_bimc(adapter)
        self.assertFalse(hasattr(model,"base_enhanced_visual_prototype"))
        manifest=make_checkpoint_manifest()
        data_manager=FakeCheckpointDataManager(manifest)
        runner=Runner.__new__(Runner)
        runner.model=runner.model_without_dp=model
        runner.data_manager=data_manager
        runner.device=torch.device("cpu")
        runner.base_reference_source_ids=[10,11]
        runner.base_reference_cls_features={}
        runner.base_reference_prefix_cache=None
        runner.base_reference_feature_prototypes=None
        runner.base_reference_class_ids=None
        runner.base_reference_accuracy_baseline=None
        runner.acc_list=[]
        runner.task_acc_list=[]
        runner.session_diagnostics=[]
        state_list=[]
        snapshot=runner._snapshot_session_transaction(state_list)

        model.base_enhanced_visual_prototype=torch.randn(3,8)
        adapter.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2)
        adapter.freeze_all()
        data_manager.support_manifest=make_checkpoint_manifest()
        data_manager.support_manifest["sessions"]["1"]["1"]=[999,1000]
        runner.base_reference_source_ids.append(999)

        runner._restore_session_transaction(snapshot,state_list)
        self.assertFalse(hasattr(model,"base_enhanced_visual_prototype"))
        self.assertEqual(adapter.num_experts,2)
        self.assertAlmostEqual(adapter.get_expansion_threshold(),0.625,places=6)
        self.assertEqual(
            {name:parameter.requires_grad for name,parameter in adapter.named_parameters()},
            expected_trainability,
        )
        self.assertEqual(data_manager.get_support_manifest(),manifest)
        self.assertEqual(runner.base_reference_source_ids,[10,11])

    def test_checkpoint_publish_failure_rolls_back_completed_session_metrics(self):
        cfg=setup_cfg("./configs/datasets/cub200.yaml","./configs/trainers/bimc.yaml")
        cfg.defrost()
        cfg.TRAINER.BiMC.CHECKPOINT.ENABLE=True
        cfg.TRAINER.BiMC.END_SESSION=1
        cfg.TRAINER.BiMC.VISUAL_MOE.BILEVEL_CALIBRATION=False
        cfg.freeze()
        adapter=ready_adapter()
        adapter.set_expansion_threshold(0.875)
        adapter.freeze_all()
        model=make_bimc(adapter)
        model.base_enhanced_visual_prototype=torch.randn(1,8)
        base_state=make_checkpoint_task_state(0,[10,11],0)
        next_state=make_checkpoint_task_state(1,[20,21],1)
        runner=Runner.__new__(Runner)
        runner.cfg=cfg
        runner.model=runner.model_without_dp=model
        runner.data_manager=FakeCheckpointDataManager()
        runner.device=torch.device("cpu")
        runner.acc_list=[80.0]
        runner.task_acc_list=[[80.0]]
        runner.session_diagnostics=[{"session":0}]
        runner.base_reference_source_ids=[10,11]
        runner.base_reference_cls_features=base_state["reference_cls_by_block"]
        runner.base_reference_prefix_cache=None
        runner.base_reference_feature_prototypes=None
        runner.base_reference_class_ids=None
        runner.base_reference_accuracy_baseline=None
        runner.base_semantic_validation_split={
            "protocol_version":1,"support_shot":5,"query_shot":5,
            "base_train_source_ids":[1,2],"support_source_ids":[3],"query_source_ids":[4],
        }
        runner._resume_completed_session=0
        runner._resume_state_dict_list=[base_state]
        runner._log_expert_topology=lambda *args,**kwargs:None
        runner._routing_diagnostics=lambda *args,**kwargs:{}
        runner.train_incremental_task=lambda *args,**kwargs:{
            "task_state":next_state,"decisions":[],"expanded":[],"reused":[],"training":{},
        }
        runner._base_reference_feature_diagnostics=lambda state:{}
        runner._historical_feature_anchor_diagnostics=lambda states:{}
        runner.inference_task_bilevel=lambda task_id,merged:{
            "mean_acc":75.0,"base_avg_acc":80.0,"inc_avg_acc":70.0,
            "harmonic_acc":74.6667,"task_acc":[80.0,70.0],
        }
        def fail_publish(*args,**kwargs):
            raise OSError("synthetic checkpoint publish failure")
        runner.save_checkpoint=fail_publish
        before_topology=adapter.export_topology()
        before_state={key:value.detach().clone() for key,value in adapter.state_dict().items()}
        before_proto=model.base_enhanced_visual_prototype.clone()
        with self.assertRaisesRegex(OSError,"synthetic checkpoint publish failure"):
            runner.run()
        self.assertEqual(runner.acc_list,[80.0])
        self.assertEqual(runner.task_acc_list,[[80.0]])
        self.assertEqual(runner.session_diagnostics,[{"session":0}])
        self.assertEqual(runner._resume_state_dict_list,[base_state])
        self.assertEqual(adapter.export_topology(),before_topology)
        for key,value in adapter.state_dict().items():
            torch.testing.assert_close(value,before_state[key],rtol=0,atol=0)
        torch.testing.assert_close(model.base_enhanced_visual_prototype,before_proto,rtol=0,atol=0)

    def test_run_rolls_back_all_session_mutations_and_rng_after_failure(self):
        cfg=setup_cfg("./configs/datasets/cub200.yaml","./configs/trainers/bimc.yaml")
        cfg.defrost()
        cfg.TRAINER.BiMC.CHECKPOINT.ENABLE=False
        cfg.TRAINER.BiMC.END_SESSION=1
        cfg.freeze()
        adapter=ready_adapter()
        adapter.set_expansion_threshold(0.875)
        adapter.freeze_all()
        model=make_bimc(adapter)
        model.base_enhanced_visual_prototype=torch.randn(1,8)
        base_state=make_checkpoint_task_state(0,[10,11],0)
        runner=Runner.__new__(Runner)
        runner.cfg=cfg
        runner.model=runner.model_without_dp=model
        runner.data_manager=FakeCheckpointDataManager()
        runner.device=torch.device("cpu")
        runner.acc_list=[80.0]
        runner.task_acc_list=[[80.0]]
        runner.session_diagnostics=[{"session":0}]
        runner.base_reference_source_ids=[10,11]
        runner.base_reference_cls_features=base_state["reference_cls_by_block"]
        runner.base_reference_prefix_cache=None
        runner.base_reference_feature_prototypes=None
        runner.base_reference_class_ids=None
        runner.base_reference_accuracy_baseline=None
        runner._resume_completed_session=0
        runner._resume_state_dict_list=[base_state]
        topology_before=adapter.export_topology()
        state_before={key:value.detach().clone() for key,value in adapter.state_dict().items()}
        prototype_before=model.base_enhanced_visual_prototype.clone()
        python_rng_before=random.getstate()
        numpy_rng_before=np.random.get_state()
        torch_rng_before=torch.get_rng_state().clone()

        def fail_after_expansion(task_id, train_loader, extract_loader, class_index, class_names, old_states):
            self.assertEqual(task_id,1)
            adapter.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2)
            adapter.descriptors[-1].update_reference(torch.tensor([0.10,0.11,0.09,0.10]))
            adapter.set_expansion_threshold(1.75)
            model.base_enhanced_visual_prototype.add_(10.0)
            runner.base_reference_source_ids.append(999)
            runner.acc_list.append(999.0)
            runner.task_acc_list.append([999.0,999.0])
            runner.session_diagnostics.append({"session":999})
            random.random()
            np.random.rand()
            torch.rand(5)
            raise RuntimeError("synthetic failure after expert expansion")

        runner._log_expert_topology=lambda *args,**kwargs:None
        runner._routing_diagnostics=lambda *args,**kwargs:{}
        runner.train_incremental_task=fail_after_expansion
        with self.assertRaisesRegex(RuntimeError,"synthetic failure after expert expansion"):
            runner.run()

        self.assertEqual(adapter.export_topology(),topology_before)
        self.assertEqual(adapter.num_experts,2)
        self.assertAlmostEqual(adapter.get_expansion_threshold(),0.875,places=6)
        for key,value in adapter.state_dict().items():
            torch.testing.assert_close(value,state_before[key],rtol=0,atol=0)
        self.assertTrue(all(not parameter.requires_grad for parameter in adapter.parameters()))
        self.assertFalse(adapter.training)
        torch.testing.assert_close(model.base_enhanced_visual_prototype,prototype_before,rtol=0,atol=0)
        self.assertEqual(runner.base_reference_source_ids,[10,11])
        self.assertEqual(runner.acc_list,[80.0])
        self.assertEqual(runner.task_acc_list,[[80.0]])
        self.assertEqual(runner.session_diagnostics,[{"session":0}])
        self.assertEqual(random.getstate(),python_rng_before)
        numpy_rng_after=np.random.get_state()
        self.assertEqual(numpy_rng_after[0],numpy_rng_before[0])
        np.testing.assert_array_equal(numpy_rng_after[1],numpy_rng_before[1])
        self.assertEqual(numpy_rng_after[2:],numpy_rng_before[2:])
        torch.testing.assert_close(torch.get_rng_state(),torch_rng_before,rtol=0,atol=0)

    def test_topology_and_state_roundtrip_restore_threshold_and_global_router(self):
        source=ready_adapter()
        source.set_expansion_threshold(1.375)
        source.add_expert(
            session_id=2,anchor_expert_id=1,descriptor_residual_rank=2,gate_bias_init=-3.0
        )
        topology=source.export_topology()
        state={key:value.detach().clone() for key,value in source.state_dict().items()}
        restored=VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=4)
        restored.rebuild_topology(topology)
        restored.load_state_dict(state,strict=True)
        self.assertEqual(restored.num_experts,3)
        self.assertAlmostEqual(restored.get_expansion_threshold(),1.375,places=6)
        self.assertEqual(restored.expert_birth_sessions,[0,0,2])
        self.assertEqual(restored.expert_anchor_ids,[-1,-1,1])
        x=torch.randn(6,8)
        _,source_weights=source.routing_outputs(x)
        _,restored_weights=restored.routing_outputs(x)
        torch.testing.assert_close(source_weights,restored_weights,rtol=0,atol=0)
        tokens=torch.randn(4,6,8)
        torch.testing.assert_close(source(tokens)[0],restored(tokens)[0],rtol=0,atol=0)

    def test_historical_route_and_layer_residual_preservation_are_differentiable(self):
        a=ready_adapter()
        route_mean=torch.randn(3,8)
        route_var=torch.rand(3,8)+0.1
        expert_mean=torch.randn(3,8)
        expert_var=torch.rand(3,8)+0.1
        anchors, reference=a.snapshot_route_anchor_targets(route_mean,route_var)
        a.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2,gate_bias_init=-1.)
        route_loss=a.route_preservation_loss(anchors,reference)
        layer_loss=a.old_feature_preservation_loss(
            route_mean,route_var,expert_mean,expert_var
        )
        total=route_loss+layer_loss
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertIsNotNone(a.router.columns[-1].weight.grad)
        self.assertIsNotNone(a.experts[-1].c_fc.weight.grad)
        self.assertTrue(all(p.grad is None for p in a.router.columns[0].parameters()))
        self.assertTrue(all(p.grad is None for p in a.experts[0].parameters()))

    def test_frozen_historical_experts_stay_eval(self):
        a=ready_adapter(); a.add_expert(session_id=1,anchor_expert_id=0,descriptor_residual_rank=2)
        a.train()
        self.assertFalse(a.experts[0].training); self.assertTrue(a.experts[-1].training)
        self.assertFalse(a.router.columns[0].training)
        self.assertTrue(a.router.columns[-1].training)
        a.freeze_all()
        model = make_bimc(a)
        model.cfg = SimpleNamespace(TRAINER=SimpleNamespace(BiMC=SimpleNamespace(
            VISUAL_MOE=SimpleNamespace(ENABLE=True))))
        model.train()
        self.assertFalse(a.training)
        self.assertFalse(any(p.requires_grad for p in a.parameters()))

    def test_base_reference_threshold_split_is_disjoint(self):
        labels=torch.tensor([0]*4+[1]*4); sources=torch.tensor([10,11,12,13,20,21,22,23])
        c,v=Runner._split_base_rd_reference_rows(labels,sources,torch.ones(8,dtype=torch.bool))
        self.assertFalse((c&v).any()); self.assertTrue((c|v).all())

    def test_semantic_alpha_is_selected_on_independent_query_features(self):
        runner=Runner.__new__(Runner)
        runner.device=torch.device("cpu")
        runner.cfg=SimpleNamespace(TRAINER=SimpleNamespace(BiMC=SimpleNamespace(
            VISUAL_MOE=SimpleNamespace(
                SEMANTIC_CALIBRATION_MAX_ALPHA=0.5,
                SEMANTIC_CALIBRATION_SUPPORT_SHOT=5,
                SEMANTIC_CALIBRATION_QUERY_SHOT=5,
                SEMANTIC_TEMPERATURE=0.07,
                SEMANTIC_RETRIEVAL_TOP_K=1,
            )
        )))
        class FeatureModel:
            @staticmethod
            def inference_all_img_feature(loader):
                return loader["features"],loader["labels"],None,None
        runner.model_without_dp=FeatureModel()
        class_ids=torch.tensor([0,1,2])
        prototypes=torch.eye(3)
        support_features=prototypes.repeat_interleave(5,dim=0)
        query_features=prototypes.repeat_interleave(5,dim=0)
        labels=torch.tensor([0]*5+[1]*5+[2]*5)
        state={
            "class_ids":class_ids,
            "image_proto":prototypes,
            "description_proto":prototypes,
        }
        alpha,diagnostics=runner._calibrate_semantic_alpha(
            state,
            {"features":support_features,"labels":labels},
            {"features":query_features,"labels":labels},
        )
        self.assertGreaterEqual(alpha,0.0)
        self.assertLessEqual(alpha,0.5)
        self.assertEqual(diagnostics["support_count"],15)
        self.assertEqual(diagnostics["query_count"],15)
        self.assertEqual(diagnostics["support_shot"],5)
        self.assertEqual(diagnostics["query_shot"],5)
        self.assertEqual(diagnostics["method"],"independent_base_train_disjoint_configured_shot_support_query")

    def test_base_semantic_support_query_split_is_deterministic(self):
        dm=DatasetManager.__new__(DatasetManager); dm.support_manifest_seed=17
        dm.class_index_in_task=[np.array([0,1])]; dm.train_targets=np.array([0]*20+[1]*20)
        dm.support_manifest={"sessions":{"0":{"0":list(range(20)),"1":list(range(20,40))}}}
        a=dm.build_base_semantic_validation_split(5,5); b=dm.build_base_semantic_validation_split(5,5)
        self.assertEqual(a,b)
        train,support,query=map(set,[a["base_train_source_ids"],a["support_source_ids"],a["query_source_ids"]])
        self.assertFalse(train&support); self.assertFalse(train&query); self.assertFalse(support&query)
        self.assertEqual(len(support),10); self.assertEqual(len(query),10)

if __name__=="__main__": unittest.main()

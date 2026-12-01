"""Regression tests for unified Softmax routing and sample-wise RD expansion."""
import unittest
import tempfile
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
from datasets.data_manager import DatasetManager
from engine.engine import Runner
from main import setup_cfg
from models.bimc import BiMC
from models.clip.model import VisualMoEAdapter

def ready_adapter():
    a=VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=4)
    for d in a.descriptors: d.update_reference(torch.tensor([.1,.11,.09,.1]))
    return a

def make_bimc(adapter):
    m=BiMC.__new__(BiMC); nn.Module.__init__(m)
    block=nn.Module(); block.moe_adapter=adapter
    tr=nn.Module(); tr.resblocks=nn.ModuleList([block])
    vis=nn.Module(); vis.transformer=tr
    m.clip_model=nn.Module(); m.clip_model.visual=vis; m.device=torch.device("cpu")
    return m

class UnifiedDynamicMoETests(unittest.TestCase):
    def test_single_sample_triggers_session_expansion(self):
        a=ready_adapter(); a.set_expansion_threshold(1.)
        scores=torch.tensor([[.2,1.4],[.4,1.6],[1.2,1.3],[.8,2.]])
        a.descriptor_scores=lambda x,require_ready=True:scores
        d=make_bimc(a).plan_layer_expansion(0,{0:{"cls_in":torch.randn(4,8),"labels":torch.tensor([7,7,8,8]),"source_ids":torch.tensor([1,2,3,4])}},[7,8])
        self.assertTrue(d.expand); self.assertEqual(d.triggered_sample_count,1)
        self.assertAlmostEqual(d.max_best_z,1.2); self.assertEqual(d.threshold,1.)

    def test_reuse_if_each_sample_is_covered_by_some_rd(self):
        a=ready_adapter(); a.set_expansion_threshold(1.)
        scores=torch.tensor([[1.4,.2],[1.6,.4],[1.8,.6],[2.,.8]])
        a.descriptor_scores=lambda x,require_ready=True:scores
        d=make_bimc(a).plan_layer_expansion(0,{0:{"cls_in":torch.randn(4,8),"labels":torch.tensor([1,1,2,2]),"source_ids":torch.tensor([1,2,3,4])}},[1,2])
        self.assertFalse(d.expand); self.assertEqual(d.triggered_sample_count,0)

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
            payload=torch.load(target,map_location="cpu")
            self.assertEqual(payload["schema_version"],43)
            self.assertEqual(payload["expansion_policy"]["version"],24)
            self.assertEqual(payload["base_semantic_validation_split"],runner.base_semantic_validation_split)
            restored=make_bimc(VisualMoEAdapter(8,num_experts=2,reduction=2,descriptor_dim=4))
            restored.rebuild_moe_topology(payload["moe_topology"])
            restored.load_state_dict(payload["model_state"],strict=True)
            restored_adapter=restored.clip_model.visual.transformer.resblocks[0].moe_adapter
            self.assertAlmostEqual(restored_adapter.get_expansion_threshold(),0.875,places=6)
            self.assertEqual(restored_adapter.num_experts,3)
            _,weights=restored_adapter.routing_outputs(torch.randn(4,8))
            torch.testing.assert_close(weights.sum(-1),torch.ones(4))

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
        self.assertEqual(diagnostics["method"],"independent_base_train_disjoint_5shot_support_query")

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

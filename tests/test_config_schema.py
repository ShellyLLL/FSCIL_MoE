"""Regression tests for the unique unified FSCIL MoE configuration."""
import unittest
from main import setup_cfg
from engine.engine import Runner
class ConfigSchemaTests(unittest.TestCase):
    def test_cub200_uses_independent_query_and_unified_moe_contract(self):
        cfg=setup_cfg("./configs/datasets/cub200.yaml","./configs/trainers/bimc.yaml")
        moe=cfg.TRAINER.BiMC.VISUAL_MOE
        self.assertEqual(moe.SEMANTIC_CALIBRATION_SUPPORT_SHOT,5)
        self.assertEqual(moe.SEMANTIC_CALIBRATION_QUERY_SHOT,5)
        self.assertFalse(hasattr(moe,"PROTOTYPE_RELIABILITY_K"))
        self.assertEqual(moe.SEMANTIC_RETRIEVAL_TOP_K,5)
        self.assertEqual(moe.INCREMENTAL_DROPOUT,0.0)
        inc=cfg.TRAINER.BiMC.INCREMENTAL
        self.assertEqual(inc.ROUTING_PRESERVATION_WEIGHT,1.0)
        self.assertEqual(inc.LAYER_FEATURE_PRESERVATION_WEIGHT,1.0)
        runner=Runner.__new__(Runner)
        runner.cfg=cfg
        policy=runner._expansion_policy()
        self.assertEqual(policy["version"],25)
        self.assertEqual(policy["incremental"]["routing_preservation_weight"],1.0)
        self.assertEqual(policy["incremental"]["layer_feature_preservation_weight"],1.0)
if __name__=="__main__": unittest.main()

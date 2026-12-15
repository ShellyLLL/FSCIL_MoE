"""Dataset-specific PC-DMoE contracts must not inherit CUB-only artifacts."""
import unittest
from main import setup_cfg


class DatasetConfigTests(unittest.TestCase):
    def test_other_datasets_have_native_splits_and_independent_artifacts(self):
        manifests = set()
        checkpoints = set()
        for name in ('cifar100', 'miniimagenet'):
            with self.subTest(dataset=name):
                cfg = setup_cfg(f'configs/datasets/{name}.yaml',
                                f'configs/trainers/pcdmoe_{name}.yaml')
                options = cfg.TRAINER.BiMC
                self.assertEqual((cfg.DATASET.NUM_CLASSES, cfg.DATASET.NUM_INIT_CLS,
                                  cfg.DATASET.NUM_INC_CLS, cfg.DATASET.NUM_INC_SHOT), (100, 60, 5, 5))
                self.assertTrue(options.VISUAL_MOE.ENABLE)
                self.assertFalse(options.VISUAL_MOE.BILEVEL_CALIBRATION)
                self.assertTrue(options.PCDMOE.SEMANTIC_RELATION_TRANSFER)
                self.assertGreater(options.PCDMOE.BASE_SEMANTIC_CE_WEIGHT, 0)
                self.assertGreater(options.PCDMOE.BASE_VISUAL_GEOMETRY_WEIGHT, 0)
                self.assertFalse(options.PCDMOE.SEMANTIC_EPISODES)
                self.assertFalse(options.VISUAL_MOE.FEATURE_SPACE_HARD_ADMISSION)
                self.assertTrue(options.PCDMOE.ROBUST_RD)
                self.assertEqual(options.PCDMOE.META_EPISODES, 64)
                self.assertEqual(options.PCDMOE.PROTOTYPE_VIEWS, 2)
                self.assertFalse(options.PCDMOE.CLASS_HELDOUT_RECIPE)
                self.assertFalse(options.PCDMOE.BASE_TRANSFER_ENABLE)
                self.assertFalse(options.CHECKPOINT.BASE_INIT)
                self.assertFalse(options.CHECKPOINT.BASE_ADAPTER_INIT)
                self.assertFalse(options.PERFORMANCE_ACCEPTANCE.ENABLE)
                self.assertEqual(options.PERFORMANCE_ACCEPTANCE.SESSION_BASELINE, [])
                self.assertTrue(options.FREEZE_TEXT_ENCODER)
                self.assertTrue(options.FREEZE_VISUAL_BACKBONE)
                self.assertIn(name, cfg.DATASET.SUPPORT_MANIFEST_PATH)
                self.assertIn(name, options.CHECKPOINT.DIR)
                manifests.add(cfg.DATASET.SUPPORT_MANIFEST_PATH)
                checkpoints.add(options.CHECKPOINT.DIR)
        self.assertEqual(len(manifests), 2)
        self.assertEqual(len(checkpoints), 2)


if __name__ == '__main__':
    unittest.main()

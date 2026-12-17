"""Checks for the v3-compatible global visual classifier."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from datasets.miniimagenet import MiniImagenet, WNID_TO_INDEX, CLASSES
from engine.engine import Runner
from main import run_training, setup_cfg
from models.pcdmoe import balance_visual_prototypes, metric_unit, semantic_relation_graph
from utils.evaluator import AccuracyEvaluator


class ShotAwareTests(unittest.TestCase):
    def setUp(self):
        self.runner = Runner.__new__(Runner)
        self.runner.device = 'cpu'
        self.runner.cfg = setup_cfg('configs/datasets/cub200.yaml',
                                    'configs/trainers/pcdmoe_cub200_5shot.yaml')
        self.base = {
            'class_ids': torch.tensor([9, 2]),
            'image_proto': F.normalize(torch.tensor([[1., 1., 0.], [1., -1., 0.]]), dim=1),
            'text_features': torch.eye(3)[:2],
            'base_metric': {'center': torch.zeros(3), 'matrix': torch.diag(torch.tensor([2., 1., 1.]))},
            'support_count': torch.tensor([30, 30]),
            'visual_relation_weight': .02 * torch.eye(3),
            'final_feature_anchors': {
                'labels': torch.tensor([9, 2, 2, 9]),
                'final_features': torch.tensor([[1., 1., 1.], [1., -1., -1.],
                                                [1., -1., 1.], [1., 1., -1.]])
            }
        }
        self.inc = {
            'class_ids': torch.tensor([1, 4]),
            'image_proto': torch.tensor([[0., 0., 1.], [0., 0., -1.]]),
            'text_features': torch.eye(3)[1:],
            'support_count': torch.tensor([5, 30])
        }

    def test_all_paths_share_bank_with_non_contiguous_ids(self):
        runner, base, inc = self.runner, self.base, self.inc
        raw = base['image_proto'].clone()
        self.assertIsNone(runner._semantic_relation_classifier([base])['diagnostic_graph_centers'])
        cache = dict(visual_prototypes=inc['image_proto'], classes=inc['class_ids'],
                     support_count=inc['support_count'], features=inc['image_proto'],
                     labels=inc['class_ids'], source_ids=torch.tensor([31, 32]))
        runner.model_without_dp = SimpleNamespace(build_support_prototypes=lambda *_: cache)
        graph = semantic_relation_graph(torch.cat([base['text_features'], inc['text_features']]))
        trained = runner._build_incremental_bank(None, [1, 4], [base], relation_graph=graph)
        deployed = runner._semantic_relation_classifier([base, inc])
        self.assertEqual(deployed['class_ids'].tolist(), [1, 2, 4, 9])
        bank, before = deployed['image_proto'], deployed['diagnostic_graph_centers']
        self.assertFalse(torch.allclose(bank[0], before[0]))
        self.assertTrue(torch.equal(bank[1:], before[1:]))
        order = trained['global_ids'].argsort()
        torch.testing.assert_close(trained['global_full'][order], bank)
        torch.testing.assert_close(runner._balance_relation_bank(
            before[order.argsort()], [base, inc])[order], bank)
        self.assertTrue(torch.equal(base['image_proto'], raw))
        repeated = runner._semantic_relation_classifier([base, inc])
        self.assertTrue(torch.equal(bank, repeated['image_proto']))

    def test_fewer_sources_give_bounded_correction_and_no_drift_for_base(self):
        bank = self.inc['image_proto'][0].expand(5, -1).clone()
        counts = torch.tensor([1, 5, 10, 30, 1])
        mask = torch.tensor([False, False, False, False, True])
        balanced = balance_visual_prototypes(bank, counts, mask, self.base)
        matrix = self.base['base_metric']['matrix']
        shift = ((balanced - bank) @ matrix).norm(dim=1)
        self.assertTrue((shift <= .100001).all())
        self.assertGreaterEqual(shift[0], shift[1])
        self.assertGreater(shift[1], shift[2])
        self.assertTrue(torch.equal(bank[3:], balanced[3:]))
        self.assertTrue(torch.isfinite(metric_unit(balanced, self.base['base_metric'])).all())

    def test_zero_dispersion_or_singleton_anchors_leave_bank_unchanged(self):
        bank = self.inc['image_proto']
        for features in [torch.ones(4, 3), torch.eye(3)[:2]]:
            anchors = self.base['final_feature_anchors']
            anchors.update(final_features=features, labels=anchors['labels'][:len(features)])
            result = balance_visual_prototypes(bank, self.inc['support_count'],
                                               torch.zeros(2, dtype=torch.bool), self.base)
            self.assertTrue(torch.equal(result, bank))

    def test_score_logging_reuses_embeddings_even_if_correction_is_worse(self):
        r = self.runner
        r.evaluator = AccuracyEvaluator([[9, 2], [1, 4]])
        r.data_manager = SimpleNamespace(class_index_in_task=[[9, 2], [1, 4]],
                                         get_dataloader=lambda *a, **k: [
                                             {'image': torch.eye(4), 'label': torch.tensor([9, 2, 1, 4])}])
        calls = []
        r.model_without_dp = SimpleNamespace(extract_img_feature=lambda x: calls.append(1) or x)
        result = r.inference_task_bilevel(1, dict(class_ids=torch.tensor([9, 2, 1, 4]),
            image_proto=torch.eye(4)[[0, 1, 3, 2]], diagnostic_graph_centers=torch.eye(4),
            diagnostic_raw_centers=torch.eye(4), relation_geometry={}))
        self.assertEqual(len(calls), 1)
        self.assertEqual(result['mean_acc'], 50.)
        self.assertEqual(result['relation_diagnostics']['shot_delta_pp'], -50.)
        self.assertEqual(result['relation_diagnostics']['graph_task_acc'], [100., 100.])

    def test_read_only_comparison_uses_v3_checkpoint_and_never_trains(self):
        with patch('engine.engine.Runner') as constructor, patch('main.set_gpu'), patch('main.set_seed'):
            runner = constructor.return_value
            runner._resume_completed_session = 1
            runner.acc_list = [80., 75.]
            runner.inference_task_bilevel.return_value = {
                'relation_diagnostics': {'graph_acc': 75.}, 'mean_acc': 76.}
            run_training(self.runner.cfg, score_v3=True)
            self.assertFalse(constructor.call_args.args[0].TRAINER.BiMC.PCDMOE.SHOT_AWARE_PROTOTYPES)
            self.assertTrue(runner.cfg.TRAINER.BiMC.PCDMOE.SHOT_AWARE_PROTOTYPES)
            runner.inference_task_bilevel.assert_called_once()
            runner.run.assert_not_called()
            runner.save_checkpoint.assert_not_called()


class MiniImageNetTests(unittest.TestCase):
    def test_mapping_consistent_with_text_and_train_order(self):
        self.assertEqual(len(WNID_TO_INDEX), len(CLASSES))
        with tempfile.TemporaryDirectory() as root:
            split = Path(root, 'miniimagenet', 'split')
            split.mkdir(parents=True)
            for labels, expected in [(('n01558993', 'n01532829'), [1, 0]), (('B', 'A'), [0, 1])]:
                a, b = labels
                (split / 'train.csv').write_text(f'file,label\na,{a}\nb,{b}\n')
                (split / 'test.csv').write_text(f'file,label\nc,{b}\nd,{a}\n')
                data = MiniImagenet(root)
                self.assertEqual(data.train_targets, expected)
                self.assertEqual(data.test_targets, expected[::-1])
            (split / 'test.csv').write_text('file,label\nc,Z\n')
            with self.assertRaisesRegex(ValueError, 'missing from train.csv'):
                MiniImagenet(root)

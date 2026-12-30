import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from datasets.data_manager import DatasetManager
from models.bimc import BiMC, align_visual_centers, bilevel_prototypes, recover_visual_center
from models.pcdmoe import (build_base_bank, capture_birth_targets, class_medians, fit_expert_template,
                          metric_unit, new_expert_activation_loss, rd_responsibilities, replay_birth_loss, select_base_bank, select_shared_visual_metric, shared_visual_metric, session_scores,
                          validate_birth_targets, load_class_heldout_recipe, base_transfer_objective,
                          reset_validation_descriptors, global_anchor_objective, base_visual_geometry_loss,
                          balance_visual_prototypes, fit_visual_relation_weight, semantic_relation_graph,
                          transfer_visual_prototypes, replaced_graph_rows, base_visual_direction, deployment_unit)
from models.prototype_statistics import estimate_visual_nodes, fit_prototype_statistics, fit_direction_strength
from models.prototype_statistics import fit_base_prior, ConditionalVisualMap
from models.prototype_statistics import base_span, competition_unit, fit_competition_scale
from models.prototype_statistics import fit_joint_visual_rows, joint_visual_features
from models.session_bank import SessionBank, improves_admission
from models.siglip_reference import SiglipReference
from utils.evaluator import AccuracyEvaluator, report_fscil_goals


def compute_load_balance_loss(moe_aux_list, num_experts):
    """Base-session load balance over the unified soft router."""
    if not moe_aux_list:
        return torch.tensor(0.0)
    losses = []
    for aux in moe_aux_list:
        weights = aux["route_weights"].float()
        top1 = F.one_hot(weights.argmax(dim=-1), num_classes=num_experts).float()
        losses.append(num_experts * torch.sum(weights.mean(dim=0) * top1.mean(dim=0)))
    return torch.stack(losses).mean()


def _cfg_value(node, name, default):
    return getattr(node, name, default) if node is not None else default


class Runner:
    """FSCIL runner with class-balanced RD detection, dynamic experts and calibrated visual prototypes."""

    def __init__(self, cfg, *, replay_v9=False, replay_v11=False):
        self.cfg = cfg
        self._reading_v11 = replay_v11
        if replay_v11 and (replay_v9 or self._checkpoint_enabled()):
            raise ValueError("v11 replay requires a read-only v11 source.")
        self._reading_v9 = replay_v9
        if replay_v9 and self._checkpoint_enabled():
            raise ValueError("v9 replay requires read-only checkpoints.")
        if self._uses_semantic_relation_transfer():
            self._validate_semantic_relation_config()
        self.data_manager = DatasetManager(cfg)
        self.device = cfg.DEVICE.DEVICE_NAME
        self.model = BiMC(cfg, self.data_manager.template, self.device)
        if torch.cuda.device_count() > 1:
            print(f"Multiple GPUs detected (n_gpus={torch.cuda.device_count()}), use all of them!")
            self.model = nn.DataParallel(self.model)
            self.is_distributed = True
        else:
            self.is_distributed = False
        self.model_without_dp = self.model.module if self.is_distributed else self.model
        self.acc_list, self.task_acc_list = [], []
        self.session_diagnostics = []
        self.base_reference_source_ids = []
        self.base_reference_cls_features = {}
        self.base_reference_prefix_cache = None
        self.base_reference_feature_prototypes = None
        self.base_reference_class_ids = None
        self.base_reference_accuracy_baseline = None
        self.evaluator = AccuracyEvaluator(self.data_manager.class_index_in_task)
        self._rescore_base = False
        self._resume_completed_session = -1
        self._resume_state_dict_list = []
        self._base_for_refit = None
        self.base_semantic_validation_split = None
        self._resume_base_semantic_validation_split = None
        self._load_resume_checkpoint_if_requested()
        if bool(_cfg_value(self._visual_moe_cfg(), "ENABLE", False)):
            support_shot = int(_cfg_value(self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_SUPPORT_SHOT", 5))
            query_shot = int(_cfg_value(self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_QUERY_SHOT", 5))
            self.base_semantic_validation_split = self.data_manager.build_base_semantic_validation_split(
                support_shot=support_shot, query_shot=query_shot
            )
            if (self._resume_base_semantic_validation_split is not None
                    and self.base_semantic_validation_split != self._resume_base_semantic_validation_split):
                raise ValueError("Checkpoint Base semantic-validation split differs from the current support manifest/configuration.")

    # ------------------------------------------------------------------
    # Generic state / model helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _tensor_tree_nbytes(value):
        if torch.is_tensor(value):
            return int(value.numel() * value.element_size())
        if isinstance(value, dict):
            return sum(Runner._tensor_tree_nbytes(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return sum(Runner._tensor_tree_nbytes(item) for item in value)
        return 0

    def _feature_memory_summary(self, state_dict_list):
        """Report persistent feature-anchor/cache memory in bytes and MiB."""
        base_prefix = self._tensor_tree_nbytes(
            None if self.base_reference_prefix_cache is None
            else self.base_reference_prefix_cache.get("prefix_tokens")
        )
        final_anchor_prefix = sum(
            self._tensor_tree_nbytes(state.get("final_feature_anchors", {}).get("prefix_tokens"))
            for state in state_dict_list
        )
        final_anchor_targets = sum(
            self._tensor_tree_nbytes(state.get("final_feature_anchors", {}).get("final_features"))
            for state in state_dict_list
        )
        reference_cls = sum(
            self._tensor_tree_nbytes(cache.get("cls_in"))
            for state in state_dict_list
            for cache in state.get("reference_cls_by_block", {}).values()
        )
        birth_targets = sum(
            self._tensor_tree_nbytes(state.get("final_feature_anchors", {}).get("birth_targets"))
            for state in state_dict_list
        )
        templates = self._tensor_tree_nbytes(state_dict_list[0].get("pcdmoe_expert_templates")) if state_dict_list else 0
        deployment = sum(self._tensor_tree_nbytes(s.get("deployment")) for s in state_dict_list)
        total = (base_prefix + final_anchor_prefix + final_anchor_targets + reference_cls
                 + birth_targets + templates + deployment)
        return {
            "historical_birth_targets_bytes": birth_targets,
            "expert_templates_bytes": templates,
            "deployment_bank_bytes": deployment,
            "base_reference_prefix_bytes": base_prefix,
            "historical_prefix_anchor_bytes": final_anchor_prefix,
            "historical_final_feature_bytes": final_anchor_targets,
            "known_domain_cls_cache_bytes": reference_cls,
            "total_feature_cache_bytes": total,
            "total_feature_cache_mib": float(total / (1024.0 ** 2)),
        }

    def _snapshot_session_transaction(self, state_dict_list):
        """Capture every mutable FSCIL state component before a Session starts."""
        adapter_states = []
        for block_idx, adapter in self._moe_adapters():
            adapter_states.append((
                int(block_idx),
                adapter.export_topology(),
                {key: value.detach().clone() for key, value in adapter.state_dict().items()},
                {name: bool(parameter.requires_grad) for name, parameter in adapter.named_parameters()},
            ))
        base_prototype = getattr(self.model_without_dp, "base_enhanced_visual_prototype", None)
        return {
            "adapters": adapter_states,
            "base_reference_source_ids": list(self.base_reference_source_ids),
            # These reference caches are immutable after Base completion; retain
            # their objects instead of duplicating potentially large CPU tensors.
            "base_reference_cls_features": self.base_reference_cls_features,
            "base_reference_prefix_cache": self.base_reference_prefix_cache,
            "base_reference_feature_prototypes": self.base_reference_feature_prototypes,
            "base_reference_class_ids": self.base_reference_class_ids,
            "base_reference_accuracy_baseline": self.base_reference_accuracy_baseline,
            "base_enhanced_visual_prototype_present": hasattr(
                self.model_without_dp, "base_enhanced_visual_prototype"
            ),
            "base_enhanced_visual_prototype": (
                None if base_prototype is None else base_prototype.detach().clone()
            ),
            "support_manifest": (
                self.data_manager.get_support_manifest()
                if callable(getattr(self.data_manager, "get_support_manifest", None))
                else None
            ),
            "state_dict_list": list(state_dict_list),
            "acc_list": list(self.acc_list),
            "task_acc_list": list(self.task_acc_list),
            "session_diagnostics": list(self.session_diagnostics),
            "rng_state": self._rng_state(),
            "training_modes": {
                name: bool(module.training) for name, module in self.model.named_modules()
            },
        }

    def _restore_session_transaction(self, snapshot, state_dict_list):
        """Roll back model, references, metrics, RNG and module modes as one Session unit."""
        for block_idx, topology, state, requires_grad_state in snapshot["adapters"]:
            adapter = self._adapter_by_block(block_idx)
            adapter.rebuild_topology(topology)
            adapter.load_state_dict(state, strict=True)
            current_parameters = dict(adapter.named_parameters())
            if set(current_parameters) != set(requires_grad_state):
                raise RuntimeError(
                    f"Session rollback parameter topology mismatch in visual block {block_idx}."
                )
            for name, parameter in current_parameters.items():
                parameter.requires_grad_(requires_grad_state[name])
        self.base_reference_source_ids = list(snapshot["base_reference_source_ids"])
        self.base_reference_cls_features = snapshot["base_reference_cls_features"]
        self.base_reference_prefix_cache = snapshot["base_reference_prefix_cache"]
        self.base_reference_feature_prototypes = snapshot["base_reference_feature_prototypes"]
        self.base_reference_class_ids = snapshot["base_reference_class_ids"]
        self.base_reference_accuracy_baseline = snapshot["base_reference_accuracy_baseline"]
        prototype = snapshot["base_enhanced_visual_prototype"]
        if snapshot["base_enhanced_visual_prototype_present"]:
            if prototype is None:
                self.model_without_dp.base_enhanced_visual_prototype = None
            else:
                current = getattr(self.model_without_dp, "base_enhanced_visual_prototype", None)
                if torch.is_tensor(current) and current.shape == prototype.shape:
                    current.copy_(prototype)
                else:
                    self.model_without_dp.base_enhanced_visual_prototype = (
                        prototype.detach().clone().to(self.device)
                    )
        elif hasattr(self.model_without_dp, "base_enhanced_visual_prototype"):
            delattr(self.model_without_dp, "base_enhanced_visual_prototype")
        if snapshot["support_manifest"] is not None:
            restore_manifest = getattr(self.data_manager, "load_support_manifest", None)
            if callable(restore_manifest):
                restore_manifest(snapshot["support_manifest"])
        state_dict_list[:] = snapshot["state_dict_list"]
        self.acc_list = list(snapshot["acc_list"])
        self.task_acc_list = list(snapshot["task_acc_list"])
        self.session_diagnostics = list(snapshot["session_diagnostics"])
        self._restore_rng_state(snapshot["rng_state"])
        for name, module in self.model.named_modules():
            module.training = snapshot["training_modes"].get(name, False)

    def _moe_adapters(self):
        result = []
        for block_idx, block in enumerate(self.model_without_dp.clip_model.visual.transformer.resblocks):
            adapter = getattr(block, "moe_adapter", None)
            if adapter is not None:
                result.append((block_idx, adapter))
        return result

    def _assert_inference_masks_clear(self, context):
        for block_idx, adapter in self._moe_adapters():
            disabled = sorted(getattr(adapter, "_inference_disabled_expert_ids", ()))
            if disabled:
                raise RuntimeError(
                    f"Inference-only expert mask is active in MoE block {block_idx} "
                    f"during {context}: disabled_expert_ids={disabled}. "
                    "Clear diagnostic masks before any FSCIL session or optimization."
                )

    def _assert_pretrained_encoder_frozen(self, context):
        """Fail if any pretrained CLIP parameter outside explicit visual adapters is trainable."""
        for name, parameter in self.model_without_dp.clip_model.named_parameters():
            if "moe_adapter" not in name and parameter.requires_grad:
                raise RuntimeError(
                    f"Pretrained CLIP parameter {name} is trainable during {context}; "
                    "only explicitly inserted visual MoE adapters may be optimized."
                )

    def _assert_moe_frozen(self, context):
        self._assert_pretrained_encoder_frozen(context)
        self._assert_inference_masks_clear(context)
        for block_idx, adapter in self._moe_adapters():
            trainable = [
                name for name, parameter in adapter.named_parameters()
                if parameter.requires_grad
            ]
            if trainable or adapter.training:
                raise RuntimeError(
                    f"MoE block {block_idx} is not fully frozen at {context}: "
                    f"trainable={trainable}, training_mode={adapter.training}."
                )

    def _adapter_by_block(self, block_idx):
        block = self.model_without_dp.clip_model.visual.transformer.resblocks[int(block_idx)]
        adapter = getattr(block, "moe_adapter", None)
        if adapter is None:
            raise KeyError(f"Block {block_idx} has no VisualMoEAdapter.")
        return adapter

    def _visual_moe_cfg(self):
        return self.cfg.TRAINER.BiMC.VISUAL_MOE

    def _uses_bilevel_calibration(self):
        trainer = getattr(getattr(getattr(self, "cfg", None), "TRAINER", None), "BiMC", None)
        return bool(_cfg_value(getattr(trainer, "VISUAL_MOE", None), "BILEVEL_CALIBRATION", False))

    def _uses_semantic_relation_transfer(self):
        return bool(_cfg_value(self._pcdmoe(), "SEMANTIC_RELATION_TRANSFER", False))

    def _validate_semantic_relation_config(self):
        trainer = self.cfg.TRAINER.BiMC
        settings = self._pcdmoe()
        if (not trainer.VISUAL_MOE.ENABLE or not trainer.FREEZE_VISUAL_BACKBONE
                or not trainer.FREEZE_TEXT_ENCODER):
            raise ValueError("PC-MoE relation transfer requires frozen CLIP and enabled visual MoE.")
        if (self._uses_bilevel_calibration() or settings.SEMANTIC_EPISODES
                or settings.CLASS_HELDOUT_RECIPE or settings.BASE_FINAL_REFIT_FULL_SUPPORT
                or settings.BASE_SPECIALIZATION_EPOCHS or settings.PURE_VISUAL_BANK):
            raise ValueError("PC-MoE relation transfer requires the Base mean bank and excludes legacy prototype calibration.")
        if self._readout() != "legacy" and (self._readout() != "multiscale"
                or settings.PROTOTYPE_VIEWS != 2 or not settings.SHOT_AWARE_PROTOTYPES
                or settings.BASE_DIRECTION_METRIC):
            raise ValueError("PC-MoE requires multiscale readout, two orientations, shot correction "
                             "and no legacy BASE_DIRECTION_METRIC override.")
        if _cfg_value(settings, "BASE_DIRECTION_METRIC", False) and not settings.SHOT_AWARE_PROTOTYPES:
            raise ValueError("The Base direction metric requires shot-aware visual prototypes.")
        if _cfg_value(settings, "RD_CALIBRATION_FOLDS", 0):
            raise ValueError("PC-MoE uses fixed Base RD thresholds. Set RD_CALIBRATION_FOLDS to 0.")
        if (settings.RELATION_EPOCHS < 1 or any(not math.isfinite(value) or value <= 0 for value in (
                settings.RELATION_LR, trainer.INCREMENTAL.LOGIT_SCALE))):
            raise ValueError("PC-MoE relation fitting requires positive epochs, learning rate and logit scale.")
        if not math.isfinite(settings.BASE_SEMANTIC_CE_WEIGHT) or settings.BASE_SEMANTIC_CE_WEIGHT < 0:
            raise ValueError("Base semantic cross-entropy requires a finite non-negative weight.")

    def _checkpoint_cfg(self):
        return getattr(self.cfg.TRAINER.BiMC, "CHECKPOINT", None)

    def _expansion_policy(self):
        """Versioned contract for sequential adapted-stream AE-driven expansion."""
        moe = self._visual_moe_cfg()
        inc = self.cfg.TRAINER.BiMC.INCREMENTAL
        opt = self.cfg.TRAINER.BiMC.OPTIM
        data = _cfg_value(self.cfg, "DATASET", None)
        incremental_dropout = float(_cfg_value(moe, "INCREMENTAL_DROPOUT", 0.0))
        if not np.isfinite(incremental_dropout) or abs(incremental_dropout) > 1e-12:
            raise ValueError(
                "INCREMENTAL_DROPOUT must be 0 because incremental support-bank and query "
                "features share deterministic eval-mode encoder semantics."
            )
        option = self._pcdmoe()
        policy = {
            "version": 29,
            "prototype_protocol": "full_support",
            "base_lifecycle": "metric_then_semantic_then_rd_then_meta",
            "rd_validation": "class_heldout_fresh_rd_initialization_false_trigger_budget",
            "pd_definition": "session0_current_minus_session_t_current",
            "decision": "sequential_layerwise_expand_if_any_support_sample_min_historical_rd_z_exceeds_fixed_base_layer_threshold",
            "threshold_calibration": "base_source_exclusive_reference_holdout_max_of_per_sample_min_rd_z_per_layer",
            "session_statistic": "per_sample_minimum_historical_rd_z_then_session_any_trigger",
            "feature_stream": "adapted_hidden_state_after_completed_shallower_blocks",
            "migration": "same_argmin_rd_initializes_expert_and_anchored_rd",
            "expert_initialization": "exact_historical_parameter_copy_and_hidden_width_inheritance",
            "regularization": "l2_sp_to_frozen_migration_snapshot",
            "reuse": "all_existing_experts_and_router_columns_frozen_and_active",
            "rd_fit": "separate_reconstruction_only_on_current_layer_augmented_session_inputs",
            "rd_calibration": "unweighted_deterministic_current_session_reference_errors",
            "router": "single_softmax_over_all_historical_and_new_experts_on_adapted_layer_input",
            "routing_preservation": "frozen_historical_conditional_router_distribution_invariant_plus_new_expert_mass_penalty",
            "layer_feature_preservation": "full_softmax_mixture_delta_against_pre_expansion_historical_residual",
            "feature_preservation": "frozen_prefix_replay_cosine_and_global_historical_prototype_accuracy_distillation_plus_hard_acceptance_gate",
            "historical_prototypes": "immutable_original_support_prototypes",
            "prototype_calibration": "topk_base_semantic_retrieval_with_fixed_alpha_selected_by_independent_configured_shot_query",
            "semantic_alpha_selection": "base_train_disjoint_configured_shot_pseudo_incremental_support_query_grid_search",
            "semantic_calibration_support_shot": int(_cfg_value(moe, "SEMANTIC_CALIBRATION_SUPPORT_SHOT", 5)),
            "semantic_calibration_query_shot": int(_cfg_value(moe, "SEMANTIC_CALIBRATION_QUERY_SHOT", 5)),
            "visual_moe_enabled": bool(_cfg_value(moe, "ENABLE", False)),
            "insert_blocks": [int(v) for v in _cfg_value(moe, "INSERT_BLOCKS", [])],
            "num_base_experts": int(_cfg_value(moe, "NUM_BASE_EXPERTS", 4)),
            "base_reduction": int(_cfg_value(moe, "BASE_REDUCTION", 4)),
            "descriptor_dim": int(_cfg_value(moe, "DESCRIPTOR_DIM", 64)),
            "descriptor_eps": float(_cfg_value(moe, "DESCRIPTOR_EPS", 1e-4)),
            "descriptor_buffer_size": int(_cfg_value(moe, "DESCRIPTOR_BUFFER_SIZE", 500)),
            "descriptor_residual_rank": int(_cfg_value(moe, "DESCRIPTOR_RESIDUAL_RANK", 16)),
            "descriptor_denoise_scale": float(_cfg_value(moe, "DESCRIPTOR_DENOISE_SCALE", 0.05)),
            "descriptor_residual_weight": float(_cfg_value(moe, "DESCRIPTOR_RESIDUAL_WEIGHT", 1e-3)),
            "incremental_gate_bias_init": float(_cfg_value(moe, "INCREMENTAL_GATE_BIAS_INIT", -4.0)),
            "incremental_dropout": incremental_dropout,
            "semantic_temperature": float(_cfg_value(moe, "SEMANTIC_TEMPERATURE", 0.07)),
            "semantic_retrieval_top_k": int(_cfg_value(moe, "SEMANTIC_RETRIEVAL_TOP_K", 5)),
            "semantic_calibration_max_alpha": float(_cfg_value(moe, "SEMANTIC_CALIBRATION_MAX_ALPHA", 0.5)),
            "feature_space_acceptance": {
                "minimum_class_prototype_cosine": float(_cfg_value(moe, "FEATURE_SPACE_MIN_COSINE", 0.98)),
                "maximum_base_reference_accuracy_drop_pp": float(
                    _cfg_value(moe, "FEATURE_SPACE_MAX_ACCURACY_DROP", 0.0)
                ),
                "anchors_per_class": int(_cfg_value(moe, "FEATURE_SPACE_ANCHORS_PER_CLASS", 2)),
                "anchor_batch_size": int(_cfg_value(moe, "FEATURE_SPACE_ANCHOR_BATCH_SIZE", 16)),
            },
            "incremental": {
                "historical_ce_weight": float(_cfg_value(inc, "HISTORICAL_CE_WEIGHT", 0.0)),
                "epochs": int(_cfg_value(inc, "EPOCHS", 6)),
                "logit_scale": float(_cfg_value(inc, "LOGIT_SCALE", 100.0)),
                "l2sp_weight": float(_cfg_value(inc, "L2SP_WEIGHT", 1e-4)),
                "feature_space_preservation_weight": float(
                    _cfg_value(inc, "FEATURE_SPACE_PRESERVATION_WEIGHT", 1.0)
                ),
                "routing_preservation_weight": float(
                    _cfg_value(inc, "ROUTING_PRESERVATION_WEIGHT", 1.0)
                ),
                "layer_feature_preservation_weight": float(
                    _cfg_value(inc, "LAYER_FEATURE_PRESERVATION_WEIGHT", 1.0)
                ),
            },
            "optimizer": {
                "base_epochs": int(_cfg_value(opt, "BASE_EPOCHS", 50)),
                "base_descriptor_epochs": int(_cfg_value(opt, "BASE_DESCRIPTOR_EPOCHS", 8)),
                "incremental_descriptor_epochs": int(_cfg_value(opt, "INCREMENTAL_DESCRIPTOR_EPOCHS", 8)),
                "lr_base_moe": float(_cfg_value(opt, "LR_BASE_MOE", 1e-4)),
                "lr_incremental_expert": float(_cfg_value(opt, "LR_INCREMENTAL_EXPERT", 3e-4)),
                "lr_incremental_router": float(_cfg_value(opt, "LR_INCREMENTAL_ROUTER", 3e-4)),
                "lr_descriptor": float(_cfg_value(opt, "LR_DESCRIPTOR", 1e-3)),
                "weight_decay": float(_cfg_value(opt, "WEIGHT_DECAY", 1e-4)),
            },
            "data": {
                "seed": int(_cfg_value(self.cfg, "SEED", 1)),
                "num_init_classes": int(_cfg_value(data, "NUM_INIT_CLS", -1)),
                "num_incremental_classes": int(_cfg_value(data, "NUM_INC_CLS", -1)),
                "base_shot": int(_cfg_value(data, "NUM_BASE_SHOT", -1)),
                "incremental_shot": int(_cfg_value(data, "NUM_INC_SHOT", -1)),
            },
        }
        if option and any((
            option.ROBUST_RD, option.META_EPISODES, option.BIRTH_ANCHORS, option.SEMANTIC_EPISODES,
            _cfg_value(option, "BASE_BANK_REFINEMENT", False),
        )):
            if (option.META_EPISODES < 0 or not 0 <= option.RD_QUANTILE <= 1
                    or not math.isfinite(option.ACTIVATION_WEIGHT) or option.ACTIVATION_WEIGHT < 0
                    or any(not math.isfinite(rate) or rate <= 0
                           for rate in (option.META_INNER_LR, option.META_OUTER_LR))):
                raise ValueError("Invalid PC-DMoE training or calibration settings.")
            policy["version"] = 29
            policy["pcdmoe"] = dict(option)
            for key in ("SEMANTIC_RELATION_TRANSFER", "SHOT_AWARE_PROTOTYPES", "BASE_DIRECTION_METRIC",
                        "VISUAL_READOUT", "CONDITIONAL_PROTOTYPES", "BASE_SEMANTIC_CE_WEIGHT", "RELATION_EPOCHS", "RELATION_LR"):
                policy["pcdmoe"].pop(key, None)
            if not float(_cfg_value(option, "BASE_VISUAL_GEOMETRY_WEIGHT", 0.0)):
                policy["pcdmoe"].pop("BASE_VISUAL_GEOMETRY_WEIGHT", None)
            if not bool(_cfg_value(option, "BASE_BANK_REFINEMENT", False)):
                policy["pcdmoe"].pop("BASE_BANK_REFINEMENT", None)
            else:
                policy["base_prototype"] = "heldout_selected_regularized_cosine_bank"
            if option.ROBUST_RD:
                policy["decision"] = "sequential_layerwise_median_by_class_max_over_classes"
                if option.RD_CALIBRATION_FOLDS:
                    policy["threshold_calibration"] = "class_heldout_quantile_under_false_trigger_budget"
                else:
                    policy["rd_validation"] = "source_exclusive_base_reference_max"
                policy["session_statistic"] = "max_class_median_min_historical_rd_z"
            if option.META_EPISODES:
                policy["expert_initialization"] = "base_fomaml_layer_template"
            if option.BIRTH_ANCHORS:
                policy["layer_feature_preservation"] += "_and_fixed_birth_feature_and_route_replay"
            if option.SEMANTIC_EPISODES:
                policy["semantic_alpha_selection"] = "shot_matched_global_classifier_pseudo_sessions"
        recipe = self._class_heldout_recipe()
        if recipe is not None:
            policy["class_heldout_recipe"] = recipe
        if self._uses_semantic_relation_transfer():
            self._validate_semantic_relation_config()
            policy["base_prototype"] = "full_base_training_visual_mean"
            if option.ROBUST_RD and option.ACTIVATION_WEIGHT > 0:
                policy["router_initialization"] = "triggered_class_log_odds_with_historical_anchor_bound"
            policy["base_lifecycle"] = "base_moe_then_rd_holdout_then_meta_then_full_base_classifier"
            policy["prototype_calibration"] = "semantic_graph_over_seen_visual_centers"
            policy["semantic_alpha_selection"] = "none"
            if option.ROBUST_RD:
                policy["rd_validation"] = "source_exclusive_base_support_class_medians"
                policy["threshold_calibration"] = "base_class_novelty_quantile"
                policy["session_statistic"] = "max_class_min_historical_rd_median_z"
            policy["semantic_relation_transfer"] = {
                "version": (6 if _cfg_value(option, "BASE_DIRECTION_METRIC", False)
                            else 5 if _cfg_value(option, "SHOT_AWARE_PROTOTYPES", False) else 3),
                "base_semantic_ce_weight": option.BASE_SEMANTIC_CE_WEIGHT,
                "base_visual_geometry_weight": option.BASE_VISUAL_GEOMETRY_WEIGHT,
                "epochs": option.RELATION_EPOCHS,
                "lr": option.RELATION_LR,
                "batch_size": self.cfg.DATALOADER.TRAIN.BATCH_SIZE_BASE,
                "prototype_views": option.PROTOTYPE_VIEWS,
                "metric": "within_class_shrinkage_whitening",
                "expert_admission": bool(_cfg_value(moe, "FEATURE_SPACE_HARD_ADMISSION", False)),
            }
            if self._readout() != "legacy":
                version = (9 if getattr(self, "_reading_v9", False) else
                           11 if getattr(self, "_reading_v11", False) else self._joint_version())
                policy["semantic_relation_transfer"].update(
                    version=version if self._conditional_nodes() else 7, readout=self._readout())
        return policy

    def _class_heldout_recipe(self):
        path = _cfg_value(self._pcdmoe(), "CLASS_HELDOUT_RECIPE", "")
        if not path:
            return None
        recipe = load_class_heldout_recipe(path, int(self.cfg.DATASET.NUM_INC_SHOT),
                                          self.data_manager.get_support_manifest(),
                                          int(_cfg_value(self._pcdmoe(), "PROTOTYPE_VIEWS",1)))
        settings = recipe["selected"]["calibration"]
        moe = self._visual_moe_cfg()
        if (not bool(_cfg_value(self._pcdmoe(), "PURE_VISUAL_BANK", False))
                or int(moe.SEMANTIC_RETRIEVAL_TOP_K) != settings["top_k"]
                or abs(float(moe.SEMANTIC_TEMPERATURE) - settings["temperature"]) > 1e-9
                or settings["alpha"] > float(moe.SEMANTIC_CALIBRATION_MAX_ALPHA)):
            raise ValueError("Classifier geometry/retrieval configuration differs from the frozen calibration recipe.")
        return recipe

    def _validate_frozen_calibration_resume(self, validation, calibrated_alpha, recipe):
        expected_alpha=float(recipe["selected"]["calibration"]["alpha"])
        if (validation.get("method") != "supervised_class_heldout_frozen_recipe"
                or validation.get("recipe") != recipe
                or validation.get("deployment_shot") != int(self.cfg.DATASET.NUM_INC_SHOT)
                or not math.isfinite(calibrated_alpha)
                or abs(calibrated_alpha-expected_alpha)>1e-6):
            raise ValueError("Checkpoint frozen semantic calibration recipe, sources, shot or alpha does not match.")

    def _pcdmoe(self):
        trainer = _cfg_value(getattr(self, "cfg", None), "TRAINER", None)
        return _cfg_value(_cfg_value(trainer, "BiMC", None), "PCDMOE", None)

    @staticmethod
    def _cpu_copy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: Runner._cpu_copy(item) for key, item in value.items()}
        if isinstance(value, list):
            return [Runner._cpu_copy(item) for item in value]
        if isinstance(value, tuple):
            return tuple(Runner._cpu_copy(item) for item in value)
        return copy.deepcopy(value)

    def merge_dicts(self, dict_list):
        """Merge task classifier states by global class id, not append order."""
        if not dict_list:
            raise ValueError("Cannot merge an empty classifier state list.")
        class_ids = []
        per_state_ids = []
        for state in dict_list:
            ids = state.get("class_ids", state.get("class_index"))
            if ids is None:
                raise KeyError("Each task classifier state needs class_ids or class_index.")
            ids = torch.as_tensor(ids, device=self.device, dtype=torch.long).reshape(-1)
            per_state_ids.append(ids)
            class_ids.append(ids)
        all_ids = torch.cat(class_ids, dim=0)
        if torch.unique(all_ids).numel() != all_ids.numel():
            raise ValueError("Classifier states contain duplicate global class ids.")
        order = all_ids.argsort()
        result = {"class_ids": all_ids[order]}
        result["task_ids"] = torch.cat([
            torch.full_like(ids, int(state.get("creation_session", index)))
            for index, (ids, state) in enumerate(zip(per_state_ids, dict_list))
        ])[order]
        candidate_keys = ("description_proto", "text_features", "image_proto")
        for key in candidate_keys:
            if not all(key in state for state in dict_list):
                continue
            chunks = []
            valid = True
            for state, ids in zip(dict_list, per_state_ids):
                value = torch.as_tensor(state[key], device=self.device)
                if value.ndim < 1 or value.size(0) != ids.numel():
                    valid = False
                    break
                chunks.append(value)
            if valid:
                result[key] = torch.cat(chunks, dim=0)[order]
        if "image_proto" not in result:
            raise KeyError("Classifier state is missing calibrated visual prototypes.")
        result["class_index"] = result["class_ids"]
        if dict_list[0].get("base_metric") is not None:
            result["base_metric"] = dict_list[0]["base_metric"]
        return result

    @staticmethod
    def _targets_to_columns(labels, classifier_state):
        class_ids = torch.as_tensor(classifier_state["class_ids"], device=labels.device, dtype=torch.long)
        if class_ids.ndim != 1 or class_ids.numel() == 0:
            raise ValueError("Classifier class_ids must be a non-empty one-dimensional tensor.")
        matches = labels.reshape(-1, 1).eq(class_ids.reshape(1, -1))
        valid = matches.sum(dim=1).eq(1)
        if not valid.all():
            missing = labels[~valid].unique().tolist()
            raise ValueError(
                "Classifier bank must contain each target exactly once; invalid labels: "
                f"{missing}"
            )
        return matches.to(dtype=torch.long).argmax(dim=1)

    @staticmethod
    def _batch_source_ids(batch, expected_size, device):
        raw = None
        if isinstance(batch, dict):
            raw = batch.get("source_ids", batch.get("source_id", batch.get("idx")))
        if raw is None:
            raise KeyError("Incremental batch requires stable source_id for full-Support training.")
        source_ids = torch.as_tensor(raw, device=device).reshape(-1)
        if source_ids.numel() != expected_size:
            raise ValueError("Batch source ids must align with image batch size.")
        return source_ids

    @staticmethod
    def _validate_checkpoint_source_rows(session_index, source_to_class, source_ids, labels, source_kind):
        """Validate cached rows against the complete session support manifest.

        Reference CLS caches may intentionally be a subset (the Base RD
        calibration holdout), while final-feature anchors are selected from
        the complete Session support set. They must both belong to the same
        manifest, but need not be subsets of one another.
        """
        source_ids = torch.as_tensor(source_ids, dtype=torch.long).reshape(-1)
        labels = torch.as_tensor(labels, dtype=torch.long).reshape(-1)
        if (source_ids.numel() == 0 or source_ids.numel() != labels.numel()
                or torch.unique(source_ids).numel() != source_ids.numel()):
            raise ValueError(
                f"Checkpoint task state {session_index} {source_kind} source ids/labels are malformed."
            )
        source_values = [int(value) for value in source_ids.tolist()]
        label_values = [int(value) for value in labels.tolist()]
        missing = [value for value in source_values if value not in source_to_class]
        if missing:
            raise ValueError(
                f"Checkpoint task state {session_index} {source_kind} contains source ids "
                f"outside its support manifest: {missing[:8]}"
            )
        mismatched = [
            (source_id, label, int(source_to_class[source_id]))
            for source_id, label in zip(source_values, label_values)
            if int(source_to_class[source_id]) != label
        ]
        if mismatched:
            raise ValueError(
                f"Checkpoint task state {session_index} {source_kind} labels disagree "
                f"with its support manifest: {mismatched[:8]}"
            )
        return set(source_values)

    def _support_manifest_hash(self):
        """Short stable identity for the exact support protocol in this run."""
        manifest = self.data_manager.get_support_manifest()
        payload = json.dumps(manifest, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def _log_expert_topology(self, tag):
        rows = []
        for block_idx, adapter in self._moe_adapters():
            rows.append(
                f"B{block_idx}:experts={adapter.num_experts} "
                f"birth_sessions={adapter.expert_birth_sessions}"
            )
        if rows:
            print(f"=> [Experts][{tag}] " + " | ".join(rows))

    @torch.no_grad()
    def _routing_diagnostics(self, loader, tag, current_task=None):
        adapters = dict(self._moe_adapters())
        if not adapters:
            return {}
        totals = {
            block: {
                "weight_sum": torch.zeros(adapter.num_experts),
                "global_top1": torch.zeros(adapter.num_experts),
                "base_conditional_top1": torch.zeros(adapter.base_expert_count),
                "weighted_residual_energy": torch.zeros(adapter.num_experts),
                "count": 0,
            }
            for block, adapter in adapters.items()
        }
        self.model.eval()
        for batch in loader:
            images, _ = self.parse_batch(batch)
            _, aux_list = self.model_without_dp.extract_img_feature_train(images)
            for (block_idx, adapter), aux in zip(self._moe_adapters(), aux_list):
                weights = aux["route_weights"].detach().float().cpu()
                item = totals[block_idx]
                item["weight_sum"] += weights.sum(dim=0)
                global_top1 = weights.argmax(dim=-1)
                item["global_top1"] += F.one_hot(
                    global_top1, adapter.num_experts
                ).sum(dim=0)
                base_conditional_top1 = weights[:, :adapter.base_expert_count].argmax(dim=-1)
                item["base_conditional_top1"] += F.one_hot(
                    base_conditional_top1, adapter.base_expert_count
                ).sum(dim=0)
                if "expert_residual_norms" in aux:
                    item["weighted_residual_energy"] += aux["expert_residual_norms"].float().cpu().square() * weights.size(0)
                item["count"] += weights.size(0)
        output = {}
        for block_idx, item in totals.items():
            count = max(1, item["count"])
            means = item["weight_sum"] / count
            global_usage = item["global_top1"] / count
            base_conditional_usage = item["base_conditional_top1"] / count
            rows = []
            adapter = adapters[block_idx]
            for expert_id in range(adapter.num_experts):
                born = adapter.expert_birth_sessions[expert_id]
                role = "new" if current_task is not None and born == int(current_task) else "history"
                global_top1 = float(global_usage[expert_id])
                if expert_id < adapter.base_expert_count:
                    rows.append(
                        f"e{expert_id}({role},birth={born}) base_weight={means[expert_id]:.3f} "
                        f"base_conditional_top1={base_conditional_usage[expert_id]:.3f} "
                        f"global_top1={global_top1:.3f}"
                    )
                else:
                    rows.append(
                        f"e{expert_id}({role},birth={born}) gate_mean={means[expert_id]:.3f} "
                        f"global_top1={global_top1:.3f}"
                    )
            print(f"=> [Router][{tag}][B{block_idx}] " + " | ".join(rows))
            contributions = item["weighted_residual_energy"].sqrt()
            contributions = contributions / contributions.sum().clamp_min(1e-12)
            if current_task and adapter.expert_birth_sessions[-1] == int(current_task):
                print(f"=> [Expert-Contribution][{tag}][B{block_idx}] "
                      f"expert={adapter.num_experts - 1} gate_mean={means[-1]:.6f} "
                      f"weighted_residual_share={contributions[-1]:.6f}")
            output[block_idx] = {
                "weighted_residual_share": contributions,
                "mean_weight": means,
                "global_top1_usage": global_usage,
                "base_conditional_top1_usage": base_conditional_usage,
            }
        return output

    # ------------------------------------------------------------------
    # Checkpoint / resume
    # ------------------------------------------------------------------
    def _checkpoint_enabled(self):
        return bool(_cfg_value(self._checkpoint_cfg(), "ENABLE", False))

    def _checkpoint_dir(self):
        raw = _cfg_value(self._checkpoint_cfg(), "DIR", "checkpoints/fscil_moe")
        return Path(raw)

    @staticmethod
    def _rng_state():
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    @staticmethod
    def _restore_rng_state(state):
        if not state:
            return
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])

    @staticmethod
    def _matches_previous_training_profile(saved, configured):
        """Recognize the complete pre-unification profile, never arbitrary overrides."""
        if "pcdmoe" not in configured:
            return False
        legacy = copy.deepcopy(configured)
        legacy["pcdmoe"]["BASE_TRANSFER_ENABLE"] = False
        legacy["semantic_temperature"] = 0.07
        legacy["optimizer"]["lr_base_moe"] = 1e-4
        legacy["incremental"].update(routing_preservation_weight=1., layer_feature_preservation_weight=1.)
        if saved == legacy:
            return True
        # The other supported source is the v7 CUB / v8 shared profile.
        legacy["pcdmoe"]["BASE_TRANSFER_ENABLE"] = True
        legacy["semantic_temperature"] = 0.15
        legacy["optimizer"]["lr_base_moe"] = 3e-5
        legacy["incremental"].update(routing_preservation_weight=2., layer_feature_preservation_weight=8.)
        return saved == legacy

    def _load_resume_checkpoint_if_requested(self):
        resume = _cfg_value(self._checkpoint_cfg(), "RESUME", "")
        if not resume:
            return
        path = Path(resume)
        if not path.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
        try:
            # RNG state intentionally contains Python/NumPy objects, so this
            # is a trusted local experiment checkpoint rather than a
            # weights-only interchange file.  Explicitly state that for
            # PyTorch versions whose default changed to ``weights_only=True``.
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch versions before the weights_only argument
            payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError("Resume checkpoint must contain a dictionary payload.")
        required = (
            "schema_version", "completed_session", "model_state", "task_states",
            "support_manifest", "moe_topology", "expansion_policy",
            "base_reference_source_ids", "base_reference_cls_features",
            "base_reference_prefix_cache", "base_reference_feature_prototypes", "base_reference_class_ids",
            "base_reference_accuracy_baseline", "base_semantic_validation_split",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(f"Resume checkpoint is missing required fields: {missing}")
        schema = int(payload["schema_version"])
        if schema != 44:
            raise ValueError("Checkpoint must use full-Support prototypes and endpoint PD (schema 44).")
        if not isinstance(payload["model_state"], dict):
            raise TypeError("Resume checkpoint model_state must be a state_dict mapping.")
        if not isinstance(payload["task_states"], list):
            raise TypeError("Resume checkpoint task_states must be a list.")
        diagnostics = payload.get("session_diagnostics", [])
        if not isinstance(diagnostics, list):
            raise TypeError("Resume checkpoint session_diagnostics must be a list.")
        completed_session = int(payload["completed_session"])
        if completed_session < 0 or completed_session >= self.data_manager.num_tasks:
            raise ValueError("Checkpoint completed_session is outside the configured FSCIL task range.")
        manifest = payload.get("support_manifest")
        if manifest is None:
            raise ValueError("Resume checkpoint support_manifest must not be null.")
        # Validate the checkpoint's complete support protocol before using it
        # to verify cached reference and feature-anchor source identities.
        self.data_manager._validate_support_manifest(manifest)
        base_source_to_class = {}
        for class_key, raw_source_ids in manifest["sessions"]["0"].items():
            class_id = int(class_key)
            for raw_source_id in raw_source_ids:
                source_id = int(raw_source_id)
                if source_id in base_source_to_class:
                    raise ValueError(
                        f"Checkpoint Base support manifest reuses source id {source_id}."
                    )
                base_source_to_class[source_id] = class_id

        # Historical feature anchors always use the Base-train partition.
        # Pure visual classifier refitting can add reserved Base training
        # sources after the separate class-heldout recipe has been frozen.
        self.data_manager.load_support_manifest(manifest)
        # DatasetManager defers its manifest on resume. The frozen calibration
        # recipe needs the checkpoint's validated sources to verify its binding.
        checkpoint_policy = payload.get("expansion_policy")
        configured_policy = self._expansion_policy()
        override = _cfg_value(self._checkpoint_cfg(), "NEXT_SESSION_LOSS_OVERRIDE", "")
        if override and isinstance(checkpoint_policy, dict):
            fields = {
                "HISTORICAL_CE_WEIGHT": ("incremental", "historical_ce_weight"),
                "FEATURE_SPACE_PRESERVATION_WEIGHT": ("incremental", "feature_space_preservation_weight"),
                "ROUTING_PRESERVATION_WEIGHT": ("incremental", "routing_preservation_weight"),
                "LAYER_FEATURE_PRESERVATION_WEIGHT": ("incremental", "layer_feature_preservation_weight"),
                "ACTIVATION_WEIGHT": ("pcdmoe", "ACTIVATION_WEIGHT"),
            }
            names = [name.strip() for name in override.split(",")]
            if len(names) != len(set(names)) or any(name not in fields for name in names):
                raise ValueError(f"Unsupported prospective loss override: {override}.")
            checkpoint_policy = copy.deepcopy(checkpoint_policy)
            changes = []
            for name in names:
                section, key = fields[name]
                if key not in checkpoint_policy.get(section, {}) or key not in configured_policy.get(section, {}):
                    raise ValueError(f"The checkpoint and run must both define {name}.")
                prior_value = checkpoint_policy[section][key]
                new_value = configured_policy[section][key]
                checkpoint_policy[section][key] = new_value
                if prior_value != new_value:
                    changes.append(f"{name}: {prior_value} -> {new_value}")
            if checkpoint_policy == configured_policy and changes:
                print(f"=> [Resume-Loss-Override] Session={completed_session + 1} "
                      + ", ".join(changes), flush=True)
        # Older versions used a different classifier and novelty statistic. Only a completed Base can
        # be refitted before any expansion or cross-session evaluation.
        refit_base = False
        saved_relation = checkpoint_policy.get("semantic_relation_transfer") if isinstance(checkpoint_policy, dict) else None
        source_version = saved_relation.get("version") if isinstance(saved_relation, dict) else None
        target_version = configured_policy.get("semantic_relation_transfer", {}).get("version")
        old_hidden = source_version == 7 and saved_relation.get("readout") == "hidden"
        migrate_readout = ((target_version in (7, 13, 14) and (source_version in (3, 5, 6) or old_hidden))
                           or (target_version in (13, 14) and source_version in (7, 8, 9, 10, 11, 12))
                           or (source_version, target_version) == (13, 14))
        if migrate_readout or (source_version, target_version) in ((3, 5), (3, 6), (5, 6)):
            # Only Session 0 has a complete, reproducible history in one file.
            if completed_session != 0:
                if old_hidden:
                    raise ValueError("Hidden-CLS birth centers cannot be mixed with multiscale centers. "
                                     "Resume the original session_00.pth in a separate directory.")
                raise ValueError("Resume with session_00.pth or replay the complete history via --replay_v5 or --replay_v7 or --replay_v9 or --replay_v11.")
            if self._checkpoint_enabled() and path.resolve().parent == self._checkpoint_dir().resolve():
                raise ValueError("Set a separate TRAINER.BiMC.CHECKPOINT.DIR to preserve the previous run.")
            checkpoint_policy = copy.deepcopy(checkpoint_policy)
            checkpoint_policy["semantic_relation_transfer"]["version"] = target_version
            if migrate_readout:
                checkpoint_policy["semantic_relation_transfer"]["readout"] = self._readout()
        if (self._uses_semantic_relation_transfer() and isinstance(saved_relation, dict)
                and saved_relation.get("version") in (1, 2)):
            if completed_session != 0:
                raise ValueError("Use the original session_00.pth to refit the visual relation transform.")
            legacy = copy.deepcopy(configured_policy)
            legacy["semantic_relation_transfer"]["version"] = saved_relation["version"]
            legacy["semantic_relation_transfer"].pop("readout", None)
            legacy["semantic_relation_transfer"].pop("metric")
            legacy["semantic_relation_transfer"].pop("expert_admission")
            legacy["base_prototype"] = "base_training_visual_mean"
            legacy["base_lifecycle"] = "base_moe_then_rd_holdout_then_relation_fit_then_meta"
            if legacy.get("pcdmoe", {}).get("ROBUST_RD"):
                legacy["session_statistic"] = "max_class_median_min_historical_rd_z"
                if saved_relation["version"] == 2:
                    legacy["rd_validation"] = "source_exclusive_base_class_medians"
                    legacy["threshold_calibration"] = "base_class_median_quantile_adjusted_for_way"
                else:
                    legacy["rd_validation"] = "source_exclusive_base_reference_max"
                    legacy["threshold_calibration"] = "base_source_exclusive_reference_holdout_max_of_per_sample_min_rd_z_per_layer"
                if checkpoint_policy.get("threshold_calibration") == "class_heldout_quantile_under_false_trigger_budget":
                    legacy.pop("router_initialization", None)
                    legacy["base_lifecycle"] = "visual_mean_then_relation_fit_then_rd_then_meta"
                    legacy["rd_validation"] = "class_heldout_fresh_rd_initialization_false_trigger_budget"
                    legacy["threshold_calibration"] = "class_heldout_quantile_under_false_trigger_budget"
                    legacy["pcdmoe"]["RD_CALIBRATION_FOLDS"] = 3
            refit_base = checkpoint_policy == legacy
            if refit_base and self._checkpoint_enabled() and path.resolve().parent == self._checkpoint_dir().resolve():
                raise ValueError("Set TRAINER.BiMC.CHECKPOINT.DIR to a separate directory for the refitted Base.")
        # Legacy read-only comparisons use their original training profiles.
        replay = (not self._checkpoint_enabled() and target_version in (5, 7)
                  and not _cfg_value(self.cfg.DATASET, "SUPPORT_MANIFEST_AUTO_SAVE", True))
        if (checkpoint_policy != configured_policy and source_version in (3, 5, 6, 7, 8)
                and (replay or (migrate_readout and completed_session == 0))
                and self._matches_previous_training_profile(checkpoint_policy, configured_policy)):
            print("=> [Compatibility] Frozen legacy Base training profile.")
            configured_policy = checkpoint_policy
        if checkpoint_policy != configured_policy and not refit_base:
            raise ValueError(
                "Checkpoint expansion policy does not match the configured Session-level "
                f"contract: {checkpoint_policy} versus {configured_policy}."
            )
        support_shot = int(_cfg_value(
            self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_SUPPORT_SHOT", 5
        ))
        query_shot = int(_cfg_value(
            self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_QUERY_SHOT", 5
        ))
        stored_semantic_split = payload.get("base_semantic_validation_split")
        if not isinstance(stored_semantic_split, dict):
            raise ValueError("Checkpoint is missing its deterministic Base semantic-validation split.")
        expected_semantic_split = self.data_manager.build_base_semantic_validation_split(
            support_shot=support_shot, query_shot=query_shot
        )
        if stored_semantic_split != expected_semantic_split:
            raise ValueError(
                "Checkpoint Base semantic-validation split does not match the support manifest, "
                "manifest seed and configured independent Support/Query protocol."
            )
        self._resume_base_semantic_validation_split = stored_semantic_split
        base_train_source_to_class = {}
        for raw_source_id in stored_semantic_split["base_train_source_ids"]:
            source_id = int(raw_source_id)
            if source_id not in base_source_to_class:
                raise ValueError(
                    f"Checkpoint Base-train source {source_id} is outside the Base support manifest."
                )
            base_train_source_to_class[source_id] = base_source_to_class[source_id]
        if len(base_train_source_to_class) != len(stored_semantic_split["base_train_source_ids"]):
            raise ValueError("Checkpoint Base-train source ids are duplicated.")

        if completed_session != len(payload["task_states"]) - 1:
            raise ValueError(
                "Resume checkpoint has inconsistent completed_session/task_states length: "
                f"{completed_session} versus {len(payload['task_states'])} states."
            )
        if diagnostics and len(diagnostics) != len(payload["task_states"]):
            raise ValueError(
                "Resume checkpoint has inconsistent session_diagnostics/task_states length: "
                f"{len(diagnostics)} versus {len(payload['task_states'])}."
            )
        topology = payload.get("moe_topology", {})
        if not isinstance(topology, dict):
            raise TypeError("Resume checkpoint moe_topology must be a mapping.")
        expected_topology_blocks = {
            str(block) for block in self.model_without_dp.expandable_blocks()
        }
        if set(topology) != expected_topology_blocks:
            raise ValueError(
                "Checkpoint MoE topology blocks do not match configured insertion blocks: "
                f"{set(topology)} versus {expected_topology_blocks}."
            )
        self.base_reference_source_ids = [
            int(value) for value in payload["base_reference_source_ids"]
        ]
        if (not self.base_reference_source_ids
                or len(set(self.base_reference_source_ids)) != len(self.base_reference_source_ids)):
            raise ValueError("Checkpoint Base reference source ids must be non-empty and unique.")
        if not set(self.base_reference_source_ids).issubset(base_train_source_to_class):
            raise ValueError("Checkpoint Base reference sources must be drawn only from the Base-train partition.")
        raw_reference_cache = payload.get("base_reference_cls_features")
        if not isinstance(raw_reference_cache, dict):
            raise ValueError("Checkpoint is missing cached Base reference CLS features.")
        expected_reference_blocks = {int(value) for value in expected_topology_blocks}
        normalized_reference_cache = {}
        expected_base_ids = torch.as_tensor(
            payload["task_states"][0].get("class_ids", payload["task_states"][0].get("class_index")),
            dtype=torch.long,
        ).reshape(-1)
        for block_idx in expected_reference_blocks:
            cache = raw_reference_cache.get(block_idx, raw_reference_cache.get(str(block_idx)))
            if not isinstance(cache, dict):
                raise ValueError(f"Checkpoint is missing Base reference CLS cache for block {block_idx}.")
            cls_in = torch.as_tensor(cache.get("cls_in")).float()
            labels = torch.as_tensor(cache.get("labels"), dtype=torch.long).reshape(-1)
            source_ids = torch.as_tensor(cache.get("source_ids"), dtype=torch.long).reshape(-1)
            expected_sources = torch.as_tensor(self.base_reference_source_ids, dtype=torch.long)
            adapter = self._adapter_by_block(block_idx)
            if (cls_in.ndim != 2 or cls_in.size(1) != adapter.d_model
                    or cls_in.size(0) == 0 or labels.numel() != cls_in.size(0)
                    or source_ids.numel() != cls_in.size(0)
                    or not torch.isfinite(cls_in).all()
                    or torch.unique(source_ids).numel() != source_ids.numel()
                    or not torch.equal(source_ids, expected_sources)
                    or not torch.equal(torch.unique(labels, sorted=True), expected_base_ids.sort().values)):
                raise ValueError(
                    f"Checkpoint Base reference CLS cache for block {block_idx} is malformed or misaligned."
                )
            self._validate_checkpoint_source_rows(
                0, base_train_source_to_class, source_ids, labels, "Base reference CLS cache"
            )
            normalized_reference_cache[block_idx] = {
                "cls_in": cls_in.cpu().half(),
                "labels": labels.cpu(),
                "source_ids": source_ids.cpu(),
            }
        if set(normalized_reference_cache) != expected_reference_blocks:
            raise ValueError("Checkpoint Base reference CLS cache blocks do not match the MoE topology.")
        self.base_reference_cls_features = normalized_reference_cache
        raw_prefix_cache = payload.get("base_reference_prefix_cache")
        if raw_prefix_cache is None:
            if callable(getattr(getattr(self, "data_manager", None), "get_base_source_dataloader", None)):
                raise ValueError("Production checkpoint is missing cached Base reference prefix tokens.")
            self.base_reference_prefix_cache = None
        else:
            if not isinstance(raw_prefix_cache, dict):
                raise ValueError("Checkpoint Base reference prefix cache must be a mapping.")
            prefix_tokens = torch.as_tensor(raw_prefix_cache.get("prefix_tokens")).float()
            prefix_labels = torch.as_tensor(raw_prefix_cache.get("labels"), dtype=torch.long).reshape(-1)
            prefix_sources = torch.as_tensor(raw_prefix_cache.get("source_ids"), dtype=torch.long).reshape(-1)
            expected_sources = torch.as_tensor(self.base_reference_source_ids, dtype=torch.long)
            if (prefix_tokens.ndim != 3 or prefix_tokens.size(0) == 0
                    or prefix_labels.numel() != prefix_tokens.size(0)
                    or prefix_sources.numel() != prefix_tokens.size(0)
                    or not torch.isfinite(prefix_tokens).all()
                    or torch.unique(prefix_sources).numel() != prefix_sources.numel()
                    or not torch.equal(prefix_sources, expected_sources)
                    or not torch.equal(torch.unique(prefix_labels, sorted=True), expected_base_ids.sort().values)):
                raise ValueError("Checkpoint Base reference prefix cache is malformed or misaligned.")
            self._validate_checkpoint_source_rows(
                0, base_train_source_to_class, prefix_sources, prefix_labels,
                "Base reference prefix cache",
            )
            self.base_reference_prefix_cache = {
                "prefix_tokens": prefix_tokens.cpu().half(),
                "labels": prefix_labels.cpu(),
                "source_ids": prefix_sources.cpu(),
            }
        holdout_prototypes = payload["base_reference_feature_prototypes"]
        holdout_class_ids = payload["base_reference_class_ids"]
        if (holdout_prototypes is None) != (holdout_class_ids is None):
            raise ValueError("Checkpoint Base reference feature prototypes and class ids must be jointly present.")
        if holdout_prototypes is not None:
            holdout_prototypes = torch.as_tensor(holdout_prototypes).float()
            holdout_class_ids = torch.as_tensor(holdout_class_ids, dtype=torch.long).reshape(-1)
            expected_base_ids = torch.as_tensor(
                payload["task_states"][0].get("class_ids", payload["task_states"][0].get("class_index")),
                dtype=torch.long,
            ).reshape(-1)
            if (holdout_prototypes.ndim != 2
                    or holdout_prototypes.size(0) != holdout_class_ids.numel()
                    or holdout_prototypes.size(1) != int(self.model_without_dp.clip_model.visual.output_dim)
                    or not torch.isfinite(holdout_prototypes).all()
                    or not torch.equal(holdout_class_ids.sort().values, expected_base_ids.sort().values)):
                raise ValueError("Checkpoint Base reference feature anchors are malformed or misaligned.")
            self.base_reference_feature_prototypes = F.normalize(holdout_prototypes, dim=-1).cpu().half()
            self.base_reference_class_ids = holdout_class_ids.cpu()
            baseline_accuracy = payload.get("base_reference_accuracy_baseline")
            if (baseline_accuracy is None or not np.isfinite(float(baseline_accuracy))
                    or not 0.0 <= float(baseline_accuracy) <= 100.0):
                raise ValueError("Checkpoint Base reference accuracy baseline is missing or invalid.")
            self.base_reference_accuracy_baseline = float(baseline_accuracy)
        else:
            if callable(getattr(getattr(self, "data_manager", None), "get_base_source_dataloader", None)):
                raise ValueError("Production checkpoint is missing Base reference feature-space anchors.")
            self.base_reference_feature_prototypes = None
            self.base_reference_class_ids = None
            self.base_reference_accuracy_baseline = None
        self.model_without_dp.rebuild_moe_topology(topology)
        self.model_without_dp.load_state_dict(payload["model_state"], strict=True)
        for _, adapter in self._moe_adapters():
            adapter.freeze_all()
        self._assert_moe_frozen("checkpoint restore")
        settings = self._pcdmoe()
        if int(_cfg_value(settings, "META_EPISODES", 0)) > 0:
            templates = payload["task_states"][0].get("pcdmoe_expert_templates")
            adapters = dict(self._moe_adapters())
            if not isinstance(templates, dict) or set(templates) != set(adapters):
                raise ValueError("Checkpoint is missing the required per-layer expert templates.")
            for block, adapter in adapters.items():
                tensors = dict(adapter.experts[0].named_parameters())
                template = templates[block]
                if (not isinstance(template, dict) or template.keys() != tensors.keys()
                        or any(not isinstance(v, torch.Tensor) or v.shape != tensors[k].shape
                               or not torch.isfinite(v).all() for k, v in template.items())):
                    raise ValueError(f"Invalid expert template for block {block}.")
        checkpoint_class_ids = []
        checkpoint_support_sources = set()
        checkpoint_anchor_sources = set()
        for session_index, state in enumerate(payload["task_states"]):
            required_state = ("class_ids", "image_proto", "reference_image_proto",
                              "text_features", "description_proto", "support_count",
                              "anchor_by_block", "final_feature_anchors",
                              "reference_cls_by_block")
            forbidden_state = ("anchor_features", "anchor_labels", "anchor_source_ids")
            retained_raw = [key for key in forbidden_state if key in state]
            if retained_raw:
                raise ValueError(
                    f"Checkpoint task state {session_index} stores forbidden historical sample features: {retained_raw}"
                )
            missing_state = [key for key in required_state if key not in state]
            if missing_state:
                raise ValueError(
                    f"Checkpoint task state {session_index} is missing calibrated fields: {missing_state}"
                )
            if session_index == 0:
                if "semantic_calibration_alpha" not in state:
                    raise ValueError("Checkpoint Base state is missing its independent-Query semantic alpha.")
                if bool(_cfg_value(settings, "BASE_BANK_REFINEMENT", False)):
                    prior = state.get("base_visual_prior")
                    if (not torch.is_tensor(prior) or prior.shape != state["image_proto"].shape
                            or not torch.isfinite(prior).all() or not isinstance(state.get("base_bank_refinement"), dict)):
                        raise ValueError("Checkpoint Base refinement is missing its visual prior or calibrated recipe.")
                    metric = state.get("base_metric")
                    if state["base_bank_refinement"].get("family") == "shared_visual":
                        dim = prior.size(1)
                        if (not isinstance(metric, dict) or metric.get("version") != 1
                                or metric.get("matrix") is None or metric.get("center") is None
                                or metric["matrix"].shape != (dim, dim) or metric["center"].shape != (dim,)
                                or not torch.isfinite(metric["matrix"]).all()
                                or not torch.isfinite(metric["center"]).all()):
                            raise ValueError("Checkpoint shared visual metric is invalid.")
                    elif state["base_bank_refinement"].get("family") == "whiten":
                        dim = prior.size(1)
                        if (not torch.is_tensor(metric) or metric.shape != (dim, dim)
                                or not torch.isfinite(metric).all()
                                or not torch.allclose(metric, metric.T, atol=1e-4)):
                            raise ValueError("Checkpoint is missing a valid shared whitening metric.")
                calibrated_alpha = float(state["semantic_calibration_alpha"])
                if not np.isfinite(calibrated_alpha) or not 0.0 <= calibrated_alpha <= 1.0:
                    raise ValueError("Checkpoint Base semantic calibration alpha is invalid.")
            class_ids = torch.as_tensor(state["class_ids"], dtype=torch.long).reshape(-1)
            expected_ids = torch.as_tensor(
                self.data_manager.class_index_in_task[session_index], dtype=torch.long
            ).reshape(-1)
            if not torch.equal(class_ids.sort().values, expected_ids.sort().values):
                raise ValueError(
                    f"Checkpoint session {session_index} class ids do not match the configured FSCIL split."
                )
            relation_state = state.get("prototype_calibration") == "semantic_relation_transfer"
            if relation_state != self._uses_semantic_relation_transfer():
                raise ValueError("Checkpoint prototype calibration does not match semantic relation transfer settings.")
            if relation_state:
                if migrate_readout and source_version not in (9, 10, 11, 12, 13):
                    # Only Base can be rebuilt with all original training sources.
                    previous = state.pop("deployment", None)
                    if source_version in (7, 8) and saved_relation.get("readout") == "multiscale":
                        # Keep the actual S0 readout, including its fitted W and whitening.
                        if not isinstance(previous, dict):
                            raise ValueError("Missing multiscale Base deployment.")
                        self._base_deployment_source = {k: previous.get(k) for k in (
                            "image_proto", "base_metric", "visual_relation_weight", "final_feature_anchors")}
                        self._validate_deployment({**state, "deployment": self._base_deployment_source},
                                                  0, raw_base=True)
                elif source_version in (7, 9, 10, 11, 12, 13, 14):
                    if source_version in (13, 14) and "joint_centers" not in state["deployment"]:
                        raise ValueError("Missing joint visual centers.")
                    if migrate_readout and source_version in (9, 10) and target_version in (13, 14):
                        base = state["deployment"]
                        saved_stats = base["statistics"]
                        if not torch.allclose(saved_stats["between"], saved_stats["between"].T, atol=1e-6):
                            raise ValueError("Invalid previous Base covariance.")
                        base["statistics"] = fit_base_prior(
                            saved_stats["means"], state["support_count"], state["text_features"],
                            saved_stats["within"], base["base_metric"])
                    self._validate_deployment(state, session_index, version=source_version)
                    if migrate_readout and source_version == 13:
                        # Refit only the frozen component from the S0 training manifest.
                        del state["deployment"]["joint_metric"], state["deployment"]["joint_centers"]
                if session_index == 0:
                    weight = state.get("visual_relation_weight")
                    dim = torch.as_tensor(state["image_proto"]).size(-1)
                    if (not torch.is_tensor(weight) or weight.shape != (dim, dim)
                            or not weight.is_floating_point() or not torch.isfinite(weight).all()
                            or calibrated_alpha != 0.0):
                        raise ValueError("Checkpoint Base visual relation transform is invalid.")
                    if not refit_base and state.get("base_bank_refinement", {}).get("family") != "shared_visual":
                        raise ValueError("Checkpoint relation classifier is missing its shared visual metric.")
                    if (not refit_base and _cfg_value(settings, "SHOT_AWARE_PROTOTYPES", False)
                            and torch.count_nonzero(state["base_metric"]["center"])):
                        raise ValueError("Shot-aware prototypes require the zero-centered v3 metric.")
            elif session_index == 0 and state.get("prototype_calibration") == "bimc":
                if not self._uses_bilevel_calibration():
                    raise ValueError("A BiMC Base checkpoint requires BILEVEL_CALIBRATION.")
            elif session_index == 0:
                validation = state.get("semantic_calibration_validation")
                support_shot = int(_cfg_value(
                    self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_SUPPORT_SHOT", 5
                ))
                query_shot = int(_cfg_value(
                    self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_QUERY_SHOT", 5
                ))
                max_alpha = float(_cfg_value(
                    self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_MAX_ALPHA", 0.5
                ))
                if not isinstance(validation, dict) or validation.get("available") is not True:
                    raise ValueError("Checkpoint Base semantic alpha lacks independent Support/Query evidence.")
                frozen_recipe = self._class_heldout_recipe()
                if frozen_recipe is not None:
                    self._validate_frozen_calibration_resume(validation,calibrated_alpha,frozen_recipe)
                else:
                    if (int(validation.get("support_shot", -1)) != support_shot
                            or int(validation.get("query_shot", -1)) != query_shot
                            or int(validation.get("support_count", -1)) != support_shot * class_ids.numel()
                            or int(validation.get("query_count", -1)) != query_shot * class_ids.numel()
                            or int(validation.get("base_class_count", -1)) != class_ids.numel()):
                        raise ValueError("Checkpoint Base semantic calibration evidence does not match the configured protocol.")
                    if (bool(_cfg_value(settings, "SEMANTIC_EPISODES", False))
                            and validation.get("deployment_shot") != int(self.cfg.DATASET.NUM_INC_SHOT)):
                        raise ValueError("Checkpoint semantic calibration uses a different deployment shot.")
                    validation_accuracy = float(validation.get("validation_accuracy", float("nan")))
                    selected_alpha = float(validation.get("selected_alpha", float("nan")))
                    candidates = validation.get("candidate_results")
                    if (not np.isfinite(validation_accuracy) or not 0.0 <= validation_accuracy <= 1.0
                            or not np.isfinite(selected_alpha) or abs(selected_alpha - calibrated_alpha) > 1e-6
                            or not isinstance(candidates, list) or not candidates):
                        raise ValueError("Checkpoint Base semantic calibration evidence is malformed.")
                    candidate_pairs = []
                    for candidate in candidates:
                        candidate_alpha = float(candidate.get("alpha", float("nan")))
                        candidate_accuracy = float(candidate.get("query_accuracy", float("nan")))
                        if (not np.isfinite(candidate_alpha) or not 0.0 <= candidate_alpha <= max_alpha
                                or not np.isfinite(candidate_accuracy) or not 0.0 <= candidate_accuracy <= 1.0):
                            raise ValueError("Checkpoint Base semantic calibration candidate is invalid.")
                        candidate_pairs.append((candidate_alpha, candidate_accuracy))
                    best_accuracy = max(value for _, value in candidate_pairs)
                    best_alpha = min(alpha for alpha, value in candidate_pairs if value >= best_accuracy - 1e-12)
                    if (abs(validation_accuracy - best_accuracy) > 1e-6
                            or abs(selected_alpha - best_alpha) > 1e-6):
                        raise ValueError("Checkpoint Base semantic alpha is not the best recorded independent-Query candidate.")
            elif state.get("prototype_calibration") == "bimc":
                if not self._uses_bilevel_calibration():
                    raise ValueError("An incremental BiMC checkpoint requires BILEVEL_CALIBRATION.")
            else:
                calibration_alpha = torch.as_tensor(
                    state.get("calibration_alpha"), dtype=torch.float32
                ).reshape(-1)
                semantic_confidence = torch.as_tensor(
                    state.get("semantic_confidence"), dtype=torch.float32
                ).reshape(-1)
                deployed_alpha = float(state.get("deployment_prior_weight", calibrated_alpha))
                if not math.isfinite(deployed_alpha) or not 0.0 <= deployed_alpha <= 1.0:
                    raise ValueError(f"Checkpoint Session {session_index} has an invalid deployment prior weight.")
                if (calibration_alpha.numel() != class_ids.numel()
                        or not torch.isfinite(calibration_alpha).all()
                        or (calibration_alpha < 0).any() or (calibration_alpha > 1).any()
                        or not torch.allclose(
                            calibration_alpha,
                            torch.full_like(calibration_alpha, deployed_alpha),
                            rtol=0.0, atol=1e-6,
                        )):
                    reference = ("its recorded deployment prior weight" if "deployment_prior_weight" in state
                                 else "the Base independently validated fixed alpha")
                    raise ValueError(
                        f"Checkpoint incremental Session {session_index} calibration alpha "
                        f"does not match {reference}."
                    )
                if (semantic_confidence.numel() != class_ids.numel()
                        or not torch.isfinite(semantic_confidence).all()
                        or (semantic_confidence < 0).any() or (semantic_confidence > 1).any()):
                    raise ValueError(
                        f"Checkpoint incremental Session {session_index} semantic confidence is malformed."
                    )
            checkpoint_class_ids.append(class_ids)
            session_manifest = manifest["sessions"][str(session_index)]
            expected_manifest_classes = {str(int(value)) for value in class_ids.tolist()}
            if set(session_manifest) != expected_manifest_classes:
                raise ValueError(
                    f"Checkpoint task state {session_index} support-manifest classes "
                    "do not match its classifier classes."
                )
            session_support_source_to_class = {}
            for class_key, raw_source_ids in session_manifest.items():
                class_id = int(class_key)
                for raw_source_id in raw_source_ids:
                    source_id = int(raw_source_id)
                    if source_id in session_support_source_to_class:
                        raise ValueError(
                            f"Checkpoint session {session_index} support manifest reuses source {source_id}."
                        )
                    session_support_source_to_class[source_id] = class_id
            session_support_sources = set(session_support_source_to_class)
            state_source_to_class = (
                base_train_source_to_class if session_index == 0
                else session_support_source_to_class
            )
            support_count = torch.as_tensor(state["support_count"], dtype=torch.long).reshape(-1)
            prototype_source_to_class = dict(state_source_to_class)
            if session_index == 0 and relation_state and not refit_base:
                prototype_source_to_class = base_source_to_class
            if session_index == 0 and bool(_cfg_value(settings, "PURE_VISUAL_BANK", False)):
                for source_id in stored_semantic_split["support_source_ids"]:
                    prototype_source_to_class[int(source_id)] = base_source_to_class[int(source_id)]
                if bool(_cfg_value(settings, "BASE_FINAL_REFIT_FULL_SUPPORT", False)):
                    for source_id in stored_semantic_split["query_source_ids"]:
                        prototype_source_to_class[int(source_id)] = base_source_to_class[int(source_id)]
            expected_support_count = torch.as_tensor([
                sum(1 for value in prototype_source_to_class.values() if int(value) == int(class_id))
                for class_id in class_ids.tolist()
            ], dtype=torch.long)
            if (support_count.numel() != class_ids.numel()
                    or (support_count <= 0).any()
                    or not torch.equal(support_count.cpu(), expected_support_count)):
                raise ValueError(
                    f"Checkpoint session {session_index} support_count does not match its "
                    "Base-train/support-manifest source protocol."
                )
            for key in ("image_proto", "reference_image_proto", "text_features",
                        "description_proto"):
                prototype = torch.as_tensor(state[key]).float()
                if prototype.ndim != 2 or prototype.size(0) != class_ids.numel():
                    raise ValueError(
                        f"Checkpoint task state {session_index} has invalid {key}/class-id alignment."
                    )
                if key != "image_proto" and prototype.shape != torch.as_tensor(
                    state["image_proto"]
                ).shape:
                    raise ValueError(
                        f"Checkpoint task state {session_index} has inconsistent prototype dimensions."
                    )
                if not torch.isfinite(prototype).all():
                    raise ValueError(
                        f"Checkpoint task state {session_index} has non-finite {key}."
                    )
            reference_cls_by_block = state["reference_cls_by_block"]
            if not isinstance(reference_cls_by_block, dict) or not reference_cls_by_block:
                raise ValueError(f"Checkpoint task state {session_index} has no reference CLS cache.")
            expected_reference_blocks = {int(value) for value in expected_topology_blocks}
            session_reference_sources = None
            if {int(value) for value in reference_cls_by_block} != expected_reference_blocks:
                raise ValueError(f"Checkpoint task state {session_index} reference CLS blocks do not match MoE topology.")
            for block_idx, cache in reference_cls_by_block.items():
                cls_in = torch.as_tensor(cache.get("cls_in")).float()
                labels = torch.as_tensor(cache.get("labels"), dtype=torch.long).reshape(-1)
                source_ids = torch.as_tensor(cache.get("source_ids"), dtype=torch.long).reshape(-1)
                adapter = self._adapter_by_block(int(block_idx))
                if (cls_in.ndim != 2 or cls_in.size(1) != adapter.d_model
                        or cls_in.size(0) == 0 or labels.numel() != cls_in.size(0)
                        or source_ids.numel() != cls_in.size(0)
                        or torch.unique(source_ids).numel() != source_ids.numel()
                        or not torch.isfinite(cls_in).all()
                        or not torch.equal(torch.unique(labels, sorted=True), class_ids.sort().values)):
                    raise ValueError(
                        f"Checkpoint task state {session_index} block {block_idx} reference CLS cache is malformed."
                    )
                self._validate_checkpoint_source_rows(
                    session_index, state_source_to_class,
                    source_ids, labels, "reference CLS cache",
                )
                if session_reference_sources is None:
                    session_reference_sources = set(int(value) for value in source_ids.tolist())
                elif session_reference_sources != set(int(value) for value in source_ids.tolist()):
                    raise ValueError(
                        f"Checkpoint task state {session_index} reference CLS blocks disagree on source identity."
                    )
            if not session_reference_sources:
                raise ValueError(f"Checkpoint task state {session_index} has an empty reference CLS source set.")
            expected_reference_sources = (
                set(self.base_reference_source_ids) if session_index == 0
                else set(state_source_to_class)
            )
            if session_reference_sources != expected_reference_sources:
                missing_sources = sorted(expected_reference_sources - session_reference_sources)
                unexpected_sources = sorted(session_reference_sources - expected_reference_sources)
                raise ValueError(
                    f"Checkpoint task state {session_index} reference CLS cache does not cover "
                    f"its exact source protocol: missing={missing_sources}, unexpected={unexpected_sources}."
                )
            if checkpoint_support_sources.intersection(session_support_sources):
                raise ValueError(
                    f"Checkpoint task state {session_index} reuses support sources from an earlier Session."
                )
            checkpoint_support_sources.update(session_support_sources)
            feature_anchors = state["final_feature_anchors"]
            if bool(_cfg_value(settings, "BIRTH_ANCHORS", False)):
                validate_birth_targets(feature_anchors, list(self._moe_adapters()), session_index)

            if not isinstance(feature_anchors, dict):
                raise ValueError(f"Checkpoint task state {session_index} has no final feature-space anchors.")
            prefix_tokens = torch.as_tensor(feature_anchors.get("prefix_tokens"))
            final_features = torch.as_tensor(feature_anchors.get("final_features"))
            anchor_sources = torch.as_tensor(feature_anchors.get("source_ids"), dtype=torch.long).reshape(-1)
            anchor_labels = torch.as_tensor(feature_anchors.get("labels"), dtype=torch.long).reshape(-1)
            anchor_class_ids = torch.as_tensor(feature_anchors.get("class_ids"), dtype=torch.long).reshape(-1)
            expected_anchor_session = int(feature_anchors.get("session_id", -1))
            if (prefix_tokens.ndim != 3 or final_features.ndim != 2
                    or prefix_tokens.size(0) != final_features.size(0)
                    or final_features.size(0) != anchor_sources.numel()
                    or anchor_labels.numel() != anchor_sources.numel()
                    or not torch.equal(torch.unique(anchor_labels, sorted=True), anchor_class_ids.sort().values)
                    or not torch.equal(anchor_class_ids.sort().values, class_ids.sort().values)
                    or expected_anchor_session != int(session_index)
                    or final_features.size(1) != int(torch.as_tensor(state["image_proto"]).size(1))
                    or final_features.size(0) == 0
                    or not torch.isfinite(prefix_tokens.float()).all()
                    or not torch.isfinite(final_features.float()).all()
                    or torch.unique(anchor_sources).numel() != anchor_sources.numel()):
                raise ValueError(f"Checkpoint task state {session_index} has malformed final feature anchors.")
            anchor_source_set = self._validate_checkpoint_source_rows(
                session_index, state_source_to_class,
                anchor_sources, anchor_labels, "final feature anchors",
            )
            if checkpoint_anchor_sources.intersection(anchor_source_set):
                raise ValueError(
                    f"Checkpoint task state {session_index} reuses historical feature-anchor sources."
                )
            checkpoint_anchor_sources.update(anchor_source_set)
            anchor_by_block = state["anchor_by_block"]
            if not isinstance(anchor_by_block, dict) or not anchor_by_block:
                raise ValueError(f"Checkpoint task state {session_index} has no per-layer old-class anchors.")
            anchor_blocks = {int(block) for block in anchor_by_block}
            if bool(self._visual_moe_cfg().ENABLE) and anchor_blocks != {int(block) for block in expected_topology_blocks}:
                raise ValueError(
                    f"Checkpoint task state {session_index} anchor blocks do not match MoE topology."
                )
            for block_idx, bank in anchor_by_block.items():
                anchor_fields = ("class_ids", "route_mean", "route_var", "expert_mean", "expert_var")
                missing_anchor = [key for key in anchor_fields if key not in bank]
                if missing_anchor:
                    raise ValueError(
                        f"Checkpoint task state {session_index} block {block_idx} "
                        f"is missing anchor fields: {missing_anchor}"
                    )
                anchor_ids = torch.as_tensor(bank["class_ids"], dtype=torch.long).reshape(-1)
                if not torch.equal(anchor_ids.sort().values, class_ids.sort().values):
                    raise ValueError(
                        f"Checkpoint task state {session_index} block {block_idx} "
                        "anchor class ids do not match classifier class ids."
                    )
                route_mean = torch.as_tensor(bank["route_mean"]).float()
                route_var = torch.as_tensor(bank["route_var"]).float()
                expert_mean = torch.as_tensor(bank["expert_mean"]).float()
                expert_var = torch.as_tensor(bank["expert_var"]).float()
                expected_anchor_dim = self._adapter_by_block(int(block_idx)).d_model
                if (route_mean.ndim != 2 or route_var.shape != route_mean.shape
                        or route_mean.size(0) != class_ids.numel()
                        or route_mean.size(1) != expected_anchor_dim):
                    raise ValueError(
                        f"Checkpoint task state {session_index} block {block_idx} "
                        "has misaligned reference-route anchor tensors."
                    )
                if (expert_mean.shape != route_mean.shape or expert_var.shape != route_var.shape):
                    raise ValueError(
                        f"Checkpoint task state {session_index} block {block_idx} has misaligned expert-input anchors."
                    )
                for tensor in (route_mean, route_var, expert_mean, expert_var):
                    if not torch.isfinite(tensor).all():
                        raise ValueError(
                            f"Checkpoint task state {session_index} block {block_idx} "
                            "contains non-finite anchors."
                        )
                if (route_var < 0).any() or (expert_var < 0).any():
                    raise ValueError(
                        f"Checkpoint task state {session_index} block {block_idx} "
                        "contains negative anchor variances."
                    )
        all_checkpoint_ids = torch.cat(checkpoint_class_ids)
        if torch.unique(all_checkpoint_ids).numel() != all_checkpoint_ids.numel():
            raise ValueError("Checkpoint task states contain duplicate global class ids.")
        base_proto = payload.get("base_enhanced_visual_prototype")
        if base_proto is None:
            raise ValueError("Checkpoint is missing the frozen Base reference visual prototype bank.")
        base_proto = torch.as_tensor(base_proto).float()
        expected_base = torch.as_tensor(
            payload["task_states"][0]["image_proto"]
        ).float()
        if base_proto.shape != expected_base.shape or not torch.isfinite(base_proto).all():
            raise ValueError("Checkpoint Base enhanced visual prototype bank has invalid shape or values.")
        if not torch.allclose(base_proto.cpu(), expected_base.cpu(), rtol=1e-5, atol=1e-6):
            raise ValueError("Checkpoint Base reference prototype bank disagrees with Base task state.")
        self.model_without_dp.base_enhanced_visual_prototype = base_proto.to(self.device)
        for block_idx, adapter in self._moe_adapters():
            adapter.assert_descriptors_ready()
            adapter.get_expansion_threshold()
            births = list(adapter.expert_birth_sessions)
            if len(births) != adapter.num_experts or any(
                int(session) < 0 or int(session) > completed_session for session in births
            ):
                raise ValueError(f"Checkpoint block {block_idx} has invalid expert birth-session metadata.")
            if any(int(session) != 0 for session in births[:adapter.base_expert_count]):
                raise ValueError(f"Checkpoint block {block_idx} has non-Base birth metadata in its Base pool.")
            incremental_births = births[adapter.base_expert_count:]
            if (len(incremental_births) != len(set(incremental_births))
                    or incremental_births != sorted(incremental_births)):
                raise ValueError(
                    f"Checkpoint block {block_idx} has duplicate or non-monotonic expansion birth sessions."
                )
        acc_list = payload.get("acc_list")
        task_acc_list = payload.get("task_acc_list")
        expected_sessions = completed_session + 1
        if (not isinstance(acc_list, list) or len(acc_list) != expected_sessions
                or not all(np.isfinite(float(value)) for value in acc_list)):
            raise ValueError("Checkpoint acc_list must contain one finite AA entry per completed session.")
        if (not isinstance(task_acc_list, list) or len(task_acc_list) != expected_sessions):
            raise ValueError("Checkpoint task_acc_list must contain one entry per completed session.")
        for session_index, values in enumerate(task_acc_list):
            if (not isinstance(values, (list, tuple))
                    or len(values) != session_index + 1
                    or not all(np.isfinite(float(value)) for value in values)):
                raise ValueError(
                    f"Checkpoint task accuracy history for session {session_index} is incomplete or non-finite."
                )
        if refit_base:
            self._base_for_refit = payload["task_states"][0]
            self._restore_rng_state(payload.get("rng_state"))
            print(f"=> [Base-Refit] Loaded frozen encoder and templates from {path}. "
                  f"Previous S0={acc_list[0]:.2f}%. Re-evaluating Session 0.")
            return
        self._resume_state_dict_list = payload.get("task_states", [])
        self.acc_list = list(acc_list)
        self.task_acc_list = [list(values) for values in task_acc_list]
        self.session_diagnostics = diagnostics
        self._refresh_templates = bool(target_version in (13, 14) and migrate_readout
                                       and source_version not in (11, 12, 13))
        if self._refresh_templates:
            self._resume_state_dict_list[0].pop("pcdmoe_expert_templates", None)
        self._rescore_base = migrate_readout or (source_version in (3, 5) and target_version == 6)
        self._resume_completed_session = completed_session
        self._restore_rng_state(payload.get("rng_state"))
        print(f"=> Resumed session {self._resume_completed_session} from {path}")

    def save_checkpoint(self, completed_session, state_dict_list):
        if not self._checkpoint_enabled():
            return None
        self._assert_moe_frozen("checkpoint save")
        directory = self._checkpoint_dir()
        directory.mkdir(parents=True, exist_ok=True)
        topology = self.model_without_dp.export_moe_topology()
        payload = {
            "schema_version": 44,
            "completed_session": int(completed_session),
            "base_reference_source_ids": list(self.base_reference_source_ids),
            "base_reference_cls_features": self._cpu_copy(self.base_reference_cls_features),
            "base_reference_prefix_cache": self._cpu_copy(getattr(self, "base_reference_prefix_cache", None)),
            "base_reference_feature_prototypes": self._cpu_copy(getattr(self, "base_reference_feature_prototypes", None)),
            "base_reference_class_ids": self._cpu_copy(getattr(self, "base_reference_class_ids", None)),
            "base_reference_accuracy_baseline": self._cpu_copy(getattr(self, "base_reference_accuracy_baseline", None)),
            "model_state": self._cpu_copy(self.model_without_dp.state_dict()),
            "moe_topology": topology,
            "task_states": self._cpu_copy(state_dict_list),
            "base_enhanced_visual_prototype": self._cpu_copy(self.model_without_dp.base_enhanced_visual_prototype),
            "support_manifest": self.data_manager.get_support_manifest(),
            "base_semantic_validation_split": self.base_semantic_validation_split,
            "acc_list": list(self.acc_list),
            "task_acc_list": copy.deepcopy(self.task_acc_list),
            "session_diagnostics": self._cpu_copy(self.session_diagnostics),
            "expansion_policy": self._expansion_policy(),
            "rng_state": self._rng_state(),
            "config": self.cfg.dump() if hasattr(self.cfg, "dump") else str(self.cfg),
        }
        target = directory / f"session_{int(completed_session):02d}.pth"
        publish_targets = [target]
        if bool(_cfg_value(self._checkpoint_cfg(), "SAVE_EVERY_SESSION", True)):
            publish_targets.append(directory / "latest.pth")
        temp_paths = [path.with_suffix(path.suffix + ".tmp") for path in publish_targets]
        backup_paths = [path.with_suffix(path.suffix + ".bak") for path in publish_targets]
        for temp_path in temp_paths:
            if temp_path.exists():
                temp_path.unlink()
        for backup_path in backup_paths:
            if backup_path.exists():
                backup_path.unlink()
        try:
            for temp_path in temp_paths:
                torch.save(payload, temp_path)
            backed_up = []
            published = []
            try:
                for path, backup_path in zip(publish_targets, backup_paths):
                    if path.exists():
                        os.replace(path, backup_path)
                        backed_up.append((path, backup_path))
                for temp_path, path in zip(temp_paths, publish_targets):
                    os.replace(temp_path, path)
                    published.append(path)
            except Exception:
                for path in published:
                    if path.exists():
                        path.unlink()
                for path, backup_path in reversed(backed_up):
                    if backup_path.exists():
                        if path.exists():
                            path.unlink()
                        os.replace(backup_path, path)
                raise
            else:
                for _, backup_path in backed_up:
                    if backup_path.exists():
                        try:
                            backup_path.unlink()
                        except OSError:
                            pass
        finally:
            for temp_path in temp_paths:
                if temp_path.exists():
                    try:
                        temp_path.unlink()
                    except OSError:
                        pass
        print(f"=> Saved checkpoint: {target}")
        return target

    # ------------------------------------------------------------------
    # Base MoE and descriptors
    # ------------------------------------------------------------------
    def build_base_optimizer(self):
        optim_cfg = self.cfg.TRAINER.BiMC.OPTIM
        base_lr = _cfg_value(optim_cfg, "LR_BASE_MOE", _cfg_value(optim_cfg, "LR_MOE", 1e-4))
        wd = _cfg_value(optim_cfg, "WEIGHT_DECAY", 1e-4)
        moe_params = []
        for name, param in self.model_without_dp.named_parameters():
            if not param.requires_grad or "moe_adapter" not in name:
                continue
            # Descriptors are fitted in a separate reconstruction-only stage.
            if ".descriptors." in name:
                continue
            moe_params.append(param)
        if not moe_params:
            raise RuntimeError("No trainable Base visual MoE parameters were found.")
        return optim.AdamW([{ "params": moe_params, "lr": base_lr }], weight_decay=wd,
                           betas=tuple(_cfg_value(optim_cfg, "BETAS", (0.9, 0.999))))

    def _train_descriptor(
        self, adapter, expert_id, values, epochs, sample_weights=None,
        calibration_values=None, calibration_weights=None,
    ):
        """Fit a Base RD or anchored residual; reference errors may reuse support sources."""
        descriptor = adapter.descriptors[int(expert_id)]
        descriptor.float()
        values = values.detach().float()
        if values.ndim != 2 or values.size(0) < 3 or not torch.isfinite(values).all():
            raise ValueError("AE fitting requires at least three finite CLS representations.")
        weights = (
            torch.ones(values.size(0), device=values.device)
            if sample_weights is None
            else torch.as_tensor(sample_weights, device=values.device).float().reshape(-1)
        )
        if (weights.numel() != values.size(0) or not torch.isfinite(weights).all()
                or (weights < 0).any() or not bool((weights.sum() > 0).item())):
            raise ValueError("AE sample weights must align with features and have positive finite mass.")

        if descriptor.is_anchored:
            if not bool(adapter.base_feature_stats_ready.item()):
                raise RuntimeError("Anchored RD training requires frozen Base feature statistics.")
            denoise_scale = float(_cfg_value(
                self._visual_moe_cfg(), "DESCRIPTOR_DENOISE_SCALE", 0.05
            ))
            residual_weight = float(_cfg_value(
                self._visual_moe_cfg(), "DESCRIPTOR_RESIDUAL_WEIGHT", 1e-3
            ))
            if (not np.isfinite(denoise_scale) or denoise_scale < 0
                    or not np.isfinite(residual_weight) or residual_weight < 0):
                raise ValueError("RD denoising and residual regularization weights must be finite and non-negative.")
            noise_std = adapter.base_feature_std.to(values.device).reshape(1, -1) * denoise_scale
        else:
            descriptor.set_center(values, weights)
            denoise_scale, residual_weight = 0.0, 0.0
            noise_std = None

        descriptor.set_trainable(True)
        descriptor.train()
        trainable_parameters = descriptor.trainable_parameters()
        if not trainable_parameters:
            raise RuntimeError("RD training has no trainable descriptor parameters.")
        optimizer = optim.AdamW(
            trainable_parameters,
            lr=float(_cfg_value(self.cfg.TRAINER.BiMC.OPTIM, "LR_DESCRIPTOR", 1e-3)),
            weight_decay=0.0,
        )
        epochs = max(1, int(epochs))
        for _ in range(epochs):
            permutation = torch.randperm(values.size(0), device=values.device)
            for indices in permutation.split(max(3, min(256, values.size(0)))):
                optimizer.zero_grad(set_to_none=True)
                clean = values[indices]
                noisy = clean if noise_std is None else clean + torch.randn_like(clean) * noise_std
                reconstruction = descriptor(noisy)
                per_sample = (reconstruction - clean).square().mean(dim=-1)
                batch_weights = weights[indices]
                reconstruction_loss = (
                    (per_sample * batch_weights).sum() / batch_weights.sum().clamp_min(1e-8)
                )
                orthogonality = descriptor.orthogonality_loss()
                residual_penalty = (
                    descriptor.residual_output(clean).square().mean()
                    if descriptor.is_anchored else clean.new_zeros(())
                )
                loss = (
                    reconstruction_loss
                    + 1e-3 * orthogonality
                    + residual_weight * residual_penalty
                )
                if not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError("Non-finite AE reconstruction loss.")
                loss.backward()
                optimizer.step()
                descriptor.retract_basis_()
        descriptor.eval()
        with torch.no_grad():
            reference_values = (
                values if calibration_values is None
                else torch.as_tensor(calibration_values, device=values.device).float()
            )
            minimum_reference = 2
            if (reference_values.ndim != 2 or reference_values.size(0) < minimum_reference
                    or not torch.isfinite(reference_values).all()):
                raise ValueError(
                    f"AE error calibration requires at least {minimum_reference} "
                    "finite reference representations."
                )
            errors = descriptor.reconstruction_error(reference_values)
            if calibration_weights is None:
                reference_weights = (
                    weights if calibration_values is None else torch.ones_like(errors)
                )
            else:
                reference_weights = torch.as_tensor(
                    calibration_weights, device=errors.device, dtype=torch.float32
                ).reshape(-1)
            if reference_weights.numel() != errors.numel():
                raise ValueError("AE calibration responsibilities must align with reference sources.")
            descriptor.update_reference(errors, reference_weights)
            if int(descriptor.error_count.item()) < 2:
                raise RuntimeError("AE descriptors require at least two reference errors.")
        descriptor.set_trainable(False)
        if not descriptor.is_ready():
            raise RuntimeError("AE descriptor did not reach a valid independent reference-statistics state.")
        return float(loss.item())

    @staticmethod
    def _select_class_balanced_reference_mask(
        labels, source_ids, per_class_count=None, total_count=None,
    ):
        """Select deterministic class-balanced reference rows without excluding them from RD fitting."""
        labels = torch.as_tensor(labels).long().reshape(-1)
        source_ids = torch.as_tensor(source_ids, device=labels.device).long().reshape(-1)
        if labels.numel() == 0 or source_ids.numel() != labels.numel():
            raise ValueError("Base reference labels and source ids must be non-empty and aligned.")
        for source_id in torch.unique(source_ids, sorted=True):
            source_labels = torch.unique(labels[source_ids.eq(source_id)])
            if source_labels.numel() != 1:
                raise ValueError(
                    f"Base reference source id {int(source_id)} is associated with multiple classes."
                )
        if torch.unique(source_ids).numel() != source_ids.numel():
            raise ValueError("Base reference source ids must identify unique feature rows.")
        if (per_class_count is None) == (total_count is None):
            raise ValueError("Specify exactly one of per_class_count or total_count.")
        classes = torch.unique(labels, sorted=True)
        if per_class_count is not None:
            count_by_class = {int(class_id): int(per_class_count) for class_id in classes.tolist()}
            if int(per_class_count) < 1:
                raise ValueError("Per-class Base reference count must be positive.")
        else:
            requested = min(int(total_count), int(labels.numel()))
            if requested < int(classes.numel()):
                raise ValueError("Base reference total count must cover every represented class.")
            quotient, remainder = divmod(requested, int(classes.numel()))
            count_by_class = {
                int(class_id): quotient + (1 if index < remainder else 0)
                for index, class_id in enumerate(classes.tolist())
            }
        mask = torch.zeros(labels.numel(), dtype=torch.bool, device=labels.device)
        for class_id in classes.tolist():
            class_sources = torch.unique(source_ids[labels.eq(int(class_id))], sorted=True)
            count = count_by_class[int(class_id)]
            if class_sources.numel() < count:
                raise ValueError(
                    f"Base class {int(class_id)} has {class_sources.numel()} sources, "
                    f"but the reference protocol requires {count}."
                )
            ordered = sorted(
                (int(value) for value in class_sources.detach().cpu().tolist()),
                key=lambda source_id: hashlib.sha256(
                    f"fscil-ae-reference:{int(class_id)}:{source_id}".encode("utf-8")
                ).digest(),
            )
            selected = torch.as_tensor(
                ordered[:count], device=source_ids.device, dtype=source_ids.dtype
            )
            mask |= labels.eq(int(class_id)) & torch.isin(source_ids, selected)
        if int(mask.sum().item()) != sum(count_by_class.values()):
            raise RuntimeError("Class-balanced Base reference selection produced an invalid row count.")
        return mask

    @classmethod
    def _source_exclusive_rd_split(
        cls, fit_labels, fit_source_ids, reference_labels, reference_source_ids,
        per_class_reference=1,
    ):
        """Split RD fitting and error calibration by source identity, not augmentation view."""
        fit_labels = torch.as_tensor(fit_labels).long().reshape(-1)
        fit_source_ids = torch.as_tensor(fit_source_ids, device=fit_labels.device).long().reshape(-1)
        reference_labels = torch.as_tensor(reference_labels, device=fit_labels.device).long().reshape(-1)
        reference_source_ids = torch.as_tensor(reference_source_ids, device=fit_labels.device).long().reshape(-1)
        if (fit_labels.numel() == 0 or reference_labels.numel() == 0
                or fit_source_ids.numel() != fit_labels.numel()
                or reference_source_ids.numel() != reference_labels.numel()):
            raise ValueError("RD fit/reference labels and source ids must be non-empty and aligned.")
        if (torch.unique(fit_source_ids).numel() != fit_source_ids.numel()
                or torch.unique(reference_source_ids).numel() != reference_source_ids.numel()):
            raise ValueError("RD fit/reference loaders must expose one row per support source.")
        if set(fit_source_ids.tolist()) != set(reference_source_ids.tolist()):
            raise ValueError("RD fit/reference loaders must cover the same support sources.")
        fit_label_map = {int(source): int(label) for source, label in zip(fit_source_ids.tolist(), fit_labels.tolist())}
        if any(fit_label_map.get(int(source)) != int(label)
               for source, label in zip(reference_source_ids.tolist(), reference_labels.tolist())):
            raise ValueError("RD fit/reference labels disagree by source id.")
        reference_mask = cls._select_class_balanced_reference_mask(
            reference_labels, reference_source_ids, per_class_count=int(per_class_reference),
        )
        held_out_sources = reference_source_ids[reference_mask]
        fit_mask = ~torch.isin(fit_source_ids, held_out_sources)
        fit_classes = torch.unique(fit_labels[fit_mask], sorted=True)
        expected_classes = torch.unique(reference_labels, sorted=True)
        if not torch.equal(fit_classes, expected_classes):
            missing = expected_classes[~torch.isin(expected_classes, fit_classes)].tolist()
            raise ValueError(f"RD source-exclusive fitting split leaves classes without fit samples: {missing}.")
        if int(fit_mask.sum().item()) < 3:
            raise ValueError("RD source-exclusive fitting split requires at least three non-calibration sources.")
        if torch.isin(fit_source_ids[fit_mask], held_out_sources).any():
            raise RuntimeError("RD fit/calibration source split is not disjoint.")
        return fit_mask, reference_mask

    @staticmethod
    def _split_base_rd_reference_rows(labels, source_ids, reference_mask):
        """Split source-exclusive Base holdouts into RD-statistic and threshold-validation rows."""
        labels = torch.as_tensor(labels).long().reshape(-1)
        source_ids = torch.as_tensor(source_ids, device=labels.device).long().reshape(-1)
        reference_mask = torch.as_tensor(reference_mask, device=labels.device).bool().reshape(-1)
        if labels.numel() == 0 or source_ids.numel() != labels.numel() or reference_mask.numel() != labels.numel():
            raise ValueError("Base RD reference labels, source ids and mask must be aligned.")
        calibration_mask = torch.zeros_like(reference_mask)
        threshold_mask = torch.zeros_like(reference_mask)
        for class_id in torch.unique(labels[reference_mask], sorted=True).tolist():
            rows = torch.nonzero(reference_mask & labels.eq(int(class_id)), as_tuple=False).flatten().tolist()
            if len(rows) < 2:
                raise ValueError(f"Base class {int(class_id)} needs at least two held-out RD reference sources.")
            ordered = sorted(rows, key=lambda row: hashlib.sha256(
                f"fscil-base-rd-threshold:{int(class_id)}:{int(source_ids[row])}".encode("utf-8")
            ).digest())
            calibration_count = min(max(1, len(ordered) // 2), len(ordered) - 1)
            calibration_mask[ordered[:calibration_count]] = True
            threshold_mask[ordered[calibration_count:]] = True
        if (not calibration_mask.any() or not threshold_mask.any()
                or torch.any(calibration_mask & threshold_mask)
                or not torch.equal(calibration_mask | threshold_mask, reference_mask)):
            raise RuntimeError("Base RD reference split is empty, overlapping or incomplete.")
        return calibration_mask, threshold_mask

    @torch.no_grad()
    def _set_base_threshold(self, block_idx, adapter, threshold_values, labels):
        validation_z = adapter.descriptor_scores(threshold_values, require_ready=True).float()
        if not validation_z.numel() or not torch.isfinite(validation_z).all():
            raise FloatingPointError(f"Block {block_idx} Base threshold validation produced invalid scores.")
        best = validation_z.min(dim=1).values
        threshold = float(best.max())
        settings = self._pcdmoe()
        if self._uses_semantic_relation_transfer() and _cfg_value(settings, "ROBUST_RD", False):
            # Calibrate each candidate class, as at deployment. A separate
            # admission check protects historical accuracy when a class triggers.
            q = float(settings.RD_QUANTILE)
            if not 0 < q < 1:
                raise ValueError("RD_QUANTILE must lie in (0, 1).")
            novelty = class_medians(validation_z, labels.to(best.device)).min(dim=1).values
            threshold = float(novelty.quantile(q))
            print(f"=> [RD-Reference][B{block_idx}] classes={novelty.numel()} "
                  f"class_quantile={q:.6f} sample_max={float(best.max()):.6f}")
        adapter.set_expansion_threshold(threshold)
        print(f"=> [AE-Threshold][B{block_idx}] threshold={threshold:.6f} "
              f"validation_sources={threshold_values.size(0)}")

    def _train_base_descriptors(self, train_loader, extract_loader):
        """Fit Base RDs, calibrate error statistics, then fix each layer's novelty threshold."""
        epochs = int(_cfg_value(self.cfg.TRAINER.BiMC.OPTIM, "BASE_DESCRIPTOR_EPOCHS", 8))
        fit_map = self.model_without_dp.collect_blockwise_cls_features(train_loader)
        ref_map = self.model_without_dp.collect_blockwise_cls_features(extract_loader)
        if set(fit_map) != set(ref_map):
            raise RuntimeError("Base RD fit/reference block views differ.")
        self.base_reference_cls_features, self.base_reference_source_ids = {}, []
        for block_idx, adapter in self._moe_adapters():
            fit, ref = fit_map[block_idx], ref_map[block_idx]
            fit_x = fit.get("expert_in", fit["cls_in"]).to(self.device).float()
            fit_y = fit["labels"].to(self.device).long()
            fit_sid = fit["source_ids"].to(self.device).long()
            ref_x = ref.get("expert_in", ref["cls_in"]).to(self.device).float()
            ref_y = ref["labels"].to(self.device).long()
            ref_sid = ref["source_ids"].to(self.device).long()
            if (set(fit_sid.tolist()) != set(ref_sid.tolist())
                    or torch.unique(fit_sid).numel() != fit_sid.numel()
                    or torch.unique(ref_sid).numel() != ref_sid.numel()):
                raise RuntimeError(f"Block {block_idx} Base fit/reference source ids are misaligned.")
            label_map = {int(i): int(y) for i, y in zip(fit_sid.tolist(), fit_y.tolist())}
            if any(label_map.get(int(i)) != int(y) for i, y in zip(ref_sid.tolist(), ref_y.tolist())):
                raise RuntimeError(f"Block {block_idx} Base fit/reference labels disagree.")
            classes = torch.unique(ref_y, sorted=True)
            reference_per_class = max(2, min(5, int(adapter.descriptors[0].buffer_size) // int(classes.numel())))
            fit_mask, reference_mask = self._source_exclusive_rd_split(
                fit_y, fit_sid, ref_y, ref_sid, per_class_reference=reference_per_class,
            )
            calibration_mask, threshold_mask = self._split_base_rd_reference_rows(ref_y, ref_sid, reference_mask)
            fit_values = fit_x[fit_mask]
            calibration_values = ref_x[calibration_mask]
            threshold_values = ref_x[threshold_mask]
            adapter.set_base_feature_stats(fit_values)

            selected = [int(value) for value in ref_sid[reference_mask].tolist()]
            if not self.base_reference_source_ids:
                self.base_reference_source_ids = selected
            elif self.base_reference_source_ids != selected:
                raise RuntimeError("Base reference source ids differ across MoE blocks.")
            ref_routes = ref["cls_in"].to(self.device).float()
            reference_values = ref_routes[reference_mask]
            self.base_reference_cls_features[int(block_idx)] = {
                "cls_in": reference_values.detach().cpu().half(),
                "labels": ref_y[reference_mask].detach().cpu(),
                "source_ids": ref_sid[reference_mask].detach().cpu(),
            }
            with torch.no_grad():
                temperature = float(_cfg_value(self._pcdmoe(), "RD_RESPONSIBILITY_TEMPERATURE", 1.0))
                fit_resp = rd_responsibilities(adapter, fit["cls_in"].to(self.device).float()[fit_mask], temperature)
                calibration_resp = rd_responsibilities(adapter, ref_routes[calibration_mask], temperature)
            for expert_id in range(adapter.num_experts):
                loss = self._train_descriptor(
                    adapter, expert_id, fit_values, epochs, fit_resp[:, expert_id],
                    calibration_values=calibration_values,
                    calibration_weights=calibration_resp[:, expert_id],
                )
                descriptor = adapter.descriptors[expert_id]
                if not descriptor.is_ready() or int(descriptor.error_count.item()) < 2:
                    raise RuntimeError("Base RD failed to calibrate reconstruction statistics.")
                print(f"=> [AE-Descriptor][B{block_idx}][E{expert_id}] loss={loss:.6f} "
                      f"mean={descriptor.error_mean.item():.6f} std={descriptor.error_std.item():.6f}")
            self._set_base_threshold(block_idx, adapter, threshold_values, ref_y[threshold_mask])
            adapter.freeze_all()
        if not self.base_reference_source_ids:
            raise RuntimeError("Base RD calibration produced no reference sources.")
        self._capture_base_reference_feature_anchors()

    @torch.no_grad()
    def _capture_base_reference_feature_anchors(self):
        """Cache frozen-reference ViT prefix tokens and Base feature anchors once at Base completion."""
        data_manager = getattr(self, "data_manager", None)
        loader_factory = getattr(data_manager, "get_base_source_dataloader", None)
        if not callable(loader_factory):
            return None
        if not self.base_reference_source_ids:
            raise RuntimeError("Cannot capture Base feature anchors before reference source identities are fixed.")
        loader = loader_factory(self.base_reference_source_ids)
        self.model.eval()
        prefix_rows, label_rows, source_rows = [], [], []
        for batch in loader:
            images, labels = self.parse_batch(batch)
            source_ids = self._batch_source_ids(batch, labels.numel(), labels.device)
            prefix = self.model_without_dp.extract_reference_prefix_tokens(images)
            prefix_rows.append(prefix.detach().cpu())
            label_rows.append(labels.detach().cpu().long())
            source_rows.append(source_ids.detach().cpu().long())
        if not prefix_rows:
            raise RuntimeError("Base reference prefix capture received an empty loader.")
        prefix_tokens = torch.cat(prefix_rows)
        labels = torch.cat(label_rows).long()
        source_ids = torch.cat(source_rows).long()
        expected_sources = torch.as_tensor(self.base_reference_source_ids, dtype=torch.long)
        if (not torch.equal(source_ids, expected_sources)
                or torch.unique(source_ids).numel() != source_ids.numel()
                or not torch.equal(torch.unique(labels, sorted=True),
                                   torch.as_tensor(
                                       self.base_reference_cls_features[next(iter(self.base_reference_cls_features))]["labels"]
                                   ).unique(sorted=True))):
            raise RuntimeError("Base reference prefix tokens lost source identity or ordering.")
        features = F.normalize(
            self.model_without_dp.extract_img_feature_from_reference_prefix(
                prefix_tokens.to(self.device)
            ).float(), dim=-1
        )
        class_ids = torch.unique(labels, sorted=True).to(self.device)
        prototypes = torch.stack([
            F.normalize(features[labels.to(self.device).eq(class_id)].mean(0), dim=-1)
            for class_id in class_ids
        ])
        if prototypes.ndim != 2 or prototypes.size(0) != class_ids.numel() or not torch.isfinite(prototypes).all():
            raise RuntimeError("Base reference feature-anchor capture produced invalid class prototypes.")
        self.base_reference_prefix_cache = {
            "prefix_tokens": prefix_tokens.contiguous().half(),
            "labels": labels.cpu(),
            "source_ids": source_ids.cpu(),
        }
        self.base_reference_feature_prototypes = prototypes.detach().cpu().half()
        self.base_reference_class_ids = class_ids.detach().cpu()
        print(
            f"=> [Feature-Space][Base-anchor] classes={class_ids.numel()} "
            f"reference_sources={len(self.base_reference_source_ids)} "
            f"cached_prefix_shape={tuple(prefix_tokens.shape)}"
        )
        return True

    @torch.no_grad()
    def _capture_base_reference_accuracy_anchor(self, base_state):
        """Measure fixed Base-reference accuracy before any incremental Session."""
        cache = getattr(self, "base_reference_prefix_cache", None)
        if cache is None:
            return None
        prefix_tokens = torch.as_tensor(cache["prefix_tokens"], device=self.device).float()
        labels = torch.as_tensor(cache["labels"], device=self.device, dtype=torch.long)
        base_ids = torch.as_tensor(base_state["class_ids"], device=self.device, dtype=torch.long).reshape(-1)
        prototypes = F.normalize(torch.as_tensor(base_state["image_proto"], device=self.device).float(), dim=-1)
        features = F.normalize(
            self.model_without_dp.extract_img_feature_from_reference_prefix(prefix_tokens).float(),
            dim=-1,
        )
        matches = labels[:, None].eq(base_ids[None, :])
        if not matches.any(dim=1).all():
            raise RuntimeError("Base reference accuracy anchor contains labels absent from Base prototypes.")
        targets = matches.long().argmax(-1)
        metric = base_state.get("base_metric")
        predictions = (metric_unit(features, metric) @ metric_unit(prototypes, metric).T).argmax(-1)
        accuracy = float(predictions.eq(targets).float().mean().item() * 100.0)
        if not np.isfinite(accuracy):
            raise FloatingPointError("Base reference accuracy anchor is non-finite.")
        self.base_reference_accuracy_baseline = accuracy
        print(f"=> [Feature-Space][Base-anchor] reference_accuracy={accuracy:.2f}%")
        return accuracy

    @torch.no_grad()
    def _historical_entry_features(self, historical_states):
        """Capture the same anchor rows before this Session can change the encoder."""
        self.model.eval()
        return [
            self.model_without_dp.extract_img_feature_from_reference_prefix(
                state["final_feature_anchors"]["prefix_tokens"].to(self.device)
            ).detach().float()
            for state in historical_states
        ]

    @torch.no_grad()
    def _historical_feature_anchor_diagnostics(self, historical_states, entry_features=None):
        """Measure every accepted Session's stored class anchors in the current encoder."""
        if not historical_states:
            return {"available": False, "reason": "no_historical_states"}
        self.model.eval()
        class_cosines, sample_cosines = [], []
        baseline_accuracies, current_accuracies, accuracy_drops = [], [], []
        per_session = {}
        seen_classes, seen_sources = set(), set()

        # Historical anchors must be evaluated against the complete immutable
        # prototype bank of all classes seen before the current Session. A
        # per-Session bank would miss cross-Session class confusion.
        global_class_id_parts, global_prototype_parts = [], []
        for state_index, state in enumerate(historical_states):
            state_ids = torch.as_tensor(
                state.get("class_ids", state.get("class_index")),
                device=self.device, dtype=torch.long,
            ).reshape(-1)
            state_prototypes = torch.as_tensor(
                state["image_proto"], device=self.device
            ).float()
            if (state_ids.numel() == 0 or state_prototypes.ndim != 2
                    or state_prototypes.size(0) != state_ids.numel()
                    or not torch.isfinite(state_prototypes).all()
                    or torch.unique(state_ids).numel() != state_ids.numel()):
                raise ValueError(
                    f"Historical classifier prototype bank for state {state_index} is malformed."
                )
            global_class_id_parts.append(state_ids)
            global_prototype_parts.append(state_prototypes)
        global_class_ids = torch.cat(global_class_id_parts)
        if torch.unique(global_class_ids).numel() != global_class_ids.numel():
            raise ValueError("Historical classifier prototype banks contain duplicate class ids.")
        metric = historical_states[0].get("base_metric")
        if self._uses_bilevel_calibration():
            (_, centers, prompt, desc), base_visual = self._bilevel_history(historical_states, align=False)
            metric = None
            global_prototypes = self._bilevel_global_prototypes(
                global_class_ids, centers, prompt, desc, len(base_visual), base_visual)
        elif self._uses_semantic_relation_transfer() and metric is not None:
            text = torch.cat([state["text_features"].to(self.device) for state in historical_states])
            weight = historical_states[0]["visual_relation_weight"].to(self.device)
            centers = transfer_visual_prototypes(
                torch.cat(global_prototype_parts), semantic_relation_graph(text), weight, metric)
            centers = self._balance_relation_bank(centers, historical_states)
            global_prototypes = metric_unit(centers, metric)
        else:
            global_prototypes = metric_unit(torch.cat(global_prototype_parts), metric)

        for state_index, state in enumerate(historical_states):
            anchors = state.get("final_feature_anchors")
            if not isinstance(anchors, dict):
                return {
                    "available": False,
                    "reason": "missing_final_feature_anchors",
                    "missing_state_index": int(state_index),
                }
            session_id = int(anchors.get("session_id", state.get("creation_session", state_index)))
            class_ids = torch.as_tensor(
                anchors.get("class_ids"), dtype=torch.long
            ).reshape(-1)
            labels = torch.as_tensor(anchors.get("labels"), dtype=torch.long).reshape(-1)
            source_ids = torch.as_tensor(anchors.get("source_ids"), dtype=torch.long).reshape(-1)
            prefixes = torch.as_tensor(anchors.get("prefix_tokens")).float()
            targets = torch.as_tensor(anchors.get("final_features")).float()
            count = int(prefixes.size(0)) if prefixes.ndim == 3 else -1
            if (prefixes.ndim != 3 or count == 0 or targets.ndim != 2
                    or targets.size(0) != count or labels.numel() != count
                    or source_ids.numel() != count or class_ids.numel() == 0
                    or not torch.isfinite(prefixes).all() or not torch.isfinite(targets).all()
                    or torch.unique(source_ids).numel() != source_ids.numel()
                    or not set(torch.unique(labels).tolist()).issubset(set(class_ids.tolist()))):
                raise ValueError(
                    f"Historical feature anchors for Session {session_id} are malformed or misaligned."
                )
            duplicate_classes = seen_classes.intersection(int(value) for value in class_ids.tolist())
            duplicate_sources = seen_sources.intersection(int(value) for value in source_ids.tolist())
            if duplicate_classes:
                raise ValueError(
                    f"Historical feature anchors repeat classes across Sessions: {sorted(duplicate_classes)}."
                )
            if duplicate_sources:
                raise ValueError(
                    f"Historical feature anchors repeat source ids across Sessions: {sorted(duplicate_sources)}."
                )
            seen_classes.update(int(value) for value in class_ids.tolist())
            seen_sources.update(int(value) for value in source_ids.tolist())

            current = self.model_without_dp.extract_img_feature_from_reference_prefix(
                prefixes.to(self.device)
            )
            current = F.normalize(current.float(), dim=-1)
            target = F.normalize(targets.to(self.device), dim=-1)
            if current.shape != target.shape or not torch.isfinite(current).all():
                raise RuntimeError(
                    f"Historical feature replay for Session {session_id} produced invalid embeddings."
                )
            sample_alignment = F.cosine_similarity(current, target, dim=-1)

            # Cosine alignment alone does not prove that the immutable
            # historical classifier still separates these classes. Evaluate
            # both the creation-time anchors and their current replay against
            # the complete historical prototype bank, including other Sessions.
            state_class_ids = torch.as_tensor(
                state.get("class_ids", state.get("class_index")),
                device=self.device, dtype=torch.long,
            ).reshape(-1)
            if (global_prototypes.ndim != 2
                    or global_prototypes.size(1) != current.size(1)
                    or not torch.equal(state_class_ids.sort().values, class_ids.to(self.device).sort().values)):
                raise ValueError(
                    f"Historical classifier prototypes for Session {session_id} do not align with feature anchors."
                )
            matches = labels.to(self.device)[:, None].eq(global_class_ids[None, :])
            if not bool(matches.any(dim=1).all().item()):
                raise ValueError(
                    f"Historical feature anchors for Session {session_id} contain labels outside its prototype bank."
                )
            targets_index = matches.long().argmax(dim=-1)
            accuracy_reference = target if entry_features is None else entry_features[state_index]
            if accuracy_reference.shape != current.shape or not torch.isfinite(accuracy_reference).all():
                raise RuntimeError(f"Historical accuracy reference does not align for Session {session_id}.")
            baseline_predictions = (
                metric_unit(accuracy_reference, metric) @ global_prototypes.T
            ).argmax(dim=-1)
            current_predictions = (metric_unit(current, metric) @ global_prototypes.T).argmax(dim=-1)
            baseline_accuracy = float(
                baseline_predictions.eq(targets_index).float().mean().item() * 100.0
            )
            current_accuracy = float(
                current_predictions.eq(targets_index).float().mean().item() * 100.0
            )
            accuracy_drop = max(0.0, baseline_accuracy - current_accuracy)
            baseline_accuracies.append(baseline_accuracy)
            current_accuracies.append(current_accuracy)
            accuracy_drops.append(accuracy_drop)

            session_class_cosines = {}
            for class_id in sorted(int(value) for value in class_ids.tolist()):
                mask = labels.to(self.device).eq(class_id)
                if not bool(mask.any().item()):
                    raise ValueError(
                        f"Historical feature anchors for Session {session_id} omit class {class_id}."
                    )
                current_prototype = F.normalize(current[mask].mean(0), dim=-1)
                target_prototype = F.normalize(target[mask].mean(0), dim=-1)
                cosine = float(F.cosine_similarity(
                    current_prototype.unsqueeze(0), target_prototype.unsqueeze(0), dim=-1
                ).item())
                session_class_cosines[int(class_id)] = cosine
                class_cosines.append(cosine)
            sample_cosines.extend(float(value) for value in sample_alignment.detach().cpu().tolist())
            per_session[int(session_id)] = {
                "num_classes": int(len(session_class_cosines)),
                "num_anchors": int(count),
                "class_prototype_cosine_mean": float(np.mean(list(session_class_cosines.values()))),
                "class_prototype_cosine_min": float(min(session_class_cosines.values())),
                "class_prototype_cosine_per_class": session_class_cosines,
                "sample_cosine_mean": float(sample_alignment.mean().item()),
                "sample_cosine_min": float(sample_alignment.min().item()),
                "historical_prototype_baseline_accuracy": baseline_accuracy,
                "historical_prototype_current_accuracy": current_accuracy,
                "historical_prototype_accuracy_drop": accuracy_drop,
            }
        if not class_cosines:
            return {"available": False, "reason": "empty_historical_anchor_bank"}
        target_cosine = float(_cfg_value(
            self._visual_moe_cfg(), "FEATURE_SPACE_MIN_COSINE", 0.98
        ))
        max_accuracy_drop = float(_cfg_value(
            self._visual_moe_cfg(), "FEATURE_SPACE_MAX_ACCURACY_DROP", 0.0
        ))
        if not np.isfinite(target_cosine) or not -1.0 <= target_cosine <= 1.0:
            raise ValueError("FEATURE_SPACE_MIN_COSINE must be finite and in [-1, 1].")
        if not np.isfinite(max_accuracy_drop) or max_accuracy_drop < 0:
            raise ValueError("FEATURE_SPACE_MAX_ACCURACY_DROP must be finite and non-negative.")
        within_cosine_target = bool(min(class_cosines) >= target_cosine)
        max_observed_accuracy_drop = float(max(accuracy_drops))
        within_accuracy_target = bool(max_observed_accuracy_drop <= max_accuracy_drop)
        result = {
            "available": True,
            "num_sessions": int(len(per_session)),
            "num_classes": int(len(class_cosines)),
            "num_anchors": int(len(sample_cosines)),
            "class_prototype_cosine_mean": float(np.mean(class_cosines)),
            "class_prototype_cosine_min": float(min(class_cosines)),
            "sample_cosine_mean": float(np.mean(sample_cosines)),
            "sample_cosine_median": float(np.median(sample_cosines)),
            "sample_cosine_p05": float(np.quantile(sample_cosines, 0.05)),
            "sample_cosine_min": float(min(sample_cosines)),
            "historical_prototype_baseline_accuracy_mean": float(np.mean(baseline_accuracies)),
            "historical_prototype_current_accuracy_mean": float(np.mean(current_accuracies)),
            "historical_prototype_accuracy_drop": max_observed_accuracy_drop,
            "max_accuracy_drop": max_accuracy_drop,
            "minimum_cosine_target": target_cosine,
            "within_cosine_target": within_cosine_target,
            "within_accuracy_target": within_accuracy_target,
            "within_target": within_cosine_target and within_accuracy_target,
            "per_session": per_session,
        }
        result["accuracy_reference"] = "birth" if entry_features is None else "session_entry"
        print(
            f"=> [Historical-Feature-Space][{result['accuracy_reference']}] sessions={result['num_sessions']} "
            f"classes={result['num_classes']} anchors={result['num_anchors']} "
            f"class_cosine_mean={result['class_prototype_cosine_mean']:.6f} "
            f"class_cosine_min={result['class_prototype_cosine_min']:.6f} "
            f"sample_cosine_mean={result['sample_cosine_mean']:.6f} "
            f"sample_cosine_median={result['sample_cosine_median']:.6f} "
            f"sample_cosine_p05={result['sample_cosine_p05']:.6f} "
            f"sample_cosine_min={result['sample_cosine_min']:.6f} "
            f"prototype_acc_drop={result['historical_prototype_accuracy_drop']:.2f}pp "
            f"within_target={result['within_target']}"
        )
        return result

    def _base_reference_feature_diagnostics(self, base_state):
        """Measure Base drift by replaying cached reference prefixes; never reload Base images."""
        cache = getattr(self, "base_reference_prefix_cache", None)
        baseline = getattr(self, "base_reference_feature_prototypes", None)
        baseline_ids = getattr(self, "base_reference_class_ids", None)
        baseline_accuracy = getattr(self, "base_reference_accuracy_baseline", None)
        if cache is None or baseline is None or baseline_ids is None or baseline_accuracy is None:
            return {"available": False}
        prefix_tokens = torch.as_tensor(
            cache["prefix_tokens"], device=self.device
        ).float()
        labels = torch.as_tensor(cache["labels"], device=self.device, dtype=torch.long)
        source_ids = torch.as_tensor(cache["source_ids"], dtype=torch.long)
        if (prefix_tokens.ndim != 3 or prefix_tokens.size(0) == 0
                or labels.numel() != prefix_tokens.size(0)
                or source_ids.numel() != prefix_tokens.size(0)
                or not torch.equal(source_ids, torch.as_tensor(self.base_reference_source_ids, dtype=torch.long))):
            raise RuntimeError("Cached Base reference prefix tokens are malformed or misaligned.")
        self.model.eval()
        features = F.normalize(
            self.model_without_dp.extract_img_feature_from_reference_prefix(prefix_tokens).float(),
            dim=-1,
        )
        current_ids = torch.unique(labels, sorted=True)
        baseline_ids = torch.as_tensor(baseline_ids, device=self.device, dtype=torch.long).reshape(-1)
        if not torch.equal(current_ids.to(self.device), baseline_ids.sort().values):
            raise RuntimeError("Current Base reference classes differ from captured feature-space anchors.")
        current = torch.stack([
            F.normalize(features[labels.to(self.device).eq(class_id)].mean(0), dim=-1)
            for class_id in baseline_ids
        ])
        reference = F.normalize(torch.as_tensor(baseline, device=self.device).float(), dim=-1)
        alignment = F.cosine_similarity(reference, current, dim=-1)
        base_ids = torch.as_tensor(base_state["class_ids"], device=self.device, dtype=torch.long).reshape(-1)
        prototypes = F.normalize(torch.as_tensor(base_state["image_proto"], device=self.device).float(), dim=-1)
        matches = labels[:, None].eq(base_ids[None, :])
        if not matches.any(dim=1).all():
            raise RuntimeError("Base reference contains labels absent from the Base classifier bank.")
        targets = matches.long().argmax(-1)
        metric = base_state.get("base_metric")
        predictions = (metric_unit(features, metric) @ metric_unit(prototypes, metric).T).argmax(-1)
        predicted_ids = base_ids[predictions]
        class_acc = {
            int(class_id): float(
                predicted_ids[labels.to(self.device).eq(int(class_id))]
                .eq(int(class_id)).float().mean().item() * 100.0
            )
            for class_id in base_ids.tolist()
        }
        target_cosine = float(_cfg_value(self._visual_moe_cfg(), "FEATURE_SPACE_MIN_COSINE", 0.98))
        max_accuracy_drop = float(_cfg_value(
            self._visual_moe_cfg(), "FEATURE_SPACE_MAX_ACCURACY_DROP", 0.0
        ))
        if not np.isfinite(max_accuracy_drop) or max_accuracy_drop < 0:
            raise ValueError("FEATURE_SPACE_MAX_ACCURACY_DROP must be finite and non-negative.")
        current_accuracy = float(
            predictions.eq(targets.to(self.device)).float().mean().item() * 100.0
        )
        accuracy_drop = max(0.0, float(baseline_accuracy) - current_accuracy)
        within_accuracy_target = bool(accuracy_drop <= max_accuracy_drop)
        result = {
            "available": True,
            "num_classes": int(baseline_ids.numel()),
            "num_sources": int(labels.numel()),
            "prototype_cosine_mean": float(alignment.mean().item()),
            "prototype_cosine_min": float(alignment.min().item()),
            "prototype_cosine_per_class": {
                int(k): float(v) for k, v in zip(baseline_ids.tolist(), alignment.tolist())
            },
            "base_reference_accuracy_baseline": float(baseline_accuracy),
            "base_reference_accuracy": current_accuracy,
            "base_reference_accuracy_drop": accuracy_drop,
            "max_accuracy_drop": max_accuracy_drop,
            "base_reference_class_accuracy": class_acc,
            "minimum_cosine_target": target_cosine,
            "within_cosine_target": bool(float(alignment.min().item()) >= target_cosine),
            "within_accuracy_target": within_accuracy_target,
            "within_target": bool(float(alignment.min().item()) >= target_cosine) and within_accuracy_target,
        }
        print(
            f"=> [Feature-Space][Session] cosine_mean={result['prototype_cosine_mean']:.6f} "
            f"cosine_min={result['prototype_cosine_min']:.6f} "
            f"base_reference_acc={result['base_reference_accuracy']:.2f}% "
            f"accuracy_drop={result['base_reference_accuracy_drop']:.2f}pp "
            f"within_target={result['within_target']}"
        )
        return result

    @torch.no_grad()
    def _collect_final_feature_anchors(self, loader, session_id):
        """Cache a deterministic, class-balanced set of frozen-prefix tokens and final embeddings."""
        visual_cfg = self._visual_moe_cfg()
        per_class = int(_cfg_value(visual_cfg, "FEATURE_SPACE_ANCHORS_PER_CLASS", 2))
        if per_class < 1:
            raise ValueError("FEATURE_SPACE_ANCHORS_PER_CLASS must be positive.")
        dataset=getattr(loader,"dataset",None)
        if (dataset is not None and (session_id == 0 or len(dataset) > 4096)
                and hasattr(dataset,"source_ids") and hasattr(dataset,"labels")):
            # Select identical source identities before encoding; 30k Base
            # prefixes would otherwise occupy many GB just to retain 120 rows.
            labels=np.asarray(dataset.labels);sources=np.asarray(dataset.source_ids)
            if len(np.unique(sources))!=len(sources):
                raise ValueError("Feature-space anchor sources must be unique within a Session.")
            chosen=[]
            for cid in np.unique(labels):
                rows=np.flatnonzero(labels==cid).tolist()
                rows.sort(key=lambda row:hashlib.sha256(
                    f"fscil-feature-anchor:{int(session_id)}:{int(cid)}:{int(sources[row])}".encode()).digest())
                chosen.extend(rows[:per_class])
            bounded=DataLoader(Subset(dataset,chosen),batch_size=loader.batch_size,shuffle=False,
                               num_workers=loader.num_workers,pin_memory=loader.pin_memory)
            return self._collect_final_feature_anchors(bounded,session_id)
        prefix_rows, feature_rows, label_rows, source_rows = [], [], [], []
        was_training = self.model.training
        self.model.eval()
        try:
            for batch in loader:
                images, labels = self.parse_batch(batch)
                source_ids = self._batch_source_ids(batch, labels.numel(), labels.device)
                prefix = self.model_without_dp.extract_reference_prefix_tokens(images)
                features = self.model_without_dp.extract_img_feature_from_reference_prefix(prefix)
                prefix_rows.append(prefix.detach().cpu())
                feature_rows.append(F.normalize(features.detach().float(), dim=-1).cpu())
                label_rows.append(labels.detach().cpu())
                source_rows.append(source_ids.detach().cpu())
        finally:
            self.model.train(was_training)
        if not prefix_rows:
            raise RuntimeError("Cannot create final feature-space anchors from an empty support loader.")
        prefixes = torch.cat(prefix_rows)
        features = torch.cat(feature_rows)
        labels = torch.cat(label_rows).long()
        sources = torch.cat(source_rows).long()
        if sources.numel() != torch.unique(sources).numel():
            raise ValueError("Feature-space anchor sources must be unique within a Session.")
        selected = []
        for class_id in torch.unique(labels, sorted=True).tolist():
            rows = torch.nonzero(labels.eq(int(class_id)), as_tuple=False).flatten().tolist()
            ordered_rows = sorted(
                rows,
                key=lambda row: hashlib.sha256(
                    f"fscil-feature-anchor:{int(session_id)}:{int(class_id)}:{int(sources[row])}".encode("utf-8")
                ).digest(),
            )
            selected.extend(ordered_rows[:per_class])
        selected = torch.as_tensor(selected, dtype=torch.long)
        record = {
            "session_id": int(session_id),
            "class_ids": torch.unique(labels, sorted=True).cpu(),
            "labels": labels[selected].clone(),
            "source_ids": sources[selected].clone(),
            "prefix_tokens": prefixes[selected].contiguous().half(),
            "final_features": features[selected].contiguous().half(),
            "anchor_count": int(selected.numel()),
        }
        if bool(_cfg_value(self._pcdmoe(), "BIRTH_ANCHORS", False)):
            visual = self.model_without_dp.clip_model.visual
            record["birth_targets"] = capture_birth_targets(visual, record["prefix_tokens"])
        return record

    def _historical_feature_anchor_batches(self, old_states):
        anchors = [state["final_feature_anchors"] for state in old_states
                   if state.get("final_feature_anchors") is not None]
        if not anchors:
            raise RuntimeError("Incremental feature-space preservation requires historical final-feature anchors.")
        prefixes = torch.cat([torch.as_tensor(item["prefix_tokens"]) for item in anchors], dim=0)
        targets = torch.cat([torch.as_tensor(item["final_features"]) for item in anchors], dim=0)
        if prefixes.size(0) != targets.size(0) or prefixes.size(0) == 0:
            raise ValueError("Historical feature-anchor prefixes and targets are empty or misaligned.")
        batch_size = int(_cfg_value(self._visual_moe_cfg(), "FEATURE_SPACE_ANCHOR_BATCH_SIZE", 16))
        if batch_size < 1:
            raise ValueError("FEATURE_SPACE_ANCHOR_BATCH_SIZE must be positive.")
        return prefixes.to(self.device), targets.to(self.device), batch_size

    def _final_feature_anchor_loss(self, old_prefix_tokens, old_final_features):
        """Distill the deployed final visual embedding; gradients reach only current new adapters."""
        current = self.model_without_dp.extract_img_feature_from_reference_prefix(old_prefix_tokens)
        current = F.normalize(current.float(), dim=-1)
        target = F.normalize(old_final_features.detach().to(self.device).float(), dim=-1)
        if current.shape != target.shape or not torch.isfinite(current).all():
            raise RuntimeError("Final feature-space replay produced invalid or misaligned embeddings.")
        return (1.0 - F.cosine_similarity(current, target, dim=-1)).mean()

    @staticmethod
    def _l2sp_anchor_loss(module, anchor_parameters):
        current = dict(module.named_parameters())
        if not current or set(current) != set(anchor_parameters):
            raise ValueError("L2-SP anchors must exactly match migrated expert parameters.")
        terms = []
        for name, parameter in current.items():
            anchor = torch.as_tensor(anchor_parameters[name], device=parameter.device, dtype=torch.float32)
            if anchor.shape != parameter.shape or not torch.isfinite(anchor).all():
                raise ValueError(f"Invalid L2-SP anchor tensor: {name}")
            terms.append((parameter.float() - anchor).square().sum())
        loss = 0.5 * torch.stack(terms).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("L2-SP loss is non-finite.")
        return loss

    @torch.no_grad()
    def _collect_reference_cls_cache(self, feature_map):
        """Cache exact adapted layer-input CLS rows for future known-domain diagnostics."""
        cache = {}
        for block_idx, item in feature_map.items():
            cls_in = torch.as_tensor(item["cls_in"]).detach().cpu().half()
            labels = torch.as_tensor(item["labels"]).detach().cpu().long()
            source_ids = torch.as_tensor(item["source_ids"]).detach().cpu().long()
            if (cls_in.ndim != 2 or cls_in.size(0) == 0
                    or labels.numel() != cls_in.size(0)
                    or source_ids.numel() != cls_in.size(0)
                    or torch.unique(source_ids).numel() != source_ids.numel()
                    or not torch.isfinite(cls_in.float()).all()):
                raise ValueError(f"Block {int(block_idx)} reference CLS cache is malformed.")
            cache[int(block_idx)] = {
                "cls_in": cls_in, "labels": labels, "source_ids": source_ids,
            }
        if not cache:
            raise RuntimeError("Cannot cache reference CLS rows without configured MoE blocks.")
        return cache

    def _collect_class_anchors(self, loader, *, feature_map=None):
        """Store compact per-class anchors in each deployed adapted layer-input space."""
        if feature_map is None:
            feature_map = self.model_without_dp.collect_blockwise_cls_features(loader)
        anchors = {}
        for block_idx, item in feature_map.items():
            route_values = item["cls_in"].float()
            labels = item["labels"].long()
            route_means, route_variances = [], []
            class_ids = []
            for class_id in torch.unique(labels, sorted=True):
                mask = labels.eq(class_id)
                route_group = route_values[mask]
                route_means.append(route_group.mean(0))
                route_variances.append(route_group.var(0, unbiased=False).clamp_min(1e-6))
                class_ids.append(int(class_id))
            route_mean = torch.stack(route_means).cpu().half()
            route_var = torch.stack(route_variances).cpu().half()
            anchors[int(block_idx)] = {
                "class_ids": torch.tensor(class_ids, dtype=torch.long),
                "route_mean": route_mean,
                "route_var": route_var,
                "expert_mean": torch.stack([
                    item["expert_in"].float()[labels.eq(class_id)].mean(0)
                    for class_id in torch.unique(labels, sorted=True)
                ]).cpu().half(),
                "expert_var": torch.stack([
                    item["expert_in"].float()[labels.eq(class_id)].var(0, unbiased=False).clamp_min(1e-6)
                    for class_id in torch.unique(labels, sorted=True)
                ]).cpu().half(),
                # Keep the old names as read-only aliases for diagnostics.
                "mean": route_mean,
                "var": route_var,
            }
        return anchors

    def _all_old_anchor_sets(self, old_states, block_idx):
        # Shallow-to-deep expansion changes the input distribution seen by
        # every later insertion block. Recompute historical layer anchors by
        # replaying their cached frozen-prefix tokens through the *current*
        # upstream adapters; stored per-session means are stale after an
        # upstream expert has been optimized.
        anchor_records = [state.get("final_feature_anchors") for state in old_states]
        replay_historical_prefixes = getattr(
            self.model_without_dp, "collect_blockwise_cls_features_from_prefix", None
        )
        if callable(replay_historical_prefixes) and anchor_records and all(
            isinstance(item, dict) and item.get("prefix_tokens") is not None
            and item.get("labels") is not None
            for item in anchor_records
        ):
            prefixes = torch.cat([
                torch.as_tensor(item["prefix_tokens"]) for item in anchor_records
            ], dim=0)
            labels = torch.cat([
                torch.as_tensor(item["labels"], dtype=torch.long).reshape(-1)
                for item in anchor_records
            ], dim=0)
            # Keep only the current layer's CLS rows between replay batches.
            # Full-token activations for hundreds of anchors can exhaust VRAM.
            parts = []
            for prefix_batch, label_batch in zip(prefixes.split(32), labels.split(32)):
                replayed = replay_historical_prefixes(prefix_batch, label_batch)
                if int(block_idx) not in replayed:
                    raise RuntimeError(f"Historical replay omitted block {block_idx}.")
                item = replayed[int(block_idx)]
                parts.append((item["cls_in"].clone(), item["expert_in"].clone(), item["labels"]))
            route_values, expert_values, targets = (torch.cat(rows) for rows in zip(*parts))
            route_values, expert_values = route_values.float(), expert_values.float()
            targets = targets.long()
            route_means, route_variances, expert_means, expert_variances = [], [], [], []
            for class_id in torch.unique(targets, sorted=True):
                mask = targets.eq(class_id)
                if not bool(mask.any().item()):
                    continue
                route_group, expert_group = route_values[mask], expert_values[mask]
                route_means.append(route_group.mean(0))
                route_variances.append(route_group.var(0, unbiased=False).clamp_min(1e-6))
                expert_means.append(expert_group.mean(0))
                expert_variances.append(expert_group.var(0, unbiased=False).clamp_min(1e-6))
            if not route_means:
                raise RuntimeError(f"Historical prefix replay produced no class anchors for block {block_idx}.")
            return {
                "route_mean": torch.stack(route_means),
                "route_var": torch.stack(route_variances),
                "expert_mean": torch.stack(expert_means),
                "expert_var": torch.stack(expert_variances),
                "anchor_source": "replayed_current_upstream_adapters",
                "anchor_sample_count": int(targets.numel()),
                "route_samples": route_values,
            }

        # Synthetic/legacy states without prefix caches retain the compact
        # stored-statistics path. Production checkpoints are validated to
        # contain prefix caches for every completed Session.
        route_means, route_variances, expert_means, expert_variances = [], [], [], []
        for state in old_states:
            bank = state.get("anchor_by_block", {}).get(int(block_idx))
            if bank is None:
                continue
            route_mean = bank.get("route_mean", bank.get("mean"))
            route_var = bank.get("route_var", bank.get("var"))
            if any(value is None for value in (route_mean, route_var)):
                raise ValueError(f"Block {block_idx} old-class anchors must include route statistics.")
            route_means.append(torch.as_tensor(route_mean, device=self.device).float())
            route_variances.append(torch.as_tensor(route_var, device=self.device).float())
            expert_mean, expert_var = bank.get("expert_mean"), bank.get("expert_var")
            if expert_mean is None or expert_var is None:
                raise ValueError(f"Block {block_idx} old-class anchors lack expert-input statistics.")
            expert_means.append(torch.as_tensor(expert_mean, device=self.device).float())
            expert_variances.append(torch.as_tensor(expert_var, device=self.device).float())
        if not route_means:
            return {
                "route_mean": None, "route_var": None,
                "expert_mean": None, "expert_var": None,
            }
        return {
            "route_mean": torch.cat(route_means, dim=0),
            "route_var": torch.cat(route_variances, dim=0),
            "expert_mean": torch.cat(expert_means, dim=0),
            "expert_var": torch.cat(expert_variances, dim=0),
            "anchor_source": "stored_session_statistics",
        }

    def _build_session_semantic_prototype(self, class_names, class_index):
        """Build one class-aligned description bank shared by training and inference."""
        class_ids = torch.as_tensor(class_index, device=self.device, dtype=torch.long).reshape(-1)
        if callable(getattr(self, "_text_prototypes", None)):
            _, semantic = self._text_prototypes(class_names, class_ids)
        elif hasattr(self, "data_manager"):
            encoder = getattr(self.model_without_dp, "inference_all_description_feature", None)
            gpt_path = _cfg_value(self.cfg.DATASET, "GPT_PATH", "")
            if not callable(encoder) or not gpt_path:
                raise RuntimeError("Semantic calibration requires description encoder and DATASET.GPT_PATH.")
            _, _, semantic = encoder(class_names, gpt_path, int(class_ids[0].item()))
        else:
            return None
        semantic = F.normalize(torch.as_tensor(semantic, device=self.device).float(), dim=-1)
        if semantic.ndim != 2 or semantic.size(0) != class_ids.numel() or not torch.isfinite(semantic).all():
            raise ValueError("Current Session semantic prototypes must be finite and class-aligned.")
        return semantic.detach()

    def _semantic_retrieval_prior(
        self, semantic, base_semantic, base_visual, exclude_indices=None,
    ):
        """Retrieve a sparse Top-K Base visual prior from semantic similarities."""
        semantic = F.normalize(torch.as_tensor(semantic, device=self.device).float(), dim=-1)
        base_semantic = F.normalize(torch.as_tensor(base_semantic, device=self.device).float(), dim=-1)
        base_visual = F.normalize(torch.as_tensor(base_visual, device=self.device).float(), dim=-1)
        if (semantic.ndim != 2 or base_semantic.ndim != 2 or base_visual.ndim != 2
                or base_semantic.shape != base_visual.shape
                or semantic.size(1) != base_semantic.size(1)
                or not torch.isfinite(semantic).all()
                or not torch.isfinite(base_semantic).all()
                or not torch.isfinite(base_visual).all()):
            raise ValueError("Semantic retrieval requires finite, dimension-aligned prototype matrices.")
        temperature = float(_cfg_value(self._visual_moe_cfg(), "SEMANTIC_TEMPERATURE", 0.07))
        configured_top_k = int(_cfg_value(self._visual_moe_cfg(), "SEMANTIC_RETRIEVAL_TOP_K", 5))
        if not np.isfinite(temperature) or temperature <= 0 or configured_top_k < 1:
            raise ValueError("Semantic retrieval temperature and Top-K must be positive.")
        similarity = semantic @ base_semantic.t()
        if exclude_indices is not None:
            excluded = torch.as_tensor(exclude_indices, device=self.device, dtype=torch.long).reshape(-1)
            if excluded.numel() != semantic.size(0):
                raise ValueError("Semantic retrieval exclusion indices must align with query classes.")
            if (excluded < 0).any() or (excluded >= base_semantic.size(0)).any():
                raise ValueError("Semantic retrieval exclusion index is outside the Base bank.")
            similarity[torch.arange(semantic.size(0), device=self.device), excluded] = -torch.inf
            available = base_semantic.size(0) - 1
        else:
            available = base_semantic.size(0)
        if available < 1:
            raise ValueError("Semantic retrieval requires at least one eligible Base class.")
        top_k = min(configured_top_k, available)
        if bool(_cfg_value(self._pcdmoe(), "SEMANTIC_EPISODES", False)):
            # Base rows are stored in ascending global class ID order.
            top_indices = torch.argsort(similarity, dim=-1, descending=True, stable=True)[:, :top_k]
            top_values = similarity.gather(1, top_indices)
        else:
            top_values, top_indices = torch.topk(similarity, k=top_k, dim=-1)
        weights = torch.softmax(top_values / temperature, dim=-1)
        retrieved = base_visual[top_indices]
        guided = F.normalize((weights.unsqueeze(-1) * retrieved).sum(dim=1), dim=-1)
        if top_k == 1:
            confidence = torch.ones(semantic.size(0), device=self.device)
        else:
            entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(-1)
            confidence = (1.0 - entropy / math.log(float(top_k))).clamp(0.0, 1.0)
        return guided, confidence, top_indices, weights

    @torch.no_grad()
    def _calibrate_semantic_alpha(self, base_state, support_loader, query_loader):
        """Select one fixed alpha on Base-train-disjoint configured-shot Support/Query episodes."""
        frozen_recipe = self._class_heldout_recipe()
        if frozen_recipe is not None:
            alpha = float(frozen_recipe["selected"]["calibration"]["alpha"])
            print(f"=> [Semantic-Calibration][Class-Heldout-Frozen] alpha={alpha:.3f}", flush=True)
            return alpha, {"available": True, "method": "supervised_class_heldout_frozen_recipe",
                           "recipe": frozen_recipe, "deployment_shot": int(self.cfg.DATASET.NUM_INC_SHOT),
                           "query_independent_of_base_pretraining": True}
        configured_max = float(_cfg_value(self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_MAX_ALPHA", 0.5))
        support_shot = int(_cfg_value(self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_SUPPORT_SHOT", 5))
        query_shot = int(_cfg_value(self._visual_moe_cfg(), "SEMANTIC_CALIBRATION_QUERY_SHOT", 5))
        if (not np.isfinite(configured_max) or not 0.0 <= configured_max <= 1.0
                or support_shot < 1 or query_shot < 1):
            raise ValueError("Semantic calibration range and pseudo-incremental shot counts are invalid.")
        if support_loader is None or query_loader is None:
            raise ValueError("Semantic alpha calibration requires independent Base pseudo-incremental Support and Query loaders.")
        class_ids = torch.as_tensor(
            base_state.get("class_ids", base_state.get("class_index")),
            device=self.device, dtype=torch.long,
        ).reshape(-1)
        if class_ids.numel() < 2:
            raise ValueError("Semantic alpha calibration requires at least two Base classes.")
        support_features, support_labels, _, _ = self.model_without_dp.inference_all_img_feature(support_loader)
        query_features, query_labels, _, _ = self.model_without_dp.inference_all_img_feature(query_loader)
        support_features = F.normalize(torch.as_tensor(support_features, device=self.device).float(), dim=-1)
        query_features = F.normalize(torch.as_tensor(query_features, device=self.device).float(), dim=-1)
        support_labels = torch.as_tensor(support_labels, device=self.device, dtype=torch.long).reshape(-1)
        query_labels = torch.as_tensor(query_labels, device=self.device, dtype=torch.long).reshape(-1)
        if (support_features.ndim != 2 or query_features.ndim != 2
                or support_features.size(0) != support_labels.numel()
                or query_features.size(0) != query_labels.numel()
                or not torch.isfinite(support_features).all()
                or not torch.isfinite(query_features).all()):
            raise ValueError("Pseudo-incremental Support/Query features and labels are malformed.")
        expected_ids = class_ids.sort().values
        if (not torch.equal(torch.unique(support_labels, sorted=True), expected_ids)
                or not torch.equal(torch.unique(query_labels, sorted=True), expected_ids)):
            raise ValueError("Pseudo-incremental Support and Query must cover every Base class.")
        support_counts = torch.stack([support_labels.eq(class_id).sum() for class_id in class_ids])
        query_counts = torch.stack([query_labels.eq(class_id).sum() for class_id in class_ids])
        if not support_counts.eq(support_shot).all() or not query_counts.eq(query_shot).all():
            raise ValueError(
                "Base semantic validation does not match the configured independent "
                f"{support_shot}-shot Support / {query_shot}-query protocol."
            )
        episodic = bool(_cfg_value(self._pcdmoe(), "SEMANTIC_EPISODES", False))
        deployment_shot = int(self.cfg.DATASET.NUM_INC_SHOT) if episodic else support_shot
        if not 1 <= deployment_shot <= support_shot:
            raise ValueError("Reserved semantic Support cannot supply the deployed shot.")
        support_prototypes = F.normalize(torch.stack([
            support_features[support_labels.eq(class_id)][:deployment_shot].mean(dim=0)
            for class_id in class_ids
        ]), dim=-1)
        base_visual = F.normalize(torch.as_tensor(base_state["image_proto"], device=self.device).float(), dim=-1)
        base_semantic = F.normalize(torch.as_tensor(base_state["description_proto"], device=self.device).float(), dim=-1)
        if (base_visual.shape != base_semantic.shape or base_visual.ndim != 2
                or base_visual.size(0) != class_ids.numel()
                or base_visual.size(1) != support_prototypes.size(1)):
            raise ValueError("Base visual and semantic prototype banks do not align with pseudo classes.")
        guided, confidence, _, _ = self._semantic_retrieval_prior(
            base_semantic, base_semantic, base_state.get("base_visual_prior", base_visual),
            exclude_indices=torch.arange(class_ids.numel(), device=self.device),
        )
        matches = query_labels[:, None].eq(class_ids[None, :])
        if not matches.any(dim=1).all():
            raise ValueError("Pseudo-incremental Query labels do not map to Base classes.")
        targets = matches.long().argmax(dim=1)
        episodes = []
        if episodic:
            width = int(self.cfg.DATASET.NUM_INC_CLS)
            generator = torch.Generator().manual_seed(int(self.cfg.SEED))
            for pseudo_novel in torch.randperm(class_ids.numel(), generator=generator).split(width):
                pseudo_novel = pseudo_novel.sort().values.to(self.device)
                keep = torch.ones(class_ids.numel(), dtype=torch.bool, device=self.device)
                keep[pseudo_novel] = False
                prior, _, _, _ = self._semantic_retrieval_prior(
                    base_semantic[pseudo_novel], base_semantic[keep],
                    base_state.get("base_visual_prior", base_visual)[keep],
                )
                episodes.append((pseudo_novel, prior))
        best_alpha, best_accuracy = 0.0, -1.0
        candidate_results = []
        for candidate in torch.linspace(0.0, configured_max, steps=11, device=self.device):
            alpha = float(candidate.item())
            calibrated = F.normalize((1.0 - alpha) * support_prototypes + alpha * guided, dim=-1)
            if episodes:
                correct = 0
                for ids, prior in episodes:
                    novel = F.normalize((1 - alpha) * support_prototypes[ids] + alpha * prior, dim=-1)
                    bank = base_visual.index_copy(0, ids, novel)
                    metric = base_state.get("base_metric")
                    pred = (metric_unit(query_features, metric) @ metric_unit(bank, metric).T).argmax(dim=-1)
                    correct += int(pred.eq(targets).sum())
                accuracy = correct / (len(episodes) * targets.numel())
            else:
                metric = base_state.get("base_metric")
                accuracy = float((metric_unit(query_features, metric) @ metric_unit(calibrated, metric).T
                                  ).argmax(dim=-1).eq(targets).float().mean().item())
            candidate_results.append({"alpha": alpha, "query_accuracy": accuracy})
            if accuracy > best_accuracy + 1e-12:
                best_alpha, best_accuracy = alpha, accuracy
        diagnostics = {
            "available": True,
            "method": ("independent_base_train_disjoint_configured_shot_support_query"
                       if base_state.get("base_adapter_initialization") is None else "base_pseudo_query_pretrained_adapter"),
            "query_independent_of_base_pretraining": base_state.get("base_adapter_initialization") is None,
            "selected_alpha": float(best_alpha),
            "validation_accuracy": float(best_accuracy),
            "support_shot": int(support_shot),
            "deployment_shot": int(deployment_shot),
            "query_shot": int(query_shot),
            "support_count": int(support_features.size(0)),
            "query_count": int(query_features.size(0)),
            "base_class_count": int(class_ids.numel()),
            "retrieval_top_k": min(
                int(_cfg_value(self._visual_moe_cfg(), "SEMANTIC_RETRIEVAL_TOP_K", 5)),
                int(class_ids.numel()) - 1,
            ),
            "retrieval_confidence_mean": float(confidence.mean().item()),
            "candidate_results": candidate_results,
        }
        query_protocol = "Independent-Query" if diagnostics["query_independent_of_base_pretraining"] else "Base-Pseudo-Query"
        print(f"=> [Semantic-Calibration][{query_protocol}] alpha={best_alpha:.3f} "
              f"accuracy={best_accuracy * 100.0:.2f}% "
              f"support={support_features.size(0)} query={query_features.size(0)}")
        return float(best_alpha), diagnostics

    def _semantic_guided_visual_prototype_calibration(self, visual, semantic, support_count, old_states,
                                                      *, deployment_prior_weight=None):
        """Fuse Support with a fixed weight on the Base visual prior."""
        visual = F.normalize(torch.as_tensor(visual, device=self.device).float(), dim=-1)
        semantic = F.normalize(torch.as_tensor(semantic, device=self.device).float(), dim=-1)
        support_count = torch.as_tensor(support_count, device=self.device, dtype=torch.float32)
        if visual.ndim != 2 or semantic.ndim != 2:
            raise ValueError("Visual and semantic prototypes must both be [C,D].")
        classes, dim = visual.shape[-2], visual.shape[-1]
        if semantic.shape != (classes, dim):
            raise ValueError("Novel visual and semantic prototypes must align.")
        expected_shape = (classes,)
        if support_count.shape != expected_shape or (support_count <= 0).any():
            raise ValueError("Support counts must be positive and aligned with visual prototype rows.")
        if not torch.isfinite(visual).all() or not torch.isfinite(semantic).all():
            raise ValueError("Novel visual and semantic prototypes must be finite.")
        if not old_states:
            return visual, {
                "alpha": torch.zeros(expected_shape, device=self.device),
                "semantic_confidence": torch.zeros(classes, device=self.device),
            }
        base = old_states[0]
        base_visual = F.normalize(torch.as_tensor(
            base.get("base_visual_prior", base["image_proto"]), device=self.device,
        ).float(), dim=-1)
        base_semantic = F.normalize(torch.as_tensor(base["description_proto"], device=self.device).float(), dim=-1)
        if base_visual.ndim != 2 or base_semantic.shape != base_visual.shape or base_visual.size(1) != dim:
            raise ValueError("Base visual and semantic prototype banks must align.")
        guided, confidence, retrieval_indices, retrieval_weights = self._semantic_retrieval_prior(
            semantic, base_semantic, base_visual
        )
        if "semantic_calibration_alpha" not in base:
            raise KeyError("Base state is missing the independently validated fixed semantic alpha.")
        alpha = float(base["semantic_calibration_alpha"] if deployment_prior_weight is None
                      else deployment_prior_weight)
        if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("The fixed Base semantic calibration alpha is invalid.")
        calibrated = F.normalize((1.0 - alpha) * visual + alpha * guided, dim=-1)
        if not torch.isfinite(calibrated).all() or (calibrated.norm(dim=-1) <= 1e-8).any():
            raise ValueError("Semantic-guided calibration produced invalid prototypes.")
        alpha_values = torch.full(expected_shape, alpha, device=self.device)
        return calibrated, {
            "alpha": alpha_values.detach(),
            "semantic_confidence": confidence.detach(),
            "retrieval_indices": retrieval_indices.detach(),
            "retrieval_weights": retrieval_weights.detach(),
        }


    @torch.no_grad()
    def _bilevel_history(self, states, entry_features=None, *, align=True):
        """Recover birth visual centers and derive the current bank without modifying states."""
        base = states[0]
        base_prior = base.get("base_visual_prior", base["image_proto"]).to(self.device)
        if align and entry_features is None and states[-1].get("final_feature_anchors") is not None:
            entry_features = self._historical_entry_features(states)
        parts = []
        for index, state in enumerate(states):
            centers = state["image_proto"].to(self.device).float()
            ids = torch.as_tensor(state["class_ids"], device=self.device, dtype=torch.long)
            semantics = state["description_proto"].to(self.device)
            if index == 0:
                centers = base_prior
            elif state.get("prototype_calibration") != "bimc":
                # Recover the original visual center once per derived bank. The
                # stored alpha and the exact legacy Base prior make this invertible.
                prior, _, _, _ = self._semantic_retrieval_prior(
                    semantics, base["description_proto"], base_prior)
                centers = recover_visual_center(centers, prior, state["calibration_alpha"])
            if align and entry_features is not None:
                anchors = state["final_feature_anchors"]
                centers = align_visual_centers(
                    centers.float(), ids, anchors["labels"].to(self.device),
                    anchors["final_features"].to(self.device), entry_features[index],
                )
            parts.append((ids, centers, state["text_features"].to(self.device), semantics))
        return tuple(torch.cat(columns) for columns in zip(*parts)), parts[0][1]

    def _bilevel_global_prototypes(self, ids, visual, prompt, descriptions, base_count, base_visual):
        moe = self._visual_moe_cfg()
        novel = ~torch.isin(ids, ids[:base_count])
        return bilevel_prototypes(
            visual, prompt, descriptions, base_visual, novel,
            visual_weight=float(moe.BILEVEL_VISUAL_WEIGHT), text_weight=float(moe.BILEVEL_TEXT_WEIGHT),
            cross_modal_weight=float(self.cfg.DATASET.BETA), similarity_scale=float(moe.BILEVEL_SIMILARITY_SCALE),
        )

    @torch.no_grad()
    def _bilevel_classifier(self, states):
        (ids, visual, prompt, desc), base_visual = self._bilevel_history(states)
        bank = self._bilevel_global_prototypes(ids, visual, prompt, desc, len(base_visual), base_visual)
        print(f"=> [BiMC] classes={ids.numel()} base_classes={len(base_visual)} "
              f"visual_weight={self._visual_moe_cfg().BILEVEL_VISUAL_WEIGHT} "
              f"text_weight={self.cfg.DATASET.BETA} metric=cosine", flush=True)
        return {"class_ids": ids, "image_proto": bank, "prototype_calibration": "bimc"}

    def _balance_relation_bank(self, bank, states, *, current_counts=None, order=None):
        """Use the same row alignment for training, historical checks and deployment."""
        if (not _cfg_value(self._pcdmoe(), "SHOT_AWARE_PROTOTYPES", False)
                or (len(states) == 1 and current_counts is None)):
            return bank
        parts = [state["support_count"].to(bank).reshape(-1) for state in states]
        if current_counts is not None:
            parts.append(current_counts.to(bank).reshape(-1))
        counts = torch.cat(parts)
        is_base = torch.arange(len(counts), device=bank.device) < len(parts[0])
        if order is not None:
            counts, is_base = counts[order], is_base[order]
        return balance_visual_prototypes(bank, counts, is_base, states[0])

    def _readout(self):
        return _cfg_value(self._pcdmoe(), "VISUAL_READOUT", "legacy")

    def _conditional_nodes(self):
        return self._readout() == "multiscale" and _cfg_value(self._pcdmoe(), "CONDITIONAL_PROTOTYPES", False)

    def _joint_readout(self):
        # Historical replay may reproduce v10 for diagnostics only.
        return (self._conditional_nodes() and not getattr(self, "_reading_v9", False)
                and not getattr(self, "_legacy_comparison", False))

    def _discriminative_readout(self):
        return self._joint_readout() and not getattr(self, "_reading_v11", False)

    def _joint_version(self):
        return 14 if _cfg_value(self.cfg.DATASET, "NAME", "").lower() == "cifar100" else 13

    def _paired_readout(self, images):
        if self._joint_version() == 13:
            return self.model_without_dp.paired_visual_readout(images)
        if getattr(self, "_reference", None) is None:
            self._reference = SiglipReference(self.device)
        visual, original = self.model_without_dp.visual_readout(images)
        return visual, original, self._reference.images(images)

    def _validate_deployment(self, state, session, *, raw_base=False, version=None):
        """Check the extra frozen statistics before allowing incremental resume."""
        bank = state.get("deployment")
        dim = state["image_proto"].shape[1]

        def valid(tensor, shape):
            return (torch.is_tensor(tensor) and tensor.is_floating_point()
                    and tensor.shape == shape and torch.isfinite(tensor).all())

        required = {"image_proto"}
        conditional = self._conditional_nodes() and not raw_base
        if conditional:
            required.add("score_centers")
            if session:
                required.add("estimated_proto")
                if self._discriminative_readout():
                    required.update(("initial_centers", "final_feature_anchors"))
                if getattr(self, "_legacy_comparison", False) and not getattr(self, "_reading_v9", False):
                    required.add("competition")
            else:
                required.update(("statistics", "axis_strength"))
        if session == 0:
            required.update(("visual_relation_weight", "base_metric", "final_feature_anchors"))
        if conditional and isinstance(bank, dict) and "joint_centers" in bank:
            nearest = (version or self._joint_version()) == 14
            ref_dim = SiglipReference.dimension if nearest else dim
            required.add("joint_centers")
            rows = bank["joint_centers"]
            if (not valid(rows, (len(state["class_ids"]), dim + ref_dim))
                    or not torch.allclose(rows.norm(dim=1), torch.ones_like(rows[:, 0]), atol=1e-5)):
                raise ValueError("Invalid joint visual centers.")
            if not session:
                required.add("joint_metric")
                shared = bank.get("joint_metric")
                if (not isinstance(shared, dict) or not valid(shared.get("center"), (ref_dim,))
                        or not valid(shared.get("text_center"), (ref_dim,))
                        or not valid(shared.get("matrix"), (ref_dim, ref_dim))
                        or not valid(shared.get("dispersion"), ())):
                    raise ValueError("Invalid joint visual metric.")
                if nearest:
                    if (not valid(shared.get("base_centers"), (len(rows), dim))
                            or not torch.equal(shared["base_centers"], bank["score_centers"])):
                        raise ValueError("Invalid joint Base projection centers.")
                elif ("base_centers" in shared or not torch.is_tensor(shared.get("basis"))
                      or shared["basis"].ndim != 2 or not valid(shared["basis"], (dim, shared["basis"].size(1)))):
                    raise ValueError("Invalid joint visual basis.")
        if (not isinstance(bank, dict) or set(bank) != required
                or not valid(bank["image_proto"], (len(state["class_ids"]), dim))
                or not torch.allclose(bank["image_proto"].norm(dim=-1),
                                      torch.ones_like(bank["image_proto"][:, 0]), atol=1e-4)):
            raise ValueError(f"Invalid deployment center bank for session {session}.")
        if conditional:
            centers = bank["score_centers"]
            if (not valid(centers, bank["image_proto"].shape)
                    or not torch.allclose(centers.norm(dim=1), torch.ones_like(centers[:, 0]), atol=1e-5)):
                raise ValueError("Invalid frozen scoring centers.")
        if session:
            if conditional:
                if "competition" in required:
                    training = bank["competition"]
                    labels = state["final_feature_anchors"]["labels"].cpu()
                    if (not isinstance(training, dict) or not isinstance(training.get("scale"), float)
                            or not math.isfinite(training["scale"]) or training["scale"] <= 0
                            or not torch.is_tensor(training.get("labels"))
                            or not torch.equal(training["labels"].cpu(), labels)
                            or any(not valid(training.get(k), (len(labels), dim))
                                   for k in ("features", "positive"))):
                        raise ValueError("Invalid competition metric or anchor rows.")
                if self._discriminative_readout():
                    raw = bank["initial_centers"]
                    anchors = bank["final_feature_anchors"]
                    ids = state["final_feature_anchors"]["source_ids"].cpu().reshape(-1)
                    labels = state["final_feature_anchors"]["labels"].cpu().reshape(-1)
                    if (not valid(raw, centers.shape)
                            or not torch.allclose(raw.norm(dim=1), torch.ones_like(raw[:, 0]), atol=1e-5)
                            or not isinstance(anchors, dict)
                            or not valid(anchors.get("final_features"), (len(ids), dim))
                            or not torch.is_tensor(anchors.get("labels"))
                            or not torch.is_tensor(anchors.get("source_ids"))
                            or not torch.equal(anchors["labels"].cpu(), labels)
                            or not torch.equal(anchors["source_ids"].cpu(), ids)):
                        raise ValueError("Invalid incremental training anchors or initial visual centers.")
                nodes = bank["estimated_proto"]
                if (not valid(nodes, bank["image_proto"].shape)
                        or not torch.allclose(nodes.norm(dim=1), torch.ones_like(nodes[:, 0]), atol=1e-4)):
                    raise ValueError("Invalid frozen conditional visual nodes.")
            return
        if conditional:
            stats = bank["statistics"]
            keys = {"means", "within", "between"}
            if self._joint_readout():
                keys.add("semantic_mix")
                mix = stats.get("semantic_mix") if isinstance(stats, dict) else None
                if not isinstance(mix, float) or not 0 <= mix < 1:
                    raise ValueError("Invalid Base semantic covariance fraction.")
            if (not isinstance(bank["axis_strength"], float) or not 0 <= bank["axis_strength"] <= 1
                    or not isinstance(stats, dict) or set(stats) != keys
                    or not valid(stats["means"], bank["image_proto"].shape)
                    or not torch.allclose(F.normalize(stats["means"], dim=1),
                                          bank["image_proto"].to(stats["means"]), atol=1e-5)
                    or any(not valid(stats[k], (dim, dim))
                           or not torch.allclose(stats[k], stats[k].T, atol=1e-6)
                           for k in ("within", "between"))):
                raise ValueError("Invalid Base conditional prototype statistics.")
        metric, anchors = bank["base_metric"], bank["final_feature_anchors"]
        labels = state["final_feature_anchors"]["labels"]
        if (not valid(bank["visual_relation_weight"], (dim, dim))
                or not isinstance(metric, dict) or metric.get("version") != 1
                or not valid(metric.get("matrix"), (dim, dim)) or not valid(metric.get("center"), (dim,))
                or torch.count_nonzero(metric["center"])
                or not isinstance(anchors, dict) or not valid(anchors.get("final_features"), (len(labels), dim))
                or not torch.is_tensor(anchors.get("labels"))
                or not torch.equal(anchors["labels"].cpu().sort().values, labels.cpu().sort().values)):
            raise ValueError("Invalid deployment Base metric, graph or anchor statistics.")

    def _fit_relation_space(self, features, columns, centers, text):
        """Same covariance and graph objective, fitted separately for each training view pool."""
        metric = shared_visual_metric(features, columns, power=.5, ridge=1., centering=0.)
        settings = self._pcdmoe()
        with torch.enable_grad():
            weight = fit_visual_relation_weight(
                features, columns, centers, text, metric=metric,
                epochs=int(settings.RELATION_EPOCHS), lr=float(settings.RELATION_LR),
                batch_size=int(self.cfg.DATALOADER.TRAIN.BATCH_SIZE_BASE),
                scale=float(self.cfg.TRAINER.BiMC.INCREMENTAL.LOGIT_SCALE))
        return metric, weight

    @torch.no_grad()
    def _fit_deployment(self, states, *, saved=None):
        """Encode only this session's training sources with its frozen birth encoder."""
        session = len(states) - 1
        state = states[-1]
        manifest = self.data_manager.get_support_manifest()["sessions"][str(session)]
        expected = {int(row): int(c) for c, rows in manifest.items() for row in rows}
        loader = self.data_manager.get_dataloader(session, source="train", mode="test", accumulate_past=False)
        amp = torch.device(self.device).type == "cuda" and self.cfg.TRAINER.BiMC.PREC == "amp"
        features, labels, sources, references = [], [], [], []
        for batch in loader:
            images, targets = self.parse_batch(batch)
            with torch.autocast(device_type=torch.device(self.device).type, enabled=amp):
                if self._discriminative_readout():
                    x, _, frozen = self._paired_readout(images)
                    references.append(frozen)
                else:
                    x, _ = self.model_without_dp.visual_readout(images)
            features.append(x)
            labels.append(targets)
            sources.append(self._batch_source_ids(batch, len(targets), "cpu"))
        if not features or sum(map(len, sources)) != len(expected):
            raise ValueError("Deployment requires the complete current Support manifest.")
        x, labels, sources = torch.cat(features), torch.cat(labels), torch.cat(sources)
        self._validate_checkpoint_source_rows(session, expected, sources, labels.cpu(), "deployment")
        columns = self._targets_to_columns(labels, state)
        count = len(state["class_ids"])
        if not torch.equal(torch.bincount(columns, minlength=count).cpu(), state["support_count"].cpu().reshape(-1)):
            raise ValueError("Deployment Support counts differ from the birth bank.")
        means = torch.stack([x[columns == i].mean(0) for i in range(count)])
        centers = F.normalize(means, dim=-1)
        deployment = {"image_proto": centers} if saved is None else dict(saved)
        if saved is not None and not torch.isfinite(saved["image_proto"]).all():
            raise ValueError("Invalid saved visual directions.")
        if session == 0 and saved is None:
            metric, weight = self._fit_relation_space(x, columns, centers, state["text_features"])
            anchors = state["final_feature_anchors"]
            selected = torch.isin(sources, anchors["source_ids"].cpu()).to(x.device)
            if int(selected.sum()) != len(anchors["source_ids"]):
                raise ValueError("Missing Base anchor in the deployment Support.")
            deployment.update(base_metric=metric, visual_relation_weight=weight,
                              final_feature_anchors={"final_features": x[selected], "labels": labels[selected]})
        if self._conditional_nodes() and not (session == 0 and saved is not None and "statistics" in saved):
            if saved is not None and session == 0:
                # v7 saved unit directions. Recover lengths from the original training sources.
                means = means.norm(dim=1, keepdim=True) * saved["image_proto"].to(means)
            if session == 0:
                metric = deployment["base_metric"]
                deployment["statistics"] = fit_prototype_statistics(
                    x, columns, means, state["text_features"], metric, joint=self._joint_readout())
                raw = deployment["image_proto"].to(x)
                graph = semantic_relation_graph(state["text_features"].to(x))
                updated = transfer_visual_prototypes(raw, graph, deployment["visual_relation_weight"].to(x), metric)
                deployment["axis_strength"] = fit_direction_strength(
                    metric_unit(x, metric), columns, metric_unit(updated, metric), base_visual_direction(raw, metric))
            elif "estimated_proto" not in deployment:
                base = states[0]["deployment"]
                if self._joint_readout():
                    estimator = ConditionalVisualMap(states[0]["text_features"], state["text_features"].to(x),
                                                     base["statistics"], base["base_metric"])
                    deployment["estimated_proto"] = estimator(
                        means, state["support_count"], torch.arange(count, device=x.device))
                else:
                    deployment["estimated_proto"] = estimate_visual_nodes(
                        means, state["support_count"], state["text_features"], states[0]["text_features"],
                        base["statistics"], base["base_metric"])
            self._freeze_scoring_rows(states, deployment, x, columns, sources, means)
            if session and self._discriminative_readout():
                self._refine_incoming(states, deployment, x, labels, sources)
        if references:
            base = states[0]["deployment"] if session else deployment
            metric = base["base_metric"]
            axis = base_visual_direction(base["image_proto"].to(x), metric)
            samples = x if session else base["final_feature_anchors"]["final_features"].to(x)
            adapted = deployment_unit(metric_unit(samples, metric), axis)
            shared = {k: v.to(x) for k, v in base["joint_metric"].items()} if session else None
            nearest = self._joint_version() == 14
            text = state["text_features"].to(x)
            if nearest:
                names = [self.data_manager.class_names[c] for c in state["class_ids"].tolist()]
                text = self._reference.text(names, x.device)
            rows, shared = fit_joint_visual_rows(
                adapted, torch.cat(references), columns, deployment["score_centers"].to(x),
                text, metric=shared, nearest=nearest)
            deployment["joint_centers"] = rows
            if not session:
                deployment["joint_metric"] = shared
        # Statistical estimates live on CPU, while fresh prototypes may be on
        # CUDA. Validate the exact checkpoint snapshot before publishing it.
        snapshot = self._cpu_copy(deployment)
        self._validate_deployment({**state, "deployment": snapshot}, session)
        state["deployment"] = snapshot
        print(f"=> [Visual-Readout][S{session}] mode={self._readout()} sources={len(x)} dim={x.size(1)}")

    @torch.no_grad()
    def _refine_incoming(self, states, deployment, features, labels, sources):
        """After all RD decisions, including all-REUSE, fit only the incoming rows."""
        state = states[-1]
        ids = torch.as_tensor(state["class_ids"], device=features.device)
        graph = SessionBank(states[:-1], ids, state["text_features"].to(features))
        cache = dict(classes=ids, features=features, labels=labels, source_ids=sources)
        bank = graph.refresh(cache)
        initial = deployment["score_centers"].to(features)
        if not torch.allclose(bank["global_full"][-len(ids):], initial, atol=2e-4, rtol=1e-4):
            raise ValueError("Support graph does not reproduce the initial deployment rows.")
        # Preserve the exact initial rows for paired evaluation and zero-update fallback.
        bank["global_full"][-len(ids):] = initial
        final, diagnostics = graph.refine(bank, states[:-1],
                                         float(self.cfg.TRAINER.BiMC.INCREMENTAL.LOGIT_SCALE))
        anchors = state["final_feature_anchors"]
        source_ids = anchors["source_ids"].cpu().reshape(-1)
        matches = source_ids[:, None].eq(sources.cpu().reshape(-1))
        if not matches.sum(1).eq(1).all():
            raise ValueError("Missing or repeated original in incremental anchor selection.")
        rows = matches.long().argmax(1).to(features.device)
        if not torch.equal(labels[rows].cpu(), anchors["labels"].cpu().reshape(-1)):
            raise ValueError("Incremental anchor class disagrees with its original.")
        deployment.update(initial_centers=initial, score_centers=final,
                          final_feature_anchors=dict(final_features=features[rows],
                                                     labels=labels[rows], source_ids=source_ids))
        print(f"=> [Visual-Calibration][S{len(states)-1}] {json.dumps(diagnostics)}", flush=True)

    @torch.no_grad()
    def _freeze_scoring_rows(self, states, deployment, features, columns, sources, means):
        """Add rows in the common, fixed v7 metric. Historical rows never move."""
        state = states[-1]
        base = states[0]["deployment"] if len(states) > 1 else deployment
        metric = base["base_metric"]
        axis = base_visual_direction(base["image_proto"].to(features), metric)

        def project(values):
            return deployment_unit(metric_unit(values, metric), axis)

        weight = base["visual_relation_weight"].to(features)
        if len(states) == 1:
            # Match v7 even when the task's class list is not sorted by global ID.
            order = torch.as_tensor(state["class_ids"], device=features.device).argsort()
            graph = semantic_relation_graph(state["text_features"].to(features)[order])
            aligned = transfer_visual_prototypes(base["image_proto"].to(features)[order], graph, weight, metric)
            deployment["score_centers"] = project(aligned)[order.argsort()]
            return

        old = [s["deployment"] for s in states[:-1]]
        # Use every seen class in the graph, but write only the new rows.
        # Previously calibrated centers must never be propagated again.
        nodes = torch.cat([s.get("estimated_proto", s["image_proto"]).to(features)
                           for s in old + [deployment]])
        graph = semantic_relation_graph(torch.cat([s["text_features"].to(features) for s in states]))
        start = len(nodes) - len(state["class_ids"])
        # During read-only v9/v11 replay use the exact originally published rows.
        if "score_centers" not in deployment:
            aligned = transfer_visual_prototypes(nodes, graph, weight, metric, start=start)
            deployment["score_centers"] = project(aligned)

        if self._joint_readout():
            return

        # Legacy v10 replay only. Each source is one pooled multiscale vector. Exclude the entire
        # source from its own conditional estimate and the centered graph.
        n = state["support_count"].to(features.device).reshape(-1)[columns]
        valid = n > 1
        positive = deployment["score_centers"].to(features)[columns].clone()
        if valid.any():
            c = columns[valid]
            count = n[valid, None]
            excluded = (means[c] * count - features[valid]) / (count - 1)
            replacement = estimate_visual_nodes(
                excluded, count - 1, state["text_features"].to(features)[c],
                states[0]["text_features"], base["statistics"], metric)
            positive[valid] = project(replaced_graph_rows(
                nodes, graph, weight, metric, start + c, replacement))

        # Keep only the same historical source identities as the expert anchors.
        anchors = state["final_feature_anchors"]
        order = sources.argsort()
        wanted = anchors["source_ids"].cpu()
        offsets = torch.searchsorted(sources[order], wanted)
        if (offsets == len(sources)).any() or not torch.equal(sources[order[offsets]], wanted):
            raise ValueError("Missing incremental anchor in the deployment Support.")
        indices = order[offsets]
        current = project(features).cpu()
        positive = positive.cpu()
        labels = torch.as_tensor(state["class_ids"]).cpu()[columns.cpu()]
        if not torch.equal(labels[indices], anchors["labels"].cpu()):
            raise ValueError("Deployment anchor labels differ from the training manifest.")

        centers = torch.cat([s["score_centers"].cpu() for s in old + [deployment]])
        a = base["final_feature_anchors"]
        base_labels = a["labels"].cpu()
        base_cols = self._targets_to_columns(base_labels, states[0])
        # The Base graph and its fitted metric stay frozen. Remove the same
        # anchor's contribution to its class mean before applying that graph.
        x0 = a["final_features"].to(features)
        c0 = base_cols.to(features.device)
        n0 = states[0]["support_count"].to(features.device).reshape(-1)[c0, None]
        m0 = base["statistics"]["means"].to(features)[c0]
        b0 = base["image_proto"].to(features)
        own = replaced_graph_rows(b0, semantic_relation_graph(states[0]["text_features"].to(features)),
                                  weight, metric, c0, m0 * n0 - x0)
        base_training = dict(features=project(x0).cpu(), positive=project(own).cpu(), labels=base_labels)
        training = dict(features=current, positive=positive, labels=labels)
        deployment["competition"] = {key: value[indices] for key, value in training.items()}
        deployment["competition"]["scale"] = self._fit_shared_scale(states, centers, base_training, training)

    def _fit_shared_scale(self, states, centers, base_training, current_training):
        """Use all current sources and only the existing anchor identities from earlier tasks."""
        ids = torch.cat([torch.as_tensor(s["class_ids"]).cpu() for s in states])
        history = [s["deployment"]["competition"] for s in states[1:-1]]
        train = [base_training, *history, current_training]

        def stack(key):
            return torch.cat([a[key].cpu() for a in train])

        targets = self._targets_to_columns(stack("labels"), {"class_ids": ids})
        counts = torch.cat([s["support_count"].reshape(-1).cpu() for s in states])
        keep = counts[targets] > 1
        scale = fit_competition_scale(
            centers, len(states[0]["class_ids"]), stack("features")[keep], targets[keep],
            stack("positive")[keep], self.cfg.TRAINER.BiMC.INCREMENTAL.LOGIT_SCALE)
        print(f"=> [Competition-Metric][S{len(states)-1}] training_sources={int(keep.sum())} scale={scale:.6f}")
        return scale

    def _deployment_classifier(self, states):
        # Build the deployment bank exactly once per frozen birth state.
        if self._readout() == "legacy":
            return self._semantic_relation_classifier(states)
        migrate_base = (len(states) == 1 and self._discriminative_readout()
                        and "deployment" in states[0] and "joint_centers" not in states[0]["deployment"])
        if "deployment" not in states[-1] or migrate_base:
            rng = self._rng_state()
            try:
                self.model.eval()
                torch.manual_seed(int(self.cfg.SEED))
                saved = getattr(self, "_base_deployment_source", None) if len(states) == 1 else None
                if migrate_base:
                    saved = states[0]["deployment"]
                self._fit_deployment(states, saved=saved)
                if saved is not None:
                    self._base_deployment_source = None
            finally:
                self._restore_rng_state(rng)
        deployed = [{**s, **s["deployment"]} for s in states]
        bank = self._semantic_relation_classifier(deployed)
        if self._conditional_nodes():
            ids = torch.cat([torch.as_tensor(s["class_ids"], device=self.device) for s in states])
            bank["score_centers"] = torch.cat([s["score_centers"].to(self.device) for s in deployed])[ids.argsort()]
            if self._joint_readout():
                bank["joint_readout"] = True
                if self._discriminative_readout():
                    bank["joint_metric"] = {k: v.to(self.device) for k, v in deployed[0]["joint_metric"].items()}
                    bank["joint_centers"] = torch.cat([s["joint_centers"].to(self.device)
                                                        for s in deployed])[ids.argsort()]
                    bank["initial_centers"] = torch.cat([
                        s["initial_centers" if i else "score_centers"].to(self.device)
                        for i, s in enumerate(deployed)])[ids.argsort()]
                bank["relation_geometry"]["semantic_mix"] = deployed[0]["statistics"]["semantic_mix"]
            else:
                scale = deployed[-1]["competition"]["scale"] if len(states) > 1 else 1.0
                basis = base_span(deployed[0]["score_centers"]).to(bank["score_centers"]) if scale != 1. else None
                bank["competition_metric"] = (basis, scale)
                bank["competition_centers"] = competition_unit(bank["score_centers"], basis, scale)
        bank["readout"] = self._readout()
        # Only the diagnostic code scores the original projected features.
        bank["reference"] = self._semantic_relation_classifier(states)
        return bank

    @torch.no_grad()
    def _semantic_relation_classifier(self, states):
        # Rebuild the graph over raw birth centers so earlier graph outputs
        # are never fed back into the next Session's nodes.
        merged = self.merge_dicts(states)
        ids = merged["class_ids"]
        visual = merged["image_proto"]
        graph = semantic_relation_graph(merged["text_features"])
        weight = states[0]["visual_relation_weight"].to(device=visual.device, dtype=torch.float32)
        metric = merged.get("base_metric")
        graph_bank = transfer_visual_prototypes(visual, graph, weight, metric)
        # merge_dicts sorts global IDs. Historical checks and training use
        # concatenation order instead. Do not infer Base membership from IDs.
        order = torch.cat([torch.as_tensor(s.get("class_ids", s.get("class_index")),
                                           device=visual.device).reshape(-1) for s in states]).argsort()
        bank = self._balance_relation_bank(graph_bank, states, order=order)
        raw = F.normalize(visual.float(), dim=-1)
        projected = F.normalize(graph_bank, dim=-1)
        if (not torch.isfinite(bank).all() or not torch.isfinite(projected).all()
                or (projected.norm(dim=1) < 0.99).any()):
            raise FloatingPointError("Invalid visual center after relation transfer.")
        pairs = ~torch.eye(len(ids), dtype=torch.bool, device=ids.device)
        whitened_raw = metric_unit(raw, metric)
        whitened_graph = metric_unit(graph_bank, metric)
        whitened_bank = metric_unit(bank, metric)
        geometry = {
            "raw_pair_cos": float((raw @ raw.T)[pairs].mean()) if len(ids) > 1 else None,
            "graph_pair_cos": float((projected @ projected.T)[pairs].mean()) if len(ids) > 1 else None,
            "min_raw_graph_cos": float((raw * projected).sum(1).min()),
            "min_metric_graph_cos": float((whitened_raw * whitened_graph).sum(1).min()),
            "min_graph_final_cos": float((whitened_graph * whitened_bank).sum(1).min()),
        }
        direction = None
        if _cfg_value(self._pcdmoe(), "SHOT_AWARE_PROTOTYPES", False):
            # v11 reuses this same Base direction for current expert supervision.
            direction = base_visual_direction(states[0]["image_proto"].to(visual.device), metric)
            geometry["base_common_energy"] = float(direction.square().sum())
            deployed_graph = deployment_unit(whitened_graph, direction)
            geometry["min_deployed_graph_cos"] = float(
                (deployment_unit(whitened_raw, direction) * deployed_graph).sum(1).min())
            geometry["min_deployed_shot_cos"] = float(
                (deployed_graph * deployment_unit(whitened_bank, direction)).sum(1).min())
        conditional = None
        if "statistics" in states[0]:
            parts = [states[0]["image_proto"].to(visual)]
            parts.extend(s["estimated_proto"].to(visual) for s in states[1:])
            nodes = torch.cat(parts)[order]
            conditional = transfer_visual_prototypes(nodes, graph, weight, metric)
            if not torch.isfinite(conditional).all():
                raise FloatingPointError("Invalid conditional graph update.")
            geometry["axis_strength"] = states[0]["axis_strength"]
            geometry["min_raw_conditional_cos"] = float((raw * nodes).sum(1).min())
        print(f"=> [Semantic-Relation] classes={ids.numel()} {json.dumps(geometry)}", flush=True)
        return {"axis_strength": states[0].get("axis_strength"),
                "diagnostic_v7_centers": bank if conditional is not None else None,
                "class_ids": ids, "image_proto": conditional if conditional is not None else bank,
                "prototype_calibration": "semantic_relation_transfer",
                "base_metric": metric, "diagnostic_raw_centers": raw, "base_direction": direction,
                "deploy_v6": _cfg_value(self._pcdmoe(), "BASE_DIRECTION_METRIC", False),
                "diagnostic_graph_centers": graph_bank if bank is not graph_bank else None,
                "prototype_views": int(_cfg_value(self._pcdmoe(), "PROTOTYPE_VIEWS", 1)),
                "relation_geometry": geometry}

    def _build_incremental_bank(self, loader, class_index, old_states, semantic_proto=None, *,
                                bilevel_context=None, relation_graph=None):
        """Build one calibrated prototype per class using its complete Support."""
        if not old_states:
            raise ValueError("Incremental classification requires a Base classifier.")
        cache = self.model_without_dp.build_support_prototypes(loader, class_index)
        classes = cache["classes"].to(self.device)
        raw = cache["visual_prototypes"].to(self.device).float()
        counts = cache["support_count"].to(self.device).float()
        novel, calibration = raw, None
        if bilevel_context is not None:
            (old_ids, visual, prompt, descriptions), base_visual, current_prompt = bilevel_context
            semantic_ids = torch.as_tensor(class_index, device=self.device, dtype=torch.long)
            rows = self._targets_to_columns(classes, {"class_ids": semantic_ids})
            ids = torch.cat((old_ids, classes))
            if ids.unique().numel() != ids.numel():
                raise ValueError("Global prototype bank contains duplicate class IDs.")
            bank = self._bilevel_global_prototypes(
                ids, torch.cat((visual, raw)), torch.cat((prompt, current_prompt[rows])),
                torch.cat((descriptions, semantic_proto[rows])), len(base_visual), base_visual,
            )
            return {"classes": classes, "features": cache["features"].to(self.device),
                    "labels": cache["labels"].to(self.device), "source_ids": cache["source_ids"].to(self.device),
                    "novel_full": bank[len(old_ids):], "novel_full_raw": raw, "novel_support_count": counts,
                    "semantic_calibration_full": None, "global_full": bank, "global_ids": ids,
                    "old_class_count": old_ids.numel(), "base_metric": None}
        if semantic_proto is not None:
            semantic_ids = torch.as_tensor(class_index, device=self.device, dtype=torch.long)
            semantic = torch.as_tensor(semantic_proto, device=self.device).float()
            matches = classes[:, None].eq(semantic_ids)
            if semantic.ndim != 2 or semantic.size(0) != semantic_ids.numel() or not matches.sum(1).eq(1).all():
                raise ValueError("Semantic rows must align with the Support classes.")
            semantic = semantic[matches.long().argmax(1)]
            novel, calibration = self._semantic_guided_visual_prototype_calibration(
                raw, semantic, counts, old_states)
        old_visual = torch.cat([F.normalize(state["image_proto"].to(self.device).float(), dim=-1)
                                for state in old_states])
        old_ids = torch.cat([torch.as_tensor(state.get("class_ids", state.get("class_index")),
                                             device=self.device, dtype=torch.long) for state in old_states])
        ids = torch.cat((old_ids, classes))
        if ids.unique().numel() != ids.numel():
            raise ValueError("Global prototype bank contains duplicate class IDs.")
        global_full = torch.cat((old_visual, novel))
        if relation_graph is not None:
            weight = old_states[0]["visual_relation_weight"].to(self.device)
            global_full = transfer_visual_prototypes(global_full, relation_graph, weight, old_states[0]["base_metric"])
            global_full = self._balance_relation_bank(global_full, old_states, current_counts=counts)
            novel = global_full[len(old_ids):]
        return {"classes": classes, "features": cache["features"].to(self.device),
                "labels": cache["labels"].to(self.device), "source_ids": cache["source_ids"].to(self.device),
                "novel_full": novel, "novel_full_raw": raw, "novel_support_count": counts,
                "semantic_calibration_full": calibration, "global_full": global_full,
                "global_ids": ids, "old_class_count": old_ids.numel(),
                "base_metric": old_states[0].get("base_metric")}


    def _global_incremental_logits(
        self, images, labels, source_ids, bank, scale, expected_encoder_step=None, *, return_features=False,
    ):
        if expected_encoder_step is not None:
            observed_step = bank.get("encoder_step")
            if observed_step is None or int(observed_step) != int(expected_encoder_step):
                raise RuntimeError(
                    "Incremental prototype bank is stale: "
                    f"bank_step={observed_step}, query_step={expected_encoder_step}."
                )
        session_bank = bank.get("session_bank")
        if session_bank is not None:
            if source_ids is None:
                raise ValueError("Source-exclusive training requires original-image IDs.")
            features = self.model_without_dp.training_readout(images)
        elif torch.is_grad_enabled():
            features, _ = self.model_without_dp.extract_img_feature_train(images)
        else:
            features = self.model_without_dp.extract_img_feature(images)
        features = F.normalize(features.float(), dim=-1)
        prototypes = bank["global_full"]
        if source_ids is not None:
            source_ids = torch.as_tensor(source_ids, device=images.device).reshape(-1)
            if source_ids.numel() != images.size(0):
                raise ValueError("Training query source ids must align with the image batch.")
            support_source_ids = torch.as_tensor(
                bank["source_ids"], device=images.device
            ).reshape(-1)
            match = source_ids[:, None].eq(support_source_ids[None, :])
            if not bool(match.any(dim=1).all().item()):
                raise KeyError("Training query source is absent from the incremental support-prototype bank.")
            rows = match.long().argmax(dim=1)
            support_labels = torch.as_tensor(
                bank["labels"], device=labels.device, dtype=labels.dtype
            ).reshape(-1)[rows]
            if not torch.equal(support_labels, labels.reshape(-1)):
                raise ValueError(
                    "Training query source ids and labels disagree with the Support bank."
                )
        metric = bank.get("base_metric")
        if session_bank is not None:
            logits = float(scale) * session_bank.scores(features, bank, rows)
        else:
            logits = float(scale) * torch.einsum(
                "bd,cd->bc", metric_unit(features, metric), metric_unit(prototypes, metric),
            )
        targets = self._targets_to_columns(labels, {"class_ids": bank["global_ids"]})
        return (logits, targets, features) if return_features else (logits, targets)


    def _base_pcdmoe_thresholds(self, support_loader, query_loader, fit_loader):
        """Keep the independent Base thresholds unless a legacy fold run is requested."""
        settings = self._pcdmoe()
        if not bool(_cfg_value(settings, "ROBUST_RD", False)):
            return {}
        folds = int(settings.RD_CALIBRATION_FOLDS)
        if folds == 0:
            support_size = None
            if self._uses_semantic_relation_transfer() and support_loader is not None:
                # Base Support is outside RD fitting and standardization. A
                # single statistic uses the reserved images for EVERY Base class.
                reference = self.model_without_dp.collect_blockwise_cls_features(support_loader)
                support_size = int(self.base_semantic_validation_split["support_shot"])
                expected_sources = self.base_semantic_validation_split["support_source_ids"]
                for block, adapter in self._moe_adapters():
                    rows = reference[block]
                    labels = rows["labels"]
                    if rows["source_ids"].tolist() != list(expected_sources):
                        raise ValueError("RD threshold Support must match the reserved Base source IDs.")
                    classes, counts = labels.unique(sorted=True, return_counts=True)
                    expected_classes = sorted(self.base_semantic_validation_split["class_ids"])
                    if classes.tolist() != expected_classes or (counts < support_size).any():
                        raise ValueError("RD threshold Support needs the reserved shots for every Base class.")
                    selected = torch.cat([labels.eq(class_id).nonzero().flatten()[:support_size] for class_id in classes])
                    self._set_base_threshold(block, adapter, rows["expert_in"][selected].to(self.device).float(),
                                             labels[selected])
            return {
                "method": ("source_exclusive_base_support_class_medians" if support_size is not None
                           else "source_exclusive_base_reference_max"),
                "threshold_shots": support_size,
                "fold_calibration": "disabled",
                "thresholds": {block: adapter.get_expansion_threshold()
                               for block, adapter in self._moe_adapters()},
            }
        shot = int(self.cfg.DATASET.NUM_INC_SHOT)
        way = int(self.cfg.DATASET.NUM_INC_CLS)
        maximum_false_trigger = float(settings.RD_MAX_FALSE_TRIGGER_RATE)
        if not 1 <= folds <= 10 or not 0 <= maximum_false_trigger <= 1:
            raise ValueError("Invalid Base RD calibration folds or false-trigger budget.")
        fit_map = self.model_without_dp.collect_blockwise_cls_features(fit_loader)
        support_map = self.model_without_dp.collect_blockwise_cls_features(support_loader)
        query_map = self.model_without_dp.collect_blockwise_cls_features(query_loader)
        diagnostics = {}
        devices = [torch.device(self.device).index or 0] if torch.device(self.device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(self.cfg.SEED))
            for block, adapter in self._moe_adapters():
                train, support, query = fit_map[block], support_map[block], query_map[block]
                x = train["cls_in"].to(self.device).float()
                labels = train["labels"].to(self.device).long()
                sx, sy = support["cls_in"].to(self.device).float(), support["labels"].to(self.device).long()
                qx, qy = query["cls_in"].to(self.device).float(), query["labels"].to(self.device).long()
                classes = labels.unique(sorted=True)
                if classes.numel() < 2 * way or shot > min(int(sy.eq(c).sum()) for c in classes):
                    raise ValueError("RD validation needs covered and class-held-out pseudo Sessions.")
                order = classes[torch.randperm(classes.numel(), device=classes.device)]
                candidates = {
                    (quantile, margin): {"known": [], "novel": []}
                    for quantile in (0.70, 0.80, 0.90, 0.95, 0.99)
                    for margin in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
                }
                for fold in range(folds):
                    held = order.roll(fold * way)[:way]
                    fit_mask = ~torch.isin(labels, held)
                    covered = ~torch.isin(sy, held)
                    clone = copy.deepcopy(adapter)
                    if hasattr(clone, "descriptors"):
                        reset_validation_descriptors(clone)
                    clone.freeze_all()
                    with torch.no_grad():
                        temperature = float(_cfg_value(settings, "RD_RESPONSIBILITY_TEMPERATURE", 1.0))
                        responsibilities = rd_responsibilities(clone, x[fit_mask], temperature)
                        reference_responsibilities = rd_responsibilities(clone, sx[covered], temperature)
                    for k in range(clone.num_experts):
                        self._train_descriptor(
                            clone, k, x[fit_mask],
                            int(self.cfg.TRAINER.BiMC.OPTIM.BASE_DESCRIPTOR_EPOCHS),
                            sample_weights=responsibilities[:, k],
                            calibration_values=sx[covered],
                            calibration_weights=reference_responsibilities[:, k],
                        )
                    with torch.no_grad():
                        ref_scores = clone.descriptor_scores(sx, require_ready=True).min(1).values.float()
                        eval_scores = clone.descriptor_scores(qx, require_ready=True).min(1).values.float()
                        known_mask = ~torch.isin(qy, held)
                        # Whole pseudo Sessions are class-balanced. Every
                        # validation source remains outside descriptor fitting.
                        known_session = session_scores(
                            eval_scores[known_mask], qy[known_mask], shot, way, int(self.cfg.SEED))
                        novel_session = float(class_medians(eval_scores[~known_mask], qy[~known_mask]).max())
                        reference_sessions = session_scores(
                            ref_scores[covered], sy[covered], shot, way, int(self.cfg.SEED))
                        spread = max(float(reference_sessions.std(unbiased=False)), 1e-4)
                        for (quantile, margin), record in candidates.items():
                            threshold = float(reference_sessions.quantile(quantile, interpolation="higher"))
                            threshold += margin * spread
                            record["known"].extend((known_session > threshold).float().tolist())
                            record["novel"].append(float(novel_session > threshold))
                    del clone
                results = []
                for (quantile, margin), record in candidates.items():
                    false_rate = float(np.mean(record["known"]))
                    true_rate = float(np.mean(record["novel"]))
                    results.append({"quantile": quantile, "margin_std": margin, "false_trigger_rate": false_rate,
                                    "heldout_trigger_rate": true_rate})
                feasible = [v for v in results if v["false_trigger_rate"] <= maximum_false_trigger]
                if not feasible:
                    raise RuntimeError(f"Block {block} RD calibration exceeded its false-trigger budget.")
                selected = max(feasible, key=lambda v: (v["heldout_trigger_rate"],
                                                        -v["false_trigger_rate"], -v["margin_std"], v["quantile"]))
                with torch.no_grad():
                    all_x, all_y = torch.cat((sx, qx)), torch.cat((sy, qy))
                    scores = adapter.descriptor_scores(all_x, require_ready=True).min(1).values.float()
                    deployed_sessions = session_scores(scores, all_y, shot, way, int(self.cfg.SEED))
                    threshold = float(deployed_sessions.quantile(selected["quantile"], interpolation="higher"))
                    threshold += selected["margin_std"] * max(float(deployed_sessions.std(unbiased=False)), 1e-4)
                    adapter.set_expansion_threshold(threshold)
                diagnostics[block] = {"threshold": threshold, "selected": selected,
                                      "candidates": results, "class_holdout_folds": folds,
                                      "detects_class_holdout": selected["heldout_trigger_rate"] > 0}
                print(f"=> [RD-Calibration][B{block}] threshold={threshold:.5f} selected={selected}")
        return diagnostics

    @torch.no_grad()
    def _base_prefix_pool(self, loader, class_ids):
        prefixes, targets = [], []
        for batch in loader:
            images, labels = self.parse_batch(batch)
            prefix = self.model_without_dp.extract_reference_prefix_tokens(images)
            prefixes.append(prefix.detach().cpu())
            targets.append(labels.detach().cpu())
        rows, labels = torch.cat(prefixes), torch.cat(targets)
        return torch.stack([rows[labels.eq(class_id)] for class_id in class_ids.cpu()])

    def _base_pcdmoe_templates(self, state, support_loader, query_loader):
        settings = self._pcdmoe()
        episodes = int(_cfg_value(settings, "META_EPISODES", 0))
        if not episodes:
            return
        ids = state["class_ids"]
        support = self._base_prefix_pool(support_loader, ids)
        query = self._base_prefix_pool(query_loader, ids)
        bank = F.normalize(state["image_proto"].detach().float(), dim=-1)
        visual = self.model_without_dp.clip_model.visual
        templates = {}
        devices = [bank.device.index or 0] if bank.is_cuda else []
        graph, transform = None, None
        if self._conditional_nodes() and self._uses_semantic_relation_transfer():
            graph = semantic_relation_graph(state["text_features"].to(bank))
            transform = state["visual_relation_weight"].to(bank)
        with torch.random.fork_rng(devices=devices):
            for block, adapter in self._moe_adapters():
                templates[block] = fit_expert_template(
                    visual, block, adapter, support, query, bank,
                    batch_size=int(self.cfg.DATALOADER.TRAIN.BATCH_SIZE_BASE),
                    episodes=episodes, inner_lr=float(settings.META_INNER_LR),
                    outer_lr=float(settings.META_OUTER_LR), seed=int(self.cfg.SEED),
                    metric=state.get("base_metric"), relation_graph=graph, relation_weight=transform,
                    inner_steps=int(settings.META_INNER_STEPS),
                )
        state["pcdmoe_expert_templates"] = templates

    @torch.no_grad()
    def _refine_base_bank(self, state, extract_loader, support_loader, query_loader, *, fit_templates=False):
        use_bilevel = self._uses_bilevel_calibration()
        use_relation = self._uses_semantic_relation_transfer()
        if not (use_bilevel or use_relation or _cfg_value(self._pcdmoe(), "BASE_BANK_REFINEMENT", False)):
            return
        if use_relation:
            self._assert_moe_frozen("Base visual relation fitting")
        class_ids = state["class_ids"]
        amp = torch.device(self.device).type == "cuda" and self.cfg.TRAINER.BiMC.PREC == "amp"

        def collect(loader, mirror):
            all_features, columns = [], []
            for batch in loader:
                images, labels = self.parse_batch(batch)
                with torch.autocast(device_type=torch.device(self.device).type, enabled=amp):
                    original = self.model_without_dp.extract_img_feature(images)
                    mirrored = self.model_without_dp.extract_img_feature(images.flip(-1)) if mirror else None
                features = F.normalize(original.float(), dim=-1)
                if mirrored is not None:
                    features = F.normalize(features + F.normalize(mirrored.float(), dim=-1), dim=-1)
                all_features.append(features)
                columns.append(self._targets_to_columns(labels, state))
            return torch.cat(all_features), torch.cat(columns)

        if not class_ids.numel():
            raise ValueError("Base refinement requires a non-empty Base class bank.")
        if use_relation:
            mirror = self.model_without_dp._prototype_view_count() == 2
            features, labels = collect(extract_loader, mirror=mirror)
            if fit_templates:
                # FOMAML's fixed bank only sees Base-train sources. The two
                # image pools join the deployment bank after meta-training.
                state["image_proto"] = F.normalize(torch.stack([
                    features[labels == index].mean(0) for index in range(len(class_ids))]), dim=-1)
                state["base_visual_prior"] = state["image_proto"]
                state["semantic_calibration_alpha"] = 0.0
                if self._conditional_nodes() and self._pcdmoe().META_EPISODES:
                    # Exclude both held-out image pools from the provisional fit.
                    devices = [features.device.index or 0] if features.is_cuda else []
                    with torch.random.fork_rng(devices=devices):
                        state["base_metric"], state["visual_relation_weight"] = self._fit_relation_space(
                            features, labels, state["image_proto"], state["text_features"])
                    print(f"=> [FOMAML] training-only metric and relation graph, sources={len(labels)}")
                with torch.enable_grad():
                    self._base_pcdmoe_templates(state, support_loader, query_loader)
            if support_loader is not None and query_loader is not None:
                support, support_labels = collect(support_loader, mirror=mirror)
                query, query_labels = collect(query_loader, mirror=mirror)
                features = torch.cat((features, support, query))
                labels = torch.cat((labels, support_labels, query_labels))
            centers = F.normalize(torch.stack([features[labels == index].mean(0)
                                               for index in range(len(class_ids))]), dim=-1)
            metric, weight = self._fit_relation_space(features, labels, centers, state["text_features"])
            state.update(image_proto=centers, base_visual_prior=centers, base_metric=metric,
                         visual_relation_weight=weight, prototype_calibration="semantic_relation_transfer",
                         base_bank_refinement={"family": "shared_visual", "power": .5,
                                               "penalty": 1.0, "centering": 0.0},
                         support_count=torch.bincount(labels, minlength=len(class_ids)), sample_cnt=len(labels))
            self.model_without_dp.base_enhanced_visual_prototype = centers.detach().clone()
            print(f"=> [Base-Visual-Metric] sources={len(labels)} classes={len(class_ids)} "
                  f"within_class_shrinkage=0.5 views={self.model_without_dp._prototype_view_count()}", flush=True)
            return
        if use_bilevel:
            mirror = self.model_without_dp._prototype_view_count() == 2
            features, labels = collect(extract_loader, mirror=mirror)
            if bool(_cfg_value(self._pcdmoe(), "BASE_FINAL_REFIT_FULL_SUPPORT", False)):
                support, support_labels = collect(support_loader, mirror=mirror)
                query, query_labels = collect(query_loader, mirror=mirror)
                features = torch.cat((features, support, query))
                labels = torch.cat((labels, support_labels, query_labels))
            centers = F.normalize(torch.stack([features[labels == i].mean(0)
                                               for i in range(class_ids.numel())]), dim=-1)
            state["image_proto"] = centers
            state["base_visual_prior"] = centers
            state["base_bank_refinement"] = {"family": "mean", "metric": "cosine"}
            state["prototype_calibration"] = "bimc"
            state["support_count"] = torch.bincount(labels, minlength=class_ids.numel())
            state["sample_cnt"] = len(labels)
            self.model_without_dp.base_enhanced_visual_prototype = centers.detach().clone()
            return
        pure_visual = bool(_cfg_value(self._pcdmoe(), "PURE_VISUAL_BANK", False))
        prototype_views = int(_cfg_value(self._pcdmoe(), "PROTOTYPE_VIEWS",1))
        if prototype_views not in (1,2):
            raise ValueError("PROTOTYPE_VIEWS must be 1 or 2.")
        features, labels = collect(extract_loader, mirror=not pure_visual or prototype_views==2)
        full_refit = bool(_cfg_value(self._pcdmoe(), "BASE_FINAL_REFIT_FULL_SUPPORT", False))
        query, targets = collect(query_loader, mirror=pure_visual and full_refit and prototype_views==2)
        text = F.normalize(state["text_features"].float(), dim=-1)
        descriptions = F.normalize(state["description_proto"].float(), dim=-1)
        if pure_visual:
            support, support_labels = collect(support_loader, mirror=prototype_views==2)
            frozen_recipe = self._class_heldout_recipe()
            full_refit = bool(_cfg_value(self._pcdmoe(), "BASE_FINAL_REFIT_FULL_SUPPORT", False))
            if full_refit and frozen_recipe is None:
                raise ValueError("Full Base refit requires a frozen class-heldout calibration recipe.")
            if frozen_recipe is None:
                recipe = select_shared_visual_metric(
                    features, labels, support, support_labels, query, targets,
                    int(self.cfg.DATASET.NUM_INC_CLS), int(self.cfg.SEED))
            else:
                recipe = {**frozen_recipe["selected"], "family": "shared_visual",
                          "semantics": "visual", "text_weight": 0.,
                          "class_heldout_recipe_sha256": frozen_recipe["recipe_sha256"]}
            fit_features = torch.cat((features, support))
            fit_labels = torch.cat((labels, support_labels))
            if full_refit:
                fit_features = torch.cat((fit_features, query))
                fit_labels = torch.cat((fit_labels, targets))
                state["base_final_refit"] = {"classifier_sources": len(fit_labels),
                    "calibration_frozen_before_refit": True, "uses_official_test": False,
                    "episodic_support_query_disjoint": True,
                    "episodic_query_disjoint_from_final_base_training": False}
            metric = shared_visual_metric(fit_features, fit_labels, recipe["power"],
                                          recipe["penalty"], recipe["centering"])
            bank = F.normalize(torch.stack([
                fit_features[fit_labels.eq(c)].mean(0) for c in range(len(class_ids))]), dim=-1)
            state["base_visual_prior"] = bank.detach().clone()
            state["image_proto"] = bank
            state["base_metric"] = metric
            state["support_count"] = torch.bincount(fit_labels, minlength=len(class_ids))
            state["sample_cnt"] = len(fit_labels)
            state["base_bank_refinement"] = recipe
            self.model_without_dp.base_enhanced_visual_prototype = bank.detach().clone()
            print(f"=> [Pure-Visual-Bank] fit_sources={len(fit_labels)} recipe={recipe}", flush=True)
            return
        recipe, score = select_base_bank(features, labels, query, targets, text, descriptions)
        # Reserved Support and Query stay outside Base classifier fitting.
        fit_features, fit_labels = features, labels
        state["base_visual_prior"] = state["image_proto"].detach().clone()
        bank, metric = build_base_bank(
            fit_features, fit_labels, text if recipe["semantics"] == "text" else descriptions,
            recipe["family"], recipe["penalty"], recipe["text_weight"],
        )
        state["image_proto"] = bank
        state["base_metric"] = metric
        self.model_without_dp.base_enhanced_visual_prototype = bank.detach().clone()
        state["base_bank_refinement"] = {**recipe, "heldout_accuracy": score}
        print(f"=> [Base-Bank] heldout_accuracy={100 * score:.2f}% fit_sources={fit_labels.numel()} {recipe}")

    def _initialize_base_adapters(self, checkpoint):
        """Import audited Base functional parameters into the current architecture."""
        path = Path(checkpoint)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if (payload.get("completed_session") != 0
                or payload.get("support_manifest") != self.data_manager.get_support_manifest()):
            raise ValueError("Adapter initialization requires a matching completed Base training manifest.")
        source = payload["model_state"]
        current = self.model_without_dp.state_dict()
        for key, value in current.items():
            if "moe_adapter" not in key:
                if key not in source or not torch.equal(value.detach().cpu().float(), source[key].float()):
                    raise ValueError(f"Frozen CLIP differs in the initialization checkpoint at {key}.")
        copied = []
        for key, value in current.items():
            if "moe_adapter" in key and any(part in key for part in (
                    ".experts.", ".router.", ".layer_norm.", ".residual_scale")):
                incoming = source.get(key)
                if incoming is None or incoming.shape != value.shape or not torch.isfinite(incoming).all():
                    raise ValueError(f"Base functional parameter is incompatible at {key}.")
                current[key] = incoming.to(dtype=value.dtype)
                copied.append(key)
        if not copied:
            raise ValueError("No compatible Base functional parameters were found.")
        self.model_without_dp.load_state_dict(current, strict=True)
        for _, adapter in self._moe_adapters():
            adapter.freeze_all()
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        print(f"=> [Audited-Base-Adapter-Init] functional_tensors={len(copied)} frozen_CLIP_identical=True", flush=True)
        return {"path": str(path), "sha256": digest.hexdigest(), "functional_tensor_count": len(copied),
                "pseudo_query_independent_of_pretraining": False}

    def _reuse_matched_base(self, checkpoint):
        """Reuse the completed Base of a paired run before applying candidate calibration."""
        path = Path(checkpoint)
        data = torch.load(path, map_location="cpu", weights_only=False)
        if (data.get("schema_version") not in (43, 44) or data.get("completed_session") != 0
                or data.get("support_manifest") != self.data_manager.get_support_manifest()
                or data.get("base_semantic_validation_split") != self.base_semantic_validation_split):
            raise ValueError("Base initialization requires a paired, completed Session 0 checkpoint.")
        from yacs.config import CfgNode

        saved = CfgNode.load_cfg(data["config"])
        old = saved.TRAINER.BiMC
        active = CfgNode.load_cfg(self.cfg.dump()).TRAINER.BiMC
        if (active.PCDMOE.ROBUST_RD and active.PCDMOE.RD_CALIBRATION_FOLDS == 0
                and data.get("expansion_policy", {}).get("threshold_calibration")
                != self._expansion_policy()["threshold_calibration"]):
            raise ValueError("Paired Base checkpoint must use source-exclusive Base RD thresholds.")
        if (saved.SEED != self.cfg.SEED or saved.MODEL != self.cfg.MODEL
                or saved.DATALOADER != self.cfg.DATALOADER
                or any(
                    saved.DATASET[key] != self.cfg.DATASET[key] for key in saved.DATASET
                    if key != "SUPPORT_MANIFEST_PATH"
                )
                or any(old.VISUAL_MOE[key] != active.VISUAL_MOE[key] for key in old.VISUAL_MOE
                       if key not in ("INCREMENTAL_GATE_BIAS_INIT", "INCREMENTAL_DROPOUT"))
                or any(old[key] != active[key] for key in (
                    "OPTIM", "LOSS", "PREC", "FREEZE_VISUAL_BACKBONE", "FREEZE_TEXT_ENCODER",
                ))):
            raise ValueError("Base initialization differs in training or data configuration.")
        if self.model_without_dp.export_moe_topology().keys() != data["moe_topology"].keys():
            raise ValueError("Base checkpoint MoE layers do not match the current model.")
        self.model_without_dp.load_state_dict(data["model_state"], strict=True)
        for _, adapter in self._moe_adapters():
            adapter.freeze_all()
            adapter.assert_descriptors_ready()
        for key in ("base_reference_source_ids", "base_reference_cls_features",
                    "base_reference_prefix_cache", "base_reference_feature_prototypes",
                    "base_reference_class_ids", "base_reference_accuracy_baseline"):
            setattr(self, key, data[key])
        self._restore_rng_state(data["rng_state"])
        print(f"=> [Paired Base] reused frozen Base training and RD statistics from {path}")
        return data["task_states"][0].get("base_adapter_initialization")

    def train_base_task(self, task_stat, train_loader, extract_loader, rd_train_loader=None):
        self._assert_pretrained_encoder_frozen("Base-session training")
        self._assert_inference_masks_clear("Base-session training")
        optim_cfg = self.cfg.TRAINER.BiMC.OPTIM
        loss_cfg = self.cfg.TRAINER.BiMC.LOSS
        epochs = int(_cfg_value(optim_cfg, "BASE_EPOCHS", 50))
        ce_weight = float(_cfg_value(loss_cfg, "CE_WEIGHT", 1.0))
        lb_weight = float(_cfg_value(loss_cfg, "LB_WEIGHT", 0.01))
        num_experts = int(_cfg_value(self._visual_moe_cfg(), "NUM_BASE_EXPERTS", 4))
        transfer = bool(_cfg_value(self._pcdmoe(), "BASE_TRANSFER_ENABLE", False))
        use_relation = self._uses_semantic_relation_transfer()
        geometry_weight = float(_cfg_value(self._pcdmoe(), "BASE_VISUAL_GEOMETRY_WEIGHT", 0.0))
        if (not math.isfinite(geometry_weight) or geometry_weight < 0
                or (geometry_weight and not (transfer or use_relation))):
            raise ValueError("Base visual geometry requires reference features and a finite non-negative weight.")
        groups = semantics = None
        if transfer:
            from sklearn.cluster import KMeans
            semantics = F.normalize(task_stat["text_features"].float()
                                    + task_stat["description_proto"].float(), dim=-1)
            assignments = KMeans(n_clusters=num_experts, n_init=10, random_state=int(self.cfg.SEED)
                                 ).fit_predict(task_stat["description_proto"].float().cpu().numpy())
            groups = torch.as_tensor(assignments,device=self.device,dtype=torch.long)
        if use_relation:
            text_prototypes = F.normalize(task_stat["text_features"].detach().float(), dim=-1)
            visual_prototypes = F.normalize(task_stat["reference_image_proto"].detach().float(), dim=-1)
            logit_scale = self.model_without_dp.clip_model.logit_scale.detach().float().exp()
            semantic_ce_weight = float(self._pcdmoe().BASE_SEMANTIC_CE_WEIGHT)
        amp = (transfer or use_relation) and torch.device(self.device).type == "cuda" and self.cfg.TRAINER.BiMC.PREC == "amp"
        scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128.)
        optimizer = self.build_base_optimizer()
        trainable = [p for p in self.model_without_dp.parameters() if p.requires_grad]
        horizon = int(_cfg_value(self._pcdmoe(), "BASE_TRANSFER_SCHEDULE_EPOCHS", epochs)) if transfer else epochs
        if horizon < epochs:
            raise ValueError("Base learning-rate horizon must cover every training epoch.")
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, horizon))
        print(f"\n========== Start Unified Base MoE Training ({epochs} epochs) ==========")
        for epoch in range(epochs):
            self.model.train()
            # Accumulate detached metrics on device and synchronize once for
            # reporting at epoch end. Keep the per-step finite loss check.
            totals = {name: torch.zeros((), device=self.device)
                      for name in ("loss", "ce", "semantic_ce", "lb", "kd", "routing", "geometry")}
            batches = 0
            for batch in tqdm(train_loader, desc=f"Base Epoch {epoch + 1}/{epochs}"):
                images, labels = self.parse_batch(batch)
                targets = self._targets_to_columns(labels, task_stat)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=torch.device(self.device).type, enabled=amp):
                    if transfer or use_relation:
                        features, moe_aux, reference = self.model_without_dp.extract_img_feature_train(
                            images, return_reference=True)
                    if transfer:
                        objective, parts = base_transfer_objective(
                            features, reference, task_stat["reference_image_proto"], semantics,
                            targets, moe_aux, groups,
                            text_weight=0.0 if use_relation else float(self._pcdmoe().BASE_TRANSFER_TEXT_WEIGHT),
                            kd_weight=float(self._pcdmoe().BASE_TRANSFER_KD_WEIGHT),
                            routing_weight=float(self._pcdmoe().BASE_TRANSFER_ROUTING_WEIGHT))
                        loss_ce = parts["ce"]
                        totals["kd"] += parts["kd"].detach()
                        totals["routing"] += parts["routing"].detach()
                    elif use_relation:
                        logits = logit_scale * (F.normalize(features.float(), dim=-1) @ visual_prototypes.T)
                        loss_ce = objective = F.cross_entropy(logits, targets)
                    else:
                        logits, _, moe_aux = self.model_without_dp.forward_train(images, task_stat)
                        loss_ce = objective = F.cross_entropy(logits, targets)
                    loss_lb = compute_load_balance_loss(moe_aux, num_experts).to(images.device)
                    loss = ce_weight * objective + lb_weight * loss_lb
                    if use_relation:
                        semantic_logits = logit_scale * (F.normalize(features.float(), dim=-1) @ text_prototypes.T)
                        semantic_ce = F.cross_entropy(semantic_logits, targets)
                        loss = loss + semantic_ce_weight * semantic_ce
                        totals["semantic_ce"] += semantic_ce.detach()
                if geometry_weight:
                    geometry = base_visual_geometry_loss(features, reference)
                    loss = loss + geometry_weight * geometry
                    totals["geometry"] += geometry.detach()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite Base training objective.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=not amp)
                scaler.step(optimizer)
                scaler.update()
                totals["loss"] += loss.detach()
                totals["ce"] += loss_ce.detach()
                totals["lb"] += loss_lb.detach()
                batches += 1
            scheduler.step()
            totals = dict(zip(totals, torch.stack(list(totals.values())).tolist()))
            n = max(1, batches)
            print(f"=> [Base][{epoch+1}/{epochs}] loss={totals['loss']/n:.4f} "
                  f"ce={totals['ce']/n:.4f} lb={totals['lb']/n:.4f} "
                  f"semantic_ce={totals['semantic_ce']/n:.4f} "
                  f"kd={totals['kd']/n:.4f} routing={totals['routing']/n:.4f} "
                  f"visual_geometry={totals['geometry']/n:.4f}")
        for _, adapter in self._moe_adapters():
            adapter.freeze_all()
        self._train_base_descriptors(rd_train_loader if rd_train_loader is not None else train_loader, extract_loader)

    def train_incremental_task(self, task_id, train_loader, extract_loader, class_index,
                               current_class_name, old_states):
        """Transactional wrapper: a failed session cannot leave partial experts."""
        self._assert_pretrained_encoder_frozen(f"incremental Session {int(task_id)}")
        self._assert_inference_masks_clear(f"incremental Session {int(task_id)}")
        snapshots = []
        rng_snapshot = self._rng_state()
        training_modes = {
            name: bool(module.training) for name, module in self.model.named_modules()
        }
        for block_idx, adapter in self._moe_adapters():
            snapshots.append((
                int(block_idx), adapter.export_topology(),
                {key: value.detach().clone() for key, value in adapter.state_dict().items()},
                {name: bool(parameter.requires_grad) for name, parameter in adapter.named_parameters()},
            ))
        try:
            semantic_proto = (None if self._uses_semantic_relation_transfer() else
                              self._build_session_semantic_prototype(current_class_name, class_index))
            use_admission = bool(_cfg_value(self._pcdmoe(), "ROBUST_RD", False))
            use_bilevel = self._uses_bilevel_calibration()
            entry_features = self._historical_entry_features(old_states) if use_admission or use_bilevel else None
            options = {"historical_entry_features": entry_features} if use_admission else {}
            if use_bilevel:
                with torch.no_grad():
                    prompt, _ = self.model_without_dp.inference_text_feature(
                        current_class_name, self.model_without_dp.template, int(class_index[0]))
                    history, base_visual = self._bilevel_history(old_states, entry_features)
                options["bilevel_context"] = history, base_visual, prompt
            result = self._train_incremental_task_impl(
                task_id, train_loader, extract_loader, class_index,
                current_class_name, old_states, semantic_proto, **options,
            )
            feature_check = self._base_reference_feature_diagnostics(old_states[0])
            historical_feature_check = (
                self._historical_feature_anchor_diagnostics(old_states, entry_features=entry_features)
                if use_admission else self._historical_feature_anchor_diagnostics(old_states)
            )
            production_data_protocol = hasattr(self, "data_manager") and callable(
                getattr(self.data_manager, "get_base_source_dataloader", None)
            )
            if production_data_protocol and not feature_check.get("available", False):
                raise RuntimeError(
                    "Session diagnostics failed: production Base feature-space measurement is unavailable."
                )
            if production_data_protocol and not historical_feature_check.get("available", False):
                raise RuntimeError(
                    "Session diagnostics failed: historical class feature-anchor measurement is unavailable: "
                    f"{historical_feature_check.get('reason', 'unknown')}."
                )
            hard_admission = bool(_cfg_value(self._visual_moe_cfg(), "FEATURE_SPACE_HARD_ADMISSION", True))
            if production_data_protocol and hard_admission and not feature_check.get("within_target", False):
                raise RuntimeError(
                    "Session rejected: Base feature-space acceptance failed: "
                    f"cosine_min={feature_check.get('prototype_cosine_min')}, "
                    f"accuracy_drop={feature_check.get('base_reference_accuracy_drop')} pp, "
                    f"targets=({feature_check.get('minimum_cosine_target')}, "
                    f"{feature_check.get('max_accuracy_drop')} pp)."
                )
            if production_data_protocol and hard_admission and not historical_feature_check.get("within_target", False):
                raise RuntimeError(
                    "Session rejected: historical feature-anchor drift exceeded the configured cosine target: "
                    f"minimum_cosine={historical_feature_check.get('class_prototype_cosine_min')}, "
                    f"target_cosine={historical_feature_check.get('minimum_cosine_target')}, "
                    f"historical_prototype_accuracy_drop="
                    f"{historical_feature_check.get('historical_prototype_accuracy_drop')} pp, "
                    f"maximum_allowed_drop={historical_feature_check.get('max_accuracy_drop')} pp."
                )
            # Keep historical birth centers immutable. Capture the new centers
            # and their feature anchors before building the global classifier.
            self._assert_moe_frozen("incremental Support prototype construction")
            self.model.eval()
            result["task_state"] = self._build_and_refine_task_state(
                current_class_name, extract_loader, class_index, old_states,
                semantic_proto=semantic_proto, session_id=int(task_id),
            )
            result["feature_space_acceptance"] = self._cpu_copy(feature_check)
            result["historical_feature_space_acceptance"] = self._cpu_copy(historical_feature_check)
            return result
        except Exception:
            # Restore every layer, not just the layer where the exception arose.
            for block_idx, topology, state, requires_grad_state in snapshots:
                adapter = self._adapter_by_block(block_idx)
                adapter.rebuild_topology(topology)
                adapter.load_state_dict(state, strict=True)
                current_parameters = dict(adapter.named_parameters())
                if set(current_parameters) != set(requires_grad_state):
                    raise RuntimeError(
                        f"Incremental transaction rollback parameter topology mismatch in visual block {block_idx}."
                    )
                for name, parameter in current_parameters.items():
                    parameter.requires_grad_(requires_grad_state[name])
                    parameter.grad = None
            self._restore_rng_state(rng_snapshot)
            for name, module in self.model.named_modules():
                module.training = training_modes.get(name, False)
            raise

    @torch.no_grad()
    def _admit_incremental_expert(self, block_idx, adapter, old_states, entry_features=None,
                                  competition=None):
        """Back off only the candidate router bias before admitting its layer."""
        bias = adapter.router.columns[-1].bias
        learned = bias.detach().clone()
        trials = []
        for reduction in (0.0, 0.7, 1.4, 2.1, 2.8):
            bias.copy_(learned - reduction)
            base = self._base_reference_feature_diagnostics(old_states[0])
            if not base.get("available", False):
                raise RuntimeError("Candidate admission requires the Base feature-space cache.")
            history = None
            if base["within_target"]:
                history = (
                    self._historical_feature_anchor_diagnostics(old_states, entry_features=entry_features)
                    if entry_features is not None else self._historical_feature_anchor_diagnostics(old_states)
                )
                if not history.get("available", False):
                    raise RuntimeError("Candidate admission requires the historical feature cache.")
            trial = {
                "bias_reduction": reduction,
                "base_accuracy_drop": base["base_reference_accuracy_drop"],
                "base_cosine_min": base["prototype_cosine_min"],
                "historical_within_target": None if history is None else history["within_target"],
            }
            trials.append(trial)
            if history is not None and history["within_target"] and competition is not None:
                before, measure = competition
                after = measure()
                passed = improves_admission(before, after)
                trial.update(before=before, after=after, improved=passed)
                print(f"=> [Admission-Competition][B{block_idx}] {json.dumps(trial)}", flush=True)
                if not passed:
                    continue
            if history is not None and history["within_target"]:
                print(f"=> [Expert-Admission][B{block_idx}] accepted bias_reduction={reduction:.1f}")
                return {"accepted": True, "trials": trials}

        # Adding the candidate left all historical columns, experts and RDs
        # frozen. Removing its paired modules recovers the pre-proposal pool.
        adapter.remove_newest_expert()
        print(f"=> [Expert-Admission][B{block_idx}] rejected; reusing frozen pool")
        return {"accepted": False, "trials": trials}

    def _train_reused_router(self, block_idx, reference_features):
        """Reuse an adequate deployed expert pool without mutating historical parameters."""
        adapter = self._adapter_by_block(block_idx)
        adapter.freeze_all()
        values = torch.as_tensor(reference_features["cls_in"], device=self.device).float()
        if values.ndim != 2 or values.size(0) == 0 or not torch.isfinite(values).all():
            raise ValueError(f"Block {block_idx} REUSE requires finite frozen-reference support features.")
        with torch.no_grad():
            _, weights = adapter.routing_outputs(values)
        history = {
            "mode": "reuse_frozen", "parameter_updates": 0,
            "classification_samples_per_epoch": [], "classification_samples_total": 0,
            "rd_training_samples": 0, "rd_reference_samples": 0,
            "route_anchor_count": int(values.size(0)),
            "route_weight_mean": weights.mean(0).detach().cpu(),
            "expert_count": int(adapter.num_experts),
        }
        print(f"=> [Expert-Reuse][B{block_idx}] experts={adapter.num_experts} "
              f"support={values.size(0)} parameter_updates=0")
        return history

    @staticmethod
    def _incremental_rd_source_split(fit_labels, fit_source_ids, reference_labels,
                                     reference_source_ids, session_id):
        """Hold out one source per class where possible; retain only unavoidable 1-shot overlap."""
        fit_labels = torch.as_tensor(fit_labels).long().reshape(-1)
        fit_sources = torch.as_tensor(fit_source_ids, device=fit_labels.device).long().reshape(-1)
        reference_labels = torch.as_tensor(reference_labels, device=fit_labels.device).long().reshape(-1)
        reference_sources = torch.as_tensor(reference_source_ids, device=fit_labels.device).long().reshape(-1)
        if (fit_labels.numel() == 0 or reference_labels.numel() == 0
                or fit_sources.numel() != fit_labels.numel()
                or reference_sources.numel() != reference_labels.numel()
                or torch.unique(fit_sources).numel() != fit_sources.numel()
                or torch.unique(reference_sources).numel() != reference_sources.numel()
                or set(fit_sources.tolist()) != set(reference_sources.tolist())):
            raise ValueError("Incremental RD fit/reference views require aligned unique source identities.")
        fit_label_by_source = {int(source): int(label) for source, label in zip(fit_sources.tolist(), fit_labels.tolist())}
        if any(fit_label_by_source.get(int(source)) != int(label)
               for source, label in zip(reference_sources.tolist(), reference_labels.tolist())):
            raise ValueError("Incremental RD fit/reference labels disagree by source identity.")
        fit_mask = torch.ones(fit_labels.numel(), dtype=torch.bool, device=fit_labels.device)
        reference_mask = torch.zeros(reference_labels.numel(), dtype=torch.bool, device=fit_labels.device)
        one_shot_classes = []
        for class_id in torch.unique(reference_labels, sorted=True).tolist():
            rows = torch.nonzero(reference_labels.eq(int(class_id)), as_tuple=False).flatten().tolist()
            if not rows:
                raise RuntimeError(f"Incremental RD split has no reference source for class {class_id}.")
            ordered_sources = sorted(
                (int(reference_sources[row]) for row in rows),
                key=lambda source: hashlib.sha256(
                    f"fscil-incremental-rd-reference:{int(session_id)}:{int(class_id)}:{source}".encode()
                ).digest(),
            )
            selected_source = ordered_sources[0]
            reference_mask |= reference_sources.eq(selected_source)
            if len(ordered_sources) == 1:
                one_shot_classes.append(int(class_id))
            else:
                fit_mask &= fit_sources.ne(selected_source)
        if (not fit_mask.any() or not reference_mask.any()
                or not torch.equal(torch.unique(fit_labels[fit_mask], sorted=True),
                                   torch.unique(reference_labels, sorted=True))
                or not torch.equal(torch.unique(reference_labels[reference_mask], sorted=True),
                                   torch.unique(reference_labels, sorted=True))):
            raise RuntimeError("Incremental RD source split leaves a class without fit or reference evidence.")
        return fit_mask, reference_mask, one_shot_classes

    def _train_incremental_task_impl(self, task_id, train_loader, extract_loader, class_index,
                                      current_class_name, old_states, semantic_proto=None,
                                      historical_entry_features=None, bilevel_context=None):
        """Process insertion blocks shallow-to-deep with an isolated train/freeze cycle per layer."""
        optim_cfg = self.cfg.TRAINER.BiMC.OPTIM
        inc_cfg = self.cfg.TRAINER.BiMC.INCREMENTAL
        epochs = int(_cfg_value(inc_cfg, "EPOCHS", 6))
        scale = float(_cfg_value(inc_cfg, "LOGIT_SCALE", 100.0))
        descriptor_epochs = int(_cfg_value(
            optim_cfg, "INCREMENTAL_DESCRIPTOR_EPOCHS",
            _cfg_value(optim_cfg, "BASE_DESCRIPTOR_EPOCHS", 8),
        ))
        l2sp_weight = float(_cfg_value(inc_cfg, "L2SP_WEIGHT", 1e-4))
        feature_preservation_weight = float(_cfg_value(
            inc_cfg, "FEATURE_SPACE_PRESERVATION_WEIGHT", 1.0
        ))
        routing_preservation_weight = float(_cfg_value(
            inc_cfg, "ROUTING_PRESERVATION_WEIGHT", 1.0
        ))
        layer_feature_preservation_weight = float(_cfg_value(
            inc_cfg, "LAYER_FEATURE_PRESERVATION_WEIGHT", 1.0
        ))
        weight_decay = float(_cfg_value(optim_cfg, "WEIGHT_DECAY", 1e-4))
        historical_ce_weight = float(_cfg_value(inc_cfg, "HISTORICAL_CE_WEIGHT", 0.0))
        if epochs < 1 or descriptor_epochs < 1:
            raise ValueError("Incremental expert and independent RD epochs must be positive.")
        if any(not np.isfinite(value) or value < 0 for value in (
            l2sp_weight, feature_preservation_weight, routing_preservation_weight,
            layer_feature_preservation_weight, weight_decay, historical_ce_weight
        )):
            raise ValueError(
                "Incremental L2-SP, feature preservation, routing preservation, layer feature preservation, "
                "and weight decay must be finite and non-negative."
            )
        if feature_preservation_weight > 0 or historical_ce_weight > 0:
            old_prefix_tokens, old_final_features, anchor_batch_size = (
                self._historical_feature_anchor_batches(old_states)
            )
            if old_prefix_tokens.size(0) == 0:
                raise RuntimeError("Feature-space preservation requires non-empty historical anchors.")
        else:
            old_prefix_tokens = old_final_features = None
            anchor_batch_size = 0
        old_anchor_labels = None
        if historical_ce_weight > 0:
            old_anchor_labels = torch.cat([state["final_feature_anchors"]["labels"] for state in old_states
                                          if state.get("final_feature_anchors") is not None]).to(self.device)
            if old_anchor_labels.numel() != old_prefix_tokens.size(0):
                raise ValueError("Historical classifier replay labels do not align with cached prefixes.")

        for _, adapter in self._moe_adapters():
            adapter.freeze_all()

        # Historical visual prototypes are immutable. Feature-space replay
        # constrains newly trained experts; acceptance diagnostics reject drift.
        expected_classes = sorted(int(value) for value in class_index)
        decisions, expanded, reused, training = [], [], [], {}
        processed_blocks = []
        block_order = sorted(int(value) for value in self.model_without_dp.expandable_blocks())
        if not block_order:
            raise RuntimeError("Sequential AE-driven expansion requires at least one installed MoE block.")

        ref_map = None
        support_batches = None
        relation_graph = None
        aligned_text = None
        session_bank = None
        semantic_weight = float(self._pcdmoe().BASE_SEMANTIC_CE_WEIGHT) if self._conditional_nodes() else 0.
        for layer_position, block_idx in enumerate(block_order):
            # Reused blocks do not change downstream inputs. Invalidate all
            # deeper decisions as soon as a new expert becomes active.
            if ref_map is None:
                ref_map = self.model_without_dp.collect_blockwise_cls_features(extract_loader)
            ref_item = ref_map[block_idx]
            decision = self.model_without_dp.plan_layer_expansion(block_idx, ref_map, class_index)
            decisions.append({
                "block_idx": block_idx,
                "layer_position": int(layer_position),
                "processed_blocks_before": list(processed_blocks),
                "expand": bool(decision.expand),
                "session_score": decision.session_score,
                "max_best_z": float(decision.max_best_z),
                "triggered_sample_count": int(decision.triggered_sample_count),
                "threshold": float(decision.threshold),
                "anchor_expert_id": int(decision.anchor_expert_id),
                "support_count": int(decision.support_count),
                "class_diagnostics": self._cpu_copy(decision.class_diagnostics or {}),
            })
            print(
                f"=> [Sequential-Expansion][B{block_idx}] position={layer_position + 1}/{len(block_order)} "
                f"completed_before={processed_blocks} decision={'EXPAND' if decision.expand else 'REUSE'}"
            )

            adapter = self._adapter_by_block(block_idx)
            if not decision.expand:
                history = self._train_reused_router(block_idx, ref_item)
                training[block_idx] = history
                reused.append({
                    "block_idx": block_idx,
                    "mode": "reuse_frozen",
                    "expert_count": int(adapter.num_experts),
                })
                processed_blocks.append(block_idx)
                continue

            # Only a triggered block needs augmented sources for RD fitting.
            fit_map = self.model_without_dp.collect_blockwise_cls_features(train_loader)
            if set(ref_map) != set(fit_map):
                raise RuntimeError(f"Block {block_idx} has inconsistent augmented/reference feature maps.")
            fit_item = fit_map[block_idx]
            ref_x = ref_item["cls_in"].to(self.device).float()
            ref_expert_x = ref_item.get("expert_in", ref_item["cls_in"]).to(self.device).float()
            fit_x = fit_item.get("expert_in", fit_item["cls_in"]).to(self.device).float()
            ref_y = ref_item["labels"].to(self.device).long().reshape(-1)
            fit_y = fit_item["labels"].to(self.device).long().reshape(-1)
            ref_source_ids = ref_item["source_ids"].to(self.device).reshape(-1)
            fit_source_ids = fit_item["source_ids"].to(self.device).reshape(-1)
            if (ref_x.ndim != 2 or ref_expert_x.shape != ref_x.shape
                    or fit_x.shape != (fit_y.numel(), ref_x.size(1)) or ref_x.size(0) != ref_y.numel()
                    or not torch.isfinite(ref_x).all() or not torch.isfinite(fit_x).all()
                    or not torch.isfinite(ref_expert_x).all()):
                raise ValueError(f"Block {block_idx} has malformed or non-finite Session layer inputs.")
            # This split validates source identities and labels across the two views.
            fit_mask, rd_reference_mask, one_shot_rd_classes = self._incremental_rd_source_split(
                fit_y, fit_source_ids, ref_y, ref_source_ids, task_id,
            )
            rd_fit_x = fit_x[fit_mask]
            rd_fit_y = fit_y[fit_mask]
            rd_fit_sources = fit_source_ids[fit_mask]
            rd_reference_x = ref_expert_x[rd_reference_mask]
            rd_reference_y = ref_y[rd_reference_mask]
            rd_reference_sources = ref_source_ids[rd_reference_mask]
            rd_fit_reference_overlap = len(
                set(int(value) for value in rd_fit_sources.tolist())
                & set(int(value) for value in rd_reference_sources.tolist())
            )
            if rd_fit_reference_overlap != len(one_shot_rd_classes):
                raise RuntimeError(
                    "Incremental RD fit/reference overlap must be limited to exactly the 1-shot classes."
                )

            if bilevel_context is not None and expanded:
                _, _, current_prompt = bilevel_context
                historical_bank, base_visual = self._bilevel_history(old_states)
                bilevel_context = historical_bank, base_visual, current_prompt
            anchor_id = int(decision.anchor_expert_id)
            historical_anchor_sets = self._all_old_anchor_sets(old_states, block_idx)
            if any(historical_anchor_sets[key] is None for key in (
                "route_mean", "route_var", "expert_mean", "expert_var"
            )):
                raise RuntimeError(
                    f"Block {block_idx} expansion requires historical route and expert-input anchors."
                )
            route_anchor_points, historical_route_targets = adapter.snapshot_route_anchor_targets(
                historical_anchor_sets["route_mean"], historical_anchor_sets["route_var"]
            )
            self.model.eval()
            if support_batches is None:
                if self._joint_readout():
                    support_batches = self.model_without_dp.cache_support_prefixes(extract_loader, multiscale=True)
                else:
                    support_batches = (self.model_without_dp.cache_support_prefixes(extract_loader)
                                       if self._uses_semantic_relation_transfer() else extract_loader)
                if self._uses_semantic_relation_transfer() and old_states[0].get("base_metric") is not None:
                    prompt, _ = self.model_without_dp.inference_text_feature(
                        current_class_name, self.model_without_dp.template, int(class_index[0]))
                    text = torch.cat([state["text_features"].to(self.device) for state in old_states] + [prompt])
                    if self._joint_readout():
                        session_bank = SessionBank(old_states, class_index, prompt.detach().float())
                        print(f"=> [Global-Training][S{task_id}] classes={len(session_bank.ids)} "
                              "views=4 exclude=source historical_centers=frozen")
                    else:
                        relation_graph = semantic_relation_graph(text)
                    if semantic_weight:
                        # Same row order as the global Support bank. Text provides
                        # supervision only while fitting an RD-triggered expert.
                        aligned_text = F.normalize(text.detach().float(), dim=-1)

            competition = None
            if (session_bank is not None and self._discriminative_readout()
                    and _cfg_value(self._visual_moe_cfg(), "FEATURE_SPACE_HARD_ADMISSION", True)
                    and _cfg_value(self._pcdmoe(), "ROBUST_RD", False)):
                if old_prefix_tokens is None or old_anchor_labels is None:
                    raise ValueError("Expert admission requires historical training anchors.")

                @torch.no_grad()
                def measure():
                    self.model.eval()
                    data = self.model_without_dp.build_support_prototypes(support_batches, class_index)
                    anchors = self.model_without_dp.extract_img_feature_from_reference_prefix(old_prefix_tokens)
                    return session_bank.admission_metrics(session_bank.refresh(data), anchors,
                                                          old_anchor_labels, scale)

                competition = (measure(), measure)
            expert_id = self.model_without_dp.add_expert(
                block_idx, task_id, anchor_expert_id=anchor_id
            )
            anchor_parameters = dict(adapter.experts[anchor_id].named_parameters())
            new_parameters = dict(adapter.experts[expert_id].named_parameters())
            if (set(anchor_parameters) != set(new_parameters) or any(
                anchor_parameters[name].shape != new_parameters[name].shape
                or not torch.equal(
                    anchor_parameters[name].detach(), new_parameters[name].detach()
                )
                for name in anchor_parameters
            )):
                raise RuntimeError("New expert failed exact nearest-historical parameter migration.")
            settings = self._pcdmoe()
            if int(_cfg_value(settings, "META_EPISODES", 0)) > 0:
                template = old_states[0]["pcdmoe_expert_templates"][block_idx]
                adapter.experts[expert_id].load_state_dict(template, strict=True)
            l2sp_anchor = {
                name: parameter.detach().clone()
                for name, parameter in new_parameters.items()
            }
            activation_weight = 0.0
            if bool(_cfg_value(settings, "ROBUST_RD", False)):
                activation_weight = float(settings.ACTIVATION_WEIGHT)
            novel_inputs = None
            if activation_weight > 0:
                novelty_key = "class_novelty_z" if self._uses_semantic_relation_transfer() else "median_best_z"
                triggered_classes = [cid for cid, values in decision.class_diagnostics.items()
                                     if values.get(novelty_key) is not None and values[novelty_key] > decision.threshold]
                novel_inputs = ref_x[torch.isin(ref_y, ref_y.new_tensor(triggered_classes))]
                if not novel_inputs.numel():
                    raise RuntimeError("Expansion must carry a non-empty novelty witness.")
            birth_records = None
            if bool(_cfg_value(settings, "BIRTH_ANCHORS", False)):
                birth_records = [state["final_feature_anchors"] for state in old_states]

            # RD fitting and error calibration are an independent stage. The
            # current block input is fixed because all shallower blocks are
            # already frozen; the new block's own residual is not part of its
            # input distribution.
            adapter.freeze_all()
            rd_loss = self._train_descriptor(
                adapter, expert_id, rd_fit_x, descriptor_epochs,
                sample_weights=None,
                calibration_values=rd_reference_x,
                calibration_weights=None,
            )
            descriptor = adapter.descriptors[expert_id]
            with torch.no_grad():
                rd_reference_mean_z = float(descriptor.standardized_score(rd_reference_x).mean().item())
                rd_effective_count = float(descriptor.effective_error_count.item())
                if novel_inputs is not None:
                    initial_gate = float(adapter.expert_responsibility(novel_inputs, expert_id).mean())
                    if self._uses_semantic_relation_transfer():
                        adapter.initialize_new_router(
                            novel_inputs, historical_anchor_sets.get("route_samples", route_anchor_points),
                            float(settings.ACTIVATION_TARGET_MASS),
                        )
                    initialized_gate = float(adapter.expert_responsibility(novel_inputs, expert_id).mean())

            adapter.set_newest_trainable(descriptor=False)
            expert_parameters = list(adapter.experts[expert_id].parameters())
            router_parameters = list(adapter.router.columns[expert_id].parameters())
            if (not expert_parameters or not router_parameters
                    or any(not parameter.requires_grad for parameter in expert_parameters + router_parameters)
                    or any(parameter.requires_grad for parameter in descriptor.parameters())):
                raise RuntimeError(
                    f"Block {block_idx} must train only its newest expert and independent router after RD fitting."
                )
            optimizer = optim.AdamW(
                [
                    {"params": expert_parameters,
                     "lr": float(_cfg_value(optim_cfg, "LR_INCREMENTAL_EXPERT", 3e-4))},
                    {"params": router_parameters,
                     "lr": float(_cfg_value(optim_cfg, "LR_INCREMENTAL_ROUTER", 3e-4))},
                ],
                weight_decay=weight_decay,
                betas=tuple(_cfg_value(optim_cfg, "BETAS", (0.9, 0.999))),
            )
            history = {
                "mode": "expand_sequential",
                "expert_id": int(expert_id),
                "expert_anchor_id": anchor_id,
                "descriptor_anchor_id": int(descriptor.anchor_expert_id),
                "max_best_z": float(decision.max_best_z),
                "triggered_sample_count": int(decision.triggered_sample_count),
                "rd_training_loss": float(rd_loss),
                "rd_training_samples": int(rd_fit_x.size(0)),
                "rd_reference_samples": int(rd_reference_x.size(0)),
                "rd_reference_weighting": (
                    "same_source_identity_reference_augmentation_1shot_fallback"
                    if one_shot_rd_classes
                    else "uniform_source_exclusive_class_balanced"
                ),
                "rd_reference_mean_z": rd_reference_mean_z,
                "rd_effective_reference_count": rd_effective_count,
                "rd_training_source_ids": sorted(int(value) for value in rd_fit_sources.tolist()),
                "rd_reference_source_ids": sorted(int(value) for value in rd_reference_sources.tolist()),
                "rd_fit_reference_source_overlap": int(rd_fit_reference_overlap),
                "rd_one_shot_fallback_classes": list(one_shot_rd_classes),
                "historical_anchor_source": str(
                    historical_anchor_sets.get("anchor_source", "stored_session_statistics")
                ),
                "historical_anchor_sample_count": int(
                    historical_anchor_sets.get("anchor_sample_count", 0)
                ),
                "rd_fit_source_count_by_class": {
                    int(class_id): int(rd_fit_y.eq(int(class_id)).sum().item())
                    for class_id in torch.unique(rd_fit_y, sorted=True).tolist()
                },
                "rd_reference_source_count_by_class": {
                    int(class_id): int(rd_reference_y.eq(int(class_id)).sum().item())
                    for class_id in torch.unique(rd_reference_y, sorted=True).tolist()
                },
                "loss": [],
                "ce_loss": [],
                "l2sp_loss": [],
                "feature_space_loss": [],
                "historical_ce_loss": [],
                "routing_preservation_loss": [],
                "layer_feature_preservation_loss": [],
                "classification_samples_per_epoch": [],
                "classification_samples_total": 0,
            }

            history["prototype_refresh_policy"] = (
                "rebuild_source_exclusive_support_bank_before_every_optimizer_update"
            )
            history["prototype_feature_mode"] = "deterministic_eval_with_query_gradients"
            history["prototype_refreshes_per_epoch"] = []
            history["prototype_encoder_steps_per_epoch"] = []
            optimizer_update_step = 0
            self.model.eval()
            for epoch in range(epochs):
                # Prototype-based classification requires a deterministic
                # feature function shared by support and query paths. eval()
                # disables expert dropout but does not disable autograd or
                # optimizer updates on the newest expert/router parameters.
                self.model.eval()
                totals = {
                    "ce": 0.0, "l2sp": 0.0, "feature": 0.0,
                    "routing": 0.0, "layer_feature": 0.0, "historical_ce": 0.0, "count": 0,
                }
                observed_train_classes = set()
                epoch_refreshes = 0
                epoch_encoder_steps = []
                for batch in train_loader:
                    images, labels = self.parse_batch(batch)
                    source_ids = self._batch_source_ids(batch, labels.numel(), labels.device)
                    if not torch.isin(
                        labels, torch.as_tensor(class_index, device=labels.device)
                    ).all():
                        raise ValueError("Training loader contains labels outside the current Session.")
                    observed_train_classes.update(int(value) for value in labels.unique().tolist())

                    # Recompute support features after every preceding optimizer
                    # update. The bank and this query therefore use the exact
                    # same parameter version; an epoch-level cache is stale as
                    # soon as its first optimizer step changes the new expert.
                    self.model.eval()
                    bank_options = {} if bilevel_context is None else {"bilevel_context": bilevel_context}
                    if relation_graph is not None:
                        bank_options["relation_graph"] = relation_graph
                    if session_bank is not None:
                        cache = self.model_without_dp.build_support_prototypes(support_batches, class_index)
                        bank = session_bank.refresh(cache)
                    else:
                        bank = self._build_incremental_bank(
                            support_batches, class_index, old_states, semantic_proto, **bank_options
                        )
                    bank["encoder_step"] = int(optimizer_update_step)
                    epoch_encoder_steps.append(int(optimizer_update_step))
                    epoch_refreshes += 1
                    self.model.eval()

                    optimizer.zero_grad(set_to_none=True)
                    logits, targets, visual_features = self._global_incremental_logits(
                        images, labels, source_ids, bank, scale,
                        expected_encoder_step=optimizer_update_step, return_features=True,
                    )
                    ce_loss = F.cross_entropy(logits, targets)
                    semantic_loss = ce_loss.new_zeros(())
                    if aligned_text is not None:
                        semantic_loss = F.cross_entropy(scale * (visual_features @ aligned_text.T), targets)
                    l2sp_loss = self._l2sp_anchor_loss(
                        adapter.experts[expert_id], l2sp_anchor
                    )
                    feature_loss = ce_loss.new_zeros(())
                    historical_ce_loss = ce_loss.new_zeros(())
                    routing_loss = ce_loss.new_zeros(())
                    layer_feature_loss = ce_loss.new_zeros(())
                    if routing_preservation_weight > 0:
                        routing_loss = adapter.route_preservation_loss(
                            route_anchor_points, historical_route_targets
                        )
                    if layer_feature_preservation_weight > 0:
                        layer_feature_loss = adapter.old_feature_preservation_loss(
                            historical_anchor_sets["route_mean"],
                            historical_anchor_sets["route_var"],
                            historical_anchor_sets["expert_mean"],
                            historical_anchor_sets["expert_var"],
                        )
                    if feature_preservation_weight > 0 or historical_ce_weight > 0:
                        anchor_count = int(old_prefix_tokens.size(0))
                        selected_count = min(int(anchor_batch_size), anchor_count)
                        selected = torch.randperm(
                            anchor_count, device=self.device
                        )[:selected_count]
                        # Keep the same deterministic feature mode used by
                        # support-bank construction and query classification.
                        if historical_ce_weight > 0:
                            current = self.model_without_dp.extract_img_feature_from_reference_prefix(
                                old_prefix_tokens.index_select(0,selected))
                            reference = old_final_features.index_select(0, selected)
                            anchor_y = old_anchor_labels.index_select(0, selected)
                            if session_bank is not None:
                                feature_loss, historical_ce_loss = session_bank.anchor_loss(
                                    current, reference, anchor_y, bank, scale)
                            else:
                                feature_loss, historical_ce_loss = global_anchor_objective(
                                    current, reference, anchor_y, bank["global_full"],
                                    bank["global_ids"], bank.get("base_metric"), scale)
                        else:
                            feature_loss = self._final_feature_anchor_loss(
                                old_prefix_tokens.index_select(0, selected),
                                old_final_features.index_select(0, selected),
                            )
                    if birth_records is not None:
                        layer_drift, route_drift = replay_birth_loss(
                            self.model_without_dp.clip_model.visual, birth_records,
                            block_order.index(block_idx), anchor_batch_size or 16, self.device,
                        )
                        layer_feature_loss = layer_feature_loss + layer_drift
                        routing_loss = routing_loss + route_drift
                    activation_loss = ce_loss.new_zeros(())
                    if novel_inputs is not None:
                        route_logits, _ = adapter.routing_outputs(novel_inputs)
                        activation_loss = new_expert_activation_loss(
                            route_logits, expert_id, float(settings.ACTIVATION_TARGET_MASS))
                    total_loss = (
                        ce_loss + semantic_weight * semantic_loss
                        + activation_weight * activation_loss
                        + l2sp_weight * l2sp_loss
                        + feature_preservation_weight * feature_loss
                        + historical_ce_weight * historical_ce_loss
                        + routing_preservation_weight * routing_loss
                        + layer_feature_preservation_weight * layer_feature_loss
                    )
                    if not bool(torch.isfinite(total_loss).item()):
                        raise FloatingPointError(
                            f"Block {block_idx} incremental expert objective is non-finite."
                        )
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        expert_parameters + router_parameters, 1.0
                    )
                    optimizer.step()
                    optimizer_update_step += 1
                    count = int(labels.numel())
                    totals["activation"] = totals.get("activation", 0.0) + float(activation_loss.item()) * count
                    totals["ce"] += float(ce_loss.item()) * count
                    totals["semantic"] = totals.get("semantic", 0.) + float(semantic_loss.item()) * count
                    totals["l2sp"] += float(l2sp_loss.item()) * count
                    totals["feature"] += float(feature_loss.item()) * count
                    totals["historical_ce"] += float(historical_ce_loss.item()) * count
                    totals["routing"] += float(routing_loss.item()) * count
                    totals["layer_feature"] += float(layer_feature_loss.item()) * count
                    totals["count"] += count
                    history["classification_samples_total"] += count
                if (totals["count"] == 0
                        or sorted(observed_train_classes) != expected_classes):
                    raise RuntimeError(
                        f"Block {block_idx} incremental loader is empty or misses Session classes."
                    )
                denominator = float(totals["count"])
                history["ce_loss"].append(totals["ce"] / denominator)
                history.setdefault("semantic_ce_loss", []).append(totals["semantic"] / denominator)
                history["l2sp_loss"].append(totals["l2sp"] / denominator)
                history["feature_space_loss"].append(totals["feature"] / denominator)
                history["historical_ce_loss"].append(totals["historical_ce"] / denominator)
                history["routing_preservation_loss"].append(totals["routing"] / denominator)
                history["layer_feature_preservation_loss"].append(totals["layer_feature"] / denominator)
                history.setdefault("activation_loss", []).append(totals["activation"] / denominator)
                history["loss"].append(
                    (totals["ce"] + semantic_weight * totals["semantic"]) / denominator + activation_weight * totals["activation"] / denominator
                    + l2sp_weight * totals["l2sp"] / denominator
                    + feature_preservation_weight * totals["feature"] / denominator
                    + historical_ce_weight * totals["historical_ce"] / denominator
                    + routing_preservation_weight * totals["routing"] / denominator
                    + layer_feature_preservation_weight * totals["layer_feature"] / denominator
                )
                history["classification_samples_per_epoch"].append(totals["count"])
                history["prototype_refreshes_per_epoch"].append(int(epoch_refreshes))
                history["prototype_encoder_steps_per_epoch"].append(epoch_encoder_steps)
                print(
                    f"=> [Sequential-Expert][B{block_idx}][{epoch + 1}/{epochs}] "
                    f"ce={history['ce_loss'][-1]:.5f} semantic_ce={history['semantic_ce_loss'][-1]:.5f} "
                    f"l2sp={history['l2sp_loss'][-1]:.6f} "
                    f"feature={history['feature_space_loss'][-1]:.6f} "
                    f"historical_ce={history['historical_ce_loss'][-1]:.6f} "
                    f"routing={history['routing_preservation_loss'][-1]:.6f} "
                    f"layer_feature={history['layer_feature_preservation_loss'][-1]:.6f} "
                    f"activation={history['activation_loss'][-1]:.6f} "
                    f"prototype_refreshes={epoch_refreshes}"
                )

            with torch.no_grad():
                history["l2sp_parameter_distance"] = float(torch.sqrt(
                    2.0 * self._l2sp_anchor_loss(adapter.experts[expert_id], l2sp_anchor)
                ).item())
            adapter.freeze_all()
            self._assert_moe_frozen(f"after sequential block {block_idx}")
            training[block_idx] = history
            hard_admission = bool(_cfg_value(self._visual_moe_cfg(), "FEATURE_SPACE_HARD_ADMISSION", True))
            if not all(torch.isfinite(param).all() for param in expert_parameters + router_parameters):
                raise FloatingPointError(f"Block {block_idx} incremental parameters are non-finite.")
            if hard_admission and bool(_cfg_value(self._pcdmoe(), "ROBUST_RD", False)):
                admission = self._admit_incremental_expert(
                    block_idx, adapter, old_states, entry_features=historical_entry_features,
                    competition=competition,
                )
                history["admission"] = admission
                decisions[-1]["admission"] = admission
                if not admission["accepted"]:
                    reused.append({
                        "block_idx": block_idx,
                        "mode": "reuse_after_rejected_expansion",
                        "expert_count": int(adapter.num_experts),
                    })
                    processed_blocks.append(block_idx)
                    continue
            if novel_inputs is not None:
                with torch.no_grad():
                    gates = adapter.expert_responsibility(novel_inputs, expert_id)
                target = float(settings.ACTIVATION_TARGET_MASS)
                history["triggered_class_activation"] = {
                    "classes": triggered_classes, "target": target,
                    "mean_before": initial_gate, "mean_initialized": initialized_gate,
                    "mean_after": float(gates.mean()),
                    "fraction_at_target": float((gates >= target).float().mean()),
                }
                print(f"=> [Activation][S{task_id}][B{block_idx}] "
                      f"{json.dumps(history['triggered_class_activation'])}", flush=True)
            if not hard_admission:
                print(f"=> [Expert-Active][B{block_idx}] expert={expert_id} frozen=True")
                old_samples = historical_anchor_sets.get("route_samples")
                if old_samples is not None:
                    with torch.no_grad():
                        new_mean = float(adapter.expert_responsibility(ref_x, expert_id).mean())
                        old_mean = float(adapter.expert_responsibility(old_samples, expert_id).mean())
                    history["new_expert_route_separation"] = {
                        "new_mean": new_mean, "old_mean": old_mean, "difference": new_mean - old_mean,
                        "support_count": int(ref_x.size(0)), "old_anchor_count": int(old_samples.size(0)),
                    }
                    print(f"=> [Route-Separation][S{task_id}][B{block_idx}] "
                          f"{json.dumps(history['new_expert_route_separation'])}", flush=True)
            ref_map = None
            expanded.append({
                "block_idx": block_idx,
                "expert_id": int(expert_id),
                "expert_anchor_id": anchor_id,
                "descriptor_anchor_id": int(descriptor.anchor_expert_id),
                "session_score": decision.session_score,
                "max_best_z": float(decision.max_best_z),
                "triggered_sample_count": int(decision.triggered_sample_count),
                "threshold": float(decision.threshold),
            })
            processed_blocks.append(block_idx)

        for _, adapter in self._moe_adapters():
            adapter.freeze_all()
        self._assert_moe_frozen("incremental Session completion")
        return {
            "trained": bool(expanded),
            "decisions": decisions,
            "expanded": expanded,
            "reused": reused,
            "training": training,
            "semantic_prototype": None if semantic_proto is None else semantic_proto.detach(),
            "encoder_version": 0,
        }

    def _build_and_refine_task_state(self, current_class_name, extract_loader, class_index,
                                     old_states, semantic_proto=None, session_id=0):
        """Store each new visual center and the feature anchors needed to replay it."""
        state = self.model_without_dp.build_task_statistics(
            current_class_name, extract_loader, class_index,
        )
        if semantic_proto is not None:
            state["description_proto"] = F.normalize(torch.as_tensor(semantic_proto, device=self.device).float(), dim=-1)
        if self._uses_semantic_relation_transfer():
            state["prototype_calibration"] = "semantic_relation_transfer"
        elif self._uses_bilevel_calibration():
            state["prototype_calibration"] = "bimc"
        else:
            self._apply_legacy_prototype_calibration(state, old_states, class_index, session_id)
        state["class_ids"] = torch.as_tensor(class_index, device=self.device, dtype=torch.long)
        state["class_index"] = state["class_ids"]
        state["encoder_version"] = 0
        state["creation_session"] = int(session_id)
        feature_map = self.model_without_dp.collect_blockwise_cls_features(extract_loader)
        state["anchor_by_block"] = self._collect_class_anchors(extract_loader, feature_map=feature_map)
        state["reference_cls_by_block"] = self._collect_reference_cls_cache(feature_map)
        state["final_feature_anchors"] = self._collect_final_feature_anchors(extract_loader, int(session_id))
        return state

    def _apply_legacy_prototype_calibration(self, state, old_states, class_index, session_id):
        semantic = state["description_proto"].to(self.device).float()
        visual_cfg = self._visual_moe_cfg()
        prior_weight = float(_cfg_value(visual_cfg, "NOVEL_DEPLOYMENT_PRIOR_WEIGHT", -1.0))
        if prior_weight != -1.0 and not 0.0 <= prior_weight <= 1.0:
            raise ValueError("NOVEL_DEPLOYMENT_PRIOR_WEIGHT must be -1 or in [0, 1].")
        options = {} if prior_weight == -1.0 else {"deployment_prior_weight": prior_weight}
        raw = state["image_proto"].to(self.device)
        visual, calibration = self._semantic_guided_visual_prototype_calibration(
            raw, semantic, state["support_count"], old_states, **options,
        )
        if options:
            state["deployment_prior_weight"] = prior_weight
        if old_states and not bool(_cfg_value(visual_cfg, "FEATURE_SPACE_HARD_ADMISSION", True)):
            with torch.no_grad():
                metric = old_states[0].get("base_metric")
                raw_unit, fused_unit = (metric_unit(z, metric) for z in (raw, visual))
                geometry = {
                    "class_ids": [int(cid) for cid in class_index],
                    "prior_weight": float(calibration["alpha"][0]),
                    "raw_cosine": (raw_unit @ raw_unit.T).cpu().tolist(),
                    "fused_cosine": (fused_unit @ fused_unit.T).cpu().tolist(),
                }
            print(f"=> [Prototype-Geometry][S{session_id}] {json.dumps(geometry)}", flush=True)
        state["image_proto"] = visual.detach()
        state["calibration_alpha"] = calibration["alpha"].detach().cpu()
        state["semantic_confidence"] = calibration["semantic_confidence"].detach().cpu()

    def _specialize_base_experts(self, state, train_loader, extract_loader, query_loader):
        """Select a Base expert continuation using independent training-source Query."""
        settings = self._pcdmoe()
        epochs = int(_cfg_value(settings, "BASE_SPECIALIZATION_EPOCHS", 0))
        if epochs == 0:
            return None
        from sklearn.cluster import KMeans
        groups = int(self._visual_moe_cfg().NUM_BASE_EXPERTS)
        semantics = F.normalize(state["description_proto"].detach().float(), dim=-1)
        cluster_ids = KMeans(n_clusters=groups, n_init=10, random_state=int(self.cfg.SEED)).fit_predict(
            semantics.cpu().numpy())
        class_groups = torch.as_tensor(cluster_ids, device=self.device, dtype=torch.long)
        adapters = list(self._moe_adapters())
        if epochs < 0 or groups > semantics.size(0) or query_loader is None:
            raise ValueError("Base specialization requires valid epochs, groups and independent Query.")
        group_weight = float(settings.BASE_GROUP_ROUTING_WEIGHT)
        lr = float(settings.BASE_SPECIALIZATION_LR)
        if not math.isfinite(group_weight) or group_weight < 0 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("Invalid Base specialization learning rate or group-routing weight.")

        amp = torch.device(self.device).type == "cuda" and self.cfg.TRAINER.BiMC.PREC == "amp"
        @torch.no_grad()
        def validation():
            self.model.eval()
            def features(loader, mirror):
                rows, labels = [], []
                for batch in loader:
                    images, y = self.parse_batch(batch)
                    with torch.autocast(device_type=torch.device(self.device).type, enabled=amp):
                        original = self.model_without_dp.extract_img_feature(images)
                        flipped = self.model_without_dp.extract_img_feature(images.flip(-1)) if mirror else None
                    feature = F.normalize(original.float(), dim=-1)
                    if flipped is not None:
                        feature = F.normalize(feature + F.normalize(flipped.float(), dim=-1), dim=-1)
                    rows.append(feature)
                    labels.append(self._targets_to_columns(y, state))
                return torch.cat(rows), torch.cat(labels)
            train_features, train_labels = features(extract_loader, True)
            query_features, query_labels = features(query_loader, False)
            _, score = select_base_bank(train_features, train_labels, query_features, query_labels,
                                        state["text_features"].float(), semantics)
            return score

        best_score = validation()
        best = {block: copy.deepcopy(adapter.state_dict()) for block, adapter in adapters}
        best_epoch = 0
        trace = []
        for _, adapter in adapters:
            adapter.freeze_all()
            adapter.experts.requires_grad_(True)
            adapter.router.requires_grad_(True)
        parameters = [p for _, adapter in adapters for p in adapter.parameters() if p.requires_grad]
        optimizer = optim.AdamW(parameters, lr=lr, weight_decay=float(self.cfg.TRAINER.BiMC.OPTIM.WEIGHT_DECAY))
        scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=128.0)
        for epoch in range(epochs):
            self.model.train()
            totals = {"ce": 0., "routing": 0., "count": 0}
            for batch in train_loader:
                images, labels = self.parse_batch(batch)
                targets = self._targets_to_columns(labels, state)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=torch.device(self.device).type, enabled=amp):
                    logits, _, auxiliary = self.model_without_dp.forward_train(images, state)
                    ce = F.cross_entropy(logits.float(), targets)
                    routing = torch.stack([F.cross_entropy(aux["logits"].float(), class_groups[targets])
                                           for aux in auxiliary]).mean()
                    loss = ce + group_weight * routing
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite Base specialization objective.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=not amp)
                scaler.step(optimizer)
                scaler.update()
                totals["ce"] += float(ce.detach()) * len(labels)
                totals["routing"] += float(routing.detach()) * len(labels)
                totals["count"] += len(labels)
            score = validation()
            trace.append({"epoch": epoch + 1, "query_accuracy": score,
                          "ce": totals["ce"] / totals["count"],
                          "group_routing": totals["routing"] / totals["count"]})
            if score > best_score + 1e-12:
                best_score, best_epoch = score, epoch + 1
                best = {block: copy.deepcopy(adapter.state_dict()) for block, adapter in adapters}
            print(f"=> [Base-Specialization][{epoch+1}/{epochs}] Query={100*score:.2f}% "
                  f"best={100*best_score:.2f}% best_epoch={best_epoch}", flush=True)
        for block, adapter in adapters:
            adapter.load_state_dict(best[block], strict=True)
            adapter.freeze_all()
        self._train_base_descriptors(train_loader, extract_loader)
        return {"selected_epoch": best_epoch, "query_accuracy": best_score,
                "class_ids": state["class_ids"].detach().cpu(),
                "class_groups": class_groups.detach().cpu(), "history": trace}

    def _report_performance_acceptance(self, session_id, accuracy):
        if accuracy.get("relation_diagnostics", {}).get("deployed") in ("v13", "v14"):
            # The historical CUB threshold of 76.34 is superseded by the full-curve gates.
            return
        settings = _cfg_value(self.cfg.TRAINER.BiMC, "PERFORMANCE_ACCEPTANCE", None)
        if not bool(_cfg_value(settings, "ENABLE", False)):
            return
        thresholds = [float(v) for v in settings.SESSION_BASELINE]
        value = float(accuracy["mean_acc"])
        pd = float(accuracy["performance_drop"])
        if (not 0 <= session_id < len(thresholds) or not all(math.isfinite(v) for v in thresholds)
                or not math.isfinite(value) or not math.isfinite(pd)):
            raise RuntimeError("Performance acceptance requires finite metrics and aligned Session baselines.")
        final_session = session_id == len(thresholds) - 1
        check_pd = final_session and bool(_cfg_value(settings, "CHECK_FINAL_PD", True))
        max_pd = float(settings.MAX_FINAL_PD) if check_pd else None
        aa = float(accuracy["average_accuracy"])
        min_aa = float(_cfg_value(settings, "MIN_FINAL_AA", 0.0))
        baseline = thresholds[session_id]
        failed_targets = []
        inclusive = bool(_cfg_value(settings, "ALLOW_EQUAL", False))
        rules = [f"Current{'>=' if inclusive else '>'}{baseline:.3f}%"]
        if value < baseline or (not inclusive and value == baseline):
            failed_targets.append("Current")
        if max_pd is not None:
            rules.append(f"PD{'<=' if inclusive else '<'}{max_pd:.3f}")
            if round(pd, 8) > max_pd or (not inclusive and pd >= max_pd):
                failed_targets.append("PD")
        if final_session and min_aa > 0:
            rules.append(f"AA>={min_aa:.3f}")
            if aa < min_aa:
                failed_targets.append("AA")

        task_baseline = _cfg_value(settings, "TASK_BASELINE", [])
        task_delta = []
        if task_baseline:
            reference = task_baseline[session_id]
            if len(reference) != len(accuracy["task_acc"]):
                raise ValueError("Task baseline must have one entry per seen task.")
            task_delta = [round(float(actual) - target, 2)
                          for actual, target in zip(accuracy["task_acc"], reference)]
            print(f"=> [Task-Delta][S{session_id}] pp={task_delta}", flush=True)
        status = "MISS" if failed_targets else "PASS"
        print(f"=> [Performance-{status}] Session={session_id} Current={value:.3f}% PD={pd:.3f} "
              f"AA={aa:.3f} targets=({', '.join(rules)}) "
              f"missed={','.join(failed_targets) or 'none'}", flush=True)
        return {
            "passed": not failed_targets,
            "failed_targets": failed_targets,
            "session_baseline": baseline,
            "current_delta_pp": round(value - baseline, 2),
            "task_delta_pp": task_delta,
            "max_final_pd": max_pd,
            "min_final_aa": min_aa if final_session and min_aa > 0 else None,
        }

    def _record_accuracy(self, task_id, acc):
        initial_accuracy = float(self.acc_list[0]) if self.acc_list else float(acc["mean_acc"])
        acc["performance_drop"] = initial_accuracy - float(acc["mean_acc"])
        self.acc_list.append(round(float(acc["mean_acc"]), 3))
        acc["task_acc"] = [float(value) for value in acc["task_acc"]]
        acc["average_accuracy"] = float(np.mean(self.acc_list))
        acceptance = self._report_performance_acceptance(task_id, acc)
        if acceptance is not None:
            acc["performance_acceptance"] = acceptance
            baseline = self.cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.SESSION_BASELINE
            if len(self.acc_list) == len(baseline):
                # Report strict improvements separately from inclusive acceptance.
                gaps = np.asarray(self.acc_list) - np.asarray(baseline)
                print(f"=> [Baseline-Comparison] higher={int((gaps > 0).sum())} "
                      f"equal={int((gaps == 0).sum())} lower={int((gaps < 0).sum())} "
                      f"final_delta_pp={gaps[-1]:+.3f} aa_delta_pp={gaps.mean():+.3f} "
                      f"pd_delta_pp={gaps[0] - gaps[-1]:+.3f}", flush=True)
        print(f"=> Session [{task_id}], AA={acc['average_accuracy']:.3f}, "
              f"Current={acc['mean_acc']:.3f}, Base={acc['base_avg_acc']:.2f}, "
              f"Novel={acc['inc_avg_acc']:.2f}, H={acc['harmonic_acc']:.2f}, "
              f"PD={acc['performance_drop']:.3f}")
        print(f"=> [Task-wise][Session {task_id}] {acc['task_acc']}")
        self.task_acc_list.append(acc["task_acc"])

    def _end_task(self):
        configured_end = int(_cfg_value(self.cfg.TRAINER.BiMC, "END_SESSION", -1))
        return self.data_manager.num_tasks - 1 if configured_end < 0 else min(
            configured_end, self.data_manager.num_tasks - 1)

    def _score_restored_session(self):
        self.model.eval()
        bank = self._deployment_classifier(self._resume_state_dict_list)
        return self.inference_task_bilevel(self._resume_completed_session, bank)

    @staticmethod
    def _report_paired_curves(tag, diagnostics):
        """Print complete diagnostics only. Never use evaluation labels to choose a readout."""
        if not diagnostics:
            return
        for label in ("v5", "v6", "before_direction", "v7", "conditional", "v8", "v9", "v10", "v11", "v12", "v13", "v14"):
            key = f"{label}_acc"
            if all(key in row for row in diagnostics):
                curve = [row[key] for row in diagnostics]
                print(f"=> [{tag}][{label}] accuracy={curve} AA={np.mean(curve):.3f} "
                      f"PD={curve[0]-curve[-1]:.3f}")

        # A lower PD may simply reflect a lower initial accuracy. Separate
        # the change on Base examples from the mass of the new classes.
        last = diagnostics[-1]
        if "task_sizes" not in last or len(last["task_sizes"]) < 2:
            return
        sizes = np.asarray(last["task_sizes"])
        if not sizes[1:].sum():
            return
        for label, key in (("v7", "v7_task_acc"), ("v8", "v8_task_acc"),
                           ("v9", "v9_task_acc"), ("v10", "final_task_acc"), ("v11", "v11_task_acc"),
                           ("v12", "v12_task_acc"), ("v13", "final_task_acc"), ("v14", "final_task_acc")):
            # Legacy diagnostics only stored per-task scores for the deployed rule.
            if key not in last and last.get("deployed", "v8") == label:
                key = "final_task_acc"
            if key not in last or not all(f"{label}_acc" in row for row in diagnostics):
                continue
            base = last[key][0]
            novel = np.average(last[key][1:], weights=sizes[1:])
            base_drop = diagnostics[0][f"{label}_acc"] - base
            gap = (base - novel) * sizes[1:].sum() / sizes.sum()
            print(f"=> [{tag}-PD][{label}] final_base={base:.2f} final_incremental_micro={novel:.2f} "
                  f"base_drop_pp={base_drop:.3f} weighted_gap_pp={gap:.3f}")

    def replay_v5(self, directory, scoring_cfg):
        return self.replay_checkpoints(directory, scoring_cfg, source_version=5)

    def replay_checkpoints(self, directory, scoring_cfg, *, source_version):
        """Restore frozen encoders. Recompute the curve without updating source checkpoints."""
        if self._resume_completed_session != 0 or self._checkpoint_enabled():
            raise ValueError("Read-only replay must start from session_00.pth.")
        if source_version not in (5, 7, 9, 11):
            raise ValueError("Replay requires v5, unified v7, v9 or v11 checkpoints.")
        sources = [directory / f"session_{i:02d}.pth" for i in range(1, self._end_task() + 1)]
        for path in sources:
            if not path.is_file():
                raise FileNotFoundError(f"Missing v{source_version} Session checkpoint: {path}")

        original = self.cfg
        self._legacy_comparison = source_version != 11
        manifest = self._support_manifest_hash()
        saved, reference, scores, tasks = [], [], [], []
        centers, deployments, diagnostics = [], [], []
        for session, path in enumerate([None] + sources):
            if path is not None:
                self.cfg = original.clone()
                self.cfg.defrost()
                self.cfg.TRAINER.BiMC.CHECKPOINT.RESUME = str(path)
                self.cfg.freeze()
                self._load_resume_checkpoint_if_requested()
            if (self._resume_completed_session != session or self._support_manifest_hash() != manifest
                    or self.acc_list[:-1] != saved or any(
                        not torch.equal(previous, state["image_proto"])
                        for previous, state in zip(centers, self._resume_state_dict_list))):
                raise ValueError(f"Inconsistent session, Support or checkpoint history at {path}.")
            centers.append(self._resume_state_dict_list[-1]["image_proto"])
            saved.append(self.acc_list[-1])
            self.cfg = scoring_cfg
            self._reading_v9 = False
            self._reading_v11 = False
            try:
                if self._readout() != "legacy":
                    self._validate_semantic_relation_config()
                    for history, cached in zip(self._resume_state_dict_list, deployments):
                        if source_version == 11:
                            source = history["deployment"]
                            initial = cached.get("initial_centers", cached["score_centers"])
                            if (not torch.equal(source["image_proto"], cached["image_proto"])
                                    or not torch.equal(source["score_centers"], initial)
                                    or ("estimated_proto" in cached and not torch.equal(
                                        source["estimated_proto"], cached["estimated_proto"]))):
                                raise ValueError(f"v11 historical rows changed at {path}.")
                        if source_version in (7, 9) and any(
                                not torch.equal(history["deployment"][key], cached[key])
                                for key in (("image_proto", "score_centers") if source_version == 9
                                            else ("image_proto",))):
                            raise ValueError(f"Deployment history changed at {path}.")
                        history["deployment"] = cached
                    if source_version == 7 or (source_version in (9, 11) and session > 0):
                        current = self._resume_state_dict_list[-1].get("deployment")
                        if current is None:
                            raise ValueError("Missing multiscale deployment in replay.")
                        self.model.eval()
                        self._fit_deployment(self._resume_state_dict_list, saved=current)
                acc = self._score_restored_session()
                if self._readout() != "legacy":
                    deployments.append(self._resume_state_dict_list[-1]["deployment"])
                diagnostics.append(acc["relation_diagnostics"])
            finally:
                self.cfg = original
                self._reading_v9 = source_version == 9
                self._reading_v11 = source_version == 11
            reference.append(acc["relation_diagnostics"][f"v{source_version}_acc"])
            print(f"=> [Frozen-v{source_version}][S{session}] support_manifest={manifest} "
                  f"saved={saved[-1]:.2f} reproduced={reference[-1]:.2f} final={acc['mean_acc']:.2f}")
            self.acc_list, self.task_acc_list = scores, tasks
            self._record_accuracy(session, acc)
        if saved != reference:
            if source_version == 11:
                raise ValueError(f"Frozen v11 replay mismatch. Saved {saved}, reproduced {reference}.")
            print(f"=> [Replay] Recomputed v{source_version} differs from the saved scores {saved}. "
                  "Check the input dataset, preprocessing and precision.")
        self._report_paired_curves("Replay", diagnostics)
        if source_version == 11:
            report_fscil_goals(scoring_cfg.DATASET.NAME, scores, tasks[-1][0],
                               version=int(diagnostics[-1]["deployed"][1:]))
        return scores

    def _refresh_base_templates(self):
        """Refit only the initialization on isolated Base rows after S0 migration."""
        state = self._resume_state_dict_list[0]
        if not self._pcdmoe().META_EPISODES:
            return
        split = self.base_semantic_validation_split
        loaders = [self.data_manager.get_base_source_dataloader(split[key])
                   for key in ("base_train_source_ids", "support_source_ids", "query_source_ids")]
        # A shallow copy keeps all changes to the provisional bank local.
        temporary = dict(state)
        self.model.eval()
        original = self.model_without_dp.base_enhanced_visual_prototype
        try:
            self._refine_base_bank(temporary, loaders[0], None, None)
            with torch.enable_grad():
                self._base_pcdmoe_templates(temporary, loaders[1], loaders[2])
        finally:
            self.model_without_dp.base_enhanced_visual_prototype = original
        state["pcdmoe_expert_templates"] = temporary["pcdmoe_expert_templates"]
        print("=> [Base-Templates] Replaced legacy initialization using fixed Base classes.")

    def run(self):
        if getattr(self, "_rescore_base", False):
            # Evaluation can consume loader seeds. Preserve the saved training stream.
            source_acc = self.acc_list[0]
            rng = self._rng_state()
            modes = [(m, m.training) for m in self.model.modules()]
            try:
                if getattr(self, "_refresh_templates", False):
                    self._refresh_base_templates()
                    self._refresh_templates = False
                acc = self._score_restored_session()
            finally:
                self._restore_rng_state(rng)
                for module, mode in modes:
                    module.training = mode
            if self._conditional_nodes():
                print(f"=> [Base-Check] saved={source_acc:.2f} rescored={acc['mean_acc']:.2f} "
                      f"delta_pp={acc['mean_acc']-source_acc:+.2f}")
            self.acc_list, self.task_acc_list = [], []
            self._record_accuracy(0, acc)
            if self.session_diagnostics:
                self.session_diagnostics[0]["classifier"] = self._cpu_copy(acc)
            self._rescore_base = False
            self.save_checkpoint(0, self._resume_state_dict_list)
        end_task = self._end_task()
        print(f"Start unified FSCIL training/evaluation on sessions [0, {end_task}]")
        state_dict_list = list(self._resume_state_dict_list)
        start_task = self._resume_completed_session + 1
        use_moe = bool(getattr(self.cfg.TRAINER.BiMC, "VISUAL_MOE", None)
                       and self._visual_moe_cfg().ENABLE)
        if start_task > end_task:
            print("=> Resume checkpoint already contains all configured FSCIL sessions.")
            return

        for task_id in range(start_task, end_task + 1):
            session_start = stage_start = time.perf_counter()
            stage_seconds = {}

            def finish_stage(name):
                nonlocal stage_start
                if torch.cuda.is_available() and torch.device(self.device).type == "cuda":
                    torch.cuda.synchronize(self.device)
                now = time.perf_counter()
                stage_seconds[name] = now - stage_start
                stage_start = now

            self.model.eval()
            adaptation, plan_summary = None, None
            class_index = self.data_manager.class_index_in_task[task_id]
            class_names = np.array(self.data_manager.class_names)[class_index].tolist()
            semantic_support_loader = semantic_query_loader = None
            base_specialization = None
            base_adapter_initialization = None
            rd_train_loader = None
            if task_id == 0 and use_moe:
                split = self.base_semantic_validation_split
                if not isinstance(split, dict):
                    raise RuntimeError("Base semantic-validation split is unavailable.")
                train_loader = self.data_manager.get_base_training_dataloader(split["base_train_source_ids"])
                extract_loader = self.data_manager.get_base_source_dataloader(split["base_train_source_ids"])
                semantic_support_loader = self.data_manager.get_base_source_dataloader(split["support_source_ids"])
                semantic_query_loader = self.data_manager.get_base_source_dataloader(split["query_source_ids"])
                if bool(_cfg_value(self._pcdmoe(), "BASE_FINAL_REFIT_FULL_SUPPORT", False)):
                    if self._class_heldout_recipe() is None or int(_cfg_value(
                            self._pcdmoe(), "BASE_SPECIALIZATION_EPOCHS", 0)) != 0:
                        raise ValueError("Full Base refit requires frozen class-heldout calibration and no Query-based specialization.")
                    rd_train_loader = train_loader
                    all_base_sources = (split["base_train_source_ids"] + split["support_source_ids"]
                                        + split["query_source_ids"])
                    train_loader = self.data_manager.get_base_training_dataloader(all_base_sources)
                    print(f"=> [Base-Final-Refit] optimizer_sources={len(all_base_sources)} "
                          f"rd_fit_pool={len(split['base_train_source_ids'])} calibration=frozen_class_heldout",flush=True)
            else:
                extract_loader = self.data_manager.get_dataloader(
                    task_id, source="train", mode="test", accumulate_past=False)
                train_loader = self.data_manager.get_dataloader(
                    task_id, source="train", mode="train", accumulate_past=False)
            old_states = list(state_dict_list)
            print(f"\n=> [Session {task_id}] support_manifest={self._support_manifest_hash()}")
            if use_moe:
                self._log_expert_topology(f"session{task_id}-before")

            session_snapshot = self._snapshot_session_transaction(state_dict_list)
            try:
                finish_stage("setup")
                if task_id == 0 and getattr(self, "_base_for_refit", None) is not None:
                    state = dict(self._base_for_refit)
                    if self._pcdmoe().ROBUST_RD:
                        state["rd_threshold_validation"] = self._base_pcdmoe_thresholds(
                            semantic_support_loader, None, None)
                    if self._joint_readout():
                        state.pop("pcdmoe_expert_templates", None)
                    self._refine_base_bank(state, extract_loader, semantic_support_loader, semantic_query_loader,
                                           fit_templates=self._joint_readout())
                    self._capture_base_reference_accuracy_anchor(state)
                    finish_stage("base_refit")
                elif task_id == 0:
                    state = self.model_without_dp.build_task_statistics(
                        class_names, extract_loader, class_index,
                        )
                    state["class_ids"] = torch.as_tensor(class_index, device=self.device, dtype=torch.long)
                    state["class_index"] = state["class_ids"]
                    if use_moe:
                        base_init = _cfg_value(self._checkpoint_cfg(), "BASE_INIT", "")
                        adapter_init = _cfg_value(self._checkpoint_cfg(), "BASE_ADAPTER_INIT", "")
                        adapter_refit = bool(_cfg_value(self._checkpoint_cfg(), "BASE_ADAPTER_REFIT", False))
                        if adapter_init and base_init:
                            raise ValueError("Choose either a paired Base checkpoint or audited adapter initialization.")
                        if adapter_refit and (not adapter_init or self._class_heldout_recipe() is None
                                              or not bool(_cfg_value(self._pcdmoe(), "BASE_TRANSFER_ENABLE", False))):
                            raise ValueError("Audited Base adapter refit requires a fixed calibration recipe and Base transfer training.")
                        if adapter_init:
                            base_adapter_initialization = self._initialize_base_adapters(adapter_init)
                            if adapter_refit:
                                if any(a.num_experts != a.base_expert_count for _,a in self._moe_adapters()):
                                    raise ValueError("Base adapter refit cannot reopen incremental experts.")
                                self.model_without_dp._apply_freeze_policy()
                                self.train_base_task(state,train_loader,extract_loader,rd_train_loader)
                                base_adapter_initialization["refit_epochs"] = int(self.cfg.TRAINER.BiMC.OPTIM.BASE_EPOCHS)
                            else:
                                self._train_base_descriptors(
                                    rd_train_loader if rd_train_loader is not None else train_loader, extract_loader)
                        elif base_init:
                            base_adapter_initialization = self._reuse_matched_base(base_init)
                        else:
                            if rd_train_loader is None:
                                self.train_base_task(state, train_loader, extract_loader)
                            else:
                                self.train_base_task(state, train_loader, extract_loader, rd_train_loader)
                        base_specialization = self._specialize_base_experts(
                            state, train_loader, extract_loader, semantic_query_loader)
                        finish_stage("base_and_rd")
                        self.model.eval()
                        # Relation fitting below re-encodes all Base centers. The
                        # frozen CLIP reference and text prototypes are still valid.
                        if not self._uses_semantic_relation_transfer():
                            state = self.model_without_dp.build_task_statistics(
                                class_names, extract_loader, class_index)
                            state["class_ids"] = torch.as_tensor(class_index, device=self.device, dtype=torch.long)
                            state["class_index"] = state["class_ids"]
                        if self._uses_semantic_relation_transfer():
                            self._refine_base_bank(state, extract_loader, semantic_support_loader, semantic_query_loader,
                                                   fit_templates=True)
                        else:
                            self._refine_base_bank(state, extract_loader, semantic_support_loader, semantic_query_loader)
                        state["base_specialization_validation"] = base_specialization
                        state["base_adapter_initialization"] = base_adapter_initialization
                        if self._uses_semantic_relation_transfer():
                            alpha, alpha_diagnostics = 0.0, {"method": "semantic_relation_transfer"}
                        elif self._uses_bilevel_calibration():
                            alpha, alpha_diagnostics = 0.0, {"method": "bimc_fixed_weights"}
                        else:
                            alpha, alpha_diagnostics = self._calibrate_semantic_alpha(
                                state, semantic_support_loader, semantic_query_loader
                            )
                        state["semantic_calibration_alpha"] = float(alpha)
                        state["semantic_calibration_validation"] = self._cpu_copy(alpha_diagnostics)
                        state["rd_threshold_validation"] = self._base_pcdmoe_thresholds(
                            semantic_support_loader, semantic_query_loader, extract_loader)
                        if self._uses_semantic_relation_transfer():
                            finish_stage("prototype_and_meta")
                        else:
                            finish_stage("prototype_and_calibration")
                            self._base_pcdmoe_templates(state, semantic_support_loader, semantic_query_loader)
                            finish_stage("fomaml")
                    state["encoder_version"] = 0
                    state["creation_session"] = 0
                    state["anchor_by_block"] = self._collect_class_anchors(extract_loader)
                    if use_moe:
                        state["reference_cls_by_block"] = self._cpu_copy(self.base_reference_cls_features)
                        self._capture_base_reference_accuracy_anchor(state)
                        state["final_feature_anchors"] = self._collect_final_feature_anchors(extract_loader, 0)
                    finish_stage("base_anchors")
                else:
                    if use_moe:
                        self._routing_diagnostics(extract_loader, f"session{task_id}-before",
                                                  current_task=task_id)
                        adaptation = self.train_incremental_task(
                            task_id, train_loader, extract_loader, class_index,
                            class_names, old_states)
                        plan_summary = self._cpu_copy(adaptation["decisions"])
                    self.model.eval()
                    state = adaptation.pop("task_state")
                    finish_stage("adaptation_and_prototypes")

                state_dict_list.append(state)
                feature_space_diagnostics = self._base_reference_feature_diagnostics(state_dict_list[0])
                feature_space_diagnostics["historical_anchors"] = self._historical_feature_anchor_diagnostics(
                    state_dict_list
                )
                # Task offsets are deliberately absent from prediction. Keep a
                # zero-valued compatibility field for old checkpoint readers.
                if self._uses_semantic_relation_transfer():
                    merged = self._deployment_classifier(state_dict_list)
                elif self._uses_bilevel_calibration():
                    merged = self._bilevel_classifier(state_dict_list)
                else:
                    merged = self.merge_dicts(state_dict_list)
                final_routing = {}
                if use_moe:
                    final_routing = self._routing_diagnostics(
                        extract_loader, f"session{task_id}-final", current_task=task_id)
                    self._log_expert_topology(f"session{task_id}-final")
                finish_stage("classifier_and_diagnostics")
                acc = self.inference_task_bilevel(task_id, merged)
                finish_stage("evaluation")
                self._record_accuracy(task_id, acc)
                self.session_diagnostics.append({
                    "session": int(task_id),
                    "support_manifest_hash": self._support_manifest_hash(),
                    "expansion": self._cpu_copy(plan_summary),
                    "adaptation": self._cpu_copy(adaptation),
                    "routing": self._cpu_copy(final_routing),
                    "expert_counts": {int(b): int(a.num_experts) for b, a in self._moe_adapters()},
                    "classifier": self._cpu_copy(acc),
                    "feature_space": self._cpu_copy(feature_space_diagnostics),
                    "feature_memory": self._feature_memory_summary(state_dict_list),
                    "evaluation_seconds": stage_seconds["evaluation"],
                    "stage_seconds": dict(stage_seconds),
                })
                self.save_checkpoint(task_id, state_dict_list)
                finish_stage("report_and_checkpoint")
                timing = " ".join(f"{name}={seconds:.3f}s" for name, seconds in stage_seconds.items())
                print(f"=> [Timing][S{task_id}] {timing} total={stage_start - session_start:.3f}s", flush=True)
            except Exception:
                self._restore_session_transaction(session_snapshot, state_dict_list)
                raise

        diagnostics = [row.get("classifier", {}).get("relation_diagnostics", {})
                       for row in self.session_diagnostics]
        if len(diagnostics) == len(self.acc_list):
            self._report_paired_curves("Paired", diagnostics)
        if diagnostics and diagnostics[-1].get("deployed") in ("v13", "v14"):
            report_fscil_goals(self.cfg.DATASET.NAME, self.acc_list, self.task_acc_list[-1][0],
                               version=self._joint_version())
        print(f"\nFinal session accuracy: {self.acc_list}")
        print("Session-wise class accuracy:")
        for index, values in enumerate(self.task_acc_list):
            print(f"session {index:2d}: {values}")

    @torch.no_grad()
    def inference_task_bilevel(self, task_id, state_dict):
        """One current encoder, one feature space, one global calibrated prototype bank."""
        metric = state_dict.get("base_metric")
        prototypes = metric_unit(state_dict["image_proto"].to(self.device), metric)
        reference = state_dict.get("reference")
        readout_direction = state_dict.get("base_direction") if reference is not None else None
        v7_centers = state_dict.get("diagnostic_v7_centers")
        conditional = prototypes if v7_centers is not None else None
        score_centers = state_dict.get("score_centers")
        competition = state_dict.get("competition_metric")
        conditional_scores, final_scores, anchored_scores, metric_scores_v10 = [], [], [], []
        if conditional is not None:
            if readout_direction is None:
                raise ValueError("Conditional prototypes require the unified multiscale bank.")
            axis = math.sqrt(state_dict["axis_strength"]) * readout_direction.to(prototypes)
            final_bank = deployment_unit(conditional, axis)
            prototypes = metric_unit(v7_centers.to(self.device), metric)
        readout_scores, initial_scores, joint_scores = [], [], []
        if readout_direction is not None:
            readout_direction = readout_direction.to(prototypes)
            readout_bank = deployment_unit(prototypes, readout_direction)
        ref_metric, ref_bank = metric, prototypes
        if reference is not None:
            if not torch.equal(reference["class_ids"], state_dict["class_ids"]):
                raise ValueError("Reference and deployed class IDs differ.")
            ref_metric = reference["base_metric"]
            ref_bank = metric_unit(reference["image_proto"].to(self.device), ref_metric)
        direction = (reference if reference is not None else state_dict).get("base_direction")
        if direction is not None:
            direction = direction.to(ref_bank)
            ref_deployed = deployment_unit(ref_bank, direction)
        use_v6 = reference is None and state_dict.get("deploy_v6", direction is not None)
        reference_scores, direction_scores = [], []
        class_ids = torch.as_tensor(state_dict["class_ids"], device=self.device, dtype=torch.long)
        test_loader = self.data_manager.get_dataloader(task_id, source="test", mode="test")
        all_logits, all_targets = [], []
        raw_centers = state_dict.get("diagnostic_raw_centers")
        raw_scores = []
        metric_scores = []
        graph_scores = []
        graph_centers = state_dict.get("diagnostic_graph_centers")
        if graph_centers is not None:
            graph_centers = metric_unit(graph_centers, metric)
        raw_metric_centers = metric_unit(raw_centers, metric) if raw_centers is not None else None
        amp = torch.device(self.device).type == "cuda" and self.cfg.TRAINER.BiMC.PREC == "amp"
        for batch in tqdm(test_loader, desc=f"Global Prototype Eval {task_id}"):
            images, labels = self.parse_batch(batch)
            # Run only visual encoding in mixed precision; normalize and
            # score in float32 as before.
            with torch.autocast(device_type=torch.device(self.device).type, enabled=amp):
                if "joint_centers" in state_dict:
                    visual, original, frozen = self._paired_readout(images)
                elif reference is not None:
                    visual, original = self.model_without_dp.visual_readout(images)
                else:
                    visual = self.model_without_dp.extract_img_feature(images)
                    if state_dict.get("prototype_views", 1) == 2:
                        mirror = self.model_without_dp.extract_img_feature(images.flip(-1))
                        visual = F.normalize(visual.float(), dim=-1) + F.normalize(mirror.float(), dim=-1)
            features = metric_unit(visual, metric)
            all_logits.append(100.0 * features @ prototypes.T)
            if conditional is not None:
                conditional_scores.append(100.0 * features @ conditional.T)
                final_scores.append(100.0 * deployment_unit(features, axis) @ final_bank.T)
            if readout_direction is not None:
                shared_features = deployment_unit(features, readout_direction)
                readout_scores.append(100.0 * shared_features @ readout_bank.T)
                if score_centers is not None:
                    anchored_scores.append(100.0 * shared_features @ score_centers.T)
                    if "joint_centers" in state_dict:
                        query = joint_visual_features(shared_features, frozen, state_dict["joint_metric"])
                        joint_scores.append(100.0 * query @ state_dict["joint_centers"].T)
                    if "initial_centers" in state_dict:
                        initial_scores.append(100.0 * shared_features @ state_dict["initial_centers"].T)
                    if competition is not None:
                        query = competition_unit(shared_features, *competition)
                        metric_scores_v10.append(100.0 * query @ state_dict["competition_centers"].T)
            projected = features
            if reference is not None:
                projected = metric_unit(original, ref_metric)
                reference_scores.append(100.0 * projected @ ref_bank.T)
            if direction is not None:
                direction_scores.append(100.0 * deployment_unit(projected, direction) @ ref_deployed.T)
            if raw_centers is not None:
                raw_scores.append(100.0 * metric_unit(visual, None) @ raw_centers.T)
                metric_scores.append(100.0 * features @ raw_metric_centers.T)
                if graph_centers is not None:
                    graph_scores.append(100.0 * features @ graph_centers.T)
            all_targets.append(labels)
        if getattr(self, "_reference", None) is not None:
            self._reference.encoder.cpu()  # Leave GPU capacity for incremental expert training.
        shot_logits = torch.cat(all_logits)
        v5_logits = torch.cat(reference_scores) if reference_scores else shot_logits
        v6_logits = torch.cat(direction_scores) if direction_scores else v5_logits
        logits = v6_logits if use_v6 else shot_logits
        if readout_scores:
            v7_logits = torch.cat(readout_scores)
            v8_logits = torch.cat(final_scores) if conditional is not None else v7_logits
            v9_logits = torch.cat(anchored_scores) if anchored_scores else v8_logits
            logits = torch.cat(metric_scores_v10) if metric_scores_v10 else v9_logits
        if joint_scores:
            logits = torch.cat(joint_scores)
        targets = torch.cat(all_targets, dim=0)
        result = self.evaluator.calc_accuracy(logits, targets, task_id, class_ids=class_ids)
        if raw_centers is not None:
            # Compare on the exact same held-out images. These diagnostics
            # never affect checkpoint selection, training or prediction.
            raw = self.evaluator.calc_accuracy(torch.cat(raw_scores), targets, task_id, class_ids=class_ids)
            whitened = self.evaluator.calc_accuracy(torch.cat(metric_scores), targets, task_id, class_ids=class_ids)
            graph = (self.evaluator.calc_accuracy(torch.cat(graph_scores), targets, task_id, class_ids=class_ids)
                     if graph_scores else None)
            shot = (self.evaluator.calc_accuracy(shot_logits, targets, task_id, class_ids=class_ids)
                    if use_v6 or readout_scores else result)
            if graph is None:  # No shot correction in Session 0.
                graph = shot
            comparison = {
                "raw_acc": float(raw["mean_acc"]), "graph_acc": float(graph["mean_acc"]),
                "final_acc": float(result["mean_acc"]),
                "graph_task_acc": [float(v) for v in graph["task_acc"]],
                "final_task_acc": [float(v) for v in result["task_acc"]],
                "shot_delta_pp": round(float(shot["mean_acc"] - graph["mean_acc"]), 2),
                "metric_acc": float(whitened["mean_acc"]),
                "graph_delta_pp": round(float(graph["mean_acc"] - whitened["mean_acc"]), 2),
                "delta_pp": round(float(result["mean_acc"] - raw["mean_acc"]), 2),
                "raw_task_acc": [float(value) for value in raw["task_acc"]],
                "metric_task_acc": [float(value) for value in whitened["task_acc"]],
                **state_dict["relation_geometry"],
            }
            if direction_scores:
                v5 = (self.evaluator.calc_accuracy(v5_logits, targets, task_id, class_ids=class_ids)
                      if reference is not None else shot)
                v6 = (result if use_v6 else self.evaluator.calc_accuracy(
                    v6_logits, targets, task_id, class_ids=class_ids))
                if reference is not None:
                    v7 = (result if conditional is None else self.evaluator.calc_accuracy(
                        v7_logits, targets, task_id, class_ids=class_ids))
                    comparison.update(v7_acc=float(v7["mean_acc"]), readout=state_dict["readout"],
                                      v7_task_acc=[float(v) for v in v7["task_acc"]],
                                      before_direction_acc=float(shot["mean_acc"]),
                                      before_direction_task_acc=[float(v) for v in shot["task_acc"]],
                                      v7_delta_vs_v5_pp=round(float(v7["mean_acc"] - v5["mean_acc"]), 2),
                                      v7_delta_vs_v6_pp=round(float(v7["mean_acc"] - v6["mean_acc"]), 2))
                compared = logits if reference is not None else v6_logits
                change = (class_ids[compared.argmax(1)].eq(targets).long()
                          - class_ids[v5_logits.argmax(1)].eq(targets).long())
                groups = self.data_manager.class_index_in_task[:task_id + 1]
                masks = torch.stack([torch.isin(targets, torch.as_tensor(group, device=targets.device))
                                     for group in groups])
                if reference is not None:
                    change6 = (class_ids[logits.argmax(1)].eq(targets).long()
                               - class_ids[v6_logits.argmax(1)].eq(targets).long())
                    comparison["net_vs_v6_by_task"] = (masks * change6).sum(1).tolist()
                    if conditional is not None:
                        correct = class_ids[logits.argmax(1)].eq(targets)
                        previous = class_ids[v7_logits.argmax(1)].eq(targets)
                        unscaled = self.evaluator.calc_accuracy(
                            torch.cat(conditional_scores), targets, task_id, class_ids=class_ids)
                        v8 = self.evaluator.calc_accuracy(v8_logits, targets, task_id, class_ids=class_ids)
                        if anchored_scores:
                            v9 = self.evaluator.calc_accuracy(v9_logits, targets, task_id, class_ids=class_ids)
                            comparison.update(v9_acc=float(v9["mean_acc"]),
                                              v9_task_acc=[float(v) for v in v9["task_acc"]],
                                              v9_delta_vs_v7_pp=round(float(v9["mean_acc"] - v7["mean_acc"]), 2),
                                              v9_delta_vs_v8_pp=round(float(v9["mean_acc"] - v8["mean_acc"]), 2))
                            if metric_scores_v10:
                                old = class_ids[v9_logits.argmax(1)].eq(targets)
                                comparison.update(
                                    v10_acc=float(result["mean_acc"]), competition_scale=competition[1],
                                    v10_delta_vs_v9_pp=round(float(result["mean_acc"] - v9["mean_acc"]), 2),
                                    gained_vs_v9_by_task=(masks & correct & ~old).sum(1).tolist(),
                                    lost_vs_v9_by_task=(masks & ~correct & old).sum(1).tolist())
                        comparison.update(
                            conditional_acc=float(unscaled["mean_acc"]),
                            conditional_delta_pp=round(float(unscaled["mean_acc"] - shot["mean_acc"]), 2),
                            axis_delta_pp=round(float(v8["mean_acc"] - unscaled["mean_acc"]), 2),
                            v8_acc=float(v8["mean_acc"]), v8_task_acc=[float(v) for v in v8["task_acc"]],
                            task_sizes=masks.sum(1).tolist(),
                            v8_delta_vs_v7_pp=round(float(v8["mean_acc"] - v7["mean_acc"]), 2),
                            v8_delta_vs_before_direction_pp=round(float(v8["mean_acc"] - shot["mean_acc"]), 2),
                            gained_vs_v7_by_task=(masks & correct & ~previous).sum(1).tolist(),
                            lost_vs_v7_by_task=(masks & ~correct & previous).sum(1).tolist(),
                        )
                gains = (masks & (change > 0)).sum(1)
                losses = (masks & (change < 0)).sum(1)
                readout_label = ("v10" if metric_scores_v10 else "v9" if anchored_scores
                                 else "v8" if conditional is not None else "v7")
                if state_dict.get("joint_readout"):
                    readout_label = "v11"
                    # These alternative scores now share v11 statistics, not archived v8/v9.
                    for key in list(comparison):
                        if key.startswith(("v8_", "v9_")):
                            del comparison[key]
                    comparison["v11_acc"] = float(result["mean_acc"])
                    comparison["v11_task_acc"] = comparison["final_task_acc"]
                    if initial_scores:
                        readout_label = f"v{self._joint_version()}" if joint_scores else "v12"
                        original = torch.cat(initial_scores)
                        initial = self.evaluator.calc_accuracy(original, targets, task_id, class_ids=class_ids)
                        was_correct = class_ids[original.argmax(1)].eq(targets)
                        comparison.update(v11_acc=float(initial["mean_acc"]),
                                          v11_task_acc=[float(v) for v in initial["task_acc"]],
                                          v12_acc=float(v9["mean_acc"]),
                                          v12_task_acc=[float(v) for v in v9["task_acc"]],
                                          gained_vs_v11_by_task=(masks & correct & ~was_correct).sum(1).tolist(),
                                          lost_vs_v11_by_task=(masks & ~correct & was_correct).sum(1).tolist())
                        if joint_scores:
                            prior = class_ids[v9_logits.argmax(1)].eq(targets)
                            comparison[f"{readout_label}_acc"] = float(result["mean_acc"])
                            comparison.update(gained_vs_v12_by_task=(masks & correct & ~prior).sum(1).tolist(),
                                              lost_vs_v12_by_task=(masks & ~correct & prior).sum(1).tolist())
                comparison.update(
                    v5_acc=float(v5["mean_acc"]), v5_task_acc=[float(v) for v in v5["task_acc"]],
                    v6_acc=float(v6["mean_acc"]), v6_task_acc=[float(v) for v in v6["task_acc"]],
                    deployed=readout_label if reference is not None else "v6" if use_v6 else "v5",
                    compared_to_v5=readout_label if reference is not None else "v6",
                    direction_delta_pp=round(float(v6["mean_acc"] - v5["mean_acc"]), 2),
                    gained=int((change > 0).sum()), lost=int((change < 0).sum()),
                    gained_by_task=gains.tolist(), lost_by_task=losses.tolist(),
                    net_correct_by_task=(gains - losses).tolist(),
                )
            result["relation_diagnostics"] = comparison
            print(f"=> [Relation-Eval][S{task_id}] {json.dumps(comparison)}", flush=True)
        result["error_flow"] = self.evaluator.error_flow(
            logits, targets, task_id, class_ids=class_ids)
        if task_id > 0:
            novel_ids = torch.as_tensor(self.data_manager.class_index_in_task[task_id], device=self.device)
            novel_columns = torch.isin(class_ids, novel_ids)
            novel_rows = torch.isin(targets, novel_ids)
            predictions = class_ids[logits.argmax(dim=1)]
            novel_predictions = class_ids[novel_columns][logits[:, novel_columns].argmax(dim=1)]
            old_predictions = class_ids[~novel_columns][logits[:, ~novel_columns].argmax(dim=1)]
            old_right = old_predictions.eq(targets)
            predicted_novel = torch.isin(predictions, novel_ids)
            base_ids = torch.as_tensor(self.data_manager.class_index_in_task[0], device=self.device)
            base_rows, base_cols = torch.isin(targets, base_ids), torch.isin(class_ids, base_ids)
            base_only = class_ids[base_cols][logits[base_rows][:, base_cols].argmax(1)]
            competition = {
                "base_only_acc": round(100. * float(base_only.eq(targets[base_rows]).float().mean()), 2),
                "base_to_incremental": int((base_rows & ~torch.isin(predictions, base_ids)).sum()),
                "new_to_base": int((novel_rows & torch.isin(predictions, base_ids)).sum()),
                "new_to_prior_incremental": int((novel_rows & ~predicted_novel & ~torch.isin(predictions, base_ids)).sum()),
                "novel_count": int(novel_rows.sum()),
                "novel_correct": int((novel_rows & predictions.eq(targets)).sum()),
                "novel_internal_correct": int((novel_rows & novel_predictions.eq(targets)).sum()),
                "new_to_old": int((novel_rows & ~predicted_novel).sum()),
                "old_count": int((~novel_rows).sum()),
                "old_to_new": int((~novel_rows & predicted_novel).sum()),
                "old_correct_lost_to_new": int((~novel_rows & old_right & predicted_novel).sum()),
                "old_only_task_acc": self.evaluator.calc_accuracy(
                    logits[~novel_rows][:, ~novel_columns], targets[~novel_rows],
                    task_id - 1, class_ids=class_ids[~novel_columns])["task_acc"],
            }
            result["prototype_competition"] = competition
            print(f"=> [Prototype-Competition][S{task_id}] {json.dumps(competition)}", flush=True)
        result["prototype_classifier"] = {
            "num_classes": int(class_ids.numel()),
            "feature_space_versions": 1,
            "global": True,
        }
        if "prototype_calibration" in state_dict:
            result["prototype_classifier"]["calibration"] = state_dict["prototype_calibration"]
        return result

    def parse_batch(self, batch):
        return batch["image"].to(self.device), batch["label"].to(self.device, dtype=torch.long)

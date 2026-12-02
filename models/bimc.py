
import json
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import models.clip.clip as clip


SESSION_EXPANSION_Z_THRESHOLD = 1.0


@dataclass
class LayerExpansionDecision:
    """Session-level decision derived from individual support-sample novelty signals."""
    block_idx: int
    expand: bool
    max_best_z: float
    threshold: float
    anchor_expert_id: int
    support_count: int
    triggered_sample_count: int = 0
    class_diagnostics: dict = None



def build_loo_cache_from_embeddings(features, labels, source_ids, class_index=None):
    """Build source-exclusive visual prototypes from already encoded features."""
    feature = F.normalize(torch.as_tensor(features).detach(), dim=-1)
    target = torch.as_tensor(labels, device=feature.device, dtype=torch.long).reshape(-1)
    source = torch.as_tensor(source_ids, device=feature.device).reshape(-1)
    if feature.ndim != 2 or feature.size(0) != target.numel() or source.numel() != target.numel():
        raise ValueError("features, labels and source_ids must align for visual LOO.")
    if not torch.isfinite(feature).all():
        raise ValueError("visual LOO features must be finite.")
    # A source may own multiple augmented views, but it cannot identify
    # different semantic classes: otherwise query-exclusive LOO is ambiguous.
    for source_id in torch.unique(source, sorted=True):
        source_labels = torch.unique(target[source.eq(source_id)])
        if source_labels.numel() != 1:
            raise ValueError(
                f"source id {int(source_id)} is associated with multiple classes."
            )
    classes = (
        torch.unique(target, sorted=True)
        if class_index is None
        else torch.unique(torch.as_tensor(class_index, device=feature.device, dtype=torch.long), sorted=True)
    )
    missing_classes = classes[~torch.isin(classes, torch.unique(target))]
    if missing_classes.numel():
        raise ValueError(
            f"LOO support is missing requested classes: {missing_classes.tolist()}"
        )
    rows_per_query = []
    for sid in source:
        rows = []
        for cls in classes:
            mask = target.eq(cls) & source.ne(sid)
            rows.append(feature[mask].mean(0) if mask.any() else feature.new_zeros(feature.size(1)))
        rows_per_query.append(F.normalize(torch.stack(rows), dim=-1))
    loo_valid = torch.stack([
        (target.eq(target[index]) & source.ne(source[index])).any()
        for index in range(source.numel())
    ])
    return {
        "features": feature,
        "labels": target,
        "source_ids": source,
        "classes": classes,
        "loo_visual_prototypes": torch.stack(rows_per_query),
        "loo_valid": loo_valid,
    }


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict(), cfg=cfg)
    return model


class BiMC(nn.Module):
    def __init__(self, cfg, template, device):
        super(BiMC, self).__init__()
        self.cfg = cfg
        self.device = device
        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        self.template = template
        clip_model = load_clip_to_cpu(cfg)
        if cfg.TRAINER.BiMC.PREC in ["fp32", "amp"]:
            clip_model.float()
        clip_model.eval()
        self.clip_model = clip_model.to(self.device)
        self.text_proto = None
        self.description_proto = None
        self.vision_proto = None
        self.base_enhanced_visual_prototype = None
        self._apply_freeze_policy()

    def _apply_freeze_policy(self):
        for param in self.clip_model.parameters():
            param.requires_grad = False
        if hasattr(self.cfg.TRAINER.BiMC, 'VISUAL_MOE') and self.cfg.TRAINER.BiMC.VISUAL_MOE.ENABLE:
            for name, param in self.clip_model.visual.named_parameters():
                # 只训练显式插入的视觉 MoE Adapter。不要使用 "proj" 模糊匹配，
                # 否则会误解冻 attention projection、MLP projection 和 visual.proj。
                if "moe_adapter" in name:
                    # Descriptors are opened only by their reconstruction-only
                    # training stage; classification never owns their gradient.
                    # The same affine normalization is applied to reference
                    # router/AE/expert inputs. Freeze it so the shared
                    # reference distribution cannot drift during Base training.
                    param.requires_grad = (
                        ".descriptors." not in name and ".layer_norm." not in name
                    )
        trainable = [
            name for name, param in self.clip_model.named_parameters()
            if param.requires_grad
        ]
        trainable_numel = sum(
            param.numel() for param in self.clip_model.parameters() if param.requires_grad
        )
        total_numel = sum(param.numel() for param in self.clip_model.parameters())
        print(
            f"[Freeze] trainable tensors: {len(trainable)}, "
            f"parameters: {trainable_numel:,}/{total_numel:,}"
        )
        for name in trainable:
            print(f"  - {name}")

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.clip_model.eval()
            if hasattr(self.cfg.TRAINER.BiMC, 'VISUAL_MOE') and self.cfg.TRAINER.BiMC.VISUAL_MOE.ENABLE:
                for block in self.clip_model.visual.transformer.resblocks:
                    if hasattr(block, 'moe_adapter') and block.moe_adapter is not None:
                        block.moe_adapter.train()
                        if not any(
                            param.requires_grad
                            for param in block.moe_adapter.router.parameters()
                        ):
                            block.moe_adapter.router.eval()
        return self

    @torch.no_grad()
    def extract_reference_prefix_tokens(self, images):
        method = getattr(self.clip_model, "extract_reference_prefix_tokens", None)
        if not callable(method):
            raise TypeError("The visual encoder does not expose frozen-reference prefix tokens.")
        return method(images)

    def extract_img_feature_from_reference_prefix(self, prefix_tokens):
        method = getattr(self.clip_model, "extract_img_feature_from_reference_prefix", None)
        if not callable(method):
            raise TypeError("The visual encoder does not expose differentiable feature-anchor replay.")
        return method(prefix_tokens)

    @torch.no_grad()
    def collect_blockwise_cls_features(self, loader):
        """Collect adapted layer-input CLS features with stable source identities."""
        block_features, fallback_source_id = {}, 0
        moe_blocks = [
            idx for idx, block in enumerate(self.clip_model.visual.transformer.resblocks)
            if getattr(block, "moe_adapter", None) is not None
        ]
        if not moe_blocks:
            return block_features
        was_training = self.training
        self.eval()
        try:
            for batch in loader:
                images, labels = self.parse_batch(batch)
                raw = (
                    batch.get("source_ids", batch.get("source_id", batch.get("index")))
                    if isinstance(batch, dict) else None
                )
                source_ids = (
                    torch.arange(fallback_source_id, fallback_source_id + labels.numel())
                    if raw is None else torch.as_tensor(raw).reshape(-1)
                )
                fallback_source_id += labels.numel()
                if source_ids.numel() != labels.numel():
                    raise ValueError("Support source ids must align with labels.")
                _, aux_list = self.clip_model.encode_image(
                    images, return_moe_aux=True
                )
                if len(aux_list) != len(moe_blocks):
                    raise RuntimeError("MoE auxiliary outputs do not match inserted blocks.")
                for block_idx, aux in zip(moe_blocks, aux_list):
                    cls_in = aux.get("cls_in")
                    expert_in = aux.get("expert_in")
                    if cls_in is None or cls_in.ndim != 2:
                        raise RuntimeError(f"Block {block_idx} has invalid adapted layer-input CLS features.")
                    if expert_in is None or expert_in.shape != cls_in.shape:
                        raise RuntimeError(f"Block {block_idx} has invalid adapted expert-input CLS features.")
                    item = block_features.setdefault(block_idx, {
                        "cls_in": [], "expert_in": [], "labels": [], "source_ids": []
                    })
                    item["cls_in"].append(cls_in.detach().cpu())
                    item["expert_in"].append(expert_in.detach().cpu())
                    item["labels"].append(labels.detach().cpu())
                    item["source_ids"].append(source_ids.detach().cpu())
        finally:
            self.train(was_training)
        for item in block_features.values():
            item["cls_in"] = torch.cat(item["cls_in"])
            item["expert_in"] = torch.cat(item["expert_in"])
            item["labels"] = torch.cat(item["labels"])
            item["source_ids"] = torch.cat(item["source_ids"])
        return block_features

    @torch.no_grad()
    def collect_blockwise_cls_features_from_prefix(self, prefix_tokens, labels):
        """Replay historical frozen-prefix tokens through the current adapted encoder."""
        prefix_tokens = torch.as_tensor(prefix_tokens, device=self.device)
        labels = torch.as_tensor(labels, device=self.device, dtype=torch.long).reshape(-1)
        if prefix_tokens.ndim != 3 or prefix_tokens.size(0) == 0 or labels.numel() != prefix_tokens.size(0):
            raise ValueError("Historical prefix tokens and labels must be non-empty and aligned.")
        was_training = self.training
        self.eval()
        try:
            _, aux_list = self.clip_model.extract_img_feature_from_reference_prefix(
                prefix_tokens, return_moe_aux=True
            )
        finally:
            self.train(was_training)
        block_ids = self.expandable_blocks()
        if len(aux_list) != len(block_ids):
            raise RuntimeError("Historical prefix replay did not return one auxiliary record per MoE block.")
        result = {}
        for block_idx, aux in zip(block_ids, aux_list):
            cls_in = aux.get("cls_in")
            expert_in = aux.get("expert_in")
            if (cls_in is None or expert_in is None or cls_in.ndim != 2
                    or expert_in.shape != cls_in.shape or cls_in.size(0) != labels.numel()
                    or not torch.isfinite(cls_in).all() or not torch.isfinite(expert_in).all()):
                raise RuntimeError(f"Historical prefix replay produced invalid adapted inputs at block {block_idx}.")
            result[int(block_idx)] = {
                "cls_in": cls_in.detach(),
                "expert_in": expert_in.detach(),
                "labels": labels.detach(),
            }
        return result

    @torch.no_grad()
    def build_leave_one_out_prototypes(self, loader, class_index=None):
        """Collect a support cache with stable source ids and per-query LOO means.

        ``loo_visual_prototypes[i, j]`` is class ``j``'s support mean after
        removing all views having query ``i``'s source id.  This prevents a
        query from winning merely because its own augmented view is in support.
        """
        features, labels, source_ids = [], [], []
        next_id = 0
        was_training = self.training
        self.eval()
        try:
            for batch in loader:
                images, y = self.parse_batch(batch)
                raw = batch.get("source_ids", batch.get("source_id", batch.get("index"))) if isinstance(batch, dict) else None
                sid = torch.arange(next_id, next_id + y.numel()) if raw is None else torch.as_tensor(raw).reshape(-1)
                if sid.numel() != y.numel():
                    raise ValueError("support source ids must align with labels.")
                next_id += y.numel()
                adapted = self.clip_model.encode_image(images)
                features.append(F.normalize(adapted, dim=-1).detach().cpu())
                labels.append(y.detach().cpu())
                source_ids.append(sid.detach().cpu())
        finally:
            self.train(was_training)
        labels, source_ids = torch.cat(labels).long(), torch.cat(source_ids)
        adapted_cache = build_loo_cache_from_embeddings(
            torch.cat(features), labels, source_ids, class_index
        )
        return adapted_cache

    @staticmethod
    def _state_class_ids(state, device=None):
        if not state:
            return torch.empty(0, dtype=torch.long, device=device)
        ids = state.get("class_ids", state.get("class_index", []))
        return torch.as_tensor(ids, dtype=torch.long, device=device).reshape(-1)

    def expandable_blocks(self):
        return [index for index, block in enumerate(self.clip_model.visual.transformer.resblocks)
                if getattr(block, "moe_adapter", None) is not None]

    @torch.no_grad()
    def plan_layer_expansion(self, block_idx, features, class_index):
        """Expand when any scanned support sample is outside every historical RD."""
        block_idx = int(block_idx)
        if block_idx not in features:
            raise KeyError(f"Block {block_idx} did not produce support features.")
        adapter = self.clip_model.visual.transformer.resblocks[block_idx].moe_adapter
        adapter.assert_descriptors_ready()
        item = features[block_idx]
        # RD fitting/calibration is defined on expert inputs; expansion
        # detection must score that same representation, not the router alias.
        values = torch.as_tensor(
            item.get("expert_in", item["cls_in"]), device=self.device
        ).float()
        labels = torch.as_tensor(item["labels"], device=self.device, dtype=torch.long).reshape(-1)
        sources = torch.as_tensor(item["source_ids"], device=self.device).reshape(-1)
        expected = sorted(int(value) for value in class_index)
        observed = sorted(int(value) for value in torch.unique(labels, sorted=True).tolist())
        if observed != expected:
            raise RuntimeError(f"Block {block_idx} received classes {observed}, expected {expected}.")
        if (values.ndim != 2 or values.size(0) == 0 or labels.numel() != values.size(0)
                or sources.numel() != values.size(0) or not torch.isfinite(values).all()):
            raise ValueError(f"Block {block_idx} received empty, misaligned or non-finite support features.")
        if torch.unique(sources).numel() != sources.numel():
            raise ValueError("Session-level expansion requires one deterministic reference row per support source.")
        per_descriptor_z = adapter.descriptor_scores(values, require_ready=True).float()
        if (per_descriptor_z.ndim != 2 or per_descriptor_z.size(0) != values.size(0)
                or per_descriptor_z.size(1) != adapter.num_experts
                or not torch.isfinite(per_descriptor_z).all()):
            raise FloatingPointError(f"Block {block_idx} produced invalid RD novelty scores.")
        threshold = adapter.get_expansion_threshold()
        best_z, _ = per_descriptor_z.min(dim=1)
        novel_mask = best_z > threshold
        expand = bool(novel_mask.any().item())
        triggered_count = int(novel_mask.sum().item())
        # The migration anchor is selected over triggering samples only; this
        # selection does not alter the per-sample expansion decision.
        anchor_rows = per_descriptor_z[novel_mask] if expand else per_descriptor_z
        anchor_expert_id = int(anchor_rows.mean(dim=0).argmin().item())
        max_best_z = float(best_z.max().item())
        class_diagnostics = {}
        for class_id in expected:
            class_mask = labels.eq(int(class_id))
            if not bool(class_mask.any().item()):
                raise RuntimeError(f"Block {block_idx} has no RD evidence for class {class_id}.")
            class_best_z = best_z[class_mask]
            class_novel = novel_mask[class_mask]
            class_diagnostics[int(class_id)] = {
                "support_count": int(class_mask.sum().item()),
                "novel_sample_count": int(class_novel.sum().item()),
                "mean_best_z": float(class_best_z.mean().item()),
                "max_best_z": float(class_best_z.max().item()),
            }
        decision = LayerExpansionDecision(
            block_idx=block_idx, expand=expand, max_best_z=max_best_z,
            threshold=threshold, anchor_expert_id=anchor_expert_id,
            support_count=int(values.size(0)), triggered_sample_count=triggered_count,
            class_diagnostics=class_diagnostics,
        )
        print(
            f"=> [Session-Expansion][B{block_idx}] support_n={decision.support_count} "
            f"triggered_samples={triggered_count} max_best_z={max_best_z:.6f} "
            f"threshold={threshold:.6f} anchor_expert={anchor_expert_id} "
            f"decision={'EXPAND' if expand else 'REUSE'}"
        )
        return decision

    def add_expert(
        self, block_idx, session_id, anchor_expert_id, descriptor_residual_rank=None,
    ):
        """Append an expert and RD migrated from the same nearest historical expert."""
        adapter = self.clip_model.visual.transformer.resblocks[int(block_idx)].moe_adapter
        moe_cfg = self.cfg.TRAINER.BiMC.VISUAL_MOE
        residual_rank = (
            int(getattr(moe_cfg, "DESCRIPTOR_RESIDUAL_RANK", 16))
            if descriptor_residual_rank is None else int(descriptor_residual_rank)
        )
        return adapter.add_expert(
            session_id=session_id,
            anchor_expert_id=int(anchor_expert_id),
            descriptor_residual_rank=residual_rank,
            gate_bias_init=float(getattr(moe_cfg, "INCREMENTAL_GATE_BIAS_INIT", -4.0)),
            dropout=float(getattr(moe_cfg, "INCREMENTAL_DROPOUT", 0.0)),
        )

    def export_moe_topology(self):
        return {str(index): block.moe_adapter.export_topology()
                for index, block in enumerate(self.clip_model.visual.transformer.resblocks)
                if getattr(block, "moe_adapter", None) is not None}

    def rebuild_moe_topology(self, topology):
        topology = topology or {}
        for index, block in enumerate(self.clip_model.visual.transformer.resblocks):
            adapter = getattr(block, "moe_adapter", None)
            if adapter is not None:
                adapter.rebuild_topology(topology.get(str(index), topology.get(index)))

    @torch.no_grad()
    def extract_teacher_features(self, images):
        # The reference stream is computed alongside the adapted stream.  Do
        # not temporarily detach adapters from live Transformer blocks.
        _, reference_features = self.clip_model.encode_image(
            images.to(self.device), return_reference=True
        )
        return reference_features

    def extract_img_feature_train(self, images, return_reference=False):
        output = self.clip_model.encode_image(
            images.to(self.device),
            return_moe_aux=True,
            return_reference=return_reference,
        )
        if return_reference:
            adapted_features, reference_features, moe_aux = output
            return adapted_features, moe_aux, reference_features
        return output

    def forward_train(self, images, task_stat):
        """Train the adapted stream against frozen-reference Base visual prototypes."""
        img_feat, moe_aux = self.extract_img_feature_train(images)
        img_feat_norm = F.normalize(img_feat, dim=-1)
        reference_proto = F.normalize(
            task_stat["reference_image_proto"].to(self.device), dim=-1
        )
        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * img_feat_norm @ reference_proto.t()
        return logits, img_feat, moe_aux

    @torch.no_grad()
    def inference_text_feature(self, class_names, template, cls_begin_index):
        clip_weights, all_targets = [], []
        k = cls_begin_index
        for classname in class_names:
            targets = torch.full((len(template),), k, device=self.device)
            all_targets.append(targets)
            k += 1
            classname = classname.replace("_", " ").replace("-", " ")
            texts = [t.format(classname) for t in template]
            texts = clip.tokenize(texts).to(self.device)
            class_embeddings = self.clip_model.encode_text(texts)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            clip_weights.append(class_embeddings.mean(dim=0) / class_embeddings.mean(dim=0).norm())
        return F.normalize(torch.stack(clip_weights, dim=0), dim=-1), torch.cat(all_targets, dim=0)

    @torch.no_grad()
    def inference_all_img_feature(self, loader):
        all_features, all_reference_features, all_labels = [], [], []
        for batch in loader:
            images, labels = self.parse_batch(batch)
            features, reference = self.clip_model.encode_image(
                images, return_reference=True
            )
            all_features.append(F.normalize(features, dim=-1))
            all_reference_features.append(F.normalize(reference, dim=-1))
            all_labels.append(labels)

        all_features = torch.cat(all_features, dim=0)
        all_reference_features = torch.cat(all_reference_features, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        prototypes = [all_features[all_labels == c].mean(dim=0) for c in torch.unique(all_labels)]
        reference_prototypes = [
            all_reference_features[all_labels == c].mean(dim=0)
            for c in torch.unique(all_labels)
        ]
        return (
            all_features, all_labels,
            F.normalize(torch.stack(prototypes, dim=0), dim=-1),
            F.normalize(torch.stack(reference_prototypes, dim=0), dim=-1),
        )

    @torch.no_grad()
    def inference_all_description_feature(self, class_names, gpt_path, cls_begin_index):
        description_embeddings, mean_embeddings, all_targets = [], [], []
        with open(gpt_path, "r", encoding="utf-8") as file:
            gpt_prompt_dict = {k.lower().replace("_", " "): v for k, v in json.load(file).items()}
        k = cls_begin_index
        for single_key in class_names:
            single_class_prompts = gpt_prompt_dict[single_key.lower().replace("_", " ")]
            all_targets.append(torch.full((len(single_class_prompts),), k, device=self.device))
            k += 1
            x_tokenized = torch.cat([clip.tokenize(p) for p in single_class_prompts]).to(self.device)
            text_features = self.clip_model.encode_text(x_tokenized)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            mean_embeddings.append(text_features.mean(0, keepdim=True))
            description_embeddings.append(text_features)
        return torch.cat(description_embeddings, dim=0), torch.cat(all_targets, dim=0), F.normalize(torch.cat(mean_embeddings, dim=0), dim=-1)

    @torch.no_grad()
    def build_task_statistics(self, class_names, loader, class_index):
        """Build aligned text, adapted visual and frozen-reference support prototypes."""
        cls_begin_index = int(class_index[0])
        text_features, _ = self.inference_text_feature(
            class_names, self.template, cls_begin_index
        )
        _, _, description_proto = self.inference_all_description_feature(
            class_names, self.cfg.DATASET.GPT_PATH, cls_begin_index
        )
        images_features, anchor_labels, images_proto, reference_images_proto = self.inference_all_img_feature(loader)

        class_ids = torch.as_tensor(
            class_index, device=images_proto.device, dtype=torch.long
        ).reshape(-1)
        observed_ids = torch.unique(anchor_labels, sorted=True).to(class_ids.device)
        matches = class_ids[:, None].eq(observed_ids[None, :])
        if not matches.sum(dim=1).eq(1).all() or class_ids.numel() != images_proto.size(0):
            raise ValueError("Visual support prototypes do not align one-to-one with session class ids.")
        class_rows = matches.long().argmax(dim=1)
        images_proto = images_proto[class_rows]
        reference_images_proto = reference_images_proto[class_rows]
        support_count = torch.stack([
            anchor_labels.eq(class_id).sum() for class_id in class_ids
        ]).to(dtype=torch.long)

        if cls_begin_index == 0:
            # Semantic retrieval uses Base visual prototypes from the same
            # adapted feature space as the global classifier.
            self.base_enhanced_visual_prototype = images_proto.detach().clone()

        return {
            "description_proto": description_proto,
            "text_features": text_features,
            "image_proto": images_proto,
            "reference_image_proto": reference_images_proto,
            "class_index": class_index,
            "class_ids": class_ids,
            "sample_cnt": len(images_features),
            "support_count": support_count,
            "encoder_version": 0,
        }

    @torch.no_grad()
    def forward_ours(self, images, image_proto):
        """Compatibility inference entry point; classification is visual-only."""
        img_feat = F.normalize(self.extract_img_feature(images), dim=-1)
        visual_proto = F.normalize(torch.as_tensor(image_proto, device=self.device), dim=-1)
        return 100.0 * img_feat @ visual_proto.t()

    @torch.no_grad()
    def extract_img_feature(self, images):
        return self.clip_model.encode_image(images.to(self.device))

    def parse_batch(self, batch):
        # NumPy-backed FSCIL datasets can yield int32 labels on Windows.  Keep
        # targets in PyTorch's required class-index dtype for CE and indexing.
        return batch["image"].to(self.device), batch["label"].to(self.device, dtype=torch.long)

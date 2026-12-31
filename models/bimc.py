
import json
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import models.clip.clip as clip
from models.pcdmoe import class_medians, pool_source_views


SESSION_EXPANSION_Z_THRESHOLD = 1.0


@dataclass
class SupportPrefixBatch:
    views: tuple
    labels: torch.Tensor
    source_ids: torch.Tensor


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
    triggering_source_ids: tuple = ()
    session_score: float = None




def build_support_cache_from_embeddings(features, labels, source_ids, class_index=None):
    """Build full-Support prototypes with equal weight per unique image source."""
    features = F.normalize(torch.as_tensor(features).detach().float(), dim=-1)
    labels = torch.as_tensor(labels, device=features.device, dtype=torch.long).reshape(-1)
    sources = torch.as_tensor(source_ids, device=features.device).reshape(-1)
    if (features.ndim != 2 or not features.size(0) or features.size(0) != labels.numel()
            or sources.numel() != labels.numel() or not torch.isfinite(features).all()):
        raise ValueError("Support features, labels and source IDs must be finite and aligned.")
    classes = labels.unique(sorted=True) if class_index is None else torch.as_tensor(
        class_index, device=features.device, dtype=torch.long).reshape(-1)
    if classes.unique().numel() != classes.numel() or not torch.equal(
            classes.sort().values, labels.unique(sorted=True)):
        raise ValueError("Requested Support classes must match the observed unique labels.")
    for source in sources.unique():
        if labels[sources.eq(source)].unique().numel() != 1:
            raise ValueError("A Support source cannot belong to multiple classes.")
    prototypes, counts = [], []
    for class_id in classes:
        selected = labels.eq(class_id)
        identities = sources[selected].unique(sorted=True)
        rows = torch.stack([features[selected & sources.eq(sid)].mean(0) for sid in identities])
        prototypes.append(F.normalize(rows.mean(0), dim=-1))
        counts.append(identities.numel())
    return {"classes": classes, "labels": labels, "source_ids": sources, "features": features,
            "visual_prototypes": torch.stack(prototypes),
            "support_count": torch.tensor(counts, device=features.device, dtype=torch.long)}



def recover_visual_center(fused, prior, weight):
    """Invert the normalized legacy fusion when the visual center is dominant."""
    weight = weight.to(fused.device, torch.float32).reshape(-1, 1)
    if (weight.size(0) != fused.size(0) or not torch.isfinite(weight).all()
            or (weight < 0).any() or (weight >= 0.5).any()):
        raise ValueError("Legacy visual-center recovery requires a prior weight in [0, 0.5).")
    fused = F.normalize(fused.float(), dim=-1)
    prior = F.normalize(prior.float(), dim=-1)
    projection = (fused * prior).sum(dim=-1, keepdim=True) * weight
    length = projection + ((1 - weight).square() - weight.square() + projection.square()).sqrt()
    return F.normalize(length * fused - weight * prior, dim=-1)


def align_visual_centers(centers, class_ids, labels, at_birth, current):
    """Move full class centers by paired anchor displacement in unit-feature space."""
    if at_birth.shape != current.shape or current.shape != (labels.numel(), centers.size(-1)):
        raise ValueError("Historical anchor features and labels are misaligned.")
    membership = class_ids[:, None].eq(labels).float()
    counts = membership.sum(dim=-1, keepdim=True)
    if (counts == 0).any() or not membership.sum(dim=0).eq(1).all():
        raise ValueError("Historical anchors must cover and belong to the recorded classes.")
    delta = F.normalize(current.float(), dim=-1) - F.normalize(at_birth.float(), dim=-1)
    return F.normalize(centers + (membership @ delta) / counts, dim=-1)


def bilevel_prototypes(visual, prompt, description, base_visual, is_novel, *,
                       visual_weight, text_weight, cross_modal_weight, similarity_scale):
    """Run BiMC visual/text calibration and fuse the two class centers."""
    weights = (visual_weight, text_weight, cross_modal_weight)
    if not all(0 <= weight <= 1 for weight in weights) or not 0 < similarity_scale < float("inf"):
        raise ValueError("BiMC requires finite mixing weights and a positive similarity scale.")
    visual = F.normalize(visual.float(), dim=-1)
    base_visual = F.normalize(base_visual.float(), dim=-1)
    # Dense visual affinities give a class prior, independently of query scoring.
    affinity = (similarity_scale * (visual @ base_visual.T)).softmax(dim=-1)
    visual = torch.lerp(visual, affinity @ base_visual, is_novel[:, None].float() * visual_weight)
    language = torch.lerp(F.normalize(prompt.float(), dim=-1), description.float(), text_weight)
    return F.normalize(torch.lerp(F.normalize(visual, dim=-1),
                                  F.normalize(language, dim=-1), cross_modal_weight), dim=-1)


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
                        adapter = block.moe_adapter
                        adapter.train(any(param.requires_grad for param in adapter.parameters()))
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
        if not torch.is_grad_enabled() and prefix_tokens.size(0) > 32:
            # Anchor/reference replay can contain hundreds of images. Keep
            # per-forward activation memory bounded on desktop GPUs.
            return torch.cat([method(batch) for batch in prefix_tokens.split(32)], dim=0)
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
    def cache_support_prefixes(self, loader, *, multiscale=False):
        """Cache only the frozen ViT prefix of deterministic incremental Support views."""
        if self.training:
            raise RuntimeError("Support prefix extraction requires evaluation mode.")
        batches = []
        for batch in loader:
            images, labels = self.parse_batch(batch)
            sources = batch.get("source_ids", batch.get("source_id", batch.get("index")))
            if sources is None:
                raise ValueError("Cached Support requires stable source identities.")
            inputs = self.multiscale_views(images) if multiscale else (images,)
            if not multiscale and self._prototype_view_count() == 2:
                inputs = (images, images.flip(-1))
            views = [self.extract_reference_prefix_tokens(v) for v in inputs]
            batches.append(SupportPrefixBatch(tuple(views), labels.cpu(), torch.as_tensor(sources).cpu()))
        return batches

    @torch.no_grad()
    def build_support_prototypes(self, loader, class_index=None):
        """Collect deterministic full-Support prototypes and source identities."""
        features, labels, source_ids = [], [], []
        next_id = 0
        was_training = self.training
        self.eval()
        try:
            for batch in loader:
                if isinstance(batch, SupportPrefixBatch):
                    y, sid = batch.labels, batch.source_ids.reshape(-1)
                    views = [self.extract_img_feature_from_reference_prefix(tokens) for tokens in batch.views]
                else:
                    images, y = self.parse_batch(batch)
                    raw = batch.get("source_ids", batch.get("source_id", batch.get("index"))) if isinstance(batch, dict) else None
                    sid = torch.arange(next_id, next_id + y.numel()) if raw is None else torch.as_tensor(raw).reshape(-1)
                    views = [self.clip_model.encode_image(images)]
                    if self._prototype_view_count() == 2:
                        views.append(self.clip_model.encode_image(images.flip(-1)))
                if sid.numel() != y.numel():
                    raise ValueError("support source ids must align with labels.")
                next_id += y.numel()
                adapted = views[0] if len(views) == 1 else pool_source_views(torch.stack(views, dim=1))
                features.append(F.normalize(adapted, dim=-1).detach().cpu())
                labels.append(y.detach().cpu())
                source_ids.append(sid.detach().cpu())
        finally:
            self.train(was_training)
        if not features:
            raise ValueError("Support loader must contain at least one sample.")
        labels, source_ids = torch.cat(labels).long(), torch.cat(source_ids)
        adapted_cache = build_support_cache_from_embeddings(
            torch.cat(features), labels, source_ids, class_index
        )
        return adapted_cache

    def _prototype_view_count(self):
        trainer = getattr(getattr(self,"cfg",None),"TRAINER",None)
        options = getattr(getattr(trainer,"BiMC",None),"PCDMOE",None)
        views = int(getattr(options,"PROTOTYPE_VIEWS",1))
        if views not in (1,2):
            raise ValueError("PROTOTYPE_VIEWS must be 1 or 2.")
        return views

    def expandable_blocks(self):
        return [index for index, block in enumerate(self.clip_model.visual.transformer.resblocks)
                if getattr(block, "moe_adapter", None) is not None]

    @torch.no_grad()
    def plan_layer_expansion(self, block_idx, features, class_index):
        """Compare the class-balanced score (or legacy sample maximum) with the fixed threshold."""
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
        settings = getattr(getattr(getattr(getattr(self, "cfg", None), "TRAINER", None),
                                   "BiMC", None), "PCDMOE", None)
        robust = bool(getattr(settings, "ROBUST_RD", False))
        medians, class_novelty = {}, {}
        anchor_scores = None
        session_score = best_z.max()
        if robust:
            ids = labels.unique(sorted=True)
            scores = class_medians(best_z, labels)
            medians = dict(zip(ids.tolist(), scores.tolist()))
            if getattr(settings, "SEMANTIC_RELATION_TRANSFER", False):
                # A class needs one expert that covers most of its sources.
                # Per-image minima can hide a class split across experts.
                descriptor_medians = class_medians(per_descriptor_z, labels)
                scores = descriptor_medians.min(dim=1).values
                novel_mask = torch.isin(labels, ids[scores > threshold])
                anchor_scores = descriptor_medians[scores > threshold]
            else:
                novel_mask &= torch.isin(labels, ids[scores > threshold])
            session_score = scores.max()
            class_novelty = dict(zip(ids.tolist(), scores.tolist()))
        expand = bool((session_score > threshold).item())
        triggered_count = int(novel_mask.sum().item())
        # Pick one migration anchor for the layer from the triggering classes
        # (or triggering samples in the older policies).
        anchor_rows = per_descriptor_z
        if expand:
            anchor_rows = anchor_scores if anchor_scores is not None else per_descriptor_z[novel_mask]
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
                "median_best_z": medians.get(class_id),
                "class_novelty_z": class_novelty.get(class_id),
            }
        decision = LayerExpansionDecision(
            block_idx=block_idx, expand=expand, max_best_z=max_best_z,
            threshold=threshold, anchor_expert_id=anchor_expert_id,
            support_count=int(values.size(0)), triggered_sample_count=triggered_count,
            class_diagnostics=class_diagnostics,
            triggering_source_ids=tuple(int(source) for source in sources[novel_mask].tolist()),
            session_score=float(session_score.item()),
        )
        print(
            f"=> [Session-Expansion][B{block_idx}] support_n={decision.support_count} "
            f"triggered_samples={triggered_count} session_score={decision.session_score:.6f} "
            f"max_best_z={max_best_z:.6f} "
            f"max_samplewise_median_z={max(medians.values(), default=max_best_z):.6f} "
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
        if cls_begin_index > 0 and self._prototype_view_count() == 2:
            cache = self.build_support_prototypes(loader,class_index)
            if not torch.equal(cache["classes"].cpu(),class_ids.cpu()):
                raise ValueError("Pooled Support class ordering differs from task statistics.")
            images_proto = cache["visual_prototypes"].to(self.device)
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
    def extract_img_feature(self, images):
        return self.clip_model.encode_image(images.to(self.device))

    @staticmethod
    def multiscale_views(images):
        height, width = images.shape[-2:]
        dy, dx = height // 7, width // 7
        center = images[..., dy:height-dy, dx:width-dx]
        crop = F.interpolate(center, size=(height, width), mode="bicubic", align_corners=False)

        return images, images.flip(-1), crop, crop.flip(-1)

    def training_readout(self, images):
        """Keep gradients only through the adapted tail of each augmented view."""
        vectors = [self.extract_img_feature_from_reference_prefix(self.extract_reference_prefix_tokens(v))
                   for v in self.multiscale_views(images)]
        return pool_source_views(torch.stack(vectors, dim=1))

    @torch.no_grad()
    def low_resolution_text(self, class_names):
        """Pair acquisition-aware prompts with the existing class descriptions."""
        templates = ["a " + quality + "photo of " + article + "{}."
                     for quality in ("", "blurry ", "low resolution ", "pixelated ", "cropped ",
                                     "bright ", "dark ", "close-up ", "small ")
                     for article in ("a ", "the ")]
        prompts, _ = self.inference_text_feature(class_names, templates, 0)
        _, _, descriptions = self.inference_all_description_feature(
            class_names, self.cfg.DATASET.GPT_PATH, 0)
        return F.normalize(prompts.float() + descriptions.float(), dim=-1)

    @staticmethod
    def low_resolution_views(images):
        # Compensate for smoothing over one native pixel after 32 -> 224 resize.
        footprint = images.size(-1) // 32
        smooth = F.avg_pool2d(images, footprint, 1, footprint // 2, count_include_pad=False)
        detail = 2 * images - smooth
        # Shift the crop boundary by half a ViT-B/16 patch on either side.
        crop = F.interpolate(detail[:, :, 8:-8, 8:-8], size=images.shape[-2:],
                             mode="bicubic", align_corners=False)
        return detail, detail.flip(-1), crop, crop.flip(-1)

    @torch.no_grad()
    def paired_visual_readout(self, images):
        """Run each frozen prefix once. Pool both visual tails by source."""
        if self.cfg.DATASET.NAME.lower() == "cifar100":
            ordinary, original = self.visual_readout(images)
            frozen = [self.clip_model.encode_image(v, return_reference=True)[1]
                      for v in self.low_resolution_views(images.to(self.device))]
            global_pair = pool_source_views(torch.stack(frozen[:2], dim=1))
            local_pair = pool_source_views(torch.stack(frozen[2:], dim=1))
            return ordinary, original, F.normalize(global_pair + local_pair, dim=-1)
        pairs = [self.clip_model.encode_image(v, return_reference=True)
                 for v in self.multiscale_views(images.to(self.device))]
        adapted, frozen = zip(*pairs)
        a, b, c, d = [F.normalize(v.float(), dim=-1) for v in adapted]
        return (F.normalize(a + b + c + d, dim=-1), a + b,
                pool_source_views(torch.stack(frozen, dim=1)))

    @torch.no_grad()
    def visual_readout(self, images):
        """One four-view projected embedding per source, plus the global pair for diagnostics."""
        views = BiMC.multiscale_views(images.to(self.device))
        a, b, c, d = [F.normalize(self.extract_img_feature(v).float(), dim=-1) for v in views]
        return F.normalize(a + b + c + d, dim=-1), a + b

    def parse_batch(self, batch):
        # NumPy-backed FSCIL datasets can yield int32 labels on Windows.  Keep
        # targets in PyTorch's required class-index dtype for CE and indexing.
        return batch["image"].to(self.device), batch["label"].to(self.device, dtype=torch.long)

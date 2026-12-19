"""Base-only calibration and differentiable replay for the PC-DMoE experiment."""
import math
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
try:
    from torch.func import functional_call
except ImportError:  # PyTorch 1.13 CI
    from torch.nn.utils.stateless import functional_call


def load_class_heldout_recipe(path, shot, manifest, prototype_views=1):
    """Load a frozen Base-only calibration contract, bound to shot and sources."""
    raw = Path(path).read_bytes()
    payload = json.loads(raw)
    selected = payload["selected"]
    provenance = payload["provenance"]
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    known, held = provenance["known_classes"], provenance["held_classes"]
    calibration = selected["calibration"]
    values = [selected[k] for k in ("power", "penalty", "centering")]
    values += [calibration[k] for k in ("alpha", "temperature")]
    if (provenance.get("shot") != shot or provenance.get("manifest_sha256") != digest
            or provenance.get("prototype_views",1) != prototype_views
            or provenance.get("official_test_used") is not False
            or selected.get("proxy_query_independent_of_supervised_base_classes") is not True
            or not known or not held or set(known) & set(held)
            or len(set(known + held)) != len(known + held)
            or calibration.get("mode") != "mixture"
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
            or not 0 <= selected["power"] <= 1 or selected["penalty"] <= 0
            or not 0 <= selected["centering"] <= 1 or not 0 <= calibration["alpha"] <= 1
            or calibration["temperature"] <= 0
            or not isinstance(calibration["top_k"], int) or not 1 <= calibration["top_k"] <= len(known)):
        raise ValueError("Invalid class-held-out calibration recipe or shot/source provenance.")
    return {**payload, "recipe_sha256": hashlib.sha256(raw).hexdigest()}


def class_medians(scores, labels):
    """Median per sorted class, averaging the middle pair for even counts."""
    return torch.stack([
        scores[labels.eq(label)].quantile(0.5, dim=0) for label in labels.unique(sorted=True)
    ])


def session_scores(scores, labels, shot, way, seed):
    """Estimate the upper tail of covered pseudo-session scores, at deployment shot/way."""
    scores, labels = scores.detach().cpu(), labels.detach().cpu()
    if scores.ndim != 1 or scores.shape != labels.shape or not torch.isfinite(scores).all():
        raise ValueError("Base RD calibration requires finite, aligned class scores.")
    generator = torch.Generator().manual_seed(seed)
    groups = [scores[labels.eq(label)].cpu() for label in labels.unique(sorted=True)]
    if not 1 <= way <= len(groups) or any(group.numel() < shot for group in groups):
        raise ValueError("Covered Base calibration examples do not match episode shot/way.")
    episodes = []
    for _ in range(256):
        ids = torch.randperm(len(groups), generator=generator)[:way]
        medians = [
            groups[i][torch.randperm(groups[i].numel(), generator=generator)[:shot]].quantile(0.5)
            for i in ids.tolist()
        ]
        episodes.append(torch.stack(medians).max())
    return torch.stack(episodes)


def session_threshold(scores, labels, shot, way, seed, quantile):
    if not 0 <= quantile <= 1:
        raise ValueError("RD quantile must lie in [0, 1].")
    return float(session_scores(scores, labels, shot, way, seed).quantile(
        quantile, interpolation="higher"))


class VisualTail(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, prefix):
        if prefix.ndim == 4:
            return pool_source_views(torch.stack([
                self.visual.forward_from_reference_prefix(prefix[:,view]) for view in range(prefix.size(1))],dim=1))
        return self.visual.forward_from_reference_prefix(prefix)


def pool_source_views(features):
    """Each source contributes one direction regardless of its deterministic view count."""
    if features.ndim != 3 or features.size(1) < 1 or not torch.isfinite(features).all():
        raise ValueError("Source views must be finite [sources,views,dimensions] features.")
    return F.normalize(F.normalize(features.float(),dim=-1).mean(1),dim=-1)


def _episode_logits(tail, parameters, prefix, support_prefix, base_bank, class_ids, metric=None,
                    prior=None, alpha=0.0, relation_graph=None, relation_weight=None):
    current = dict(tail.named_parameters())
    weights = {name: value.to(current[name].dtype) for name, value in parameters.items()}
    if prefix is support_prefix:
        # Share the canonical forward between the differentiable query and
        # the detached Support. Only the additional views need another pass.
        canonical = prefix[:, 0] if prefix.ndim == 4 else prefix
        raw = functional_call(tail, weights, (canonical,)).float()
        features = F.normalize(raw, dim=-1)
        support = features.detach()
        if prefix.ndim == 4:
            with torch.no_grad():
                views = [raw.detach()] + [functional_call(tail, weights, (view,))
                                     for view in prefix[:, 1:].unbind(1)]
                support = F.normalize(pool_source_views(torch.stack(views, dim=1)), dim=-1)
    else:
        with torch.no_grad():
            support = F.normalize(functional_call(tail, weights, (support_prefix,)).float(), dim=-1)
        features = F.normalize(functional_call(tail, weights, (prefix,)).float(), dim=-1)
    novel = F.normalize(support.reshape(class_ids.numel(), -1, support.size(-1)).mean(1), dim=-1)
    # Only the pseudo-novel classes replace the matching deployed Base slots.
    if prior is not None:
        novel = F.normalize((1 - alpha) * novel + alpha * prior, dim=-1)
    bank = base_bank.index_copy(0, class_ids, novel.detach())
    if relation_graph is not None:
        bank = transfer_visual_prototypes(bank, relation_graph, relation_weight, metric)
    return 100.0 * (metric_unit(features, metric) @ metric_unit(bank, metric).T)


def fit_expert_template(visual, block_id, adapter, support, query, bank, *,
                        shot, way, episodes, inner_lr, outer_lr, seed, metric=None,
                        inner_steps=1, old_query_weight=1.0, semantic=None, visual_prior=None,
                        alpha=0.0, temperature=0.07, top_k=5,
                        relation_graph=None, relation_weight=None):
    """FOMAML on untouched Base sources, using the deployed tail and one virtual expert."""
    if (relation_graph is None) != (relation_weight is None):
        raise ValueError("Meta-training requires both the graph and its frozen transformation.")
    if (not 1 <= way <= bank.size(0) or support.size(1) < shot
            or episodes < 1 or inner_steps < 1 or old_query_weight < 0
            or not all(math.isfinite(v) for v in (inner_lr, outer_lr, old_query_weight))
            or support.size(0) != bank.size(0) or query.size(0) != bank.size(0)):
        raise ValueError("Meta-episode shot/way exceed the independent Base pools.")
    generator = torch.Generator().manual_seed(seed)
    tail = VisualTail(visual)
    expert_id = adapter.add_expert(1, anchor_expert_id=0)
    try:
        adapter.freeze_all()
        expert = adapter.experts[expert_id]
        prefix_name = f"visual.transformer.resblocks.{block_id}.moe_adapter.experts.{expert_id}."
        template = {
            prefix_name + name: value.detach().float().clone().requires_grad_(True)
            for name, value in expert.named_parameters()
        }
        optimizer = torch.optim.AdamW(list(template.values()), lr=outer_lr, weight_decay=0.0)
        query_accuracies = []
        for _ in range(episodes):
            indices = torch.randperm(bank.size(0), generator=generator)[:way].to(bank.device)
            prior = None
            if semantic is not None:
                available = torch.ones(bank.size(0), device=bank.device, dtype=torch.bool)
                available[indices] = False
                candidates = available.nonzero(as_tuple=False).flatten()
                if candidates.numel() < 1 or visual_prior is None:
                    raise ValueError("Meta calibration requires eligible Base visual priors.")
                similarity = semantic[indices] @ semantic[candidates].T
                neighbors = torch.argsort(similarity, dim=1, descending=True, stable=True)[:, :min(top_k, len(candidates))]
                weights = F.softmax(similarity.gather(1, neighbors) / temperature, dim=1)
                prior = F.normalize((weights[..., None] * visual_prior[candidates[neighbors]]).sum(1), dim=-1)
            support_rows = torch.randperm(support.size(1), generator=generator)[:shot]
            selected_support = support[indices.cpu()[:, None], support_rows].flatten(0, 1).to(bank.device)
            query_row = int(torch.randint(query.size(1), (1,), generator=generator))
            selected_query = query[indices.cpu(), query_row].to(bank.device)
            fast = {name: value.detach().clone().requires_grad_(True) for name, value in template.items()}
            support_targets = indices.repeat_interleave(shot)
            for _ in range(inner_steps):
                # Deployment classifies one query view against complete pooled
                # Support prototypes. Do the same here; only Query needs gradients.
                logits = _episode_logits(tail, fast, selected_support, selected_support,
                                         bank, indices, metric, prior, alpha, relation_graph, relation_weight)
                inner_grads = torch.autograd.grad(F.cross_entropy(logits, support_targets), tuple(fast.values()))
                fast = {
                    name: (value - inner_lr * grad).detach().requires_grad_(True)
                    for (name, value), grad in zip(fast.items(), inner_grads)
                }
            remaining = torch.ones(bank.size(0), device=bank.device, dtype=torch.bool)
            remaining[indices] = False
            old_ids = remaining.nonzero(as_tuple=False).flatten()
            if old_query_weight > 0 and old_ids.numel():
                permutation = torch.randperm(old_ids.numel(), generator=generator)[:way].to(old_ids.device)
                old_ids = old_ids[permutation]
                old_prefix = query[old_ids.cpu(), query_row].to(bank.device)
                selected_query = torch.cat((selected_query, old_prefix))
            # All outer queries use the same fast weights and Support bank.
            outer_logits = _episode_logits(tail, fast, selected_query, selected_support,
                                           bank, indices, metric, prior, alpha, relation_graph, relation_weight)
            logits = outer_logits[:way]
            objective = F.cross_entropy(logits, indices)
            if old_query_weight > 0 and old_ids.numel():
                old_loss = F.cross_entropy(outer_logits[way:], old_ids)
                objective = (objective + old_query_weight * old_loss) / (1 + old_query_weight)
            outer_grads = torch.autograd.grad(objective, tuple(fast.values()))
            optimizer.zero_grad(set_to_none=True)
            for value, grad in zip(template.values(), outer_grads):
                value.grad = grad.detach()
            norm = torch.nn.utils.clip_grad_norm_(list(template.values()), 1.0, error_if_nonfinite=True)
            optimizer.step()
            query_accuracies.append(float(logits.detach().argmax(1).eq(indices).float().mean()))
        print(f"=> [FOMAML][B{block_id}] episodes={episodes} shot={shot} "
              f"query_acc={100 * sum(query_accuracies) / episodes:.2f} last_grad_norm={float(norm):.6g}")
        return {name[len(prefix_name):]: value.detach().cpu() for name, value in template.items()}
    finally:
        adapter.remove_newest_expert()


@torch.no_grad()
def capture_birth_targets(visual, prefixes):
    """Store layer CLS features and routing probabilities in birth topology order."""
    batches = []
    for prefix in prefixes.split(16):
        _, auxiliary = visual.forward_from_reference_prefix(prefix, return_moe_aux=True)
        batches.append([
            (F.normalize(aux["block_cls_out"].float(), dim=-1).cpu().half(),
             aux["route_weights"].detach().cpu().half())
            for aux in auxiliary
        ])
    return [
        {"features": torch.cat(features), "probabilities": torch.cat(probabilities)}
        for features, probabilities in (zip(*layer) for layer in zip(*batches))
    ]


def validate_birth_targets(record, adapters, session):
    if not isinstance(record, dict) or not isinstance(record.get("birth_targets"), list):
        raise ValueError(f"Session {session} lacks birth-anchor targets.")
    targets = record["birth_targets"]
    count = int(record.get("anchor_count", 0))
    if not count or len(targets) != len(adapters):
        raise ValueError(f"Session {session} has malformed birth-anchor targets.")
    for item, (block, adapter) in zip(targets, adapters):
        features, probabilities = item["features"], item["probabilities"]
        width = sum(birth <= session for birth in adapter.expert_birth_sessions)
        if (features.shape != (count, adapter.d_model) or probabilities.shape != (count, width)
                or not torch.isfinite(features).all() or not torch.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or not torch.allclose(probabilities.float().sum(1), torch.ones(count), atol=0.002)):
            raise ValueError(f"Session {session} has invalid birth targets in block {block}.")


def replay_birth_loss(visual, records, layer, batch_size, device):
    """Align current CLS and current full-pool routing with fixed historical targets."""
    counts = [int(record["anchor_count"]) for record in records]
    selected = torch.randperm(sum(counts))[:batch_size]
    batches = []
    start = 0
    for record, count in zip(records, counts):
        local = selected[(selected >= start) & (selected < start + count)] - start
        if local.numel():
            item = record["birth_targets"][layer]
            batches.append((record["prefix_tokens"][local], item["features"][local],
                            item["probabilities"][local]))
        start += count

    prefixes = torch.cat([rows[0] for rows in batches]).to(device)
    _, auxiliary = visual.forward_from_reference_prefix(prefixes, return_moe_aux=True)
    current = auxiliary[layer]
    features = F.normalize(current["block_cls_out"].float(), dim=-1)
    targets = F.normalize(torch.cat([rows[1] for rows in batches]).to(device).float(), dim=-1)
    feature_loss = (features - targets).square().sum(dim=-1).mean()

    # New columns have zero target mass. Keeping the full softmax denominator
    # penalizes historical mass transferred to experts born after the anchor.
    log_probs = F.log_softmax(current["logits"].float(), dim=-1)
    route_loss = log_probs.new_zeros(())
    start = 0
    for _, _, probabilities in batches:
        n, width = probabilities.shape
        target = probabilities.to(device).float()
        target = target / target.sum(dim=-1, keepdim=True)
        route_loss = route_loss + F.kl_div(log_probs[start:start + n, :width], target, reduction="sum")
        start += n
    return feature_loss, route_loss / start


def build_base_bank(features, labels, semantic, family, penalty, text_weight):
    """Fit one cosine direction per Base class in the encoder's original space."""
    class_count = semantic.size(0)
    membership = F.one_hot(labels, class_count).to(features.dtype)
    counts = membership.sum(0)
    if not counts.gt(0).all():
        raise ValueError("Base refinement needs at least one labeled feature per class.")
    means = membership.T @ features / counts[:, None]
    center = features.mean(dim=0)
    metric, inverse = None, None
    if family == "whiten":
        residual = features - membership @ means
        covariance = residual.T @ residual / max(features.size(0) - class_count, 1)
        eigenvalues, basis = torch.linalg.eigh(covariance)
        regularized = eigenvalues.clamp_min(0) + penalty * eigenvalues.mean().clamp_min(1e-8)
        metric = (basis * regularized.rsqrt()) @ basis.T
        inverse = (basis * regularized.sqrt()) @ basis.T
        direction = means @ metric
        semantic = semantic @ metric
    elif family == "ridge":
        residual = features - center
        scatter = residual.T @ residual
        scale = scatter.diagonal().mean().clamp_min(1e-8)
        identity = torch.eye(scatter.size(0), device=features.device, dtype=features.dtype)
        direction = torch.linalg.solve(scatter + penalty * scale * identity,
                                       residual.T @ membership).T
        semantic = semantic - center
    elif family == "centered":
        direction = means - center
        semantic = semantic - center
    else:
        direction = means
    visual = F.normalize(direction, dim=-1)
    semantic = F.normalize(semantic, dim=-1)
    bank = F.normalize((1 - text_weight) * visual + text_weight * semantic, dim=-1)
    # Store prototypes as visual directions in encoder coordinates. The
    # same fixed metric is applied to old and new classes before scoring.
    if inverse is not None:
        bank = F.normalize(bank @ inverse, dim=-1)
    return bank, metric


def metric_unit(features, metric):
    features = F.normalize(features.float(), dim=-1)
    if isinstance(metric, dict):
        center = metric["center"].to(device=features.device, dtype=features.dtype)
        matrix = metric["matrix"].to(device=features.device, dtype=features.dtype)
        features = (features - center) @ matrix
    elif metric is not None:
        features = features @ metric.to(device=features.device, dtype=features.dtype)
    return F.normalize(features, dim=-1)


@torch.no_grad()
def base_visual_direction(base_centers, metric):
    """Class-balanced common direction, estimated once from raw Base means."""
    directions = metric_unit(base_centers, metric)
    if directions.ndim != 2 or not len(directions) or not torch.isfinite(directions).all():
        raise ValueError("Expected a finite nonempty Base prototype matrix.")
    mean = directions.mean(dim=0)
    # A single class or identical prototypes do not define a contrast.
    if len(directions) < 2 or mean.square().sum() >= 1 - 1e-6:
        return torch.zeros_like(mean)
    return mean


def deployment_unit(unit_features, direction):
    """Apply the same rank-one metric to whitened queries and prototypes."""
    if direction is None:
        return unit_features
    # Do not unit-normalize the mean. Along its axis the retained scale
    # equals 1 - ||mean||^2, the dispersion of unit Base class directions.
    residual = unit_features - (unit_features @ direction[:, None]) * direction
    return F.normalize(residual, dim=-1)


def semantic_relation_graph(text_prototypes):
    """Symmetrically normalize the class-name cosine graph with self-loops."""
    text = F.normalize(text_prototypes.detach().float(), dim=-1)
    adjacency = text @ text.T + torch.eye(len(text), device=text.device, dtype=text.dtype)
    degree = adjacency.sum(dim=1)
    # Signed cosine can give a non-positive row sum. In that case use the
    # absolute degree for that node so its normalization stays real.
    degree = torch.where(degree > 1e-6, degree, adjacency.abs().sum(dim=1))
    inverse_root = degree.rsqrt()
    return inverse_root[:, None] * adjacency * inverse_root[None, :]


def transfer_visual_prototypes(visual, graph, weight, metric=None, *, start=0):
    """Learn a bounded, signed graph correction in the original CLIP coordinates."""
    nodes = F.normalize(visual.float(), dim=-1)
    # The common component dominates a dense cosine graph of fine-grained
    # classes. Propagate only between-class variation through the graph.
    message = graph[start:] @ (nodes - nodes.mean(dim=0, keepdim=True))
    return _bounded_relation(nodes[start:], message, weight, metric)


def replaced_graph_rows(visual, graph, weight, metric, rows, replacements):
    """Row i of each independently modified graph, including its changed mean."""
    nodes = F.normalize(visual.float(), dim=-1)
    new = F.normalize(replacements.float(), dim=-1)
    message = graph[rows] @ (nodes - nodes.mean(0))
    coefficient = graph[rows, rows] - graph[rows].mean(1)
    message = message + coefficient[:, None] * (new - nodes[rows])
    return _bounded_relation(new, message, weight, metric)


def _bounded_relation(nodes, message, weight, metric):
    delta = F.normalize(message, dim=-1, eps=1e-6) @ weight
    # At W=0 the map is the identity. Limit the displacement of every unit
    # prototype, including unseen classes, to 0.1 (at most 5.74 degrees).
    delta = delta / (10.0 * delta.norm(dim=-1, keepdim=True)).clamp_min(1.0)
    if metric is not None:
        # The PC-MoE metric has zero centering. Whitening changes the angle
        # of a raw correction, so bound its length relative to the prototype
        # in the actual scoring coordinates as well.
        matrix = metric["matrix"].to(nodes)
        radius = 0.05 * (nodes @ matrix).norm(dim=-1, keepdim=True).clamp_min(1e-8)
        delta = delta / ((delta @ matrix).norm(dim=-1, keepdim=True) / radius).clamp_min(1.0)
    return nodes + delta


@torch.no_grad()
def balance_visual_prototypes(bank, counts, is_base, base):
    """Match the dispersion of noisy means to the full-data Base reference.

    The v3 checkpoint retains visual anchors, independent image counts and
    the zero-centered linear metric. All estimates use only those Base data.
    Return centers in the original coordinates so metric_unit still applies
    exactly once. Neither the input bank nor the stored birth states change.
    """
    matrix = base["base_metric"]["matrix"].to(bank)
    centers = base["image_proto"].to(bank)
    reference_counts = base["support_count"].to(bank).reshape(-1)
    anchors = base["final_feature_anchors"]
    features = anchors["final_features"].to(bank)
    labels = anchors["labels"].to(bank.device).reshape(-1)
    if counts.shape != (len(bank),) or is_base.shape != counts.shape:
        raise ValueError("Support counts and Base mask must align with graph rows.")
    if len(centers) < 2:
        return bank

    # Unit vectors in the shared metric, represented before multiplying by M.
    # Hence the mean below maps to the mean of the whitened unit directions.
    norms = (centers @ matrix).norm(dim=-1, keepdim=True).clamp_min(1e-8)
    normalized = centers / norms
    prior = normalized.mean(dim=0, keepdim=True)
    spread = ((normalized - prior) @ matrix).square().sum(-1).mean()

    # Pooled within-class trace from the frozen, class-balanced anchor set.
    # A pair contributes half its squared distance. Singletons add no df.
    projected = F.normalize(features @ matrix, dim=-1)
    ids = base["class_ids"].to(bank.device).reshape(-1)
    membership = (ids[:, None] == labels[None, :]).to(bank.dtype)
    sizes = membership.sum(1, keepdim=True)
    means = membership @ projected / sizes.clamp_min(1)
    residuals = projected - membership.T @ means
    within = residuals.square().sum() / (sizes - 1).clamp_min(0).sum().clamp_min(1)
    inverse_n = reference_counts.reciprocal().mean()
    # Estimate squared length of a Base sample mean on the unit sphere.
    mean_energy = (1 - within * (1 - inverse_n)).clamp_min(0)
    between = spread * mean_energy
    excess = (counts.to(bank).reciprocal() - inverse_n).clamp_min(0)
    ratio = within * excess / between.clamp_min(1e-8)
    # Contract deviations by 1/sqrt(1 + ratio). The common positive
    # multiplier cancels in cosine, leaving only the shift along the prior.
    shift = torch.sqrt(1 + ratio) - 1
    shift = torch.where(is_base | (between <= 1e-8), 0., shift)
    # Bound this separate sampling correction to 10% in scoring space.
    shift = shift / (10 * shift * (prior @ matrix).norm()).clamp_min(1)
    return bank + (bank @ matrix).norm(dim=-1, keepdim=True) * shift[:, None] * prior


def fit_visual_relation_weight(features, labels, visual, text, *, epochs, lr, batch_size, scale, metric=None):
    """Fit W_v with labeled Base training features and the global cosine classifier."""
    graph = semantic_relation_graph(text.to(visual.device))
    features = metric_unit(features.detach(), metric)
    visual = visual.detach().float()
    weight = nn.Parameter(visual.new_zeros((visual.size(1), visual.size(1))))
    optimizer = torch.optim.AdamW([weight], lr=lr, weight_decay=0.0)
    for _ in range(epochs):
        for rows in torch.randperm(len(labels), device=labels.device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            prototypes = metric_unit(transfer_visual_prototypes(visual, graph, weight, metric), metric)
            loss = F.cross_entropy(scale * (features[rows] @ prototypes.T), labels[rows])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite Base visual relation objective.")
            loss.backward()
            optimizer.step()
    if not torch.isfinite(weight).all():
        raise FloatingPointError("Non-finite visual relation weights.")
    return weight.detach().cpu()


@torch.no_grad()
def select_base_bank(features, labels, validation, validation_labels, text, descriptions):
    """Select the Base prototype recipe using held-out training sources only."""
    best_correct = -1
    best_recipe = None
    families = [("mean", 0.0), ("centered", 0.0)]
    families += [("whiten", value) for value in (0.1, 0.3, 1.0, 3.0, 10.0)]
    families += [("ridge", value) for value in (0.3, 1.0, 3.0, 10.0)]
    for family, penalty in families:
        for name, semantic in (("text", text), ("description", descriptions)):
            for weight in (0.0, 0.15, 0.30, 0.45, 0.60):
                bank, metric = build_base_bank(features, labels, semantic, family, penalty, weight)
                logits = metric_unit(validation, metric) @ metric_unit(bank, metric).T
                correct = int(logits.argmax(dim=1).eq(validation_labels).sum())
                if correct > best_correct:
                    best_correct = correct
                    best_recipe = {"family": family, "penalty": penalty,
                                   "text_weight": weight, "semantics": name}
    return best_recipe, best_correct / validation_labels.numel()



def new_expert_activation_loss(logits, expert_id, target_mass):
    """Penalize new-expert under-activation on RD-triggered classes."""
    if not 0 < target_mass < 1:
        raise ValueError("New-expert target mass must lie strictly between zero and one.")
    log_probability = F.log_softmax(logits.float(), dim=-1)[:, expert_id]
    log_target = logits.new_tensor(target_mass, dtype=torch.float32).log()
    return F.relu(log_target - log_probability).mean()


def rd_responsibilities(adapter, features, temperature):
    """Use the same local responsibility distribution for RD fitting and statistics."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("RD responsibility temperature must be finite and positive.")
    logits, _ = adapter.routing_outputs(features)
    return F.softmax(logits.float() / temperature, dim=-1)


def base_visual_geometry_loss(features, reference):
    """Preserve relative visual similarity between distinct Base images."""
    if features.size(0) < 2:
        return features.float().sum() * 0.0
    student = F.normalize(features.float(), dim=-1)
    teacher = F.normalize(reference.detach().float(), dim=-1)
    # Exclude self-similarity, which is always one for both normalized streams.
    off_diagonal = ~torch.eye(student.size(0), dtype=torch.bool, device=student.device)
    difference = student @ student.T - teacher @ teacher.T
    return difference.square().masked_select(off_diagonal).mean()


def base_transfer_objective(features, reference, visual_bank, semantics, targets, auxiliary,
                            groups, *, text_weight, kd_weight, routing_weight):
    """Base-only teacher supervision while retaining the frozen visual representation."""
    if (not 0 <= text_weight <= 1 or kd_weight < 0 or routing_weight < 0
            or not all(math.isfinite(v) for v in (text_weight, kd_weight, routing_weight))):
        raise ValueError("Invalid Base feature-transfer objective weights.")
    features = F.normalize(features.float(), dim=-1)
    teacher = F.normalize((1-text_weight)*F.normalize(visual_bank.detach().float(),dim=-1)
                          + text_weight*F.normalize(semantics.detach().float(),dim=-1), dim=-1)
    ce = F.cross_entropy(100.*features @ teacher.T, targets)
    kd = (1-F.cosine_similarity(features, reference.detach().float(), dim=-1)).mean()
    route = features.new_zeros(())
    if routing_weight > 0:
        if not auxiliary or groups is None:
            raise ValueError("Base routing supervision requires semantic groups and router outputs.")
        route = torch.stack([F.cross_entropy(a["logits"].float(),groups[targets])
                             for a in auxiliary]).mean()
    return ce+kd_weight*kd+routing_weight*route, {"ce":ce, "kd":kd, "routing":route}


def reset_validation_descriptors(adapter):
    """Exclude held classes from RD initialization as well as its optimizer batches."""
    from models.clip.model import RepresentationDescriptor
    if any(d.is_anchored for d in adapter.descriptors):
        raise ValueError("Class-heldout Base validation requires unanchored descriptors.")
    adapter.descriptors = nn.ModuleList([
        RepresentationDescriptor(d.d_model,d.descriptor_dim,d.eps,d.buffer_size).to(
            device=d.basis.device,dtype=torch.float32) for d in adapter.descriptors])
    adapter.freeze_all()


def global_anchor_objective(current, targets, labels, prototypes, class_ids, metric, scale):
    """Keep historical embeddings and their labels under the same seen-class bank."""
    matches = labels.reshape(-1,1).eq(class_ids.reshape(1,-1))
    if (current.shape != targets.shape or current.size(0) != labels.numel()
            or not matches.sum(1).eq(1).all() or not torch.isfinite(current).all()):
        raise ValueError("Historical global-classifier replay requires aligned finite anchors and unique class slots.")
    keep = (1-F.cosine_similarity(current.float(),targets.detach().float(),dim=-1)).mean()
    logits = float(scale)*metric_unit(current,metric)@metric_unit(prototypes.detach(),metric).T
    return keep,F.cross_entropy(logits,matches.long().argmax(1))

def _visual_residual_statistics(features, labels):
    """Fit one class-balanced visual coordinate map from Base training features."""
    classes = labels.unique(sorted=True)
    if classes.numel() < 2 or features.size(0) <= classes.numel():
        raise ValueError("A shared visual metric needs multiple classes and residual samples.")
    means = torch.stack([features[labels.eq(c)].mean(0) for c in classes])
    residuals = features - means[torch.searchsorted(classes, labels)]
    covariance = residuals.T @ residuals / (len(features) - len(classes))
    eigenvalues, basis = torch.linalg.eigh(covariance)
    scale = eigenvalues.mean().clamp_min(1e-8)
    eigenvalues = eigenvalues.clamp_min(0) / scale
    return eigenvalues, basis, features.mean(0)


def shared_visual_metric(features, labels, power, ridge, centering):
    eigenvalues, basis, mean = _visual_residual_statistics(features, labels)
    matrix = (basis * (eigenvalues + ridge).pow(-power)) @ basis.T
    return {"matrix": matrix, "center": centering * mean, "version": 1}


@torch.no_grad()
def select_shared_visual_metric(features, labels, support, support_labels, query, query_labels,
                                way, seed):
    """Validate the common map with full-Support pseudo-novel classes."""
    classes = labels.unique(sorted=True)
    if not torch.equal(classes, torch.arange(len(classes), device=classes.device)):
        raise ValueError("Metric selection requires contiguous internal classifier columns.")
    if len(classes) < 2 * way:
        raise ValueError("Metric selection needs historical and pseudo-novel classes.")
    full = F.normalize(torch.stack([features[labels.eq(c)].mean(0) for c in classes]), dim=-1)
    few = F.normalize(torch.stack([support[support_labels.eq(c)].mean(0) for c in classes]), dim=-1)
    order = torch.randperm(len(classes), generator=torch.Generator().manual_seed(seed))
    records = {}
    for held in order.split(way):
        held = held.to(labels.device)
        known = ~torch.isin(labels, held)
        bank = full.index_copy(0, held, few[held])
        novel_query = torch.isin(query_labels, held)
        eigenvalues, basis, mean = _visual_residual_statistics(features[known], labels[known])
        for power in (0., .125, .25, .5, .75):
            for ridge in ((1.,) if power == 0 else (.1, .3, 1., 3., 10.)):
                for centering in (0., .5, 1.):
                    matrix = (basis * (eigenvalues + ridge).pow(-power)) @ basis.T
                    metric = {"matrix": matrix, "center": centering * mean, "version": 1}
                    predictions = (metric_unit(query, metric) @ metric_unit(bank, metric).T).argmax(1)
                    old = predictions[~novel_query].eq(query_labels[~novel_query]).float().mean()
                    new = predictions[novel_query].eq(query_labels[novel_query]).float().mean()
                    records.setdefault((power, ridge, centering), []).append(float((old + new) / 2))
    selected = max(records, key=lambda key: sum(records[key]) / len(records[key]))
    return {"family": "shared_visual", "power": selected[0], "penalty": selected[1],
            "centering": selected[2], "text_weight": 0., "semantics": "visual",
            "heldout_accuracy": sum(records[selected]) / len(records[selected])}

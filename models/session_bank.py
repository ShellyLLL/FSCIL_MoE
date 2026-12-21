"""Global supervision for real incremental sources with immutable historical scores."""
import torch
import torch.nn.functional as F

from models.pcdmoe import (base_visual_direction, deployment_unit, metric_unit,
                          semantic_relation_graph, transfer_visual_prototypes)
from models.prototype_statistics import ConditionalVisualMap


class SessionBank:
    """Cache only quantities independent of the current expert and its router."""

    def __init__(self, history, classes, prompt):
        device = prompt.device
        self.classes = torch.as_tensor(classes, device=device, dtype=torch.long)
        self.ids = torch.cat([torch.as_tensor(s["class_ids"], device=device) for s in history]
                             + [self.classes])
        if self.ids.unique().numel() != len(self.ids) or len(prompt) != len(self.classes):
            raise ValueError("Need unique class IDs and one prompt per incoming class.")
        self.text = torch.cat([s["text_features"].to(prompt) for s in history] + [prompt])
        self.graph = semantic_relation_graph(self.text)
        base = history[0]["deployment"]
        self.metric = {k: v.to(prompt) if torch.is_tensor(v) else v
                       for k, v in base["base_metric"].items()}
        self.axis = base_visual_direction(base["image_proto"].to(prompt), self.metric)
        self.weight = base["visual_relation_weight"].to(prompt)
        self.mapping = ConditionalVisualMap(history[0]["text_features"], prompt,
                                            base["statistics"], self.metric)
        banks = [s["deployment"] for s in history]
        self.old_nodes = torch.cat([b.get("estimated_proto", b["image_proto"]).to(prompt) for b in banks])
        self.old_centers = torch.cat([b["score_centers"].to(prompt) for b in banks])

    def project(self, x):
        return deployment_unit(metric_unit(x, self.metric), self.axis)

    @torch.no_grad()
    def refresh(self, cache):
        """One counterfactual bank per original. Remove its contribution even to rival rows."""
        features = cache["features"].to(self.weight)
        labels = cache["labels"].to(self.ids)
        sources = cache["source_ids"].to(self.ids)
        if not torch.equal(cache["classes"].to(self.ids), self.classes):
            raise ValueError("Support classes disagree with the text row order.")
        # The loader normally yields one vector per original. If a source is repeated,
        # pool it before counting or excluding it. No view can be a separate vote.
        unique, inverse = sources.unique(sorted=True, return_inverse=True)
        membership = unique[:, None].eq(sources)
        x = F.normalize(membership.float() @ features, dim=1)
        y = labels[membership.long().argmax(1)]
        if not torch.equal(y[inverse], labels):
            raise ValueError("A source has conflicting class labels.")
        mask = self.classes[:, None].eq(y)
        n = mask.sum(1)
        if (n == 0).any() or not mask.sum(0).eq(1).all():
            raise ValueError("Every class needs at least one independent Support image.")
        c = mask.long().argmax(0)
        k = len(self.classes)
        means = (mask.float() @ x) / n[:, None]
        nodes = self.mapping(means, n, torch.arange(k, device=x.device))
        # Zero the diagonal explicitly. Subtracting x from a rounded class sum
        # can leave a small dependency on the excluded source.
        keep = mask[c].clone()
        keep.fill_diagonal_(False)
        counts = n[c] - 1
        excluded = (keep.float() @ x) / counts.clamp_min(1)[:, None]
        replacements = F.normalize(self.mapping.prior[c], dim=1)
        valid = counts > 0
        if valid.any():
            replacements[valid] = self.mapping(excluded[valid], counts[valid], c[valid])
        if (replacements.norm(dim=1) < 1e-6).any():
            raise ValueError("Cannot construct a source-independent one-shot prior.")
        alternatives = nodes.expand(len(x), -1, -1).clone()
        alternatives[torch.arange(len(x), device=x.device), c] = replacements
        all_nodes = torch.cat((nodes[None], alternatives))
        old = self.old_nodes.expand(len(all_nodes), -1, -1)
        graph_input = torch.cat((old, all_nodes), dim=1)
        updated = transfer_visual_prototypes(graph_input, self.graph, self.weight,
                                             self.metric, start=len(self.old_nodes))
        current = self.project(updated.flatten(0, 1)).reshape_as(updated)
        return dict(global_full=torch.cat((self.old_centers, current[0])), global_ids=self.ids,
                    labels=y, source_ids=unique, exclusive_centers=current[1:],
                    session_bank=self, support_features=x, base_metric=self.metric)

    def scores(self, features, bank, rows):
        queries = self.project(features)
        old = queries @ self.old_centers.T
        new = torch.einsum("bd,bkd->bk", queries, bank["exclusive_centers"][rows])
        return torch.cat((old, new), dim=1)

    def anchor_loss(self, current, reference, labels, bank, scale):
        """Protect already-correct historical margins against all competing rows."""
        matches = labels[:, None].eq(self.ids)
        if not matches.sum(1).eq(1).all():
            raise ValueError("Historical anchor has no unique class.")
        target = matches.long().argmax(1)
        z = bank["global_full"]
        reference = reference.detach().float()
        keep = (1 - F.cosine_similarity(current.float(), reference, dim=1)).mean()
        scores = self.project(current) @ z.T
        baseline = self.project(reference) @ z.T

        def margin(values):
            return values[matches] - values.masked_fill(matches, -torch.inf).amax(1)

        prior = margin(baseline)
        drop = torch.where(prior > 0, F.relu(prior - margin(scores)), 0.)
        return keep, F.cross_entropy(scale * scores, target) + scale * drop.mean()

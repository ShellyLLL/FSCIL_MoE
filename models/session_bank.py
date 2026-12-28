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
        # The reference predates the current classes. Including them here would
        # erase the very margin loss caused by admitting the current rows.
        baseline = self.project(reference) @ self.old_centers.T

        def margin(values):
            return values[matches] - values.masked_fill(matches, -torch.inf).amax(1)

        if len(self.old_centers) < 2:
            return keep, F.cross_entropy(scale * scores, target)
        historical = matches[:, :len(self.old_centers)]
        prior = baseline[historical] - baseline.masked_fill(historical, -torch.inf).amax(1)
        drop = torch.where(prior > 0, F.relu(prior - margin(scores)), 0.)
        return keep, F.cross_entropy(scale * scores, target) + scale * drop.mean()

    def _targets(self, labels):
        matches = labels.to(self.ids).reshape(-1, 1).eq(self.ids)
        if not matches.sum(1).eq(1).all():
            raise ValueError("Each training label must identify exactly one visual center.")
        return matches.long().argmax(1)

    @torch.no_grad()
    def admission_metrics(self, bank, anchor_features, anchor_labels, scale):
        """Measure a candidate against the complete current competition, before calibration."""
        x = bank["support_features"]
        scores = self.scores(x, bank, torch.arange(len(x), device=x.device))
        y = self._targets(bank["labels"])
        anchors = self.project(anchor_features) @ bank["global_full"].T
        ay = self._targets(anchor_labels)
        if (ay >= len(self.old_centers)).any():
            raise ValueError("Admission requires historical anchor labels.")
        # Each class has unit mass, even for unequal counts.
        w = y.bincount()[y].float().reciprocal()
        ce = F.cross_entropy(scale * scores, y, reduction="none")
        if not torch.isfinite(ce).all() or not torch.isfinite(anchors).all():
            raise FloatingPointError("Non-finite expert admission scores.")
        return dict(support_ce=float((ce * w).sum() / w.sum()),
                    support_correct=int(scores.argmax(1).eq(y).sum()),
                    anchor_correct=int(anchors.argmax(1).eq(ay).sum()))

    @torch.no_grad()
    def refine(self, bank, history, scale, *, prompt_tangent=False, reference_rows=None):
        """Fit one shared correction across all current visual graph rows."""
        # A paired v12 replay has its own immutable scoring history, but
        # uses exactly the same source-excluded nodes and training anchors.
        old = self.old_centers if reference_rows is None else reference_rows.to(self.old_centers)
        if old.shape != self.old_centers.shape:
            raise ValueError("Incomplete paired scoring history.")
        current = bank["global_full"][len(old):]
        refs = [s["deployment"]["final_feature_anchors"] for s in history]
        anchors = torch.cat([a["final_features"].to(old) for a in refs])
        labels = torch.cat([a["labels"].to(self.ids) for a in refs])
        old_y = self._targets(labels)
        if not torch.equal(old_y.unique(sorted=True), torch.arange(len(old), device=old.device)):
            raise ValueError("Calibration requires training anchors from every historical class.")
        support = self.project(bank["support_features"])
        new_y = self._targets(bank["labels"])
        direction = None
        if prompt_tangent:
            direction = prompt_contrast(self.text[:len(history[0]["class_ids"])],
                                        self.text[len(old):], self.metric["matrix"], self.axis)
        return fit_visual_residual(old, current, bank["exclusive_centers"], support, new_y,
                                   self.project(anchors), old_y, scale, direction=direction)


@torch.no_grad()
def prompt_contrast(base, incoming, matrix, axis):
    """Transport centered CLIP supervision to the dual of the visual metric.

    For a row image x the linear part of deployment is x M (I - aa').
    Solve M (I - aa') d' = (t - mean(t_base))' before tangent projection.
    Only training uses d. A common RMS preserves relative prompt strengths.
    """
    base, incoming, m, a = (v.detach().cpu().double() for v in (base, incoming, matrix, axis))
    contrast = F.normalize(incoming, dim=1) - F.normalize(base, dim=1).mean(0)
    transform = m - torch.outer(m @ a, a)
    direction = torch.linalg.solve(transform, contrast.T).T
    if not torch.isfinite(direction).all():
        raise FloatingPointError("Non-finite prompt contrast.")
    return direction / direction.square().sum(1).mean().sqrt().clamp_min(1e-12)


def improves_admission(before, after):
    """Use identical original images and anchors for both encoder states."""
    return (after["support_ce"] < before["support_ce"]
            and after["support_correct"] >= before["support_correct"]
            and after["anchor_correct"] >= before["anchor_correct"])


def _tangent_basis(nodes, old, scale, direction=None):
    """History mean, historical contrast projection and local competing direction.

    The same equivariant map applies to full and source-excluded visual nodes.
    The softmax is over similarities between prototypes, never test examples.
    """
    from models.prototype_statistics import base_span

    mean = old.mean(0)
    contrast = base_span(old - mean).to(old)
    projection = (nodes @ contrast) @ contrast.T
    rivals = (scale * (nodes @ old.T)).softmax(-1) @ old
    directions = torch.stack((mean.expand_as(nodes), projection, rivals), dim=-1)
    if direction is not None:
        if direction.shape != nodes.shape[1:] or not torch.isfinite(direction).all():
            raise ValueError("Need one finite prompt direction per incoming center.")
        directions = torch.cat((directions, direction.to(nodes).expand_as(nodes).unsqueeze(-1)), dim=-1)
    z = nodes.unsqueeze(-1)
    return directions - z * (directions * z).sum(-2, keepdim=True)


@torch.no_grad()
def fit_visual_residual(old, current, exclusive, support, new_y, anchors, old_y, scale, *, direction=None):
    """Class-balanced global CE with a spherical prior about the semantic graph.

    Optimize shared coefficients, never one free vector per image/class.
    Source i sees its own excluded graph for *all* incoming logits. Historical
    anchors use the complete graph. Only the complete, corrected rows persist.
    """
    import math
    from scipy.optimize import minimize

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("The cosine training scale must be positive and finite.")
    if exclusive.shape != (len(support), *current.shape) or not len(old) or not len(current):
        raise ValueError("Inconsistent source-exclusive visual bank.")
    historical = old
    old, z, loo, x, a = [p.detach().cpu().double() for p in (old, current, exclusive, support, anchors)]
    y, h = new_y.cpu().long(), old_y.cpu().long()
    if (not torch.equal(y.unique(), torch.arange(len(old), len(old) + len(z)))
            or not torch.equal(h.unique(), torch.arange(len(old)))
            or len(y) != len(x) or len(h) != len(a)):
        raise ValueError("Training sources and historical labels must cover their class banks.")
    nodes = torch.cat((z[None], loo))
    if not all(torch.isfinite(t).all() for t in (nodes, old, x, a)):
        raise FloatingPointError("Non-finite visual residual inputs.")
    if not torch.allclose(nodes.norm(dim=-1), torch.ones_like(nodes[..., 0]), atol=1e-5):
        raise ValueError("Calibration requires unit visual centers.")
    nodes = F.normalize(nodes, dim=-1)
    z, loo = nodes[0], nodes[1:]
    basis = _tangent_basis(nodes, old, scale, direction)
    # Scores = (q*z + (q*B) theta) / ||z + B theta||. Compile inner
    # products so every optimizer step is independent of the feature width.
    gram = basis.transpose(-2, -1) @ basis
    constant = torch.cat((a @ z.T, torch.einsum("nd,nkd->nk", x, loo)))
    linear = torch.cat((torch.einsum("nd,kdr->nkr", a, basis[0]),
                        torch.einsum("nd,nkdr->nkr", x, basis[1:])))
    fixed = scale * (torch.cat((a, x)) @ old.T)
    normalizer = torch.logsumexp(fixed, 1)
    fixed_max, fixed_winner = fixed.max(1)
    weights = torch.cat((h.bincount()[h], y.bincount()[y])).double().reciprocal()
    rows = torch.arange(len(y))
    target = y - len(old)
    count = len(a)

    def evaluate(theta):
        # Each tangent vector is perpendicular to its unit center.
        norm = (1. + ((gram @ theta) * theta).sum(-1)).sqrt()
        length = torch.cat((norm[0].expand(count, -1), norm[1:]))
        logits = scale * (constant + linear @ theta) / length
        true = torch.cat((fixed[torch.arange(count), h], logits[count:][rows, target]))
        ce = (torch.logaddexp(normalizer, torch.logsumexp(logits, 1)) - true) * weights
        # Negative log density of a von Mises-Fisher prior with concentration
        # equal to the cosine scale. Zero displacement recovers the input rows.
        penalty = scale * (1. - norm[0].reciprocal()).sum()
        return ce.sum() + penalty, ce[count:].sum(), logits

    def objective(values):
        with torch.enable_grad():
            theta = torch.tensor(values, dtype=torch.float64, requires_grad=True)
            loss, _, _ = evaluate(theta)
            grad, = torch.autograd.grad(loss, theta)
        return float(loss.detach()), grad.numpy()

    def correct(logits):
        best, winner = logits.max(1)
        keep = fixed_winner[:count].eq(h) & (fixed_max[:count] >= best[:count])
        hits = winner[count:].eq(target) & (best[count:] > fixed_max[count:])
        return keep, int(hits.sum())

    # Check actual published precision as well as the double-precision surrogate.
    def published_hits(full, excluded):
        bank = torch.cat((historical, full))
        protected = (scale * anchors @ bank.T).argmax(1).eq(old_y)
        scores = torch.cat((support @ bank[:len(old)].T,
                            torch.einsum("nd,nkd->nk", support, excluded)), dim=1)
        return protected, int(scores.argmax(1).eq(new_y).sum())

    final = current
    safe, original_hits = published_hits(current, exclusive)
    zero = torch.zeros(basis.size(-1), dtype=z.dtype)
    start, support_start, initial = evaluate(zero)
    protected, hits = correct(initial)
    chosen, value, support_end, end_hits = zero, start, support_start, original_hits
    result = minimize(objective, zero.numpy().copy(), method="L-BFGS-B", jac=True,
                      options={"maxiter": 60})
    if math.isfinite(result.fun) and torch.isfinite(torch.as_tensor(result.x)).all():
        # Backtrack toward the graph prior until the real support improves
        # and every previously correct training anchor remains correct.
        for step in range(16):
            trial = torch.as_tensor(result.x) * (0.5 ** step)
            cost, novel, logits = evaluate(trial)
            if cost >= start or novel >= support_start:
                continue
            keep, new_hits = correct(logits)
            if new_hits < hits or not (keep | ~protected).all():
                continue
            candidate = F.normalize(nodes + basis @ trial, dim=-1).to(current)
            retained, actual_hits = published_hits(candidate[0], candidate[1:])
            if actual_hits >= original_hits and (retained | ~safe).all() and not torch.equal(current, candidate[0]):
                chosen, value, support_end, end_hits = trial, cost, novel, actual_hits
                final = candidate[0].clone()
                break
    if not torch.isfinite(final).all():
        raise FloatingPointError("Non-finite calibrated visual rows.")
    report = dict(coefficients=chosen.tolist(), objective_before=float(start), objective_after=float(value),
                  support_ce_before=float(support_start / len(z)), support_ce_after=float(support_end / len(z)),
                  correct_before=original_hits, correct_after=end_hits, sources=len(x),
                  protected_anchors=int(safe.sum()), anchors=len(a), solver_status=int(result.status),
                  updated=chosen is not zero)
    return final, report

"""Conditional visual nodes and a shared metric for class-incremental competition."""
import math

import torch
import torch.nn.functional as F


def _semantic_weights(text, novel=None):
    """Cosine kernel regression with an unpenalized intercept and the graph's unit loop.

    Training rows use exact leave-one-class-out weights. Novel rows use all
    Base classes. Neither case needs query features or target-class images.
    """
    t = F.normalize(text.double(), dim=1)
    k = t @ t.T + torch.eye(len(t), dtype=t.dtype, device=t.device)
    precision = torch.cholesky_inverse(torch.linalg.cholesky(k))
    v = precision.sum(1)
    h = precision - torch.outer(v, v) / v.sum()
    if novel is not None:
        return (F.normalize(novel.to(t), dim=1) @ t.T) @ h + v / v.sum()
    weights = -h / h.diagonal()[:, None]
    return weights.fill_diagonal_(0)


def _oas(cov, n):
    """Oracle approximating shrinkage towards an isotropic covariance."""
    d = len(cov)
    trace, norm2 = cov.trace(), cov.square().sum()
    den = (n + 1) * (norm2 - trace.square() / d)
    rho = ((norm2 + trace.square()) / den.clamp_min(torch.finfo(cov.dtype).tiny)).clamp(max=1)
    return (1 - rho) * cov + (rho * trace / d) * torch.eye(d, device=cov.device, dtype=cov.dtype)


@torch.no_grad()
def fit_prototype_statistics(features, columns, means, text, metric, *, joint=False):
    """Pool all independent Base images. Keep only class means and second moments.

    Use the shared linear metric *before* final unit normalization. The small
    spectral problems are solved once on CPU in double precision.
    """
    p = means.cpu().double()
    c = len(p)
    y = columns.cpu().long()
    counts = y.bincount(minlength=c)
    if (c < 2 or len(y) != len(features) or len(y) <= c or len(counts) != c
            or (counts == 0).any() or len(text) != c):
        raise ValueError("Base statistics require aligned classes and residual degrees of freedom.")
    m = metric["matrix"].cpu().double()
    residuals = features.cpu().double() - p[y]
    within = m.T @ (residuals.T @ residuals) @ m / (len(y) - c)
    if joint:
        return fit_base_prior(p, counts, text, within, metric)
    a = _semantic_weights(text.cpu())
    errors = (p - a @ p) @ m
    # The reference is itself estimated. Subtract image noise on both
    # sides of each held-out error, including unequal Base sample counts.
    noise = counts.double().reciprocal()
    noise_scale = (noise + a.square() @ noise).mean()
    total = _oas(errors.T @ errors / c, c)
    values, basis = torch.linalg.eigh(total - noise_scale * within)
    between = (basis * values.clamp_min(0)) @ basis.T
    return dict(means=p.float(), within=within.float(), between=between.float())


@torch.no_grad()
def estimate_visual_nodes(means, counts, text, base_text, stats, metric):
    """Condition novel nodes once at birth, prior to the all-seen graph update."""
    p = means.cpu().double()
    n = counts.cpu().double().reshape(-1)
    if (len(n) != len(p) or len(text) != len(p) or not torch.isfinite(n).all()
            or (n < 1).any() or (n != n.round()).any()):
        raise ValueError("Each new visual mean needs a positive original-image count.")
    a = _semantic_weights(base_text.cpu(), text.cpu())
    prior = a @ stats["means"].cpu().double()
    b = stats["between"].cpu().double()
    w = stats["within"].cpu().double()
    m = metric["matrix"].cpu().double()
    delta = (p - prior) @ m
    adjustment = torch.zeros_like(delta)
    for count in n.unique():
        rows = n == count
        noise = w / count
        # A symmetric pseudoinverse keeps zero-noise null directions intact.
        inverse = torch.linalg.pinv(b + noise, hermitian=True, rtol=torch.finfo(torch.float32).eps)
        adjustment[rows] = delta[rows] @ inverse @ noise
    nodes = p - torch.linalg.solve(m.T, adjustment.T).T
    if not torch.isfinite(nodes).all() or (nodes.norm(dim=1) == 0).any():
        raise FloatingPointError("Invalid conditional visual prototype.")
    return F.normalize(nodes.to(means), dim=1)


@torch.no_grad()
def fit_direction_strength(features, labels, centers, direction):
    """Fit the shared axial metric on Base training examples, not evaluation logits.

    Inputs are unit vectors in the regularized within-class metric. For D=I-a mm',
    D^2=I-(2a-a^2 ||m||^2) mm'. Cache the three Gram terms for scalar fitting.
    """
    from scipy.optimize import minimize_scalar

    x, z, m = (t.detach().cpu().double() for t in (features, centers, direction))
    y = labels.cpu().long()
    energy = m @ m
    if not torch.isfinite(energy) or energy >= 1:
        raise ValueError("The Base mean direction must be finite and have norm below one.")
    if energy == 0:
        return 0.
    # Re-normalize after upcasting so near-parallel unit features retain
    # positive squared lengths even for a nearly degenerate Base bank.
    x, z = F.normalize(x, dim=1), F.normalize(z, dim=1)
    gram, xm, zm = x @ z.T, x @ m, z @ m
    outer = torch.outer(xm, zm)

    def risk(a):
        factor = 2 * a - a * a * energy
        scores = (gram - factor * outer) / torch.sqrt(
            (1 - factor * xm.square())[:, None] * (1 - factor * zm.square())[None, :])
        return float(F.cross_entropy(100 * scores, y))

    opt = minimize_scalar(risk, bounds=(0., 1.), method="bounded")
    if not opt.success or not math.isfinite(opt.fun):
        raise FloatingPointError("Base metric optimization failed.")
    return float(min((0., 1., opt.x), key=risk))


def base_span(centers):
    """Orthonormal basis for the frozen Base rows, including rank-deficient banks."""
    b = centers.detach().cpu().double()
    _, singular, vh = torch.linalg.svd(b, full_matrices=False)
    return vh[singular > singular[0] * max(b.shape) * torch.finfo(b.dtype).eps].T.contiguous()


def competition_unit(rows, basis, scale):
    """One linear metric for every image and class, followed by cosine normalization."""
    if scale == 1.0:
        return rows
    parallel = (rows @ basis) @ basis.T
    return F.normalize(parallel + scale * (rows - parallel), dim=1)


def _base_energy(adapted, metric):
    if "base_centers" in metric:
        # Projection onto the nearest positive class ray. A mixture of
        # weak matches to many Base classes need not be a good match.
        cosine = adapted @ metric["base_centers"].T
        return cosine.amax(-1, keepdim=True).clamp(0, 1).square()
    return (adapted @ metric["basis"]).square().sum(-1, keepdim=True).clamp(0, 1)


def _joint_unit(adapted, reference, energy):
    # Both blocks have unit norm. Retain the fraction of adapted energy
    # explained by Base and use the remaining energy for the frozen view.
    return F.normalize(torch.cat((energy.sqrt() * adapted,
                                  (1 - energy).sqrt() * reference), dim=-1), dim=-1)


def joint_visual_features(adapted, reference, metric):
    """One class-independent embedding. No text, labels or batch statistics."""
    energy = _base_energy(adapted, metric)
    frozen = F.normalize((reference.float() - metric["center"]) @ metric["matrix"], dim=1)
    return _joint_unit(adapted, frozen, energy)


@torch.no_grad()
def fit_joint_visual_rows(adapted, reference, columns, centers, text, *, metric=None, nearest=False):
    """Use all Base classes once, then estimate each new row on its real support.

    On Base, adapted contains the existing class-balanced training anchors.
    Thereafter adapted and reference are the pooled views of the same sources.
    """
    from models.pcdmoe import shared_visual_metric

    columns = columns.long()
    k = len(centers)
    counts = columns.bincount(minlength=k)
    if len(columns) != len(reference) or len(counts) != k or (counts == 0).any() or len(text) != k:
        raise ValueError("Joint visual calibration requires aligned, populated class rows.")
    means = torch.stack([reference[columns == i].mean(0) for i in range(k)])
    visual = F.normalize(means, dim=1)
    if metric is None:
        matrix = shared_visual_metric(reference, columns, power=.5, ridge=1., centering=0.)["matrix"]
        within = ((reference - means[columns]) @ matrix).square().sum(1).mean()
        between = ((means - means.mean(0)) @ matrix).square().sum(1).mean()
        metric = dict(matrix=matrix, center=visual.mean(0), text_center=text.mean(0),
                      dispersion=(within / between.clamp_min(1e-12)).sqrt())
        if nearest:
            metric["base_centers"] = centers
        else:
            metric["basis"] = base_span(centers).to(centers)
        energy = _base_energy(adapted, metric).mean()
    else:
        if len(adapted) != len(columns):
            raise ValueError("Adapted and reference sources disagree.")
        energies = _base_energy(adapted, metric)
        energy = torch.stack([energies[columns == i].mean(0) for i in range(k)])
    # Transport prompt contrasts through the dual of the whitening map.
    # Uncertainty of each sample mean decreases with independent source count.
    contrast = text - metric["text_center"]
    direction = torch.linalg.solve(metric["matrix"].double(), contrast.T.double()).T.float()
    # Match the query geometry before averaging. Each original has unit weight.
    samples = F.normalize((reference - metric["center"]) @ metric["matrix"], dim=1)
    observed = F.normalize(torch.stack([samples[columns == i].mean(0) for i in range(k)]), dim=1)
    uncertainty = metric["dispersion"] / counts.float().sqrt()[:, None]
    estimate = F.normalize(observed + uncertainty * F.normalize(direction, dim=1), dim=1)
    rows = _joint_unit(centers, estimate, energy)
    if not torch.isfinite(rows).all() or (rows.norm(dim=1) < .9999).any():
        raise FloatingPointError("Invalid joint visual centers.")
    return rows, metric


@torch.enable_grad()
def fit_competition_scale(centers, n_base, features, labels, positives, max_temperature):
    """Fit the complement scale on training images only. Labels are birth-order columns.

    Compare the positive with the hardest rival in each of the two groups
    (Base and incremental). Each class has unit mass. Discard temperature
    after fitting, and use the same cosine score for all classes.
    """
    from scipy.optimize import minimize, minimize_scalar

    z, x, p = (v.detach().cpu().double() for v in (centers, features, positives))
    y = labels.cpu().long()
    q = base_span(z[:n_base])
    if q.shape[1] == z.shape[1] or not (y >= n_base).any() or not (y < n_base).any():
        return 1.0
    # Cache the two Gram terms. Fitting requires no model calls or D-by-D gradients.
    u, v, w = x @ q, z @ q, p @ q
    cross = u @ v.T
    own = (u * w).sum(1)
    norm = torch.cat([a.square().sum(1) for a in (u, v, w)])
    norm_all = torch.cat([a.square().sum(1) for a in (x, z, p)])
    residual = (norm_all - norm).clamp_min(0)
    other = x @ z.T - cross
    own_other = (x * p).sum(1) - own
    columns = torch.arange(len(z))
    rivals = (y[:, None] != columns)
    groups = torch.stack((rivals & (columns < n_base), rivals & (columns >= n_base)))
    present = groups.any(-1)
    counts = y.bincount()[y]

    def margins(t):
        weight = (2 * t).exp()
        lengths = (norm + weight * residual).clamp_min(1e-24).sqrt()
        nx, nz, npos = lengths.split([len(x), len(z), len(p)])
        scores = (cross + weight * other) / nz
        rival = scores.unsqueeze(0).masked_fill(~groups, -torch.inf).amax(2)
        positive = (own + weight * own_other) / npos
        # Missing rival groups (e.g. a one-way session) have zero loss.
        return (rival.masked_fill(~present, 0.) - positive) / nx

    def risk(d, tau):
        return (F.softplus(d * tau).masked_fill(~present, 0.) / counts).sum()

    # Profile temperature at identity first so a temperature-only improvement
    # cannot be mistaken for a better visual metric.
    initial = margins(x.new_zeros(()))
    max_temperature = max(1., float(max_temperature))
    temp = minimize_scalar(lambda tau: float(risk(initial, tau)),
                           bounds=(1., float(max_temperature)), method="bounded")
    if not math.isfinite(temp.fun):
        raise FloatingPointError("Invalid training margins in competition metric.")

    def objective(params):
        values = torch.tensor(params, dtype=torch.double, requires_grad=True)
        t, log_tau = values.unbind()
        loss = risk(margins(t), log_tau.exp()) + t.square()
        return float(loss.detach()), torch.autograd.grad(loss, values)[0].numpy()

    # Outside this interval the identity already wins on the penalty alone.
    bound = math.sqrt(temp.fun)
    if not bound:
        return 1.0
    fitted = minimize(objective, [0., math.log(temp.x)], jac=True, method="L-BFGS-B",
                      bounds=[(-bound, bound), (0., math.log(max_temperature))])
    if not fitted.success or not fitted.fun < temp.fun:
        return 1.0
    return math.exp(float(fitted.x[0]))


@torch.no_grad()
def fit_base_prior(means, counts, text, within, metric):
    """Fit class covariance on ALL Base means at once. No held-out or relabeled classes.

    In class space the covariance is a mixture of the text Gram and identity.
    Match its trace-normalized, centered Gram to that of the visual means,
    subtracting the finite-sample noise of the Base means first. In feature
    space estimate the residual covariance by generalized least squares.
    """
    p, w, t = (x.detach().cpu().double() for x in (means, within, text))
    t = F.normalize(t, dim=1)
    n = counts.detach().cpu().double().reshape(-1)
    c = len(p)
    if c < 1 or len(t) != c or len(n) != c or not torch.isfinite(n).all() or (n < 1).any():
        raise ValueError("Invalid Base classes or counts in semantic covariance.")
    if c == 1:
        # There is no between-class contrast. Do not infer a text relation.
        return dict(means=p.float(), within=w.float(), between=w.float(), semantic_mix=0.)
    m = metric["matrix"].cpu().double()
    eye = torch.eye(c, dtype=p.dtype)
    h = eye - 1 / c
    x = (p - p.mean(0)) @ m
    k = t @ t.T
    observed = x @ x.T - w.trace() * (h / n) @ h
    contrast = h @ k @ h
    isotropic = h / (c - 1)
    slope = contrast / contrast.trace().clamp_min(1e-12) - isotropic
    mix = 0.
    if observed.trace() > 0 and contrast.trace() > 1e-12 and slope.square().sum() > 1e-12:
        frac = (((observed / observed.trace() - isotropic) * slope).sum()
                / slope.square().sum()).clamp(0., 1.)
        # Undo the trace normalization and leave a numerical ridge for duplicate prompts.
        mix = float(frac * (c - 1) / (frac * (c - 1) + (1 - frac) * contrast.trace()))
        mix = min(mix, 1. - math.sqrt(torch.finfo(torch.float32).eps))
    precision = torch.cholesky_inverse(torch.linalg.cholesky(mix * k + (1 - mix) * eye))
    u = precision.sum(1)
    restricted = precision - torch.outer(u, u) / u.sum()
    covariance = (x.T @ restricted @ x - (restricted.diag() / n).sum() * w) / (c - 1)
    values, vectors = torch.linalg.eigh((covariance + covariance.T) * .5)
    between = _oas((vectors * values.clamp_min(0)) @ vectors.T, c - 1)
    return dict(means=p.float(), within=w.float(), between=between.float(), semantic_mix=mix)


class ConditionalVisualMap:
    """Compile the fixed Base prior once per real session, then refresh only observed means."""

    @torch.no_grad()
    def __init__(self, base_text, text, stats, metric):
        t = F.normalize(base_text.detach().cpu().double(), dim=1)
        novel = F.normalize(text.detach().cpu().double(), dim=1)
        a = stats["semantic_mix"]
        k = a * (t @ t.T) + (1 - a) * torch.eye(len(t), dtype=t.dtype)
        cross = a * (novel @ t.T)
        inv = torch.cholesky_inverse(torch.linalg.cholesky(k))
        weights = cross @ inv
        u = inv.sum(1)
        remainder = 1. - weights.sum(1)
        # Unknown constant mean: affine prediction and its kriging variance.
        variance = 1. - (weights * cross).sum(1) + remainder.square() / u.sum()
        weights = weights + torch.outer(remainder, u / u.sum())
        self.prior = (weights @ stats["means"].cpu().double()).to(text.device, torch.float32)
        self.variance = variance.to(self.prior).clamp_min(0.)
        b = stats["between"].cpu().double()
        w = stats["within"].cpu().double()
        m = metric["matrix"].cpu().double()
        # With no measurable between-class signal, an unconditional prior
        # would map all novel classes to the same point. Retain the observations.
        if not torch.count_nonzero(b):
            w = torch.zeros_like(w)
        # Simultaneously diagonalize B and W in the range of B+W; preserve
        # the observation in their joint nullspace. No per-image matrix inverse.
        vals, vecs = torch.linalg.eigh(b + w)
        keep = vals > vals.max().clamp_min(0) * torch.finfo(torch.float32).eps
        white = vecs[:, keep] / vals[keep].sqrt()
        d, rot = torch.linalg.eigh(white.T @ w @ white)
        q = white @ rot
        self.noise = d.clamp(0., 1.).to(self.prior)
        self.left = (m @ q).to(self.prior)
        self.right = torch.linalg.solve(m.T, (q.T @ (w+b)).T).T.to(self.prior)

    def __call__(self, means, counts, rows):
        n = counts.to(means).reshape(-1, 1)
        if (len(means) != len(n) or len(rows) != len(n) or not torch.isfinite(n).all()
                or (n < 1).any() or (n != n.round()).any()):
            raise ValueError("One positive original-image count per conditional node required.")
        ratio = self.noise / (self.noise + (1 - self.noise) * n * self.variance[rows, None]).clamp_min(1e-12)
        nodes = means - (((means - self.prior[rows]) @ self.left) * ratio) @ self.right
        if not torch.isfinite(nodes).all() or (nodes.norm(dim=1) < 1e-8).any():
            raise FloatingPointError("Degenerate semantic conditional visual estimate.")
        return F.normalize(nodes, dim=1)

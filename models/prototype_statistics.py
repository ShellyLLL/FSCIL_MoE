"""Base-only uncertainty estimates for the visual nodes of the semantic graph."""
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
def fit_prototype_statistics(features, columns, means, text, metric):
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

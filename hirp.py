"""HiRP on frozen graph and class-text features (Algorithm 1)."""

import torch
import torch.nn.functional as F


def _cg(apply, rhs):
    """Solve G x = rhs without forming G."""
    x = torch.zeros_like(rhs)
    r = p = rhs
    rr = r.square().sum()
    threshold = rr.clamp_min(1e-30) * 1e-10
    for _ in range(12):
        gp = apply(p)
        alpha = rr / (p * gp).sum().clamp_min(1e-30)
        x = x + alpha * p
        r = r - alpha * gp
        next_rr = r.square().sum()
        if next_rr <= threshold:
            break
        p = r + (next_rr / rr) * p
        rr = next_rr
    return x


def _shrink(w, delta, divergence, limit):
    if divergence(w + delta) <= limit:
        return w + delta
    lo, hi = 0., 1.
    for _ in range(48):
        mid = (lo + hi) / 2
        if divergence(w + mid * delta) <= limit:
            lo = mid
        else:
            hi = mid
    return w + lo * delta


class _Task:
    def __init__(self, w, sources, text, old, scale):
        self.rows = torch.cat(sources)
        self.weights = torch.cat([
            x.new_full((len(x),), 1 / (len(sources) * len(x))) for x in sources
        ])
        self.text = text
        self.old = old
        self.scale = scale
        self.anchor = self.log_response(w)

    def logits(self, x, w):
        return self.scale * F.normalize(x @ w.T, dim=1) @ self.text.T

    def log_response(self, w):
        if not self.old:
            return None
        scores = self.logits(self.rows, w).double()
        old, new = scores[:, :self.old], scores[:, self.old:]
        groups = torch.stack((old.logsumexp(1), new.logsumexp(1)), dim=1)
        return groups.log_softmax(1), old.log_softmax(1)

    def kl(self, reference, w):
        if not self.old:
            return w.new_zeros(())
        # KL chain rule: old vs. new mass, then conditional old classes.
        groups, old = reference
        new_groups, new_old = self.log_response(w)
        between = (groups.exp() * (groups - new_groups)).sum(1)
        within = (old.exp() * (old - new_old)).sum(1)
        loss = between + groups[:, 0].exp() * within
        return (self.weights.double() * loss).sum().clamp_min(0)

    def metric(self, w):
        """Damped Fisher at the current iterate, with equal weight per source."""
        if not self.old:
            return lambda v: 0.01 * v

        h = self.rows @ w.T
        length = h.norm(dim=1, keepdim=True).clamp_min(1e-8)
        unit = h / length
        z = self.logits(self.rows, w)
        old, new = z[:, :self.old], z[:, self.old:]
        q = z.softmax(1)[:, :self.old].sum(1, keepdim=True)
        p = old.softmax(1)
        contrast = torch.cat((p, -new.softmax(1)), 1)

        def normalize_jacobian(v):
            return (v - unit * (unit * v).sum(1, keepdim=True)) / length

        def apply(v):
            dz = self.scale * normalize_jacobian(self.rows @ v.T) @ self.text.T
            # Between-group competition and conditional old-class distinctions.
            gap = (dz * contrast).sum(1, keepdim=True)
            response = q * (1 - q) * gap * contrast
            do = dz[:, :self.old]
            response[:, :self.old] += q * p * (do - (p * do).sum(1, keepdim=True))
            dh = self.scale * (response * self.weights[:, None]) @ self.text
            return normalize_jacobian(dh).T @ self.rows + 0.01 * v
        return apply

    @torch.no_grad()
    def update(self, w, grad, step=0.002, radius=0.1):
        local_limit, task_limit = step**2 / 2, radius**2 / 2
        current = self.log_response(w)

        def local_kl(x):
            return self.kl(current, x)

        def task_kl(x):
            return self.kl(self.anchor, x)

        drift = task_kl(w)
        if drift > task_limit * (1 + 1e-5):
            raise RuntimeError("Readout exceeds the task KL budget")

        metric = self.metric(w)
        v = _cg(metric, grad)
        delta = -step * v / (grad * v).sum().clamp_min(1e-20).sqrt()
        if drift >= 0.95 * task_limit:
            with torch.enable_grad():
                x = w.detach().requires_grad_()
                normal, = torch.autograd.grad(task_kl(x), x)
            outward = (normal * delta).sum()
            u = _cg(metric, normal)
            denom = (normal * u).sum()
            if outward > 0 and denom > 1e-20:
                tangent = delta - (outward / denom) * u
                size = (tangent * metric(tangent)).sum().clamp_min(0).sqrt()
                if size > 1e-12:
                    tangent = tangent * step / size
                    # Leave room for curvature by stepping slightly inward.
                    trial = tangent - (tangent * metric(tangent)).sum() / denom * u
                    norm = (trial * metric(trial)).sum().clamp_min(0).sqrt()
                    trial = trial * (step / norm).clamp_max(1)
                    if (trial * grad).sum() < 0:
                        delta = trial

        proposal = _shrink(w, delta, local_kl, local_limit)
        proposal = _shrink(w, proposal - w, task_kl, task_limit)
        if not (proposal.isfinite().all() and local_kl(proposal) <= local_limit * 1.0001
                and task_kl(proposal) <= task_limit * 1.0001):
            raise RuntimeError("Proposed update failed a KL or finiteness check")
        return proposal


def _sample_evenly(x, count):
    idx = torch.linspace(0, len(x) - 1, min(count, len(x))).round().long()
    return x[idx]


def _compress(external, tasks):
    external = _sample_evenly(external, 512)
    budget = 1024 - len(external)
    total = sum(map(len, tasks))
    if total <= budget:
        return [external, *tasks]
    quotas = [budget * len(x) for x in tasks]
    counts = [q // total for q in quotas]
    if budget >= len(tasks):
        counts = [max(1, n) for n in counts]
    order = sorted(range(len(tasks)), key=lambda i: -(quotas[i] % total))
    while sum(counts) > budget:
        largest = max(order, key=counts.__getitem__)
        counts[largest] -= 1
    for i in order:
        if sum(counts) >= budget:
            break
        if counts[i] < len(tasks[i]):
            counts[i] += 1
    return [external] + [_sample_evenly(x, n) for x, n in zip(tasks, counts) if n]


class HiRP:
    """Shared readout with a fixed unlabeled support during each task."""

    def __init__(self, weight, reference, scale, seed=88):
        self.weight = weight.detach().clone()
        self.sources = [_sample_evenly(reference.detach(), 1024)]
        self.text = weight.new_empty((0, weight.size(0)))
        self.scale = float(scale)
        self.seed = seed
        self.stage = 0

    def fit_task(self, features, labels, new_text):
        """Append new classes in global ID order. Labels index all seen classes."""
        self.stage += 1
        old = len(self.text)
        self.text = torch.cat((self.text, F.normalize(new_text.detach(), dim=1)))
        task = _Task(self.weight, self.sources, self.text, old, self.scale)
        rng = torch.Generator().manual_seed(self.seed + 100000 * self.stage)
        for _ in range(3):
            for idx in torch.randperm(len(features), generator=rng).split(16):
                w = self.weight.detach().requires_grad_()
                scores = task.logits(features[idx].detach(), w)
                loss = F.cross_entropy(scores, labels[idx], label_smoothing=0.2)
                grad, = torch.autograd.grad(loss, w)
                self.weight = task.update(self.weight, grad)

        rng.manual_seed(self.seed + 300000 * self.stage)
        idx = torch.randperm(len(features), generator=rng)[:512]
        self.sources = _compress(self.sources[0], [*self.sources[1:], features[idx].detach()])

    @torch.no_grad()
    def predict(self, features):
        projected = F.normalize(features @ self.weight.T, dim=1)
        return (self.scale * projected @ self.text.T).argmax(1)

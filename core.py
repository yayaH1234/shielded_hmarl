"""core.py -- pieces shared by the experiment's modules.

Geometry    seg_seg: closest points of two segments (Ericson 2004), i.e. the clearance of two shafts; seg_seg_f and
            seg_point_f, the same on Python floats (bit for bit; used per step); seg_seg_many, batched.
Shield      the decentralized shaft-level filter (barrier rows + verified one-step backup).
Learning    mlp, soft_update, stack, set_seed, torch_load (torch is imported only inside them), the
            replay buffer with prioritized sampling and near-miss boost (numpy only), and train_scenario,
            the seed blocks that keep training scenarios of different seeds and streams apart.
Statistics  Wilson interval, exact McNemar test, Newcombe interval for a paired difference, Wilcoxon,
            Holm adjustment, two-level (seeds, then episodes) bootstrap of a paired difference with its test,
            the seed-level bootstrap test of per-seed values, rolling mean, first crossing of a success threshold.
Diagnostics training_check (underfitting: success, safety events or return still improving when training
            stopped), next_budget (training to convergence: budgets extended while still improving, up to a
            cap), generalization (overfitting: training scenarios against held-out ones), verdict lines.
Outputs     CSV, LaTeX macros, provenance records, parallel map over worker processes, figure style.

Importing this module needs numpy only.
"""
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# ================================================================== geometry
def unit(v, eps=1e-9):
    """v / |v|, or zeros when v is (nearly) zero."""
    v = np.asarray(v, dtype=float)
    n = math.sqrt(float(v @ v))
    return v / n if n > eps else np.zeros_like(v)


def clip_norm(v, m=1.0):
    """A copy of v, scaled down to norm m when longer."""
    v = np.array(v, dtype=float)
    n = math.sqrt(float(v @ v))
    return v * (m / n) if n > m else v


def seg_seg(p1, q1, p2, q2, eps=1e-12):
    """Closest points of segments p1-q1 and p2-q2 (Ericson 2004, Real-Time Collision Detection, 5.1.9).
    Returns (s, t, c1, c2, dist) with c1 = p1 + s (q1 - p1) and c2 = p2 + t (q2 - p2). For a shaft
    given from trocar to tip, s runs from 0 at the trocar to 1 at the tip."""
    p1, q1, p2, q2 = (np.asarray(x, dtype=float) for x in (p1, q1, p2, q2))
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    if a <= eps and e <= eps:
        s = t = 0.0
    elif a <= eps:
        s, t = 0.0, min(1.0, max(0.0, f / e))
    else:
        c = float(d1 @ r)
        if e <= eps:
            s, t = min(1.0, max(0.0, -c / a)), 0.0
        else:
            b = float(d1 @ d2)
            den = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / den)) if den > eps * a * e else 0.0
            tn = b * s + f
            if tn < 0.0:
                s, t = min(1.0, max(0.0, -c / a)), 0.0
            elif tn > e:
                s, t = min(1.0, max(0.0, (b - c) / a)), 1.0
            else:
                t = tn / e
    c1, c2 = p1 + s * d1, p2 + t * d2
    w = c1 - c2
    return s, t, c1, c2, math.sqrt(float(w @ w))


def seg_seg_f(p1, q1, p2, q2, eps=1e-12):
    """seg_seg on Python floats (inputs: any 3-sequences): the same operations in the same order, so the same
    values bit for bit (selftest.py checks it), at a third of the cost for one pair. Returns (s, t, c1, c2, dist)
    with c1, c2 as tuples."""
    p1x, p1y, p1z = p1[0], p1[1], p1[2]
    p2x, p2y, p2z = p2[0], p2[1], p2[2]
    d1x, d1y, d1z = q1[0] - p1x, q1[1] - p1y, q1[2] - p1z
    d2x, d2y, d2z = q2[0] - p2x, q2[1] - p2y, q2[2] - p2z
    rx, ry, rz = p1x - p2x, p1y - p2y, p1z - p2z
    a = d1x * d1x + d1y * d1y + d1z * d1z
    e = d2x * d2x + d2y * d2y + d2z * d2z
    f = d2x * rx + d2y * ry + d2z * rz
    if a <= eps and e <= eps:
        s = t = 0.0
    elif a <= eps:
        s, t = 0.0, min(1.0, max(0.0, f / e))
    else:
        c = d1x * rx + d1y * ry + d1z * rz
        if e <= eps:
            s, t = min(1.0, max(0.0, -c / a)), 0.0
        else:
            b = d1x * d2x + d1y * d2y + d1z * d2z
            den = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / den)) if den > eps * a * e else 0.0
            tn = b * s + f
            if tn < 0.0:
                s, t = min(1.0, max(0.0, -c / a)), 0.0
            elif tn > e:
                s, t = min(1.0, max(0.0, (b - c) / a)), 1.0
            else:
                t = tn / e
    c1 = (p1x + s * d1x, p1y + s * d1y, p1z + s * d1z)
    c2 = (p2x + t * d2x, p2y + t * d2y, p2z + t * d2z)
    wx, wy, wz = c1[0] - c2[0], c1[1] - c2[1], c1[2] - c2[2]
    return s, t, c1, c2, math.sqrt(wx * wx + wy * wy + wz * wz)


def seg_seg_many(p1, q1, p2, q2, eps=1e-12):
    """seg_seg for many segment pairs at once: arrays (..., 3) that broadcast against each other. Returns (s, t, c1,
    c2, dist) as arrays, branch for branch the values of seg_seg (Ericson 2004, 5.1.9)."""
    p1, q1, p2, q2 = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (p1, q1, p2, q2)))
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    a_deg, e_deg = a <= eps, e <= eps
    a_s, e_s = np.where(a_deg, 1.0, a), np.where(e_deg, 1.0, e)
    den = a * e - b * b
    gen = den > eps * a * e
    s = np.where(gen, np.clip((b * f - c * e) / np.where(gen, den, 1.0), 0.0, 1.0), 0.0)
    tn = b * s + f
    t = tn / e_s
    low, high = tn < 0.0, tn > e
    s = np.where(low, np.clip(-c / a_s, 0.0, 1.0), np.where(high, np.clip((b - c) / a_s, 0.0, 1.0), s))
    t = np.where(low, 0.0, np.where(high, 1.0, t))
    s = np.where(e_deg & ~a_deg, np.clip(-c / a_s, 0.0, 1.0), s)       # second segment a point
    t = np.where(e_deg, 0.0, t)
    s = np.where(a_deg, 0.0, s)                                          # first segment a point
    t = np.where(a_deg & ~e_deg, np.clip(f / e_s, 0.0, 1.0), t)
    c1, c2 = p1 + s[..., None] * d1, p2 + t[..., None] * d2
    return s, t, c1, c2, np.sqrt(((c1 - c2) ** 2).sum(-1))


def seg_point(a, b, x):
    """Closest point of segment a-b to point x: (s, c, dist) with c = a + s (b - a). For a shaft given from
    trocar to tip, s runs from 0 at the trocar to 1 at the tip."""
    a, b, x = (np.asarray(v, dtype=float) for v in (a, b, x))
    d = b - a
    dd = float(d @ d)
    s = 0.0 if dd <= 1e-12 else min(1.0, max(0.0, float((x - a) @ d) / dd))
    c = a + s * d
    w = c - x
    return s, c, math.sqrt(float(w @ w))



def seg_point_f(a, b, x):
    """seg_point on Python floats (3-sequences): (s, c as a tuple, dist), the same values as seg_point."""
    ax, ay, az = a[0], a[1], a[2]
    dx, dy, dz = b[0] - ax, b[1] - ay, b[2] - az
    dd = dx * dx + dy * dy + dz * dz
    s = 0.0 if dd <= 1e-12 else min(1.0, max(0.0, ((x[0] - ax) * dx + (x[1] - ay) * dy + (x[2] - az) * dz) / dd))
    c = (ax + s * dx, ay + s * dy, az + s * dz)
    wx, wy, wz = c[0] - x[0], c[1] - x[1], c[2] - x[2]
    return s, c, math.sqrt(wx * wx + wy * wy + wz * wz)


def seg_point_many(a, b, X):
    """seg_point of one segment a-b against many points X (K, 3): (s (K,), c (K, 3), dist (K,))."""
    a, b, X = np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(X, dtype=float).reshape(-1, 3)
    d = b - a
    dd = float(d @ d)
    s = np.zeros(len(X)) if dd <= 1e-12 else np.clip(((X - a) * d).sum(1) / dd, 0.0, 1.0)
    c = a + s[:, None] * d
    return s, c, np.sqrt(((c - X) ** 2).sum(1))


# ================================================================== shield
class Shield:
    """Decentralized shaft-level safety filter (Sec. 4, Algorithm 1, Theorem 1).

    filter(U, P, T, mov, step) -> (U, intervened). U: proposed tip displacements, P: tips, T: trocars,
    all (N, 3); mov: (N,) mask of the arms that may move; step: displacement bound s.
    1. Barrier rows. For each moving arm i and every other shaft j, with h = c_ij - d_margin and
       a = max(s_i, s_min) n_ij (n_ij: unit normal between the closest points), enforce
       a.u_i >= -alpha h rho (rho = 1/2 when j also moves, else 1) by minimum-norm half-space
       projections, `sweeps` passes over all rows; then cap |u_i| at the step bound.
    2. Verified backup, arms in a fixed order. The displaced shaft, taken through `plant`, is checked
       exactly against every other shaft at its latest position (arms already processed at their new
       tips). A candidate passes when no clearance ends below min(d_hard, its value if the arm holds
       still). Candidates in order: the filtered command, a full and a half step along the escape normal
       from the nearest shaft, holding still (which always passes).
    `plant(i, p)` must be idempotent on the states it produces; then every clearance satisfies
    c(t+1) >= min(d_hard, c(t)) for any policy: from a certified start, never below d_hard.
    Keep-out zones (`zones`: list of (centre, radius R, margin m, hard floor), set by the scene) are static
    obstacles: a row a.u_i >= -alpha (h - m) with h the shaft's clearance beyond R (rho = 1), and the
    verification also keeps h at or above min(hard floor, its value if the arm holds still); the escape
    steps then leave the hazard (shaft or zone) that is closest to its hard floor. Without zones the
    filter is the one above.
    After each call, `backup` marks the arms whose filtered command failed the verification.
    """

    def __init__(self, d_margin, d_hard, alpha, plant=None, sweeps=3, s_min=0.15):
        self.d_margin, self.d_hard, self.alpha = d_margin, d_hard, alpha
        self.plant = plant if plant is not None else (lambda i, p: p)
        self.sweeps, self.s_min = sweeps, s_min
        self.backup = np.zeros(0, dtype=bool)
        self.zones = []

    def escape(self, i, p, T, Q, others):
        """Unit escape direction of arm i (tip p) from the hazard closest to its hard floor."""
        best, n = np.inf, np.zeros(3)
        for j in others:
            _, _, ci, cj, d = seg_seg_f(T[i], p, T[j], Q[j])
            if d - self.d_hard < best:
                best, n = d - self.d_hard, unit(np.subtract(ci, cj))
        for x, R, _, hard in self.zones:
            _, cp, d = seg_point_f(T[i], p, x)
            if d - R - hard < best:
                best, n = d - R - hard, unit(np.subtract(cp, x))
        return n

    def filter(self, U, P, T, mov, step):
        """(U filtered, intervened (N,)). Distances on Python floats (seg_seg_f, seg_point_f: the values of seg_seg
        and seg_point bit for bit)."""
        P = np.asarray(P, dtype=float)
        U0 = np.asarray(U, dtype=float)
        U = U0.copy()
        mov = np.asarray(mov, dtype=bool)
        arms = range(len(P))
        movers = [i for i in arms if mov[i]]
        self.backup = np.zeros(len(P), dtype=bool)
        PL, TL = P.tolist(), np.asarray(T, dtype=float).tolist()
        zones = [(np.asarray(x, dtype=float).tolist(), R, m, hard) for x, R, m, hard in self.zones]
        rows = {i: [] for i in movers}
        for i in movers:                                                   # 1. first-order rows
            for j in arms:
                if j == i:
                    continue
                s, _, ci, cj, d = seg_seg_f(TL[i], PL[i], TL[j], PL[j])
                n = unit(np.subtract(ci, cj))
                if not n.any():
                    n = unit(P[i] - P[j])
                a = max(s, self.s_min) * n
                if a.any():
                    rows[i].append((a, -self.alpha * (d - self.d_margin) * (0.5 if mov[j] else 1.0)))
            for x, R, m, _ in zones:                                       # keep-out zones (rho = 1)
                s, cp, d = seg_point_f(TL[i], PL[i], x)
                n = unit(np.subtract(cp, x))
                if n.any():
                    rows[i].append((max(s, self.s_min) * n, -self.alpha * (d - R - m)))
        for _ in range(self.sweeps):
            for i in movers:
                for a, b in rows[i]:
                    gap = b - float(a @ U[i])
                    if gap > 0.0:
                        U[i] = U[i] + gap / float(a @ a) * a
        QL = [list(x) for x in PL]                                         # 2. verified backup
        for i in movers:
            U[i] = clip_norm(U[i], step)
            others = [j for j in arms if j != i]
            hold = self.plant(i, P[i].copy()).tolist()
            floor = [min(self.d_hard, seg_seg_f(TL[i], hold, TL[j], QL[j])[4]) for j in others]
            zfloor = [min(hard, seg_point_f(TL[i], hold, x)[2] - R) for x, R, _, hard in zones]

            def passes(u, i=i, others=others, floor=floor, zfloor=zfloor):
                q = self.plant(i, P[i] + u).tolist()
                return (all(seg_seg_f(TL[i], q, TL[j], QL[j])[4] >= f for j, f in zip(others, floor))
                        and all(seg_point_f(TL[i], q, z[0])[2] - z[1] >= f for z, f in zip(zones, zfloor)))

            if not passes(U[i]):
                self.backup[i] = True
                esc = self.escape(i, hold, TL, QL, others)
                U[i] = next((k * step * esc for k in (1.0, 0.5) if esc.any() and passes(k * step * esc)),
                            np.zeros(3))
            QL[i] = self.plant(i, P[i] + U[i]).tolist()
        return U, np.linalg.norm(U - U0, axis=1) > 1e-9


# ================================================================== learning (torch imported lazily)
def mlp(n_in, n_out, hidden=(128, 128), out_act=None):
    """ReLU network n_in -> hidden -> n_out, with out_act (e.g. nn.Tanh()) at the end if given."""
    import torch.nn as nn
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, n_out))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


def set_seed(seed):
    """Seeds Python, numpy's global generator and torch (when installed)."""
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


# Training scenarios: one block of 100 000 episodes per seed inside one block of 10 000 000 per stream, a stream for
# the low level and one for each learner. Evaluation, validation, audit and check scenarios all lie below 10 000 000:
# evaluation 1000 S + e (validation: the same scenarios of the tuning seeds, which no evaluation seed uses), audit
# 3 000 000 + e, low-level reach test 5 500 000 + e.
TRAIN_STREAMS = dict(ll=10_000_000, hmarl=20_000_000, hmarl_ns=30_000_000, ppo_sh=40_000_000, ppo=50_000_000,
                     ippo_sh=60_000_000, ippo=70_000_000, mappo_sh=80_000_000, mappo=90_000_000)
SEED_BLOCK = 100_000


def train_scenario(stream, seed, ep):
    """Scenario seed of training episode `ep` of training seed `seed` in one stream (TRAIN_STREAMS: 'll' the
    low-level pretraining, then one per learner). No two seeds and no two streams share a training scenario, and no
    training scenario is an evaluation scenario, for any budget below 100 000 episodes per run."""
    if not 0 <= seed < 100:
        raise ValueError('training seeds 0-99 keep the scenario blocks apart (got %r)' % (seed,))
    if not 0 <= ep < SEED_BLOCK:
        raise ValueError('episode %r: more than %d training episodes would reach the next seed' % (ep, SEED_BLOCK))
    return TRAIN_STREAMS[stream] + SEED_BLOCK * seed + ep


def torch_setup(threads=1):
    """One CPU thread and deterministic kernels: the networks are tiny, and runs must be repeatable."""
    import torch
    torch.set_num_threads(threads)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, TypeError):
        pass


def soft_update(target, source, tau):
    """target <- (1 - tau) target + tau source, parameter by parameter."""
    import torch
    with torch.no_grad():
        for pt, ps in zip(target.parameters(), source.parameters()):
            pt.mul_(1.0 - tau).add_(ps, alpha=tau)


def stack(trs):
    """List of transition tuples -> one float32 tensor per field."""
    import torch
    return tuple(torch.as_tensor(np.asarray([t[k] for t in trs], dtype=np.float32))
                 for k in range(len(trs[0])))


def torch_load(path):
    """torch.load of this project's own files (they hold a settings dict next to the weights)."""
    import torch
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:                                                     # torch < 1.13
        return torch.load(path, map_location='cpu')


class Replay:
    """Replay buffer with prioritized sampling (Schaul et al. 2016); alpha = 0 samples uniformly.
    add(transition, near) gives near-miss windows `boost` times the priority, kept on updates."""

    def __init__(self, cap=100_000, alpha=0.6, beta=0.4, boost=2.0, eps=1e-3):
        self.cap, self.alpha, self.beta, self.boost, self.eps = cap, alpha, beta, boost, eps
        self.data = [None] * cap
        self.prio = np.zeros(cap)
        self.near = np.zeros(cap, dtype=bool)
        self.pos = self.n = 0
        self.top = 1.0

    def __len__(self):
        return self.n

    def add(self, tr, near=False):
        self.data[self.pos], self.near[self.pos] = tr, bool(near)
        self.prio[self.pos] = self.top * (self.boost if near else 1.0)
        self.pos, self.n = (self.pos + 1) % self.cap, min(self.n + 1, self.cap)

    def sample(self, batch):
        """(indices, transitions, importance weights)."""
        if self.alpha == 0:
            idx = np.random.randint(self.n, size=batch)
            w = np.ones(batch, dtype=np.float32)
        else:
            p = self.prio[:self.n] ** self.alpha
            p /= p.sum()
            idx = np.random.choice(self.n, size=batch, p=p)
            w = (self.n * p[idx]) ** -self.beta
            w = (w / w.max()).astype(np.float32)
        return idx, [self.data[k] for k in idx], w

    def update(self, idx, td):
        if self.alpha == 0:
            return
        pr = (np.abs(np.asarray(td, dtype=float)) + self.eps) * np.where(self.near[idx], self.boost, 1.0)
        self.prio[idx] = pr
        self.top = max(self.top, float(pr.max()))


# ================================================================== statistics
def wilson(k, n, z=1.959964):
    """Wilson 95% interval for k successes out of n, in percent."""
    if n == 0:
        return float('nan'), float('nan')
    p, z2 = k / n, z * z
    den = 1.0 + z2 / n
    mid = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den
    return 100 * max(0.0, mid - half), 100 * min(1.0, mid + half)


def _comb(n, k):
    """Binomial coefficient (math.comb needs Python 3.8)."""
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    out = 1
    for i in range(1, k + 1):
        out = out * (n - k + i) // i
    return out


def mcnemar_exact(a, b):
    """Exact McNemar test on paired 0/1 outcomes: (a only, b only, two-sided p). The p-value is the
    two-sided exact binomial test of the discordant pairs at 1/2 (doubled smaller tail)."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return only_a, only_b, 1.0
    tail = sum(_comb(n, i) for i in range(k + 1))
    return only_a, only_b, min(1.0, (2 * tail) / (2 ** n))      # exact integer ratio, no overflow


def newcombe_paired(a, b, z=1.959964):
    """Difference of two paired proportions, mean(a) - mean(b), with Newcombe's (1998) hybrid score
    interval for paired data (his method 10), in percentage points: (diff, lo, hi)."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    n = len(a)
    if n == 0:
        return float('nan'), float('nan'), float('nan')
    e = int(((a == 1) & (b == 1)).sum())
    f = int(((a == 1) & (b == 0)).sum())
    g = int(((a == 0) & (b == 1)).sum())
    h = n - e - f - g
    p1, p2 = (e + f) / n, (e + g) / n
    l1, u1 = (x / 100 for x in wilson(e + f, n, z))
    l2, u2 = (x / 100 for x in wilson(e + g, n, z))
    den = (e + f) * (g + h) * (e + g) * (f + h)
    if den == 0:
        phi = 0.0
    else:
        num = e * h - f * g
        if num > 0:
            num = max(num - n / 2.0, 0.0)
        phi = num / math.sqrt(den)
    d1, d2 = p1 - l1, u2 - p2
    e1, e2 = u1 - p1, p2 - l2
    delta = math.sqrt(max(0.0, d1 * d1 - 2 * phi * d1 * d2 + d2 * d2))
    eps = math.sqrt(max(0.0, e1 * e1 - 2 * phi * e1 * e2 + e2 * e2))
    diff = p1 - p2
    return 100 * diff, 100 * max(-1.0, diff - delta), 100 * min(1.0, diff + eps)


def newcombe_indep(k1, n1, k2, n2, z=1.959964):
    """Difference of two independent proportions, k1/n1 - k2/n2, with Newcombe's (1998) hybrid score
    interval for independent samples (his method 10), in percentage points: (diff, lo, hi)."""
    if n1 == 0 or n2 == 0:
        return float('nan'), float('nan'), float('nan')
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = (x / 100 for x in wilson(k1, n1, z))
    l2, u2 = (x / 100 for x in wilson(k2, n2, z))
    d = p1 - p2
    return (100 * d, 100 * max(-1.0, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)),
            100 * min(1.0, d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)))


def fisher_p(k1, n1, k2, n2):
    """Two-sided Fisher exact p for k1/n1 against k2/n2 (independent samples); needs scipy."""
    try:
        from scipy.stats import fisher_exact
        return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])
    except Exception:
        return float('nan')


def mannwhitney_p(x, y):
    """Two-sided Mann-Whitney U p for two independent samples; needs scipy."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not len(x) or not len(y):
        return float('nan')
    if np.all(x == x[0]) and np.all(y == x[0]):
        return 1.0
    try:
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(x, y, alternative='two-sided').pvalue)
    except Exception:
        return float('nan')


def wilcoxon_p(x, y):
    """Two-sided Wilcoxon signed-rank p on paired values (zero differences dropped); needs scipy."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if not np.any(d != 0):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return float(wilcoxon(d).pvalue)
    except Exception:
        return float('nan')


def holm(pvals):
    """Holm (1979) step-down adjusted p-values, returned in the input order; nan entries stay nan
    and do not count towards the family size."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m, run = len(ok), 0.0
    for rank, i in enumerate(sorted(ok, key=lambda j: p[j])):
        run = max(run, min(1.0, (m - rank) * p[i]))
        out[i] = run
    return out


def _cluster_boot(a_by_seed, b_by_seed, n_boot, seed, scale):
    """(estimate, bootstrap differences, per-seed differences) of cluster_bootstrap; None without data."""
    d = [np.asarray(a, dtype=float) - np.asarray(b, dtype=float) for a, b in zip(a_by_seed, b_by_seed)]
    d = [x for x in d if len(x)]
    if not d:
        return None
    rng = np.random.default_rng(seed)
    n_seeds, total = len(d), float(sum(len(x) for x in d))
    est = scale * float(sum(x.sum() for x in d)) / total
    boot = np.empty(n_boot)
    for k in range(n_boot):
        tot = cnt = 0.0
        for s in rng.integers(n_seeds, size=n_seeds):
            x = d[s]
            tot += float(x[rng.integers(len(x), size=len(x))].sum())
            cnt += len(x)
        boot[k] = scale * tot / cnt
    return est, boot, [scale * float(x.mean()) for x in d]


def cluster_bootstrap(a_by_seed, b_by_seed, n_boot=10000, seed=12345, level=0.95, scale=100.0):
    """Two-level bootstrap of a paired difference, mean(a) - mean(b) over all episodes of all seeds, times `scale`
    (100: percentage points for 0/1 outcomes; 1: in the outcomes' own unit, such as steps): the seeds (training
    runs) are resampled with replacement, then the paired episodes within each drawn seed, so the percentile
    interval carries the variation between training runs. a_by_seed, b_by_seed: per seed, the paired outcomes (a
    seed without any is left out). Returns (difference, lower, upper, per-seed differences); nan without data."""
    r = _cluster_boot(a_by_seed, b_by_seed, n_boot, seed, scale)
    if r is None:
        return float('nan'), float('nan'), float('nan'), []
    est, boot, per = r
    lo, hi = np.percentile(boot, [50.0 * (1.0 - level), 50.0 * (1.0 + level)])
    return est, float(lo), float(hi), per


def cluster_bootstrap_test(a_by_seed, b_by_seed, n_boot=10000, seed=12345, level=0.95, scale=100.0):
    """cluster_bootstrap and a two-sided bootstrap p-value: twice the smaller share of resampled differences on
    either side of zero (zeros counted half on each side), at least 1/n_boot (the interval of level 1 - p just
    touches zero). Returns (difference, lower, upper, p, per-seed differences); nan without data."""
    r = _cluster_boot(a_by_seed, b_by_seed, n_boot, seed, scale)
    if r is None:
        return float('nan'), float('nan'), float('nan'), float('nan'), []
    est, boot, per = r
    lo, hi = np.percentile(boot, [50.0 * (1.0 - level), 50.0 * (1.0 + level)])
    zero = 0.5 * float(np.mean(boot == 0.0))
    p = 2.0 * min(float(np.mean(boot < 0.0)) + zero, float(np.mean(boot > 0.0)) + zero)
    return est, float(lo), float(hi), float(min(1.0, max(p, 1.0 / n_boot))), per


def seed_bootstrap_test(a_vals, b_vals, n_boot=10000, seed=12345, level=0.95):
    """Difference of means of two sets of per-seed values (training runs of two learners, not paired: each learner
    has its own training scenarios), with a percentile interval from resampling each set's seeds with replacement and
    the two-sided bootstrap p-value of cluster_bootstrap_test. Returns (difference, lower, upper, p)."""
    a, b = np.asarray(a_vals, dtype=float), np.asarray(b_vals, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if not len(a) or not len(b):
        return float('nan'), float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    boot = a[rng.integers(len(a), size=(n_boot, len(a)))].mean(1) - b[rng.integers(len(b), size=(n_boot, len(b)))].mean(1)
    lo, hi = np.percentile(boot, [50.0 * (1.0 - level), 50.0 * (1.0 + level)])
    zero = 0.5 * float(np.mean(boot == 0.0))
    p = 2.0 * min(float(np.mean(boot < 0.0)) + zero, float(np.mean(boot > 0.0)) + zero)
    return float(a.mean() - b.mean()), float(lo), float(hi), float(min(1.0, max(p, 1.0 / n_boot)))


def rolling(v, w=20):
    """Rolling mean over w episodes (the running mean while there are fewer)."""
    v = np.asarray(v, dtype=float)
    if len(v) < w:
        return np.cumsum(v) / np.arange(1, len(v) + 1)
    return np.convolve(v, np.ones(w) / w, mode='valid')


def first_cross(curve, thr=0.8, w=20):
    """Environment steps at which success over the last w episodes first reaches thr, else None."""
    s = np.array([float(x['success']) for x in curve])
    for k in range(w - 1, len(s)):
        if s[k - w + 1:k + 1].mean() >= thr - 1e-9:
            return int(curve[k]['steps'])
    return None


# ================================================================== learning diagnostics
def z_bonferroni(k, alpha=0.05):
    """Two-sided normal quantile for k intervals with family-wise level alpha (Bonferroni): 1.96 for one,
    2.24 for two, 2.50 for four."""
    p, lo, hi = 1.0 - alpha / (2.0 * max(1, k)), 0.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p else (lo, mid)
    return 0.5 * (lo + hi)


def convergence(curve, frac=0.2, z=1.959964):
    """Underfitting check on a training curve (rows with 'success' and 'coll'): training success over the
    last `frac` of the episodes against the `frac` before it, with Newcombe's interval for the change (z:
    its normal quantile, larger for a family of checks). An interval entirely above zero means the learner
    was still improving when training stopped."""
    n = len(curve)
    k = max(1, int(round(frac * n)))
    if n < 10 or n < 2 * k:
        return dict(episodes=n, window=k, still_improving=False, short=True)
    last, prev = curve[-k:], curve[-2 * k:-k]
    sl = int(sum(int(float(x['success'])) for x in last))
    sp = int(sum(int(float(x['success'])) for x in prev))
    d, lo, hi = newcombe_indep(sl, k, sp, k, z)
    return dict(episodes=n, window=k, last=100.0 * sl / k, prev=100.0 * sp / k, change=d, change_lo=lo,
                change_hi=hi, events_last=float(np.mean([float(x['coll']) for x in last])),
                events_prev=float(np.mean([float(x['coll']) for x in prev])), still_improving=bool(lo > 0),
                short=False)


def convergence_mean(values, frac=0.2, higher_is_better=True, z=1.959964):
    """convergence() for a per-episode measure (safety events, return): its mean over the last `frac` of the
    episodes against the `frac` before it, with a normal
    interval for the change (z: its quantile, 1.96 for 95%). still_improving: the interval lies entirely on the
    better side of zero."""
    v = np.asarray(values, float)
    n = len(v)
    k = max(1, int(round(frac * n)))
    if n < 10 or n < 2 * k or k < 2:
        return dict(episodes=n, window=k, still_improving=False, short=True)
    last, prev = v[-k:], v[-2 * k:-k]
    d = float(last.mean() - prev.mean())
    se = math.sqrt(float(last.var(ddof=1)) / k + float(prev.var(ddof=1)) / k)
    lo, hi = d - z * se, d + z * se
    return dict(episodes=n, window=k, last=float(last.mean()), prev=float(prev.mean()), change=d, change_lo=lo,
                change_hi=hi, still_improving=bool(lo > 0 if higher_is_better else hi < 0), short=False)


def training_check(curve, frac=0.2, z=1.959964):
    """Underfitting test on a training curve (rows with 'success', 'coll' and 'ret'): over the last `frac` of the
    episodes against the `frac` before it, the learner is still improving when its success rose (Newcombe
    interval of the change above zero), its safety events per episode fell, or its return rose (normal
    intervals of the change of the means entirely on the better side of zero). A success rate that stays at 0%
    or at 100% hides learning that the events or the return still show, so all three are tested. The keys of
    convergence() describe the success rate; 'events' and 'ret' hold the other two tests."""
    cv = convergence(curve, frac, z)
    if cv['short']:
        return dict(cv, events=None, ret=None, improving_in=[])
    ev = convergence_mean([float(x['coll']) for x in curve], frac, higher_is_better=False, z=z)
    rt = convergence_mean([float(x['ret']) for x in curve], frac, higher_is_better=True, z=z)
    why = [m for m, t in (('success', cv), ('events', ev), ('return', rt)) if t['still_improving']]
    return dict(cv, success_improving=cv['still_improving'], events=ev, ret=rt, improving_in=why,
                still_improving=bool(why))


def no_success_yet(chk):
    """True when convergence() or training_check() saw no success at all in the last window of a curve long enough
    to judge: a flat curve at 0% is a plateau at failure, not convergence."""
    return not chk.get('short', True) and chk.get('last', 1.0) == 0.0


def next_budget(curve, end, base, cap, step=0.5, z=1.959964, stuck=False):
    """Training to convergence (PREREGISTRATION.md, v4): a learner that reaches the end of its budget while
    training_check() finds it still improving (each test at z, 1.96 for 95%) trains on, half its base budget at
    a time, up to `cap`. stuck=True: a learner without a single success in the last
    window of its curve (no_success_yet) trains on as well, so that no learner stops below its cap before it has
    solved the task once. Returns (new end, the reasons: the measures still improving, and 'no success yet'); the
    same end when it stops."""
    if end >= cap:
        return end, []
    chk = training_check(curve, z=z)
    why = list(chk['improving_in'])
    if stuck and no_success_yet(chk):
        why.append('no success yet')
    if not why:
        return end, []
    return min(cap, end + max(1, int(round(step * base)))), why


def extend_note(why):
    """Why a learner trains on, from next_budget's reasons: 'still improving (success, events)', 'no success yet',
    or both."""
    meas = [w for w in why if w != 'no success yet']
    parts = ['still improving (%s)' % ', '.join(meas)] if meas else []
    if len(meas) < len(why):
        parts.append('no success yet')
    return ' and '.join(parts)


def budget_note(b):
    """The end of a learner's '[train] ... trained' line (b: the budget dict of the training functions): how it
    stopped, when that was not convergence."""
    notes = []
    if b.get('at_cap') and b.get('still_improving_at_end'):
        notes.append('still improving at the cap')
    if b.get('no_success_at_end'):
        notes.append('no success in its last training episodes%s' % (' at the cap' if b.get('at_cap') else ''))
    return ' -- ' + '; '.join(notes) if notes else ''


def generalization(train_eps, heldout_eps, tol=5.0, z=1.959964):
    """Overfitting check: greedy success on the learner's own training scenarios against held-out
    evaluation scenarios, with Newcombe's interval for the gap (training minus held-out; z as in
    convergence). A gap above `tol` points whose interval excludes zero means the policy does better on
    scenarios it was trained on."""
    k1, n1 = int(sum(x['success'] for x in train_eps)), len(train_eps)
    k2, n2 = int(sum(x['success'] for x in heldout_eps)), len(heldout_eps)
    d, lo, hi = newcombe_indep(k1, n1, k2, n2, z)
    return dict(train=100.0 * k1 / max(1, n1), heldout=100.0 * k2 / max(1, n2), n_train=n1, n_heldout=n2,
                gap=d, gap_lo=lo, gap_hi=hi, overfit=bool(n1 and n2 and d > tol and lo > 0))


def verdict(ok, text):
    """One diagnostic line: PASS or WARN and the finding."""
    line = '%s  %s' % ('PASS' if ok else 'WARN', text)
    print(line, flush=True)
    return line


def underfit_verdict(name, chk, budget=None, unit='episodes'):
    """The PASS or WARN line of training_check(): success, safety events per episode and return over the last
    window of training against the window before, each with its interval, and the budget that training to
    convergence used (budget: the dict the training functions return)."""
    if chk['short']:
        return verdict(False, '%s: training curve too short to judge (%d episodes)' % (name, chk['episodes']))
    ev, rt = chk['events'], chk['ret']
    text = ('%s: last %d training episodes against the %d before: success %.0f%% vs %.0f%% (change %+.1f points '
            '[%.1f, %.1f]), events/episode %.2f vs %.2f (change [%.2f, %.2f]), return %.1f vs %.1f (change [%.1f, %.1f])'
            % (name, chk['window'], chk['window'], chk['last'], chk['prev'], chk['change'], chk['change_lo'],
               chk['change_hi'], ev['last'], ev['prev'], ev['change_lo'], ev['change_hi'], rt['last'], rt['prev'],
               rt['change_lo'], rt['change_hi']))
    if budget:
        text += '; trained %s %s (base %s, cap %s)' % ('{:,}'.format(int(budget['used'])), unit,
                                                      '{:,}'.format(int(budget['base'])), '{:,}'.format(int(budget['cap'])))
    if chk['still_improving']:
        text += ' -> still improving (%s): underfitting%s' % (', '.join(chk['improving_in']),
                                                           ', at the budget cap' if budget and budget['at_cap'] else '')
    return verdict(not chk['still_improving'], text)


def risk_profile(rows):
    """How risky a set of episodes was (training curve rows or evaluation summaries): the share (%) of episodes
    by number of keep-out zones ('nz'), with a moving zone ('nmov'), with a zone across a straight path to a
    target ('zblock') and with a forced crossing ('forced'); the share of moving arm-steps whose
    command the shield changed ('n_int' / 'n_mov', shielded runs); and the safety events per episode over the
    first and the last tenth of the rows (training: how the learner's own risk taking evolved)."""
    n = len(rows)
    if not n:
        return dict(episodes=0)
    val = lambda r, k: float(r[k])
    out = dict(episodes=n)
    if 'nz' in rows[0]:
        cnt = {}
        for r in rows:
            k = int(val(r, 'nz'))
            cnt[k] = cnt.get(k, 0) + 1
        out['zones'] = {str(k): 100.0 * v / n for k, v in sorted(cnt.items())}
        out['moving'] = 100.0 * sum(val(r, 'nmov') > 0 for r in rows) / n
    for key in ('zblock', 'forced'):
        if key in rows[0]:
            out[key] = 100.0 * sum(val(r, key) > 0 for r in rows) / n
    if 'n_int' in rows[0]:
        mov = sum(val(r, 'n_mov') for r in rows)
        out['interventions'] = 100.0 * sum(val(r, 'n_int') for r in rows) / mov if mov else float('nan')
    k = max(1, n // 10)
    out['events_first'] = float(np.mean([val(r, 'coll') for r in rows[:k]]))
    out['events_last'] = float(np.mean([val(r, 'coll') for r in rows[-k:]]))
    return out


def risk_verdict(name, train, heldout, shielded=True, tol=5.0):
    """WARN when the learner trained on scenes significantly less risky than those it is evaluated on: the share
    of episodes with the largest number of zones, with a moving zone, or with a zone across a straight path is
    lower in training, with the 95% Newcombe interval of the difference (training minus evaluation) entirely
    below -tol points. The line reports both profiles (risk_profile()) and, for a learner trained under the
    shield, how often the shield changed its commands."""
    if 'zones' not in train or 'zones' not in heldout:
        return verdict(True, '%s: %d training episodes (no keep-out zones in this design)' % (name, train['episodes']))
    n1, n2 = train['episodes'], heldout['episodes']
    top = max(heldout['zones'], key=int)
    pairs = [(train['zones'].get(top, 0.0), heldout['zones'][top])]
    pairs += [(train.get(key, 0.0), heldout[key]) for key in ('moving', 'zblock') if key in heldout]
    ok = True
    for p1, p2 in pairs:
        _, _, hi = newcombe_indep(int(round(p1 * n1 / 100.0)), n1, int(round(p2 * n2 / 100.0)), n2)
        ok = ok and not hi < -tol
    zs = lambda p: '/'.join('%.0f' % p['zones'].get(k, 0.0) for k in sorted(set(train['zones']) | set(heldout['zones'])))
    text = ('%s trained on scenes as risky as the evaluation: %d training episodes with %s zones in %s%% of them '
            '(evaluation %s%%), a moving zone in %.0f%% (%.0f%%)'
            % (name, train['episodes'], '/'.join(sorted(set(train['zones']) | set(heldout['zones']))), zs(train),
               zs(heldout), train['moving'], heldout['moving']))
    if 'zblock' in heldout:
        text += ', a zone across a straight path in %.0f%% (%.0f%%)' % (train.get('zblock', 0.0), heldout['zblock'])
    if shielded and 'interventions' in train and train['interventions'] == train['interventions']:
        text += '; the shield changed %.1f%% of its moving arm-steps' % train['interventions']
    text += '; safety events per training episode %.2f in the first tenth, %.2f in the last' % (
        train['events_first'], train['events_last'])
    if not ok:
        text = text.replace('trained on scenes as risky as', 'trained on scenes LESS risky than')
    return verdict(ok, text)


def stuck_note(name, cv, g):
    """A NOTE line when a learner ends training without a single success and fails every held-out
    scenario: its flat curve passes the convergence test, but it is a plateau at failure, not convergence."""
    if cv.get('short') or cv.get('last', 1) > 0 or g.get('heldout', 1) > 0:
        return None
    line = ('NOTE  %s never succeeded in its last training episodes nor on held-out scenarios: a flat curve at 0%% '
            'is not convergence; report it as not solving the task within its budget, or try a larger budget' % name)
    print(line, flush=True)
    return line


def apply_overrides(cfg, pairs):
    """A settings dataclass with NAME=VALUE overrides (VALUE read as JSON when it parses, else as text),
    for design variants that are fixed before training and saved with the models."""
    import json
    from dataclasses import fields, replace
    names = {f.name for f in fields(cfg)}
    kw = {}
    for pair in pairs or []:
        k, eq, v = pair.partition('=')
        if not eq or k not in names:
            raise SystemExit('bad setting %r: use NAME=VALUE with NAME one of %s' % (pair, ', '.join(sorted(names))))
        try:
            val = json.loads(v)
        except ValueError:
            val = v
        cur = getattr(cfg, k)
        if isinstance(cur, float) and isinstance(val, int) and not isinstance(val, bool):
            val = float(val)
        if isinstance(cur, tuple) and isinstance(val, list):
            val = tuple(val)
        if cur is not None and not isinstance(val, type(cur)):
            raise SystemExit('setting %s: %r is not a %s' % (k, val, type(cur).__name__))
        kw[k] = val
    return replace(cfg, **kw)


# ================================================================== outputs
def fmt(x, d=1):
    return 'n/a' if x is None or x != x else '{:.{}f}'.format(x, d)


def tex_p(p):
    """p-value for LaTeX math mode: 0.21, 1.5\\times10^{-3}, or <10^{-300}."""
    if p is None or p != p:
        return 'n/a'
    if p >= 0.01:
        return '{:.2f}'.format(p)
    if p <= 0:
        return '<10^{-300}'
    m, e = '{:.1e}'.format(p).split('e')
    return '{}\\times10^{{{}}}'.format(m, int(e))


def tex_int(x):
    """12345 -> 12{,}345."""
    return '{:,}'.format(int(round(float(x)))).replace(',', '{,}')


def tex_ci(lo, hi, d=0):
    """[lo,\\,hi] for a 95% interval, valid in text and in math (a negative bound gets a minus sign)."""
    return '\\ensuremath{{[{:.{d}f},\\,{:.{d}f}]}}'.format(lo, hi, d=d)


def tex_num(x, d=1):
    """A number that may be negative, valid in text and in math: \\ensuremath{-6.0}."""
    return 'n/a' if x is None or x != x else '\\ensuremath{{{:.{}f}}}'.format(x, d)


def write_csv(path, rows):
    """List of dicts -> CSV with every key as a column; creates the folder."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        if keys:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


def read_csv(path):
    """CSV -> list of dicts, numbers converted to float where possible."""
    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return v
    with open(path, newline='', encoding='utf-8') as f:
        return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


_MACRO = re.compile(r'^[A-Za-z]+$')


def write_macros(path, mac):
    """One \\providecommand + \\renewcommand per value, so the file overrides main.tex whether or not
    main.tex defines the macro. Macro names must be letters only (LaTeX control words)."""
    bad = [k for k in mac if not _MACRO.match(k)]
    if bad:
        raise ValueError('macro names must be letters only: ' + ', '.join(bad))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('% written by the experiment code ({}); do not edit by hand\n'.format(os.path.basename(path)))
        for k, v in mac.items():
            f.write('\\providecommand{{\\{0}}}{{}}\\renewcommand{{\\{0}}}{{{1}}}\n'.format(k, v))


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, default=float)


def file_hashes(folder=HERE):
    """sha256 (first 16 hex digits) of every .py file of the project: which code produced a result."""
    out = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith('.py'):
            with open(os.path.join(folder, name), 'rb') as f:
                out[name] = hashlib.sha256(f.read()).hexdigest()[:16]
    return out


def _version(name):
    """Installed version of a package (None if absent), without importing it when it is not loaded yet."""
    mod = sys.modules.get(name)
    if mod is not None and getattr(mod, '__version__', None):
        return str(mod.__version__)
    try:
        from importlib import metadata                    # Python 3.8+
        return metadata.version(name)
    except Exception:
        return None


def provenance(**extra):
    """Versions, platform, command line, time and code hashes, for the record kept next to each result."""
    rec = dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), argv=sys.argv,
               python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
               cpus=os.cpu_count(), numpy=np.__version__)
    for name in ('torch', 'scipy', 'matplotlib', 'gym', 'pybullet'):
        rec[name] = _version(name)
    rec['code_sha256'] = file_hashes()
    rec.update(extra)
    return rec


def _worker_init():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    try:
        torch_setup(1)
    except ImportError:
        pass


def pmap(fn, args, jobs=1):
    """[fn(*a) for a in args], spread over `jobs` spawned worker processes when jobs > 1. Every task
    seeds itself, so the results equal those of a sequential run. fn must be a module-level function."""
    args = list(args)
    if jobs <= 1 or len(args) <= 1:
        return [fn(*a) for a in args]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(jobs, len(args)), mp_context=mp.get_context('spawn'),
                             initializer=_worker_init) as ex:
        futures = [ex.submit(fn, *a) for a in args]
        return [f.result() for f in futures]


# ================================================================== figures
# Categorical slots in a fixed order (colour-vision-deficiency checked); colour follows the entity.
SLOTS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948')
INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
CRITICAL = '#d03b3b'


def plot_style():
    """matplotlib with the Agg backend and a quiet, print-friendly style; returns pyplot."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.edgecolor': AXIS, 'axes.linewidth': 0.8,
        'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-',
        'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.6,
        'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    return plt


def save_fig(fig, stem):
    """figures/<stem>.png (300 dpi, for the notebook) and figures/<stem>.pdf (vector, for the paper)."""
    os.makedirs(os.path.dirname(stem) or '.', exist_ok=True)
    fig.savefig(stem + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(stem + '.pdf', bbox_inches='tight')

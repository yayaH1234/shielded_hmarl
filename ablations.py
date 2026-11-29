#!/usr/bin/env python3
"""Extra experiments added after the first review (PREREGISTRATION.md, note of 2026-11-23).

3 PSMs, training seeds 45-54, the same 200 held-out scenarios per seed as the main run:

  A. MATD3 with and without the shield. A flat off-policy baseline: is HMARL faster because of the hierarchy,
     or only because it learns off-policy? (PPO, IPPO and MAPPO are on-policy.)
  B. The reaching skill retrained without the shield, then HMARL (no shield) retrained on it.
  C. Controls without training: the scripted teacher without the shield, and a random manager with and without it.

Everything is compared with the main run's HMARL in one family of tests (Holm). experiment/ is only read; output
goes to experiment_ablation/.

  python ablations.py [--jobs 15]              resumes where it stopped; log in experiment_ablation/logs/
  python ablations.py --quick --out <dir>      smoke test with tiny budgets
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
import warnings
from dataclasses import asdict, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import core
import dvrk_env as de
import experiment as ex
import lab
import learners as lr
from core import (clip_norm, cluster_bootstrap_test, first_cross, holm, mlp, read_csv, read_json, seed_bootstrap_test,
                  set_seed, soft_update, train_scenario, wilson, write_csv, write_json)

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'experiment')
ARMS = 3
# Scenario streams for MATD3 (the existing ones all stay below 100,000,000). The unshielded skill and HMARL on top of
# it reuse 'll' and 'hmarl_ns', so they see the same training scenarios as in the main run.
core.TRAIN_STREAMS.setdefault('matd3_sh', 100_000_000)
core.TRAIN_STREAMS.setdefault('matd3', 110_000_000)
MATD3_TUNE = [dict(lr=1e-3), dict(lr=3e-4), dict(lr=1e-4)]       # same candidates as HMARL's manager
MATD3_SET = dict(buffer=200_000, warmup=5_000, noise=0.1, target_noise=0.2, target_clip=0.5, tau=0.005, delay=2)
NAMES = {'matd3_sh': 'MATD3 + shield', 'matd3': 'MATD3', 'hmarl_llns': 'HMARL, skill trained without shield',
         'scripted_ns': 'Scripted teacher', 'random_sh': 'Random manager + shield', 'random_ns': 'Random manager'}
SHIELDED = {'matd3_sh': True, 'matd3': False, 'hmarl_llns': False, 'scripted_ns': False, 'random_sh': True,
            'random_ns': False, 'ref_hmarl': True, 'ref_hmarl_ns': False}
HM, HM_NS = 'HMARL + shield (ours)', 'HMARL'
NI_MARGIN = 2.0


def file_hash(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def seed_rel(s):
    return os.path.join('runs', 'arms%d' % ARMS, 'seed%d' % s)


# ----------------------------------------------------------------- A. MATD3
class Buffer:
    """Plain (uniform) replay buffer for joint transitions."""

    def __init__(self, cap, N, od):
        self.O, self.O2 = np.zeros((cap, N, od), np.float32), np.zeros((cap, N, od), np.float32)
        self.A = np.zeros((cap, N, 3), np.float32)
        self.R, self.C, self.D = (np.zeros(cap, np.float32) for _ in range(3))
        self.cap, self.n, self.pos = cap, 0, 0

    def add(self, o, a, r, c, o2, d):
        k = self.pos
        self.O[k], self.A[k], self.R[k], self.C[k], self.O2[k], self.D[k] = o, a, r, c, o2, d
        self.pos, self.n = (k + 1) % self.cap, min(self.n + 1, self.cap)

    def sample(self, b):
        idx = np.random.randint(self.n, size=b)
        return tuple(torch.as_tensor(x[idx]) for x in (self.O, self.A, self.R, self.C, self.O2, self.D))


class MATD3Agent:
    """One actor shared by all arms, plus two centralized critics (TD3 style). Like the other learners, it is trained
    on r - lambda * c."""

    def __init__(self, cfg, lr_):
        od, N = de.obs_dim(cfg), cfg.N
        self.c, self.N = cfg, N
        self.actor = mlp(od, 3, cfg.hidden, nn.Tanh())
        self.critics = nn.ModuleList([mlp(N * (od + 3), 1, cfg.hidden) for _ in range(2)])
        self.actor_t, self.critics_t = copy.deepcopy(self.actor), copy.deepcopy(self.critics)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr_)
        self.opt_c = torch.optim.Adam(self.critics.parameters(), lr_)
        self.it = 0

    @torch.no_grad()
    def act(self, O, noise=0.0, rng=None):
        a = self.actor(torch.as_tensor(O, dtype=torch.float32)).numpy().astype(float)
        if noise > 0:
            a = np.clip(a + noise * rng.normal(size=a.shape), -1.0, 1.0)
        return a

    def update(self, buf, lam, batch, s):
        O, A, R, C, O2, D = buf.sample(batch)
        B = O.shape[0]
        with torch.no_grad():
            A2 = (self.actor_t(O2) + (s['target_noise'] * torch.randn_like(A)).clamp(-s['target_clip'],
                                                                                    s['target_clip'])).clamp(-1, 1)
            X2 = torch.cat([O2.reshape(B, -1), A2.reshape(B, -1)], 1)
            q2 = torch.min(self.critics_t[0](X2), self.critics_t[1](X2)).squeeze(1)
            y = R - lam * C + self.c.gamma * (1 - D) * q2
        X = torch.cat([O.reshape(B, -1), A.reshape(B, -1)], 1)
        loss = F.mse_loss(self.critics[0](X).squeeze(1), y) + F.mse_loss(self.critics[1](X).squeeze(1), y)
        self.opt_c.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), 10.0)
        self.opt_c.step()
        self.it += 1
        if self.it % s['delay'] == 0:                         # delayed actor and target updates
            Ah = self.actor(O)
            la = -self.critics[0](torch.cat([O.reshape(B, -1), Ah.reshape(B, -1)], 1)).mean()
            self.opt_a.zero_grad()
            la.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.opt_a.step()
            soft_update(self.actor_t, self.actor, s['tau'])
            soft_update(self.critics_t, self.critics, s['tau'])


def train_matd3(cfg, seed, shielded, stream, s, tag, log=print):
    """Same budget rule as the other learners: 250k steps, extended while it still improves, up to the cap.
    Random actions during the warm-up, then the actor plus Gaussian noise; one critic update per step."""
    set_seed(seed)
    env = de.DVRKTeamEnv(cfg, shielded)
    ag = MATD3Agent(cfg, cfg.lr)
    buf = Buffer(s['buffer'], cfg.N, de.obs_dim(cfg))
    rng = np.random.default_rng([seed, 11])
    lam, curve, events, ep = cfg.lam0, [], 0, 0
    base, cap = cfg.steps, int(round(cfg.budget_max * cfg.steps))
    end, ext = base, []
    while env.total_steps < end:
        O, done = env.reset(train_scenario(stream, seed, ep)), False
        while not done:
            if env.total_steps < s['warmup']:
                a = rng.uniform(-1.0, 1.0, (cfg.N, 3))
            else:
                a = ag.act(O, s['noise'], rng)
            O2, r, cost, done, _ = env.step(a)
            buf.add(O, a, r, cost, O2, float(done))
            O = O2
            events += int(cost)
            if env.total_steps >= s['warmup']:
                ag.update(buf, lam, cfg.batch, s)
        st = env.summary()
        lam = lr._dual(lam, cfg, st)
        curve.append(lr.curve_row(ep, st, lam, env.total_steps))
        if ep % 200 == 0:
            log('[%s] ep %5d  steps %7d  %s' % (tag, ep, env.total_steps, lr._recent(curve, lam)))
        ep += 1
        if env.total_steps >= end:
            end = lr._extend(curve, end, base, cap, cfg, tag, log, ext)
    return ag, curve, dict(steps=env.total_steps, events=events, episodes=ep,
                           budget=lr.budget_info(curve, env.total_steps, base, cap, ext))


def matd3_job(task, cfg_dict, seed, s):
    """One MATD3 training run (in a worker process)."""
    core.torch_setup(1)
    t0 = time.time()
    ag, curve, st = train_matd3(de.CfgD(**cfg_dict), seed, SHIELDED[task], task, s, NAMES[task], log=lambda *a: None)
    return ag.actor.state_dict(), curve, st, time.time() - t0


def matd3_tune_job(task, k, cfg_dict, seed, s, n, offset):
    """Tuning run: base budget only, then greedy runs on the seed's validation scenarios."""
    core.torch_setup(1)
    cfg = replace(de.CfgD(**cfg_dict), budget_max=1.0, **MATD3_TUNE[k])
    ag, _, st = train_matd3(cfg, seed, SHIELDED[task], task, s, NAMES[task], log=lambda *a: None)
    env = de.DVRKTeamEnv(cfg, SHIELDED[task])
    eps = [de.run_prim(env, lambda e_: ag.act(e_.O), offset + 1000 * seed + e) for e in range(n)]
    return task, k, seed, [dict(success=x['success'], coll=x['coll'], steps=x['steps']) for x in eps], \
        dict(steps=st['steps'], events=st['events'])


# ----------------------------------------------------------------- B. reaching skill without the shield
def pretrain_ll_unshielded(cfg, seed, log=print):
    """Copy of learners.pretrain_ll, except that the arm moves without the shield. Seed, scenarios and updates are
    the same, so the two skills can be compared. Its safety events are counted."""
    set_seed(seed)
    ll = lr.LowLevel(cfg)
    st = dict(steps=0, events=0, reach=float('nan'), reach_p=lr.reach_rate(cfg, lr.LowLevel(cfg, 'p')))
    c, rng = cfg, np.random.default_rng(seed)
    env = de.DVRKTeamEnv(cfg, shielded=False)
    q = nn.ModuleList([mlp(9, 1, c.hidden) for _ in range(2)])
    a_t, q_t = copy.deepcopy(ll.actor), copy.deepcopy(q)
    opt_a = torch.optim.Adam(ll.actor.parameters(), 1e-3)
    opt_q = torch.optim.Adam(q.parameters(), 1e-3)
    cap, H, gam = 400_000, 2 * c.K, 0.9
    BO, BA = np.zeros((cap, 6), np.float32), np.zeros((cap, 3), np.float32)
    BR, BO2 = np.zeros(cap, np.float32), np.zeros((cap, 6), np.float32)
    n = pos = it = ep = 0

    def update():
        nonlocal it
        idx = np.random.randint(n, size=c.batch)
        O, A, R, O2 = (torch.as_tensor(x[idx]) for x in (BO, BA, BR, BO2))
        with torch.no_grad():
            A2 = (a_t(O2) + (0.2 * torch.randn_like(A)).clamp(-0.5, 0.5)).clamp(-1.0, 1.0)
            X2 = torch.cat([O2, A2], 1)
            y = R + gam * torch.min(q_t[0](X2), q_t[1](X2)).squeeze(1)
        X = torch.cat([O, A], 1)
        loss = F.mse_loss(q[0](X).squeeze(1), y) + F.mse_loss(q[1](X).squeeze(1), y)
        opt_q.zero_grad()
        loss.backward()
        opt_q.step()
        it += 1
        if it % 2 == 0:
            la = -q[0](torch.cat([O, ll.actor(O)], 1)).mean()
            opt_a.zero_grad()
            la.backward()
            opt_a.step()
            soft_update(a_t, ll.actor, 0.005)
            soft_update(q_t, q, 0.005)

    def solo_step_unshielded(i, a):                      # learners.solo_step without the shield
        env.P[i] = env.plant(i, env.P[i] + clip_norm(a) * c.step)
        return env.P[i].copy()

    while st['steps'] < c.ll_steps:
        env.reset(train_scenario('ll', seed, ep))
        ep += 1
        i = int(rng.integers(env.N))
        t, g, traj = env.T[i], lr.solo_goal(env, i, rng), []
        for _ in range(H):
            p = env.P[i].copy()
            if st['steps'] < 1000:
                a = rng.uniform(-1.0, 1.0, 3)
            else:
                a = np.clip(ll.act1(p, t, g) + 0.2 * rng.normal(size=3), -1.0, 1.0)
            p2 = solo_step_unshielded(i, a)
            st['events'] += int((env.clears() < c.d_coll).sum()) + int((env.zclear() < 0.0).sum())
            st['steps'] += 1
            traj.append((p, a, p2))
        for k, (p, a, p2) in enumerate(traj):              # HER: the true goal plus 4 future goals
            for gg in [g] + [traj[int(rng.integers(k, H))][2] for _ in range(4)]:
                BO[pos], BA[pos], BO2[pos] = lr.LowLevel.feats(p, t, gg, ll.L), a, lr.LowLevel.feats(p2, t, gg, ll.L)
                BR[pos] = -np.linalg.norm(p2 - gg) / (10.0 * c.step)
                pos, n = (pos + 1) % cap, min(n + 1, cap)
        if n >= 1000:
            for _ in range(H):
                update()
    st['reach'] = lr.reach_rate(cfg, ll)
    log('[low level, no shield] %d steps, %d safety events, reach %.0f%%' % (st['steps'], st['events'],
                                                                             100 * st['reach']))
    return ll, st


def ll_ns_job(cfg_dict, seed):
    core.torch_setup(1)
    t0 = time.time()
    ll, st = pretrain_ll_unshielded(de.CfgD(**cfg_dict), seed, log=lambda *a: None)
    return ll.state(), st, time.time() - t0


def hmarl_llns_job(cfg_dict, seed, ll_state, ll_stats):
    """HMARL without the shield, trained on the unshielded skill (same scenarios as in the main run)."""
    core.torch_setup(1)
    t0 = time.time()
    cfg = de.CfgD(**cfg_dict)
    ll = lr.LowLevel.from_state(cfg, ll_state)
    mgr, curve, st = lr.train_hmarl(cfg, seed, ll, ll_stats['steps'], shielded=False, stream='hmarl_ns',
                                    tag=NAMES['hmarl_llns'], log=lambda *a: None)
    return mgr.actor.state_dict(), curve, st, time.time() - t0


# ----------------------------------------------------------------- evaluation
def eval_job(method, seed, main_models, new_models, n, offset):
    """One method on a seed's held-out scenarios, with the MuJoCo contact check. The controls without training use
    the main run's reaching skill."""
    ex._torch_setup()
    cfg, M = lr.load_models(main_models)
    W = core.torch_load(new_models) if new_models else {}
    env = de.DVRKTeamEnv(cfg, SHIELDED[method], scene=True)
    if method in ('matd3_sh', 'matd3'):
        ag = MATD3Agent(cfg, 1e-3)
        ag.actor.load_state_dict(W[method])
        run = lambda env_, sc: de.run_prim(env_, lambda e_: ag.act(e_.O), sc)                       # noqa: E731
    elif method == 'hmarl_llns':
        mgr = lr.Manager(cfg)
        mgr.actor.load_state_dict(W['hmarl_llns'])
        ll = lr.LowLevel.from_state(cfg, W['ll_ns'])
        run = lambda env_, sc: de.run_hier(env_, lambda e_, O: mgr.act(O), ll, sc)                 # noqa: E731
    elif method == 'scripted_ns':
        run = ex.controller(cfg, 'scripted', M['ll'])
    elif method in ('random_sh', 'random_ns'):
        def run(env_, sc):                                   # seeded per scenario, so it can be repeated
            rng = np.random.default_rng([sc, 7])
            return de.run_hier(env_, lambda e_, O: rng.integers(0, 4, size=e_.N), M['ll'], sc)
    else:                                                    # --quick only: the main run's HMARL
        run = ex.policies(cfg, M)[HM if method == 'ref_hmarl' else HM_NS]
    return [ex.episode_record(run(env, offset + 1000 * seed + e)) for e in range(n)]


# ----------------------------------------------------------------- statistics
def learn_row(curve, stats, base, extra_events=0):
    """Learning measures for one learner and seed, computed as in experiment.learning_stats."""
    grid = np.linspace(0, base, 101)
    succ = np.array([float(x['success']) for x in curve])
    steps = np.array([float(x['steps']) for x in curve])
    cs = np.concatenate([[0.0], np.cumsum(succ)])
    i = np.arange(len(succ))
    lo = np.maximum(0, i - 99)
    roll = (cs[i + 1] - cs[lo]) / (i + 1 - lo)
    cross = first_cross(curve, 0.8, w=100)
    ev = int(stats['events']) + int(extra_events)
    return dict(train_steps=int(stats['steps']), train_events=ev, events_per_1000=1000.0 * ev / max(1, stats['steps']),
                steps_to_80=cross if cross is not None else float('nan'),
                auc=float(np.mean(np.interp(grid, steps, roll, left=0.0))) if len(steps) else float('nan'),
                final_success=100.0 * float(succ[-100:].mean()) if len(succ) else float('nan'),
                at_cap=int(stats['budget']['at_cap']))


def method_row(m, eps_by_seed, shielded):
    allx = [x for e in eps_by_seed for x in e]
    k, n = sum(x['success'] for x in allx), len(allx)
    lo, hi = wilson(k, n)
    won = [x['steps'] for x in allx if x['success']]
    mov = max(1, sum(x['n_mov'] for x in allx))
    return dict(method=m, shielded=int(shielded), seeds=len(eps_by_seed), episodes=n, succ=100.0 * k / n,
                succ_lo=lo, succ_hi=hi, events=float(np.mean([x['coll'] for x in allx])),
                timeouts=100.0 * float(np.mean([x['to'] for x in allx])),
                steps_success=float(np.mean(won)) if won else float('nan'),
                interventions=100.0 * sum(x['n_int'] for x in allx) / mov if shielded else float('nan'),
                mj_inside=float(np.mean([x['mj_in'] for x in allx])),
                mj_outside=float(np.mean([x['mj_out'] for x in allx])),
                mj_zone=float(np.mean([x['mj_zone'] for x in allx])),
                mj_any=100.0 * float(np.mean([(x['mj_in'] + x['mj_out'] + x['mj_zone']) > 0 for x in allx])))


def pool(dst, seeds, eps, learn, base):
    """Family E tests (Holm) and the summary tables."""
    def per(m, key):
        return [np.array([float(x[key]) for x in e[m]]) for e in eps]

    def lv(m, key):
        return [r[key] for r in learn if r['method'] == m]

    E = []

    def add(outcome, cond, a, b, better, res, unit, ni=False):
        r = ex._row('E', outcome, cond, a, b, better, res, unit)
        if ni:
            r['non_inferior'] = bool(r['lo'] > -NI_MARGIN)
        E.append(r)

    M, Ms = NAMES['matd3'], NAMES['matd3_sh']
    auc, ok, ev, ev1k = ('learning speed: area under the learning curve, base budget', 'safe success on held-out '
                         'scenarios', 'safety events per held-out episode', 'safety events per 1000 training steps')
    add(auc, 'with shield', HM, Ms, 'higher', seed_bootstrap_test(100 * np.array(lv(HM, 'auc')),
                                                                  100 * np.array(lv(Ms, 'auc'))), 'points')
    add(ok, 'with shield', HM, Ms, 'higher', cluster_bootstrap_test(per(HM, 'success'), per(Ms, 'success')),
        'points', ni=True)
    add(auc, 'without shield', HM_NS, M, 'higher', seed_bootstrap_test(100 * np.array(lv(HM_NS, 'auc')),
                                                                       100 * np.array(lv(M, 'auc'))), 'points')
    add(ok, 'without shield', HM_NS, M, 'higher', cluster_bootstrap_test(per(HM_NS, 'success'), per(M, 'success')),
        'points')
    add(ev, 'without shield', HM_NS, M, 'lower', cluster_bootstrap_test(per(HM_NS, 'coll'), per(M, 'coll'), scale=1.0),
        'events')
    add(ev1k, 'without shield', HM_NS, M, 'lower', seed_bootstrap_test(lv(HM_NS, 'events_per_1000'),
                                                                       lv(M, 'events_per_1000')), 'events')
    L2 = NAMES['hmarl_llns']
    add(ok, 'without shield', HM_NS, L2, 'higher', cluster_bootstrap_test(per(HM_NS, 'success'), per(L2, 'success')),
        'points')
    add(ev, 'without shield', HM_NS, L2, 'lower', cluster_bootstrap_test(per(HM_NS, 'coll'), per(L2, 'coll'),
                                                                         scale=1.0), 'events')
    add(auc, 'without shield', HM_NS, L2, 'higher', seed_bootstrap_test(100 * np.array(lv(HM_NS, 'auc')),
                                                                        100 * np.array(lv(L2, 'auc'))), 'points')
    add(ev1k, 'without shield', HM_NS, L2, 'lower', seed_bootstrap_test(lv(HM_NS, 'events_per_1000'),
                                                                        lv(L2, 'events_per_1000')), 'events')
    S, R, Rs = NAMES['scripted_ns'], NAMES['random_ns'], NAMES['random_sh']
    add(ok, 'without shield', HM_NS, S, 'higher', cluster_bootstrap_test(per(HM_NS, 'success'), per(S, 'success')),
        'points')
    add(ev, 'without shield', HM_NS, S, 'lower', cluster_bootstrap_test(per(HM_NS, 'coll'), per(S, 'coll'), scale=1.0),
        'events')
    add(ok, 'with shield', HM, Rs, 'higher', cluster_bootstrap_test(per(HM, 'success'), per(Rs, 'success')), 'points')
    add(ok, 'without shield', HM_NS, R, 'higher', cluster_bootstrap_test(per(HM_NS, 'success'), per(R, 'success')),
        'points')
    for r, q in zip(E, holm([r['p'] for r in E])):
        r['p_holm'] = float(q)
        r['verdict'] = ex._verdict(r)
    methods = [method_row(m, [e[m] for e in eps], m in (HM, Ms, Rs)) for m in
               (HM, Ms, Rs, HM_NS, M, L2, S, R)]
    lrows = []
    for m in (HM, Ms, HM_NS, M, L2):
        r = [x for x in learn if x['method'] == m]
        cr = [x['steps_to_80'] for x in r if x['steps_to_80'] == x['steps_to_80']]
        lrows.append(dict(method=m, seeds=len(r), train_events=int(sum(x['train_events'] for x in r)),
                          events_per_1000=float(np.mean([x['events_per_1000'] for x in r])),
                          auc=100 * float(np.mean([x['auc'] for x in r])),
                          auc_sd=100 * float(np.std([x['auc'] for x in r])),
                          reached_80=len(cr), steps_to_80_median=float(np.median(cr)) if cr else float('nan'),
                          final_success=float(np.mean([x['final_success'] for x in r])),
                          at_cap=int(sum(x['at_cap'] for x in r)),
                          train_steps=float(np.mean([x['train_steps'] for x in r]))))
    out = os.path.join(dst, 'runs', 'arms%d' % ARMS, 'pooled')
    os.makedirs(out, exist_ok=True)
    write_csv(os.path.join(out, 'methods.csv'), methods)
    write_csv(os.path.join(out, 'tests.csv'), [dict(r, per_seed=json.dumps([round(v, 2) for v in r['per_seed']]))
                                               for r in E])
    write_csv(os.path.join(out, 'learning.csv'), lrows)
    write_csv(os.path.join(out, 'learning_per_seed.csv'), learn)
    write_json(os.path.join(out, 'results.json'), dict(arms=ARMS, seeds=list(seeds), exploratory=E, methods=methods,
                                                       learning=lrows, ni_margin=NI_MARGIN, matd3=MATD3_SET))
    print('[ablations] exploratory family E (Holm over %d tests):' % len(E), flush=True)
    for r in E:
        print('  %s, %s: %s - %s = %+.2f %s [%.2f, %.2f], Holm p %.4f -> %s%s' % (
            r['outcome'], r['condition'], r['a'], r['b'], r['diff'], r['unit'], r['lo'], r['hi'], r['p_holm'],
            r['verdict'], ('' if 'non_inferior' not in r else '; non-inferior' if r['non_inferior']
                           else '; non-inferiority not shown')), flush=True)
    for m in methods:
        print('  %-38s safe success %5.1f%% [%4.1f, %5.1f]  events/ep %5.2f  MuJoCo contact %.1f%% of episodes'
              % (m['method'], m['succ'], m['succ_lo'], m['succ_hi'], m['events'], m['mj_any']), flush=True)
    for r in lrows:
        print('  %-38s AUC %5.1f  80%% in %d seeds (median %s)  events/1000 %.2f  final %.1f%%  at cap %d'
              % (r['method'], r['auc'], r['reached_80'], '{:,.0f}'.format(r['steps_to_80_median'])
                 if r['steps_to_80_median'] == r['steps_to_80_median'] else '-', r['events_per_1000'],
                 r['final_success'], r['at_cap']), flush=True)


# ----------------------------------------------------------------- the whole run
class Tee:
    """Writes everything (errors too) to the console and to the log file."""

    def __init__(self, stream, f):
        self.out, self.f = stream, f

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def main():
    ap = argparse.ArgumentParser(description='exploratory ablations and an off-policy flat baseline (3 PSMs)')
    ap.add_argument('--jobs', type=int, default=15)
    ap.add_argument('--quick', action='store_true', help='smoke test: tiny budgets; its numbers are not results')
    ap.add_argument('--out', default=os.path.join(HERE, 'experiment_ablation'))
    a = ap.parse_args()
    if a.quick:
        seeds, tune_seeds, n_eval, n_val, offset = [45], [91], 6, 4, 9_000_000   # scenarios no other run uses
        s_matd3 = dict(MATD3_SET, warmup=500)
    else:
        seeds, tune_seeds, n_eval, n_val, offset = list(range(45, 55)), [91, 92], 200, 100, 0
        s_matd3 = dict(MATD3_SET)
    dst = os.path.abspath(a.out)
    os.makedirs(os.path.join(dst, 'logs'), exist_ok=True)
    log = open(os.path.join(dst, 'logs', 'ablations.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    print('[ablations] started %s' % time.strftime('%Y-%m-%d %H:%M'), flush=True)
    main_models = {s: os.path.join(SRC, seed_rel(s), 'models.pt') for s in seeds}
    base_cfg = lr.load_models(main_models[seeds[0]])[0]
    if a.quick:
        base_cfg = replace(base_cfg, steps=8000, ll_steps=2000)
    choice = read_json(os.path.join(SRC, 'runs', 'tuning', 'choice.json'))['choice']
    key = dict(code=ex.code_hashes(), ablations=file_hash(os.path.abspath(__file__)), cfg=asdict(base_cfg),
               matd3=s_matd3, quick=a.quick, seeds=seeds, tune_seeds=tune_seeds, n_eval=n_eval, n_val=n_val)
    part = ex.Partial(os.path.join(dst, 'partial'), key)
    t0 = time.time()
    print('[ablations] %s; seeds %s; tuning seeds %s; %d held-out scenarios per seed; %d worker processes; output %s'
          % ('QUICK smoke test' if a.quick else 'full run', seeds, tune_seeds, n_eval, a.jobs, dst), flush=True)

    with lab.keep_awake():
        # 1. tune MATD3's learning rate (same rule as for the other learners)
        tasks = ('matd3_sh', 'matd3')
        got = {(t, k, s): part.load('tune_%s_%d_seed%d' % (t, k, s)) for t in tasks for k in range(len(MATD3_TUNE))
               for s in tune_seeds}

        def tune_jobs():
            return [((t, k, s), (matd3_tune_job, t, k, asdict(base_cfg), s, s_matd3, n_val, offset))
                    for (t, k, s), v in got.items() if v is None]

        def on_tune(tag, r, done, total):
            got[tag] = r
            part.save('tune_%s_%d_seed%d' % tag, r)
            print('[tune] %s lr %g seed %d: validation success %.0f%% (%d of %d, %.0f min)'
                  % (tag[0], MATD3_TUNE[tag[1]]['lr'], tag[2], 100 * np.mean([x['success'] for x in r[3]]), done,
                     total, (time.time() - t0) / 60), flush=True)

        failed = ex._run_pool(a.jobs, [], tune_jobs, None, on_tune, 'tune')
        if failed:
            raise SystemExit('[ablations] tuning: %d run(s) failed; run again to redo only these:\n  %s'
                             % (len(failed), '\n  '.join(failed)))
        tune_rows, matd3_lr = [], {}
        for t in tasks:
            rows = []
            for k in range(len(MATD3_TUNE)):
                e = [x for s in tune_seeds for x in got[(t, k, s)][3]]
                won = [x['steps'] for x in e if x['success']]
                rows.append(dict(learner=t, candidate=k, settings=json.dumps(MATD3_TUNE[k]),
                                 succ=100.0 * float(np.mean([x['success'] for x in e])),
                                 steps=float(np.mean(won)) if won else float('inf'),
                                 validation_events=int(sum(x['coll'] for x in e))))
            best = ex.tune_choice(rows)
            matd3_lr[t] = MATD3_TUNE[best['candidate']]['lr']
            for r in rows:
                r['chosen'] = int(r is best)
            tune_rows += rows
        write_csv(os.path.join(dst, 'runs', 'tuning', 'tuning_matd3.csv'), tune_rows)
        write_json(os.path.join(dst, 'runs', 'tuning', 'choice_matd3.json'), dict(
            lr=matd3_lr, seeds=tune_seeds, validation='1000*seed + e, e < %d' % n_val, rule=
            'highest validation success; within 1 point of it, fewest mean steps of successful episodes; then the '
            'earlier candidate', candidates=MATD3_TUNE, settings=s_matd3))
        print('[tune] chosen learning rates: %s' % json.dumps(matd3_lr), flush=True)

        # 2. train: unshielded skill, then HMARL on it; MATD3 with and without the shield
        ll = {s: part.load('ll_ns_seed%d' % s) for s in seeds}
        runs = {(s, t): part.load('%s_seed%d' % (t, s)) for s in seeds for t in ('hmarl_llns', 'matd3_sh', 'matd3')}
        cfg_h = asdict(replace(base_cfg, **choice['hmarl_ns']))

        def on_ll(s, r):
            ll[s] = dict(state=r[0], stats=r[1], seconds=r[2])
            part.save('ll_ns_seed%d' % s, ll[s])
            print('[train] seed %d skill without shield: %d steps, %d safety events, reach %.0f%% (%.1f min)'
                  % (s, r[1]['steps'], r[1]['events'], 100 * r[1]['reach'], r[2] / 60), flush=True)

        def train_jobs():
            out = []
            for t in ('matd3', 'matd3_sh'):                              # longest runs first
                for s in seeds:
                    if runs[(s, t)] is None:
                        out.append(((s, t), (matd3_job, t, asdict(replace(base_cfg, lr=matd3_lr[t])), s, s_matd3)))
            for s in seeds:
                if runs[(s, 'hmarl_llns')] is None and ll[s] is not None:
                    out.append(((s, 'hmarl_llns'), (hmarl_llns_job, cfg_h, s, ll[s]['state'], ll[s]['stats'])))
            return out

        def on_train(tag, r, done, total):
            runs[tag] = dict(weights=r[0], curve=r[1], stats=r[2], seconds=r[3])
            part.save('%s_seed%d' % (tag[1], tag[0]), runs[tag])
            print('[train] seed %d %-10s done in %5.1f min (%s steps, %d training events%s); %d of %d, %.0f min'
                  % (tag[0], tag[1], r[3] / 60, '{:,}'.format(r[2]['steps']), r[2]['events'],
                     core.budget_note(r[2]['budget']), done, total, (time.time() - t0) / 60), flush=True)

        failed = ex._run_pool(a.jobs, [(s, (ll_ns_job, asdict(base_cfg), s)) for s in seeds if ll[s] is None],
                              train_jobs, on_ll, on_train, 'train')
        if failed:
            raise SystemExit('[ablations] training: %d run(s) failed; run again to redo only these:\n  %s'
                             % (len(failed), '\n  '.join(failed)))
        sh_events = sum(runs[(s, 'matd3_sh')]['stats']['events'] for s in seeds)
        print('[train] MATD3 + shield: %d safety events in training (Theorem 1 predicts 0)%s'
              % (sh_events, '' if sh_events == 0 else ' -- WARNING'), flush=True)
        for s in seeds:                                                   # save models, curves and stats per seed
            d = os.path.join(dst, seed_rel(s))
            os.makedirs(d, exist_ok=True)
            torch.save(dict(cfg=asdict(base_cfg), ll_ns=ll[s]['state'],
                            **{t: runs[(s, t)]['weights'] for t in ('hmarl_llns', 'matd3_sh', 'matd3')}),
                       os.path.join(d, 'models.pt'))
            for t in ('hmarl_llns', 'matd3_sh', 'matd3'):
                write_csv(os.path.join(d, 'curve_%s.csv' % t), runs[(s, t)]['curve'])
            write_json(os.path.join(d, 'train_stats.json'), dict(
                seed=s, low_level_ns=ll[s]['stats'], matd3_lr=matd3_lr, hmarl_ns_settings=choice['hmarl_ns'],
                learners={t: dict(runs[(s, t)]['stats'], seconds=runs[(s, t)]['seconds'])
                          for t in ('hmarl_llns', 'matd3_sh', 'matd3')}))

        # 3. evaluate on the held-out scenarios (with the MuJoCo check)
        methods = ['matd3_sh', 'matd3', 'hmarl_llns', 'scripted_ns', 'random_sh', 'random_ns']
        if a.quick:
            methods += ['ref_hmarl', 'ref_hmarl_ns']
        ev = {(s, m): part.load('eval_%s_seed%d' % (m, s)) for s in seeds for m in methods}

        def eval_jobs():
            return [((s, m), (eval_job, m, s, main_models[s], os.path.join(dst, seed_rel(s), 'models.pt'), n_eval,
                              offset)) for (s, m), v in ev.items() if v is None]

        def on_eval(tag, r, done, total):
            ev[tag] = r
            part.save('eval_%s_seed%d' % (tag[1], tag[0]), r)
            print('[eval] seed %d %-12s safe success %.1f%% (%d of %d, %.0f min)'
                  % (tag[0], tag[1], 100 * np.mean([x['success'] for x in r]), done, total, (time.time() - t0) / 60),
                  flush=True)

        failed = ex._run_pool(a.jobs, [], eval_jobs, None, on_eval, 'eval')
        if failed:
            raise SystemExit('[ablations] evaluation: %d run(s) failed; run again to redo only these:\n  %s'
                             % (len(failed), '\n  '.join(failed)))

    # 4. tests against the main run's HMARL (same scenarios)
    eps, learn = [], []
    for s in seeds:
        e = {NAMES[m]: ev[(s, m)] for m in methods if m in NAMES}
        if a.quick:
            e[HM], e[HM_NS] = ev[(s, 'ref_hmarl')], ev[(s, 'ref_hmarl_ns')]
        else:
            main_eps = read_json(os.path.join(SRC, seed_rel(s), 'episodes.json'))
            e[HM], e[HM_NS] = main_eps[HM], main_eps[HM_NS]
        write_json(os.path.join(dst, seed_rel(s), 'episodes.json'), e)
        eps.append(e)
        st_main = read_json(os.path.join(SRC, seed_rel(s), 'train_stats.json'))
        for k, m in (('hmarl', HM), ('hmarl_ns', HM_NS)):
            learn.append(dict(method=m, seed=s, **learn_row(read_csv(os.path.join(SRC, seed_rel(s), 'curve_%s.csv' % k)),
                                                            st_main['learners'][k], st_main['cfg']['steps'])))
        for t in ('matd3_sh', 'matd3'):
            learn.append(dict(method=NAMES[t], seed=s, **learn_row(runs[(s, t)]['curve'], runs[(s, t)]['stats'],
                                                                   base_cfg.steps)))
        learn.append(dict(method=NAMES['hmarl_llns'], seed=s, **learn_row(
            runs[(s, 'hmarl_llns')]['curve'], runs[(s, 'hmarl_llns')]['stats'], base_cfg.steps,
            extra_events=ll[s]['stats']['events'])))                     # add the skill's safety events
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        pool(dst, seeds, eps, learn, base_cfg.steps)
    write_json(os.path.join(dst, 'provenance.json'), core.provenance(seeds=seeds, quick=a.quick, key=repr(key)))
    print('[ablations] finished in %.0f min; results in %s' % ((time.time() - t0) / 60, dst), flush=True)


if __name__ == '__main__':
    main()

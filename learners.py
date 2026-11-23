"""learners.py -- the learners of the experiment (torch, CPU).

HMARL       the shielded hierarchy (ours). LowLevel: a goal-conditioned tip controller shared by all arms, TD3
            (Fujimoto et al. 2018) with hindsight relabelling (Andrychowicz et al. 2017), pretrained on solo reaching
            with the other arms held still as obstacles, then frozen. Manager: every K steps one option actor shared
            across arms (arm one-hot in its observation) picks a maneuver per arm (approach, yield, circumvent, hold);
            centralized twin critics on the joint observation and the joint option (Lowe et al. 2017);
            straight-through Gumbel-Softmax actor updates; semi-Markov targets y = R - lambda C + gamma^k (1 - d)
            min_m Q'_m(o', w'(o')) with reward and cost in separate replay channels; near-miss prioritized replay.
PPO         single-agent RL: one policy on the joint observation that outputs the joint action of all arms, and a
            value on the joint observation (Schulman et al. 2017).
IPPO        simple multi-agent RL: independent learners, an actor shared across arms on each arm's own observation
            and a decentralized value V(o_i) (de Witt et al. 2020).
MAPPO       cooperative multi-agent RL: the shared actor of IPPO and a centralized value on the joint observation
            (Yu et al. 2022).
Every learner is trained twice, with and without the shield (the shield is then part of its environment: it may
change the sampled command before execution, and the learner learns from the command it sampled), on the same
observation, the same reward and the same Lagrangian safety cost (dual ascent on lambda after every episode), each on
training scenarios of its own stream, for the same budget in environment steps: cfg.steps, and by training to
convergence up to cfg.budget_max times it (core.next_budget). The hierarchy's low-level pretraining steps count toward
its budget. Every learner calls set_seed(seed) before building a network, so learners trained in parallel processes
are identical to learners trained one after the other.
"""
import copy
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import (Replay, clip_norm, extend_note, mlp, next_budget, no_success_yet, set_seed, soft_update, stack,
                  torch_load, torch_setup, train_scenario, training_check, unit)
from dvrk_env import CfgD, DVRKTeamEnv, PLowLevel, obs_dim, run_hier

# key: (name in tables and figures, family, trained and evaluated with the shield)
LEARNERS = {
    'hmarl': ('HMARL + shield (ours)', 'hmarl', True),
    'hmarl_ns': ('HMARL', 'hmarl', False),
    'ppo_sh': ('PPO + shield', 'ppo', True),
    'ppo': ('PPO', 'ppo', False),
    'ippo_sh': ('IPPO + shield', 'ippo', True),
    'ippo': ('IPPO', 'ippo', False),
    'mappo_sh': ('MAPPO + shield', 'mappo', True),
    'mappo': ('MAPPO', 'mappo', False),
}


# ----------------------------------------------------------------- low level
class LowLevel:
    """kind 'td3': a learned actor on ((p - t)/L, (g - p)/L) with L = 30 steps; kind 'p': proportional control."""

    def __init__(self, cfg, kind=None):
        self.c, self.kind = cfg, kind or cfg.ll
        self.actor = mlp(6, 3, cfg.hidden, nn.Tanh())
        self._p = PLowLevel(cfg)
        self.L = 30 * cfg.step

    @staticmethod
    def feats(P, T, G, L):
        return np.concatenate([(P - T) / L, (G - P) / L], axis=-1).astype(np.float32)

    @torch.no_grad()
    def act1(self, p, t, g):
        """Action of one arm with tip p, RCM t, subgoal g (unit-ball units of the step s)."""
        if self.kind == 'p':
            return self._p.act1(p, t, g)
        return self.actor(torch.as_tensor(self.feats(np.asarray(p, float), np.asarray(t, float),
                                                     np.asarray(g, float), self.L))).numpy().astype(float)

    @torch.no_grad()
    def act(self, env, sub):
        """(N, 3) actions of the controlled arms toward their subgoals, from the positions the policies see."""
        if self.kind == 'p':
            return self._p.act(env, sub)
        N = env.N
        return self.actor(torch.as_tensor(self.feats(env.Ps[:N], env.T[:N], sub, self.L))).numpy().astype(float)

    def state(self):
        return dict(kind=self.kind, actor=self.actor.state_dict())

    @classmethod
    def from_state(cls, cfg, st):
        ll = cls(cfg, st['kind'])
        ll.actor.load_state_dict(st['actor'])
        return ll


def solo_step(env, i, a):
    """Arm i moves alone (every other shaft holds still) through the shield and the plant."""
    U = np.zeros((env.M, 3))
    U[i] = clip_norm(a) * env.c.step
    U, _ = env.shield.filter(U, env.P, env.T, np.arange(env.M) == i, env.c.step)
    env.P[i] = env.plant(i, env.P[i] + U[i])
    return env.P[i].copy()


def solo_goal(env, i, rng, r_max=9.0):
    """A training subgoal for arm i: anywhere in the cavity, or within r_max steps of the tip."""
    if rng.random() < 0.2:                                  # sometimes far away: learn to saturate
        return env.plant(i, rng.uniform(env.lo, env.hi))
    return env.plant(i, env.P[i] + rng.uniform(0.0, r_max * env.c.step) * unit(rng.normal(size=3)))


def reach_rate(cfg, ll, n=100, seed=0):
    """Share of shielded solo reaches (1 to 8 steps away, 2K steps, the others static) ending within d_reach, on
    held-out check scenarios 5,500,000 + e."""
    env, rng, ok = DVRKTeamEnv(cfg, shielded=True), np.random.default_rng(seed), 0
    for e in range(n):
        env.reset(5_500_000 + e)
        i = int(rng.integers(env.N))
        g = env.plant(i, env.P[i] + rng.uniform(1.0 * cfg.step, 8.0 * cfg.step) * unit(rng.normal(size=3)))
        for _ in range(2 * cfg.K):
            solo_step(env, i, ll.act1(env.P[i], env.T[i], g))
        ok += int(np.linalg.norm(env.P[i] - g) < cfg.d_reach)
    return ok / n


def pretrain_ll(cfg, seed, log=print):
    """TD3 + HER on solo reaching under the shield; returns (LowLevel, stats). Seeded before any network is built."""
    set_seed(seed)
    ll = LowLevel(cfg)
    st = dict(steps=0, events=0, reach=float('nan'), reach_p=reach_rate(cfg, LowLevel(cfg, 'p')))
    if ll.kind != 'td3':
        st['reach'] = st['reach_p']
        return ll, st
    c, rng = cfg, np.random.default_rng(seed)
    env = DVRKTeamEnv(cfg, shielded=True)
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
        if it % 2 == 0:                                      # delayed actor and target updates
            la = -q[0](torch.cat([O, ll.actor(O)], 1)).mean()
            opt_a.zero_grad()
            la.backward()
            opt_a.step()
            soft_update(a_t, ll.actor, 0.005)
            soft_update(q_t, q, 0.005)

    while st['steps'] < c.ll_steps:
        env.reset(train_scenario('ll', seed, ep))
        ep += 1
        i = int(rng.integers(env.N))
        t, g, traj = env.T[i], solo_goal(env, i, rng), []
        for _ in range(H):
            p = env.P[i].copy()
            if st['steps'] < 1000:
                a = rng.uniform(-1.0, 1.0, 3)
            else:
                a = np.clip(ll.act1(p, t, g) + 0.2 * rng.normal(size=3), -1.0, 1.0)
            p2 = solo_step(env, i, a)
            st['events'] += int((env.clears() < c.d_coll).sum()) + int((env.zclear() < 0.0).sum())
            st['steps'] += 1
            traj.append((p, a, p2))
        for k, (p, a, p2) in enumerate(traj):              # HER: the true goal plus 4 future goals
            for gg in [g] + [traj[int(rng.integers(k, H))][2] for _ in range(4)]:
                BO[pos], BA[pos], BO2[pos] = LowLevel.feats(p, t, gg, ll.L), a, LowLevel.feats(p2, t, gg, ll.L)
                BR[pos] = -np.linalg.norm(p2 - gg) / (10.0 * c.step)
                pos, n = (pos + 1) % cap, min(n + 1, cap)
        if n >= 1000:
            for _ in range(H):
                update()
    st['reach'] = reach_rate(cfg, ll)
    log('[low level] %d steps, %d safety events, reach %.0f%% (proportional reference %.0f%%)'
        % (st['steps'], st['events'], 100 * st['reach'], 100 * st['reach_p']))
    if st['reach'] < st['reach_p'] - 0.05:
        log('[low level] WARNING: below the proportional reference; raise ll_steps or set ll="p"')
    return ll, st


# ----------------------------------------------------------------- training curves and budgets
def _recent(curve, lam):
    tail = curve[-50:]
    return ('success(last 50) %.2f  events(last 50) %.2f  lambda %.2f'
            % (np.mean([x['success'] for x in tail]), np.mean([x['coll'] for x in tail]), lam))


def curve_row(ep, s, lam, steps):
    """One training episode: outcome, multiplier, environment steps so far, how risky its scenario was (number of
    zones, moving zones, a zone across a straight path, a forced crossing) and the shield's interventions."""
    return dict(episode=ep, success=s['success'], coll=s['coll'], ret=s['ret'], lam=lam, steps=steps,
                nz=s['nz'], nmov=s['nmov'], zblock=s['zblock'], forced=s['forced'], n_int=s['n_int'],
                n_mov=s['n_mov'])


def budget_info(curve, used, base, cap, ext):
    """What training to convergence did: the budget used, its extensions, whether the learner stopped at the cap
    while still improving, and whether it ended without a success in its last window."""
    chk = training_check(curve)
    return dict(used=used, base=base, cap=cap, extensions=ext, at_cap=bool(used >= cap),
                still_improving_at_end=bool(chk['still_improving']), improving_in=chk.get('improving_in', []),
                no_success_at_end=bool(no_success_yet(chk)))


def _extend(curve, end, base, cap, cfg, tag, log, ext):
    end2, why = next_budget(curve, end, base, cap, cfg.budget_step, stuck=cfg.budget_stuck)
    if end2 > end:
        ext.append(dict(at=end, to=end2, improving=why))
        log('[%s] %s after %d steps: training on to %d' % (tag, extend_note(why), end, end2))
    return end2


def _dual(lam, cfg, s):
    """Dual ascent on the Lagrange multiplier after an episode with s['coll'] safety events."""
    return float(np.clip(lam + cfg.eta * (s['coll'] - cfg.B), 0.0, cfg.lam_max))


# ----------------------------------------------------------------- HMARL: the option manager
class Manager:
    """Option actor shared across arms plus centralized twin critics on (joint observation, joint option)."""

    def __init__(self, cfg):
        od, self.n = obs_dim(cfg), 4
        self.c, self.N = cfg, cfg.N
        self.actor = mlp(od, self.n, cfg.hidden)
        self.critics = nn.ModuleList([mlp(cfg.N * (od + self.n), 1, cfg.hidden) for _ in range(2)])
        self.actor_t, self.critics_t = copy.deepcopy(self.actor), copy.deepcopy(self.critics)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), cfg.lr)
        self.opt_c = torch.optim.Adam(self.critics.parameters(), cfg.lr)
        self.it = 0

    @torch.no_grad()
    def act(self, O, eps=0.0):
        a = self.actor(torch.as_tensor(O, dtype=torch.float32)).argmax(-1).numpy().copy()
        if eps > 0:
            r = np.random.rand(len(a)) < eps
            a[r] = np.random.randint(self.n, size=int(r.sum()))
        return a

    def q(self, k, X, A, target=False):
        return (self.critics_t if target else self.critics)[k](torch.cat([X, A], 1)).squeeze(1)

    def update(self, buf, lam, batch):
        idx, trs, w = buf.sample(batch)
        O, A, R, C, K, O2, D = stack(trs)
        B = O.shape[0]
        X, X2 = O.reshape(B, -1), O2.reshape(B, -1)
        A1 = F.one_hot(A.long(), self.n).float().reshape(B, -1)
        with torch.no_grad():
            A2 = F.one_hot(self.actor_t(O2).argmax(-1), self.n).float().reshape(B, -1)
            q2 = torch.min(self.q(0, X2, A2, True), self.q(1, X2, A2, True))
            y = R - lam * C + torch.pow(self.c.gamma, K) * (1 - D) * q2
        q0, q1 = self.q(0, X, A1), self.q(1, X, A1)
        wt = torch.as_tensor(w, dtype=torch.float32)
        loss = (wt * (F.smooth_l1_loss(q0, y, reduction='none') + F.smooth_l1_loss(q1, y, reduction='none'))).mean()
        self.opt_c.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), 10.0)
        self.opt_c.step()
        buf.update(idx, (q0 - y).detach().numpy())
        self.it += 1
        if self.it % 2 == 0:                                   # delayed actor and target updates
            raw = self.actor(O)
            Ah = F.gumbel_softmax(raw, tau=self.c.tau_g, hard=True).reshape(B, -1)
            p = F.softmax(raw, -1)
            ent = -(p * F.log_softmax(raw, -1)).sum(-1).mean()
            la = -self.q(0, X, Ah).mean() - self.c.ent * ent + 1e-3 * (raw ** 2).mean()
            self.opt_a.zero_grad()
            la.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.opt_a.step()
            soft_update(self.actor_t, self.actor, 0.01)
            soft_update(self.critics_t, self.critics, 0.01)


def train_hmarl(cfg, seed, ll, ll_steps, shielded=True, stream='hmarl', tag='HMARL', log=print):
    """Epsilon-greedy option episodes with dual ascent on lambda after each one, until the budget (cfg.steps
    environment steps, the low level's ll_steps included) is spent, more while still improving (training to
    convergence). Returns (manager, curve, stats); stats['events'] counts the safety events of all its episodes."""
    set_seed(seed)
    env = DVRKTeamEnv(cfg, shielded)
    env.total_steps = ll_steps                     # the low level's pretraining is part of the budget
    mgr = Manager(cfg)
    buf = Replay(cap=100_000, alpha=0.6)
    lam, curve, events = cfg.lam0, [], 0

    def upd():
        if len(buf) >= cfg.batch:
            for _ in range(cfg.upd_per_option):
                mgr.update(buf, lam, cfg.batch)

    base, cap = cfg.steps, int(round(cfg.budget_max * cfg.steps))
    end, ext, ep = base, [], 0
    while env.total_steps < end:
        eps = max(cfg.eps_min, cfg.eps0 * (1 - (env.total_steps - ll_steps) / (0.6 * (base - ll_steps))))
        s = run_hier(env, lambda env_, O: mgr.act(O, eps), ll, train_scenario(stream, seed, ep), buf.add, upd)
        events += s['coll']
        lam = _dual(lam, cfg, s)
        curve.append(curve_row(ep, s, lam, env.total_steps))
        if ep % 200 == 0:
            log('[%s] ep %5d  steps %7d  %s' % (tag, ep, env.total_steps, _recent(curve, lam)))
        ep += 1
        if env.total_steps >= end:
            end = _extend(curve, end, base, cap, cfg, tag, log, ext)
    return mgr, curve, dict(steps=env.total_steps, ll_steps=ll_steps, events=events, episodes=ep,
                            budget=budget_info(curve, env.total_steps, base, cap, ext))


# ----------------------------------------------------------------- PPO, IPPO, MAPPO
class PPOAgent:
    """mode 'ppo': one policy on the joint observation (N * od) with the joint action (N * 3) and a joint value;
    'ippo': an actor shared across arms on each arm's observation and a decentralized value V(o_i); 'mappo': the
    shared actor and a centralized value on the joint observation. Gaussian policies with a learned state-independent
    log standard deviation; act() returns (N, 3) actions and, when stochastic, the per-arm log-probabilities."""

    def __init__(self, cfg, mode):
        od, N = obs_dim(cfg), cfg.N
        self.c, self.N, self.mode = cfg, N, mode
        joint = mode == 'ppo'
        self.mu = mlp(N * od if joint else od, 3 * N if joint else 3, cfg.hidden)
        self.log_std = nn.Parameter(torch.full((3 * N if joint else 3,), -0.5))
        self.v = mlp(od if mode == 'ippo' else N * od, 1, cfg.hidden)
        self.params = list(self.mu.parameters()) + [self.log_std] + list(self.v.parameters())
        self.opt = torch.optim.Adam(self.params, cfg.ppo_lr)

    def dist(self, O):
        """Per-arm Gaussian over (..., N, 3) for observations O (..., N, od)."""
        if self.mode == 'ppo':
            mu = self.mu(O.reshape(*O.shape[:-2], -1)).reshape(*O.shape[:-1], 3)
            std = self.log_std.exp().reshape(self.N, 3)
        else:
            mu, std = self.mu(O), self.log_std.exp()
        return torch.distributions.Normal(mu, std)

    @torch.no_grad()
    def act(self, O, stochastic=False):
        O = torch.as_tensor(O, dtype=torch.float32)
        d = self.dist(O)
        if not stochastic:
            return d.mean.numpy().astype(float)
        a = d.sample()
        return a.numpy().astype(float), d.log_prob(a).sum(-1).numpy()

    def values(self, O):
        """(..., N) values: the joint value repeated for each arm ('ppo', 'mappo') or each arm's own ('ippo')."""
        if self.mode == 'ippo':
            return self.v(O).squeeze(-1)
        v = self.v(O.reshape(*O.shape[:-2], -1))
        return v.expand(*O.shape[:-2], self.N)

    def state(self):
        return dict(mode=self.mode, mu=self.mu.state_dict(), log_std=self.log_std.detach().clone())

    @classmethod
    def from_state(cls, cfg, st):
        ag = cls(cfg, st['mode'])
        ag.mu.load_state_dict(st['mu'])
        with torch.no_grad():
            ag.log_std.copy_(st['log_std'])
        return ag


def train_ppo(cfg, seed, mode, shielded, stream, tag, log=print):
    """PPO-family training: rollouts of cfg.ppo_rollout steps, GAE, clipped surrogate (parked arms masked), cfg.steps
    environment steps, more while still improving (training to convergence). 'ppo' maximizes the joint log-probability
    ratio of the moving arms with the team advantage; 'mappo' each arm's ratio with the team advantage; 'ippo' each
    arm's ratio with its own advantage from its own value. Returns (agent, curve, stats with the safety events of all
    training steps under 'events')."""
    set_seed(seed)
    env = DVRKTeamEnv(cfg, shielded=shielded)
    ag = PPOAgent(cfg, mode)
    N = cfg.N
    lam, curve, ep, events = cfg.lam0, [], 0, 0
    base, cap = cfg.steps, int(round(cfg.budget_max * cfg.steps))
    end, ext = base, []
    O = env.reset(train_scenario(stream, seed, 0))
    while env.total_steps < end:
        bO, bA, bLP, bR, bD, bM = [], [], [], [], [], []
        for _ in range(cfg.ppo_rollout):
            a, lp = ag.act(O, stochastic=True)
            bO.append(O)
            bA.append(a)
            bLP.append(lp)
            bM.append(~env.parked[:N])
            O, r, cost, done, _ = env.step(a)
            events += int(cost)
            bR.append(r - lam * cost)
            bD.append(float(done))
            if done:
                s = env.summary()
                lam = _dual(lam, cfg, s)
                curve.append(curve_row(ep, s, lam, env.total_steps))
                if ep % 200 == 0:
                    log('[%s] ep %5d  steps %7d  %s' % (tag, ep, env.total_steps, _recent(curve, lam)))
                ep += 1
                O = env.reset(train_scenario(stream, seed, ep))
        n = len(bR)
        Ot = torch.as_tensor(np.array(bO + [O], np.float32))              # (n + 1, N, od)
        with torch.no_grad():
            V = ag.values(Ot).numpy()                                      # (n + 1, N)
        R, D = np.array(bR, np.float32)[:, None], np.array(bD, np.float32)[:, None]
        adv, acc = np.zeros((n, N), np.float32), np.zeros(N, np.float32)
        for t in reversed(range(n)):
            acc = R[t] + cfg.gamma * (1 - D[t]) * V[t + 1] - V[t] + cfg.gamma * cfg.ppo_gae * (1 - D[t]) * acc
            adv[t] = acc
        ret = torch.as_tensor(adv + V[:-1])
        adv = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8))
        Ot = Ot[:-1]
        At = torch.as_tensor(np.array(bA, np.float32))
        LP = torch.as_tensor(np.array(bLP, np.float32))
        Mk = torch.as_tensor(np.array(bM, np.float32))
        for _ in range(cfg.ppo_epochs):
            for idx in torch.randperm(n).split(cfg.ppo_mb):
                lp = ag.dist(Ot[idx]).log_prob(At[idx]).sum(-1)            # (b, N)
                m = Mk[idx]
                if mode == 'ppo':                                         # one agent: the joint action's ratio
                    ratio = ((lp - LP[idx]) * m).sum(-1).exp()
                    a_ = adv[idx][:, 0]
                    surr = torch.min(ratio * a_, ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * a_)
                    pl = -surr.mean()
                else:                                                     # one ratio per arm
                    ratio = (lp - LP[idx]).exp()
                    a_ = adv[idx]
                    surr = torch.min(ratio * a_, ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * a_)
                    pl = -(surr * m).sum() / m.sum().clamp_min(1.0)
                vl = F.smooth_l1_loss(ag.values(Ot[idx]), ret[idx])
                ag.opt.zero_grad()
                (pl + 0.5 * vl).backward()
                nn.utils.clip_grad_norm_(ag.params, 0.5)
                ag.opt.step()
        if env.total_steps >= end:
            end = _extend(curve, end, base, cap, cfg, tag, log, ext)
    return ag, curve, dict(steps=env.total_steps, events=events, episodes=ep,
                           budget=budget_info(curve, env.total_steps, base, cap, ext))


# ----------------------------------------------------------------- tasks for worker processes
def train_task(task, cfg_dict, seed, ll_state=None, ll_stats=None, log=None):
    """One learner (a key of LEARNERS), as a module-level function for worker processes. The hierarchy needs the
    seed's pretrained low level (ll_state, ll_stats). Returns (task, weights, curve, stats)."""
    torch_setup(1)
    cfg = CfgD(**cfg_dict)
    log = log or (lambda *a: None)
    name, family, shielded = LEARNERS[task]
    if family == 'hmarl':
        ll = LowLevel.from_state(cfg, ll_state)
        mgr, curve, st = train_hmarl(cfg, seed, ll, ll_stats['steps'], shielded=shielded, stream=task, tag=name, log=log)
        return task, mgr.actor.state_dict(), curve, st
    ag, curve, st = train_ppo(cfg, seed, family, shielded, task, name, log=log)
    return task, ag.state(), curve, st


# ----------------------------------------------------------------- saving
def save_models(path, cfg, W):
    """W: {'ll': LowLevel.state(), 'hmarl' and 'hmarl_ns': manager actor weights, the PPO family: PPOAgent.state()}."""
    torch.save(dict(cfg=asdict(cfg), **W), path)


def load_models(path):
    st = torch_load(path)
    cfg = CfgD(**st['cfg'])
    M = {'ll': LowLevel.from_state(cfg, st['ll'])}
    for k, (_, family, _) in LEARNERS.items():
        if k not in st:
            continue
        if family == 'hmarl':
            M[k] = Manager(cfg)
            M[k].actor.load_state_dict(st[k])
        else:
            M[k] = PPOAgent.from_state(cfg, st[k])
    return cfg, M

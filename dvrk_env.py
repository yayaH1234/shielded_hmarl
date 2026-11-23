"""dvrk_env.py -- the surgical scene: a team of dVRK patient-side manipulators in a small cavity. numpy only, CPU.

Scene       N controlled PSMs (3 or 4) and the passive ECM (endoscope camera manipulator) of the da Vinci Research Kit,
            their remote centres of motion (RCMs) on a ring of ports 2 cm above a 14 x 14 x 10 cm cavity, and 1 to 3
            forbidden zones (critical structures, balls of radius zone_R; half of them move with breathing). Each
            controlled arm must bring its instrument tip to its target and hold it there (a parked arm, holding
            tissue, stays as an obstacle) within T steps without a safety event.
Plant       p <- Proj_i(p + u): every command is projected onto the arm's reachable set, the cavity and the dVRK joint
            limits of dvrk.py (yaw, pitch, insertion), idempotent on the states it produces.
Geometry    every instrument, the endoscope included, is the segment from its RCM to its tip: an 8-mm shaft.
            Safety events: two shafts closer than d_coll (1.5 cm between centre lines), or a shaft inside a zone.
            An optional MuJoCo observer (dvrk.Scene) counts link-level contacts of the full arm models independently.
Shield      the decentralized shaft-level filter of core.py over all shafts (the ECM's is static: rho = 1).
Maneuvers   approach, yield, circumvent, hold -> subgoals for the low level (the options of the hierarchy).
Controllers PLowLevel (analytic proportional low level), run_hier (one maneuver per arm every K steps), Scripted
            (sticky right-of-way teacher), approach only, random, potential field (Khatib 1986), sequential prioritized
            planning (Erdmann and Lozano-Perez 1987), run_prim.

Constants the method does not fix are marked `# assumed`; the difficulty audit (experiment.py audit,
PREREGISTRATION.md) checks the scene before any learning run. Random streams: for a scenario seed, the scenario, the
sensing and actuation noise and the random policy each draw from their own generator, so every method meets the same
scenario (common random numbers).
"""
import math
from dataclasses import dataclass

import numpy as np

from core import Shield, clip_norm, seg_seg, seg_seg_f, seg_seg_many, unit
from dvrk import Mount

APPROACH, YIELD, CIRC, HOLD = range(4)              # per-arm maneuvers (the options)
MANEUVERS = ('approach', 'yield', 'circumvent', 'hold')


@dataclass
class CfgD:
    """Lengths in cm. One settings object for the scene, the shield, the reward and every learner, so that all
    learners meet the same task and the same budgets (PREREGISTRATION.md)."""
    # team and scene
    N: int = 3                             # controlled PSMs: 3 (the full dVRK) or 4
    ecm: bool = True                       # the passive ECM (endoscope) takes the port at ecm_az
    box: tuple = (7.0, 7.0, 10.0)          # cavity: x and y in [-7, 7], z in [0, 10] cm                 # assumed
    ring_r: float = 6.0                    # ports on a ring of this radius, cm (8.5 cm apart with 4 ports) # assumed
    port_z: float = 12.0                   # remote centres 2 cm above the cavity (the abdominal wall)     # assumed
    ecm_az: float = 90.0                   # ECM port azimuth, deg; the PSMs share the rest of the ring evenly
    ins_min: float = 3.0                   # smallest tip depth beyond the RCM, cm (wrist out of the cannula) # assumed
    start_r: tuple = (1.5, 4.5)            # starts beneath each arm's port: radius, cm                    # assumed
    start_z: tuple = (6.0, 8.5)            #   and height, cm                                             # assumed
    start_spread: float = 30.0             #   azimuth within +- this of the port's, deg                  # assumed
    target_mode: str = 'uniform'           # where targets lie: 'uniform', 'site' or 'cross' (see draw)   # assumed
    target_xy: float = 4.0                 # uniform: x and y in [-4, 4] cm                               # assumed
    target_z: tuple = (1.5, 4.5)           # every mode: height, cm                                       # assumed
    site_xy: float = 2.0                   # site: the operative site's centre, x and y in [-2, 2] cm     # assumed
    site_r: tuple = (1.5, 3.0)             #   each target this far from it, cm                           # assumed
    target_r: tuple = (0.5, 4.0)           # cross: radius from the cavity's centre, cm                   # assumed
    cross_spread: float = 50.0             #   azimuth within +- this of the side opposite the port, deg  # assumed
    ecm_tip: tuple = (0.0, 2.75, 7.25)     # endoscope tip (camera), cm, jittered by ecm_jitter per scenario # assumed
    ecm_jitter: float = 0.75                                                                              # assumed
    step: float = 0.4                      # s: tip displacement bound per step, cm (4 cm/s at 10 Hz)
    T: int = 200                           # horizon, steps (20 s)
    d_coll: float = 1.2                    # safety event: 8-mm shafts with centre lines closer than 1.2 cm (a
                                           # surface gap below 4 mm)
    d_hard: float = 1.45                   # the shield's hard floor
    d_margin: float = 1.8                  # its barrier margin
    alpha: float = 0.35
    d_feas: float = 2.2                    # certificate: start and goal shafts this far apart
    d_reach: float = 0.5                   # an arm within this of its target parks there                 # assumed
    certify: bool = True                   # shaft-level certificate (False: tip separation only)
    # options of the hierarchy
    K: int = 8                             # primitive steps per option                                   # assumed
    man_step: float = 3.0                  # approach / circumvent subgoal reach, cm                       # assumed
    yield_step: float = 1.5                                                                               # assumed
    # reward and cost (the same for every learner)
    w_p: float = 2.0                       # progress shaping, per cm                                     # assumed
    R_g: float = 10.0                      # reach bonus per arm                                          # assumed
    w_t: float = 0.02                      # time pressure per moving arm                                 # assumed
    w_prox: float = 0.1                    # soft proximity term                                          # assumed
    gamma: float = 0.98                                                                                   # assumed
    lam0: float = 2.0                      # Lagrange multiplier of the safety cost: start, step, cap; B: the
    eta: float = 0.05                      # per-episode event budget of the dual ascent                  # assumed
    lam_max: float = 20.0                                                                                 # assumed
    B: float = 0.25                                                                                       # assumed
    # learners
    hidden: tuple = (128, 128)
    batch: int = 128                       # off-policy minibatch (low level, manager)                    # assumed
    lr: float = 1e-3                       # manager learning rate (tuned, experiment.TUNE)
    ll: str = 'td3'                        # low level: 'td3' (TD3 + HER) or 'p' (proportional)
    ll_steps: int = 15_000                 # low-level pretraining steps (counted in the hierarchy's budget) # assumed
    upd_per_option: int = 4                                                                               # assumed
    eps0: float = 0.3                                                                                     # assumed
    eps_min: float = 0.05                                                                                 # assumed
    tau_g: float = 1.0                     # Gumbel-Softmax temperature                                   # assumed
    ent: float = 0.01                      # option actor's entropy bonus                                 # assumed
    ppo_lr: float = 3e-4                   # PPO, IPPO and MAPPO learning rate (tuned, experiment.TUNE)
    ppo_rollout: int = 2000                                                                               # assumed
    ppo_epochs: int = 10                                                                                  # assumed
    ppo_mb: int = 500                                                                                     # assumed
    ppo_clip: float = 0.2
    ppo_gae: float = 0.95
    # budgets: environment steps, the same for every learner (the hierarchy's low-level pretraining included)
    steps: int = 250_000                   # base budget                                                  # assumed
    budget_step: float = 0.5               # training to convergence: a learner still improving at the end of its
    budget_max: float = 4.0                # budget (core.training_check), or without a success in its last fifth,
    budget_stuck: bool = True              # trains on, budget_step times the base at a time, up to budget_max times it
    n_eval: int = 200
    act_noise: float = 0.0                 # robustness only: unmodelled actuation noise, cm per axis
    obs_noise: float = 0.0                 # robustness only: position noise seen by the policies, cm
    # forbidden zones (critical structures)
    zones: int = 3                         # each scenario draws zones_min to zones of them, each in the path of an
    zones_min: int = 1                     # arm drawn at random                                          # assumed
    zone_R: float = 1.0                    # zone radius, cm                                              # assumed
    zone_margin: float = 0.5               # barrier margin beyond the radius, cm                         # assumed
    zone_hard: float = 0.25                # hard floor beyond the radius, cm                             # assumed
    zone_gap: tuple = (0.15, 0.5)          # goal-shaft clearance beyond R + margin, cm                   # assumed
    zone_move_p: float = 0.5               # probability that a zone moves with breathing                 # assumed
    zone_amp: float = 0.4                  # its centre oscillates +- zone_amp cm along zone_axis         # assumed
    zone_period: int = 40                  # period in steps (4 s at 10 Hz, 15 breaths per minute)        # assumed
    zone_axis: tuple = (0.0, 1.0, 0.0)     # cranio-caudal axis                                           # assumed


def n_shafts(cfg):
    return cfg.N + (1 if cfg.ecm else 0)


def obs_dim(cfg):
    """Per-arm observation size: own state 7, per other shaft 9 (the ECM's too), time 1, arm one-hot N; with
    forbidden zones 5 more (own zone clearance, clearance swept on the way to the target, offset to that zone)."""
    return 8 + 9 * (n_shafts(cfg) - 1) + cfg.N + (5 if cfg.zones else 0)


def port_azimuths(cfg):
    """Port azimuths (deg) of the N PSMs, then the ECM: the ports spread evenly over the ring."""
    if not cfg.ecm:
        return [cfg.ecm_az + 360.0 * (k + 0.5) / cfg.N for k in range(cfg.N)]
    n = cfg.N + 1
    return [cfg.ecm_az + 360.0 * (k + 1) / n for k in range(cfg.N)] + [cfg.ecm_az]


def shaft_zone(T, P, Z):
    """Distances (M, K) from each zone centre Z[k] to each shaft T[i]-P[i], with the closest shaft points
    (M, K, 3) and their shaft parameters (M, K), 0 at the RCM and 1 at the tip."""
    T, P, Z = (np.asarray(x, float).reshape(-1, 3) for x in (T, P, Z))
    d = P - T
    dd = np.maximum((d * d).sum(-1), 1e-12)
    s = np.clip(((Z[None, :, :] - T[:, None, :]) * d[:, None, :]).sum(-1) / dd[:, None], 0.0, 1.0)
    cp = T[:, None, :] + s[..., None] * d[:, None, :]
    return np.linalg.norm(cp - Z[None], axis=-1), cp, s


class DVRKTeamEnv:
    """Arm i pivots about its RCM T[i] and applies p_i <- Proj_i(p_i + u_i). Arrays over shafts (T, P, g, parked)
    have M = N + 1 rows when the ECM is present, the ECM last: its shaft is static and always 'parked'.
    Observations, actions and options cover the N controlled arms. An arm within d_reach of its target parks there.
    Clearances are distances between whole shaft segments; a safety event is one shaft pair below d_coll for one
    step, or one shaft inside a forbidden zone at its current position. Moving zones are certified, shielded and
    planned around through their motion envelope, the ball of radius R + amplitude about their mean centre."""

    def __init__(self, cfg, shielded=True, scene=False):
        self.c = c = cfg
        self.N, self.M = c.N, n_shafts(c)
        self.lo = np.array([-c.box[0], -c.box[1], 0.0])
        self.hi = np.array([c.box[0], c.box[1], c.box[2]])
        az = np.deg2rad(port_azimuths(c))
        self.T = np.stack([c.ring_r * np.cos(az), c.ring_r * np.sin(az), np.full(self.M, c.port_z)], axis=1)
        self.TL = self.T.tolist()
        kinds = ['psm'] * c.N + (['ecm'] if c.ecm else [])
        self.mounts = [Mount(k, self.T[i], az[i], c.ins_min) for i, k in enumerate(kinds)]
        self.pairs = [(i, j) for i in range(self.M) for j in range(i + 1, self.M)]
        self._pi, self._pj = (np.array(x, dtype=int) for x in zip(*self.pairs))
        oth = [(i, j) for i in range(self.N) for j in [(i + k) % self.N for k in range(1, self.N)] +
               list(range(self.N, self.M))]
        self._oi, self._oj = (np.array(x, dtype=int) for x in zip(*oth))
        self.shield = Shield(c.d_margin, c.d_hard, c.alpha, plant=self.plant) if shielded else None
        self.total_steps = self.draws = 0
        self.Z, self.zphase, self.t = np.zeros((0, 3)), 0.0, 0
        self.Zamp, self.ZR = np.zeros(0), np.zeros(0)                # per scenario: amplitudes, envelope radii
        self.scene = None
        if scene:                                                    # MuJoCo observer of the full arm models
            from dvrk import Scene
            self.scene = Scene(self.mounts, max_zones=max(1, c.zones), zone_r=c.zone_R, lo=self.lo, hi=self.hi)

    def plant(self, i, p):
        """Projection onto arm i's reachable set (idempotent); the shield's backup evaluates candidates through it."""
        return self.mounts[i].project(p, self.lo, self.hi)

    def clears(self, P=None):
        P = (self.P if P is None else np.asarray(P, float)).tolist()
        T = self.TL
        return np.array([seg_seg_f(T[i], P[i], T[j], P[j])[4] for i, j in self.pairs])

    def zone_pos(self, t=None):
        """(K, 3) zone centres at step t: moving zones oscillate along zone_axis about their mean centre."""
        t = self.t if t is None else t
        if not self.Zamp.any():
            return self.Z
        w = np.sin(2.0 * np.pi * t / self.c.zone_period + self.zphase)
        return self.Z + self.Zamp[:, None] * w * unit(np.asarray(self.c.zone_axis, float))[None]

    def zclear(self, P=None):
        """(M, K) clearances of the shafts beyond the zone radius at the zones' current positions; a negative
        value is a touch (a safety event)."""
        P = self.P if P is None else P
        if not len(self.Z):
            return np.zeros((self.M, 0))
        return shaft_zone(self.T, P, self.zone_pos())[0] - self.c.zone_R

    def zclear_env(self, P=None, Z=None, R=None):
        """(M, K) clearances of the shafts beyond the zones' motion envelopes: what the certificate, the shield,
        the maneuvers and the observation use. R: envelope radii (K,)."""
        P, Z, R = self.P if P is None else P, self.Z if Z is None else Z, self.ZR if R is None else R
        if not len(Z):
            return np.zeros((self.M, 0))
        return shaft_zone(self.T, P, Z)[0] - R

    # ---------------------------------------------------------------- scenarios
    def draw_batch(self, rng, B):
        """B independent candidate scenarios without any check: starts (B, M, 3) and targets (B, M, 3). Starts lie
        beneath each arm's own port; targets by target_mode: 'uniform' anywhere in the central region, 'site' around
        one operative site (its centre drawn in the central region, each target site_r from it in the plane), 'cross'
        on the far side of the cavity from the arm's own port (azimuth opposite the port's within cross_spread,
        radius in target_r); the endoscope's tip near its nominal position (its start is its goal). Every point is
        projected onto its arm's reachable set.                                                    # assumed"""
        c, N = self.c, self.N
        az = np.deg2rad(np.asarray(port_azimuths(c)[:N]))
        a = az + np.deg2rad(rng.uniform(-c.start_spread, c.start_spread, (B, N)))
        r = rng.uniform(*c.start_r, (B, N))
        S = np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(*c.start_z, (B, N))], axis=2)
        z = rng.uniform(*c.target_z, (B, N))
        if c.target_mode == 'site':
            ctr = rng.uniform(-c.site_xy, c.site_xy, (B, 1, 2))
            b, rr = rng.uniform(0.0, 2.0 * np.pi, (B, N)), rng.uniform(*c.site_r, (B, N))
            G = np.stack([ctr[..., 0] + rr * np.cos(b), ctr[..., 1] + rr * np.sin(b), z], axis=2)
        elif c.target_mode == 'cross':
            b = az + np.pi + np.deg2rad(rng.uniform(-c.cross_spread, c.cross_spread, (B, N)))
            rr = rng.uniform(*c.target_r, (B, N))
            G = np.stack([rr * np.cos(b), rr * np.sin(b), z], axis=2)
        else:
            G = np.stack([rng.uniform(-c.target_xy, c.target_xy, (B, N)),
                          rng.uniform(-c.target_xy, c.target_xy, (B, N)), z], axis=2)
        for i in range(N):
            S[:, i] = self.mounts[i].project_many(S[:, i], self.lo, self.hi)
            G[:, i] = self.mounts[i].project_many(G[:, i], self.lo, self.hi)
        if c.ecm:
            e = np.asarray(c.ecm_tip, float) + rng.uniform(-c.ecm_jitter, c.ecm_jitter, (B, 3))
            e = self.mounts[N].project_many(e, self.lo, self.hi)[:, None, :]
            S, G = np.concatenate([S, e], 1), np.concatenate([G, e], 1)
        return S, G

    def draw(self, rng):
        """One candidate scenario (starts (M, 3), targets (M, 3)) without any check."""
        S, G = self.draw_batch(rng, 1)
        return S[0], G[0]

    def tips_apart(self, S, G):
        """The naive check: start tips and target tips pairwise at least d_feas apart."""
        return all(np.linalg.norm(X[i] - X[j]) >= self.c.d_feas for X in (S, G) for i, j in self.pairs)

    def draw_zones(self, rng, S, G, K):
        """K forbidden zones, their placement new in every scenario: each lies beside the goal shaft of a controlled
        arm i drawn uniformly, at 55 to 80% of its length from the RCM, on the side of arm i's start, so the
        straight sweep from the start shaft to the goal shaft passes through it, and the goal shaft clears its
        motion envelope by the margin plus a gap; it moves with breathing with probability zone_move_p.
        Returns (centres (K, 3), amplitudes (K,)).                                         # assumed"""
        c = self.c
        if K <= 0:
            return np.zeros((0, 3)), np.zeros(0)
        Z, amp = [], []
        for _ in range(K):
            i = int(rng.integers(self.N))
            a = c.zone_amp if rng.random() < c.zone_move_p else 0.0
            d = G[i] - self.T[i]
            on = self.T[i] + rng.uniform(0.55, 0.8) * d
            v = S[i] - on
            v = v - float(v @ d) / float(d @ d) * d
            n = unit(v) if float(np.linalg.norm(v)) > 1e-6 else unit(np.cross(d, rng.normal(size=3)))
            Z.append(on + (c.zone_R + a + c.zone_margin + rng.uniform(*c.zone_gap)) * n)
            amp.append(a)
        return np.array(Z, dtype=float).reshape(-1, 3), np.array(amp, dtype=float)

    def certified(self, S, G, Z=None, amp=None):
        """Shaft-level certificate: every pair of induced shafts (start-start, goal-goal, start-goal and
        goal-start; the endoscope's included) clears d_feas, whatever order the arms park in; and the zones pass
        zones_ok."""
        I, J, T = self._pi, self._pj, self.T
        ok = all(bool(np.all(seg_seg_many(T[I], X[I], T[J], Y[J])[4] >= self.c.d_feas))
                 for X, Y in ((S, S), (G, G), (S, G), (G, S)))
        return ok and self.zones_ok(S, G, Z, amp)

    def zones_ok(self, S, G, Z=None, amp=None):
        """Every zone, with its motion envelope, lies inside the cavity, and every start and goal shaft clears every
        envelope by its margin plus 0.3 steps."""
        Z = self.Z if Z is None else Z
        R = self.ZR if amp is None else self.c.zone_R + amp
        if not len(Z):
            return True
        ok = bool(np.all(Z - R[:, None] >= self.lo) and np.all(Z + R[:, None] <= self.hi))
        return ok and min(float(self.zclear_env(X, Z, R).min()) for X in (S, G)) >= self.c.zone_margin + 0.3 * self.c.step

    def pairs_ok(self, S, G):
        """(B,) mask of candidates (S, G of shape (B, M, 3)) whose induced shafts, start-start, goal-goal,
        start-goal and goal-start, all clear d_feas."""
        I, J, T = self._pi, self._pj, self.T
        ok = np.ones(len(S), bool)
        for X, Y in ((S, S), (G, G), (S, G), (G, S)):
            ok &= np.all(seg_seg_many(T[I], X[:, I], T[J], Y[:, J])[4] >= self.c.d_feas, axis=1)
        return ok

    def sample(self, rng, certify=True, batch=256):
        """(starts, targets, zone centres, zone amplitudes) of a scenario that passes the certificate: rejection
        sampling, so scenarios are uniform over the certified ones (candidates are drawn and checked `batch` at a
        time, and the first that passes is taken). For a candidate whose shafts pass, the zones are drawn up to 50
        times; the number of zones is drawn once, uniform in [zones_min, zones], and kept while the rest is redrawn,
        so certified scenarios have every number of zones equally often. self.draws counts the candidates."""
        c = self.c
        K = int(rng.integers(c.zones_min, c.zones + 1)) if c.zones > 0 else 0
        for _ in range(400):
            S, G = self.draw_batch(rng, batch)
            ok = self.pairs_ok(S, G) if certify else np.array([self.tips_apart(S[b], G[b]) for b in range(batch)])
            for b in np.flatnonzero(ok):
                for _ in range(50 if certify else 1):
                    Z, amp = self.draw_zones(rng, S[b], G[b], K)
                    if not certify or self.zones_ok(S[b], G[b], Z, amp):
                        self.draws += int(b) + 1
                        return S[b], G[b], Z, amp
            self.draws += batch
        raise RuntimeError('no certified scenario in %d draws: widen the ranges in draw_batch()' % (400 * batch))

    def forced(self, S, G, n=21):
        """Forced crossing: the synchronized straight-line plan takes two shafts below d_coll."""
        return any(self.clears((1 - u) * S + u * G).min() < self.c.d_coll for u in np.linspace(0, 1, n))

    # ---------------------------------------------------------------- dynamics
    def reset(self, seed, certify=None):
        self.rng = np.random.default_rng(seed)                 # scenario
        self.noise_rng = np.random.default_rng([seed, 1])      # sensing and actuation noise
        self.pol_rng = np.random.default_rng([seed, 2])        # random policy
        self.draws = 0
        self.S, self.g, self.Z, self.Zamp = self.sample(self.rng, self.c.certify if certify is None else certify)
        self.ZR = self.c.zone_R + self.Zamp
        self.zphase = float(self.rng.uniform(0.0, 2.0 * np.pi)) if self.Zamp.any() else 0.0
        if self.shield is not None:                   # moving zones: their motion envelopes, which are static
            self.shield.zones = [(x, r, self.c.zone_margin, self.c.zone_hard) for x, r in zip(self.Z, self.ZR)]
        self.P = self.S.copy()
        self.parked = np.zeros(self.M, bool)
        self.parked[self.N:] = True                   # the endoscope never moves
        self.t = self.events = self.n_int = self.n_mov = self.n_backup = self.zev = 0
        self.mj_in = self.mj_out = self.mj_zone = 0
        self.ret, self.reached = 0.0, False
        self.forced_crossing = self.forced(self.S, self.g)
        self.zone_block = bool(len(self.Z)) and min(sweep_zone(self, i, self.S[i], self.g[i])[0]
                                                    for i in range(self.N)) < 0.0
        self.worst = float(self.clears().min())
        zc = self.zclear()
        self.worst_z = float(zc.min()) if zc.size else float('nan')
        self.log = [(self.P.copy(), self.worst, self.worst_z)]
        return self.obs()

    def obs(self):
        """(N, obs_dim) per-arm observations: own state, the other shafts in cyclic order (the endoscope's last),
        time, arm one-hot, zones. Policies, maneuvers and the teacher read Ps (noisy when obs_noise > 0); the shield
        reads the true P."""
        c, N, M = self.c, self.N, self.M
        noise = self.noise_rng.normal(0.0, c.obs_noise, self.P.shape) if c.obs_noise > 0 else 0.0
        P = self.Ps = self.P + noise
        if c.obs_noise > 0 and M > N:
            P[N:] = self.P[N:]
        T, g = self.T, self.g
        L, Lc = 30 * c.step, 10 * c.step                       # position and clearance normalizers
        I, J = self._oi, self._oj                              # arm i, its other shafts j in cyclic order
        d_sh = seg_seg_many(T[I], P[I], T[J], P[J])[4]         # shaft i to shaft j
        d_gl = seg_seg_many(P[I], g[I], T[J], P[J])[4]         # arm i's straight goal line to shaft j
        other = np.concatenate([(P[J] - P[I]) / L, (g[J] - P[J]) / L, self.parked[J, None].astype(float),
                                d_sh[:, None] / Lc, d_gl[:, None] / Lc], axis=1).reshape(N, -1)
        parts = [(P[:N] - T[:N]) / L, (g[:N] - P[:N]) / L, self.parked[:N, None].astype(float), other,
                 np.full((N, 1), self.t / c.T), np.eye(N)]
        if c.zones:
            if len(self.Z):
                zc = self.zclear_env(P)[:N].min(1)
                h, k = sweep_zones(self, P[:N], g[:N])
                parts += [((zc - c.zone_margin) / Lc)[:, None], ((h - c.zone_margin) / Lc)[:, None],
                          (self.Z[k] - P[:N]) / L]
            else:
                parts += [np.ones((N, 2)), np.zeros((N, 3))]
        self.O = np.concatenate(parts, axis=1).astype(np.float32)
        return self.O

    def step(self, A):
        """A: (N, 3) actions of the controlled arms (scaled into the unit ball); parked arms ignore theirs.
        Returns (obs, r, cost, done, info); info['U'] is the command after the shield, before noise."""
        c, N, M = self.c, self.N, self.M
        mov = ~self.parked
        U = np.zeros((M, 3))
        U[:N] = np.array([clip_norm(a) for a in np.asarray(A, float).reshape(N, 3)]) * c.step
        U[self.parked] = 0.0
        if self.shield is not None:
            U, inter = self.shield.filter(U, self.P, self.T, mov, c.step)
            self.n_int += int(inter[mov].sum())
            self.n_backup += int(self.shield.backup[mov].sum())
        self.n_mov += int(mov.sum())
        cmd = U.copy()
        if c.act_noise > 0:                                    # one (M, 3) draw per step: common numbers
            noise = self.noise_rng.normal(0.0, c.act_noise, (M, 3))
            U[mov] += noise[mov]
        d0 = np.linalg.norm(self.P - self.g, axis=1)
        self.P = self.advance(U)
        self.t += 1                                            # the zones move to their positions at t + 1
        d1 = np.linalg.norm(self.P - self.g, axis=1)
        new = mov & (d1 < c.d_reach)
        self.parked |= new
        cs = self.clears()
        zc = self.zclear()                                     # zones where they are now
        ze = self.zclear_env()                                 # their motion envelopes
        zhit = int((zc < 0.0).sum())                           # a shaft touching a forbidden zone
        cost = int((cs < c.d_coll).sum()) + zhit
        r = (c.w_p * float(((d0 - d1) * mov).sum()) + c.R_g * int(new.sum()) - c.w_t * int(mov.sum())
             - c.w_prox * float((np.maximum(0.0, c.d_margin - cs) / c.d_margin).sum()))
        if zc.size:
            r -= c.w_prox * float((np.maximum(0.0, c.zone_margin - ze) / c.zone_margin).sum())
            self.worst_z = min(self.worst_z, float(zc.min()))
        if self.scene is not None:                             # link-level contacts of the full arm models
            con = self.scene.update(self.P, self.zone_pos())
            self.mj_in += len(con['inside'])
            self.mj_out += len(con['outside'])
            self.mj_zone += len(con['zone'])
        self.events += cost
        self.zev += zhit
        self.worst = min(self.worst, float(cs.min()))
        self.total_steps += 1
        self.ret += r
        minz = float(zc.min()) if zc.size else float('inf')
        self.log.append((self.P.copy(), float(cs.min()), minz))
        self.reached = bool(self.parked.all())
        done = self.reached or self.t >= c.T
        return self.obs(), float(r), float(cost), done, {'minclr': float(cs.min()), 'minz': float(ze.min()) if ze.size
                                                         else float('inf'), 'U': cmd}

    def advance(self, U):
        """Kinematic plant over every shaft (the endoscope's command is always zero)."""
        return np.stack([self.plant(i, self.P[i] + U[i]) if i < self.N else self.P[i] for i in range(self.M)])

    def summary(self):
        succ = bool(self.reached and self.events == 0)
        return dict(success=int(succ), coll=self.events, cf=int(self.events > 0),
                    to=int(not succ and self.events == 0), clr=self.worst, n_int=self.n_int,
                    n_backup=self.n_backup, n_mov=self.n_mov, steps=self.t, ret=self.ret,
                    forced=int(self.forced_crossing), parked=int(self.parked[:self.N].sum()), draws=self.draws,
                    zev=self.zev, zclr=self.worst_z, zblock=int(self.zone_block), nz=int(len(self.Z)),
                    nmov=int((self.Zamp > 0).sum()), mj_in=self.mj_in, mj_out=self.mj_out, mj_zone=self.mj_zone)


def sampler_stats(cfg, n=1000, seed=0):
    """Why the certificate matters: with tip-separation sampling only, the share (%) of scenarios whose start
    shafts are already below d_coll and whose goal configuration collides; and the mean number of draws per
    certified reset."""
    env, rng = DVRKTeamEnv(cfg), np.random.default_rng(seed)
    start = goal = 0
    for _ in range(n):
        S, G = env.sample(rng, certify=False)[:2]
        start += int(env.clears(S).min() < cfg.d_coll)
        goal += int(env.clears(G).min() < cfg.d_coll)
    env.draws = 0
    for _ in range(200):
        env.sample(rng, certify=True)
    return dict(naive_start_coll=100 * start / n, naive_goal_infeas=100 * goal / n, draws=env.draws / 200)


# ----------------------------------------------------------------- shaft-aware maneuvers
def nearest_shaft(env, i):
    """seg_seg data (s, t, c_i, c_j, dist) of arm i's shaft against its nearest other shaft (the endoscope's too)."""
    P = env.Ps
    return min((seg_seg(env.T[i], P[i], env.T[j], P[j]) for j in range(env.M) if j != i), key=lambda x: x[4])


def blocker(env, i):
    """(j, distance) of the other shaft closest to arm i's straight goal line."""
    P = env.Ps
    return min(((j, seg_seg(P[i], env.g[i], env.T[j], P[j])[4]) for j in range(env.M) if j != i),
               key=lambda x: x[1])


def sweep_zone(env, i, p, g, n=9):
    """(clearance beyond the envelope, zone k) of the closest approach of arm i's shaft to a zone's motion
    envelope while its tip moves straight from p to g; (inf, -1) without zones."""
    if not len(env.Z):
        return float('inf'), -1
    u = np.linspace(0.0, 1.0, n)[:, None]
    h = shaft_zone(np.repeat(env.T[i][None], n, 0), (1 - u) * p + u * g, env.Z)[0].min(0) - env.ZR
    k = int(np.argmin(h))
    return float(h[k]), k


def sweep_zones(env, P, G, n=9):
    """sweep_zone for the first len(P) arms at once: (clearances (n_arms,), zones (n_arms,))."""
    m = len(P)
    u = np.linspace(0.0, 1.0, n)[None, :, None]
    tips = (1 - u) * P[:, None, :] + u * G[:, None, :]                   # (m, n, 3)
    T = np.broadcast_to(env.T[:m, None, :], tips.shape)
    d = tips - T
    dd = np.maximum((d * d).sum(-1), 1e-12)                               # (m, n)
    Z = env.Z[None, None, :, :]                                           # (1, 1, K, 3)
    s = np.clip(((Z - T[:, :, None, :]) * d[:, :, None, :]).sum(-1) / dd[..., None], 0.0, 1.0)
    cp = T[:, :, None, :] + s[..., None] * d[:, :, None, :]
    h = np.linalg.norm(cp - Z, axis=-1).min(1) - env.ZR[None, :]          # (m, K)
    k = np.argmin(h, axis=1)
    return h[np.arange(m), k], k


def escape_normal(env, i):
    """Escape normal of arm i's shaft from its nearest hazard: the nearest other shaft (measured to d_margin) or a
    zone's envelope (measured to its margin)."""
    c, P = env.c, env.Ps
    _, _, ci, cj, d = nearest_shaft(env, i)
    n = unit(ci - cj)
    if len(env.Z):
        dist, cp, _ = shaft_zone(env.T[i], P[i], env.Z)
        h = dist[0] - env.ZR
        k = int(np.argmin(h))
        if h[k] - c.zone_margin < d - c.d_margin:
            n = unit(cp[0, k] - env.Z[k])
    return n


def subgoals(env, opts):
    """Maneuvers -> subgoals (N, 3): approach the target; yield along the escape normal from the nearest hazard;
    circumvent the hazard that obstructs the way to the target most: beneath the free end (tip) of an obstructing
    shaft, or over an obstructing zone to the goal line above it (from where approach inserts along the goal line,
    which the certificate keeps clear of every zone); hold. Gate offsets are multiples of the step s."""
    c, P = env.c, env.Ps
    sub = P[:env.N].copy()
    for i in range(env.N):
        o = int(opts[i])
        if env.parked[i] or o == HOLD:
            continue
        p, g = P[i], env.g[i]
        if o == APPROACH:
            q = p + clip_norm(g - p, c.man_step)
        elif o == YIELD:
            n = escape_normal(env, i)
            q = p + c.yield_step * (n if n.any() else unit(env.T[i] - p))
        else:                                                              # CIRC
            j, dj = blocker(env, i)
            hz, k = sweep_zone(env, i, p, g)
            if k >= 0 and hz - c.zone_margin < dj - c.d_margin:
                t = env.T[i]
                top = env.Z[k][2] + env.ZR[k] + c.zone_margin + c.step
                gate = t + float(np.clip((t[2] - top) / max(t[2] - g[2], 1e-6), 0.0, 1.0)) * (g - t)
            else:
                lat = g - P[j]
                lat[2] = 0.0
                gate = P[j] + 2.0 * c.step * unit(lat) - np.array([0.0, 0.0, c.d_margin + c.step])
            q = p + clip_norm(gate - p, c.man_step)
        sub[i] = env.plant(i, q)
    return sub


class PLowLevel:
    """Analytic proportional low level: the largest admissible step straight toward the subgoal."""
    kind = 'p'

    def __init__(self, cfg):
        self.c = cfg

    def act1(self, p, t, g):
        """Action of one arm with tip p, RCM t, subgoal g (unit-ball units of the step s)."""
        return clip_norm((np.asarray(g, float) - np.asarray(p, float)) / self.c.step)

    def act(self, env, sub):
        """(N, 3) actions toward the subgoals, from the positions the policies see."""
        return np.array([self.act1(env.Ps[i], env.T[i], sub[i]) for i in range(env.N)])


def run_hier(env, choose, ll, seed, store=None, after_option=None):
    """One episode under a manager. choose(env, O) -> (N,) maneuvers every K primitive steps; the frozen low level ll
    drives each arm toward its maneuver's subgoal. Transitions are stored as (O, options, R, C, k, O', done),
    discounted reward R and cost C in separate channels."""
    c = env.c
    O, done = env.reset(seed), False
    while not done:
        opts = np.asarray(choose(env, O), dtype=int)
        sub = subgoals(env, opts)
        hold = (opts == HOLD) | env.parked[:env.N]
        R = C = 0.0
        k, near = 0, False
        while k < c.K and not done:
            A = np.array(ll.act(env, sub), dtype=float)
            A[hold] = 0.0
            O2, r, cost, done, info = env.step(A)
            R += c.gamma ** k * r
            C += c.gamma ** k * cost
            k += 1
            near = near or info['minclr'] < c.d_margin or info['minz'] < c.zone_margin
        if store is not None:
            store((O, opts, R, C, k, O2, float(done)), near)
        if after_option is not None:
            after_option()
        O = O2
    return env.summary()


class Scripted:
    """Sticky right-of-way teacher (a hand-designed manager, a baseline). In each conflicting pair of controlled
    arms the arm closer to its target keeps right of way, losing it only when the other gets closer by more than
    `hyst`; the arm without it yields when tight, else holds; an arm with right of way whose goal line is obstructed
    by a shaft (the endoscope's too), or whose straight sweep to the target would enter a zone's margin,
    circumvents, else approaches. hyst and conflict are in steps s; so are the slacks of the tight and blocked
    tests."""

    def __init__(self, cfg, hyst=2.0, conflict=1.5):                                      # assumed
        self.c, self.hyst, self.conflict, self.row = cfg, hyst * cfg.step, conflict * cfg.step, {}

    def __call__(self, env, O=None):
        c, P, N = self.c, env.Ps, env.N
        if env.t == 0:
            self.row = {}
        d = np.linalg.norm(P - env.g, axis=1)
        tight = {i: [] for i in range(N)}
        for i, j in [(i, j) for i in range(N) for j in range(i + 1, N)]:
            if env.parked[i] or env.parked[j]:
                continue
            cij = seg_seg(env.T[i], P[i], env.T[j], P[j])[4]
            near = min(cij, seg_seg(P[i], env.g[i], env.T[j], P[j])[4],
                       seg_seg(P[j], env.g[j], env.T[i], P[i])[4])
            if near > c.d_margin + self.conflict:
                self.row.pop((i, j), None)
                continue
            h = self.row.get((i, j), i if d[i] <= d[j] else j)
            o = j if h == i else i
            if d[o] < d[h] - self.hyst:
                h, o = o, h
            self.row[(i, j)] = h
            tight[o].append(cij)
        opts = np.full(N, HOLD)
        for i in range(N):
            if env.parked[i]:
                continue
            if tight[i]:
                opts[i] = YIELD if min(tight[i]) < c.d_margin + c.step else HOLD
            elif (blocker(env, i)[1] < c.d_margin + 0.5 * c.step
                  or sweep_zone(env, i, P[i], env.g[i])[0] < c.zone_margin + 0.2 * c.step):
                opts[i] = CIRC
            else:
                opts[i] = APPROACH
        return opts


def approach_only(env, O=None):
    """Every arm approaches its target, no coordination; with the shield it isolates what the safety filter alone
    achieves (a baseline)."""
    return np.full(env.N, APPROACH)


# ----------------------------------------------------------------- classical baselines
def random_policy(env):
    return env.pol_rng.uniform(-1.0, 1.0, (env.N, 3))


def potential_field(env, eta=80.0, rho0=8.0):                                             # gains assumed
    """Khatib (1986)-style field: saturated attraction to the target plus repulsion from every other shaft (the
    endoscope's too) and every forbidden zone where it is now (clearance beyond its radius) at the closest point,
    mapped to the tip by the shaft parameter (J^T F with J = s I). rho0 is in steps s and eta in steps cubed."""
    c, P = env.c, env.Ps
    eta, rho0 = eta * c.step ** 3, rho0 * c.step
    A = np.zeros((env.N, 3))
    for i in range(env.N):
        if env.parked[i]:
            continue
        e = env.g[i] - P[i]
        f = unit(e) * min(1.0, float(np.linalg.norm(e)) / c.step)
        for j in range(env.M):
            if j != i:
                s, _, ci, cj, dist = seg_seg(env.T[i], P[i], env.T[j], P[j])
                if dist < rho0:
                    dist = max(dist, 1e-3)
                    f = f + eta * (1.0 / dist - 1.0 / rho0) / dist ** 2 * max(s, 0.15) * unit(ci - cj)
        if len(env.Z):
            Zt = env.zone_pos()
            dz, cz, sz = shaft_zone(env.T[i], P[i], Zt)
            for k in range(len(Zt)):
                h = dz[0, k] - c.zone_R
                if h < rho0:
                    h = max(h, 1e-3)
                    f = f + eta * (1.0 / h - 1.0 / rho0) / h ** 2 * max(sz[0, k], 0.15) * unit(cz[0, k] - Zt[k])
        A[i] = clip_norm(f)
    return A


class Sequential:
    """Prioritized planning (Erdmann and Lozano-Perez 1987): one arm moves at a time under the potential field,
    closest-to-target first; a turn ends at the target or after `turn` steps and passes to the next unparked arm in
    cyclic priority order."""

    def __init__(self, cfg=None, turn=40):                                                # assumed
        self.turn = turn

    def __call__(self, env):
        N = env.N
        if env.t == 0:
            self.order = list(np.argsort(np.linalg.norm(env.Ps[:N] - env.g[:N], axis=1)))
            self.k, self.t0 = 0, 0
        i = self.order[self.k % N]
        for _ in range(N + 1):
            i = self.order[self.k % N]
            if not env.parked[i] and env.t - self.t0 < self.turn:
                break
            self.k, self.t0 = self.k + 1, env.t
        A = np.zeros((N, 3))
        if not env.parked[i]:
            A[i] = potential_field(env)[i]
        return A


def run_prim(env, policy, seed):
    """One episode of a primitive-level policy: policy(env) -> (N, 3) actions every step."""
    env.reset(seed)
    done = False
    while not done:
        done = env.step(policy(env))[3]
    return env.summary()


def max_target_tilt(cfg):
    """Largest instrument tilt from vertical (deg) any target needs: a check that the targets lie well inside the
    dVRK's reach (the pitch limit is 53 degrees)."""
    env = DVRKTeamEnv(cfg, shielded=False)
    worst = 0.0
    for x in (-cfg.target_xy, cfg.target_xy):
        for y in (-cfg.target_xy, cfg.target_xy):
            for i in range(cfg.N):
                v = np.array([x, y, cfg.target_z[0]]) - env.T[i]
                worst = max(worst, math.degrees(math.acos(-v[2] / np.linalg.norm(v))))
    return worst

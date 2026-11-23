"""selftest.py -- checks of the experiment's code that need no trained model (a few minutes on a CPU).

  python selftest.py          geometry; the dVRK kinematics against SurRoL's URDF files (through MuJoCo); link-level
                              contacts; the shield against the paper's pair-by-pair algorithm and against its
                              guarantee (3 and 4 PSMs, moving forbidden zones); certified scenarios and the separation
                              of every scenario stream; the environment and the controllers; statistics; the training
                              rule; the pipeline (commands, pooled checks, resume, stop); every learner (training, save,
                              load, evaluation, and determinism: a learner depends on its seed only)
  python selftest.py --fast   fewer episodes, without the determinism retraining
Every check prints PASS or FAIL; the exit code is the number of failures.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from dataclasses import asdict, replace

import numpy as np

import core
import dvrk
import dvrk_env as de

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(name, ok, detail=''):
    print('%s  %s%s' % ('PASS' if ok else 'FAIL', name, ('  (' + detail + ')') if detail else ''), flush=True)
    if not ok:
        FAIL.append(name)


# ------------------------------------------------------------------ geometry
def _pairs(rng, n):
    out = []
    for k in range(n):
        p1, q1, p2, q2 = rng.normal(size=(4, 3)) * (10 ** rng.uniform(-3, 1))
        m = k % 6
        if m == 1:
            q1 = p1.copy()                                   # a point against a segment
        elif m == 2:
            q2 = p2.copy()
        elif m == 3:
            q1, q2 = p1.copy(), p2.copy()                     # two points
        elif m == 4:
            q2 = p2 + 2.0 * (q1 - p1)                        # parallel
        elif m == 5:
            p2, q2 = p1 + 0.3 * (q1 - p1), p1 + 0.8 * (q1 - p1)   # collinear, overlapping
        out.append((p1, q1, p2, q2))
    return out


def test_geometry(rng):
    cases = _pairs(rng, 12000)
    diff = 0
    for c in cases:
        a, b = core.seg_seg(*c), core.seg_seg_f(*c)
        diff += int(not (a[0] == b[0] and a[1] == b[1] and a[4] == b[4] and np.array_equal(a[2], b[2])
                         and np.array_equal(a[3], b[3])))
    A = np.array(cases)
    many = core.seg_seg_many(A[:, 0], A[:, 1], A[:, 2], A[:, 3])
    ref = np.array([core.seg_seg(*c)[4] for c in cases])
    dp = 0
    for c in cases[:3000]:
        a, b = core.seg_point(c[0], c[1], c[2]), core.seg_point_f(c[0], c[1], c[2])
        dp += int(not (a[0] == b[0] and a[2] == b[2] and np.array_equal(a[1], b[1])))
    check('segment distances: the float version (shield, clearances) is seg_seg bit for bit, the batched one equal, '
          'degenerate segments included', diff == 0 and dp == 0 and np.array_equal(many[4], ref),
          '%d / %d differ' % (diff, dp))


# ------------------------------------------------------------------ dVRK kinematics and MuJoCo
def mounts(N):
    return de.DVRKTeamEnv(de.CfgD(N=N), shielded=False).mounts


def test_kinematics(rng):
    err = bad = worst_lim = 0.0
    env = de.DVRKTeamEnv(de.CfgD(N=4), shielded=False)
    for mt in env.mounts:
        for _ in range(400):
            q = rng.uniform(mt.lo, mt.hi)
            err = max(err, float(np.abs(mt.ik(mt.fk(q)) - q).max()))
        X = rng.uniform(env.lo - 4.0, env.hi + 4.0, (1500, 3))
        P = mt.project_many(X, env.lo, env.hi)
        for x, p in zip(X[:500], P[:500]):
            p1 = mt.project(x, env.lo, env.hi)
            bad += int(not (np.array_equal(p1, p) and np.array_equal(mt.project(p1, env.lo, env.hi), p1)))
            q = mt.ik(p1)
            worst_lim = max(worst_lim, float(np.max(mt.lo - q)), float(np.max(q - mt.hi)),
                            float(np.max(env.lo - p1)), float(np.max(p1 - env.hi)))
    check('dVRK kinematics: ik(fk(q)) = q; the plant projection is idempotent, inside the joint limits and the cavity, '
          'and the batched projection equals it', err < 1e-9 and bad == 0 and worst_lim < 1e-7,
          'ik error %.1e, %d mismatches, limit excess %.1e' % (err, bad, worst_lim))


def test_mujoco(rng):
    import importlib.util
    if importlib.util.find_spec('mujoco') is None:
        check('MuJoCo installed (requirements.txt)', False)
        return
    t0 = time.time()
    env = de.DVRKTeamEnv(de.CfgD(N=3), shielded=False)
    sc = dvrk.Scene(env.mounts, max_zones=2, zone_r=env.c.zone_R, lo=env.lo, hi=env.hi)
    emax = 0.0
    for _ in range(150):
        tips = [mt.project(rng.uniform(env.lo, env.hi), env.lo, env.hi) for mt in env.mounts]
        sc.update(tips)
        for k, mt in enumerate(env.mounts):
            pos = sc.link_positions(k)
            emax = max(emax, float(np.linalg.norm(pos['tool_tip_link' if mt.kind == 'psm' else 'tip_link'] - tips[k])),
                       float(np.linalg.norm(pos['remote_center_link'] - mt.port)))
    sc.mj.mj_forward(sc.m, sc.d)
    eq = float(np.abs(sc.d.efc_pos[:sc.d.ne]).max()) if sc.d.ne else 0.0
    check("dVRK kinematics against SurRoL's URDF in MuJoCo: tips and remote centres agree, the parallelogram's mimic "
          'joints satisfy their constraints', emax < 1e-6 and eq < 1e-9,
          'max error %.1e cm, constraint residual %.1e, %.1f s' % (emax, eq, time.time() - t0))
    # every tip halfway between its port's foot and the centre: no two shafts cross
    apart_tips = [np.array([0.5 * mt.port[0], 0.5 * mt.port[1], 3.0 if mt.kind == 'psm' else 7.0]) for mt in env.mounts]
    touch_tips = [p.copy() for p in apart_tips]
    touch_tips[1] = touch_tips[0].copy()                      # arms 0 and 1 at one point
    touch = sc.update(touch_tips)
    apart = sc.update(apart_tips)
    p0 = env.mounts[0].port
    zone = sc.update(apart_tips, zones=[0.75 * p0 + 0.25 * apart_tips[0]])   # a zone on arm 0's shaft
    check('link-level contacts: instruments at one point touch, apart they do not, a forbidden zone on a shaft is '
          'touched', (0, 1) in touch['inside'] and not any(apart.values()) and (0, 0) in zone['zone'],
          'touch %s, apart %s, zone %s' % (touch, apart, zone['zone']))


# ------------------------------------------------------------------ the shield
def reference_filter(sh, U, P, T, mov, step):
    """The shield written pair by pair with numpy, as in the paper's Algorithm 1 (the code of the first study)."""
    P, U0 = np.asarray(P, float), np.asarray(U, float)
    U, mov = U0.copy(), np.asarray(mov, bool)
    arms = range(len(P))
    movers = [i for i in arms if mov[i]]
    backup = np.zeros(len(P), bool)
    rows = {i: [] for i in movers}
    for i in movers:
        for j in arms:
            if j == i:
                continue
            s, _, ci, cj, d = core.seg_seg(T[i], P[i], T[j], P[j])
            n = core.unit(ci - cj)
            if not n.any():
                n = core.unit(P[i] - P[j])
            a = max(s, sh.s_min) * n
            if a.any():
                rows[i].append((a, -sh.alpha * (d - sh.d_margin) * (0.5 if mov[j] else 1.0)))
        for x, R, m, _ in sh.zones:
            s, cp, d = core.seg_point(T[i], P[i], x)
            n = core.unit(cp - x)
            if n.any():
                rows[i].append((max(s, sh.s_min) * n, -sh.alpha * (d - R - m)))
    for _ in range(sh.sweeps):
        for i in movers:
            for a, b in rows[i]:
                gap = b - float(a @ U[i])
                if gap > 0.0:
                    U[i] = U[i] + gap / float(a @ a) * a
    Q = P.copy()
    for i in movers:
        U[i] = core.clip_norm(U[i], step)
        others = [j for j in arms if j != i]
        hold = sh.plant(i, P[i].copy())
        floor = [min(sh.d_hard, core.seg_seg(T[i], hold, T[j], Q[j])[4]) for j in others]
        zfloor = [min(hard, core.seg_point(T[i], hold, x)[2] - R) for x, R, _, hard in sh.zones]

        def passes(u, i=i, others=others, floor=floor, zfloor=zfloor):
            q = sh.plant(i, P[i] + u)
            return (all(core.seg_seg(T[i], q, T[j], Q[j])[4] >= f for j, f in zip(others, floor))
                    and all(core.seg_point(T[i], q, z[0])[2] - z[1] >= f for z, f in zip(sh.zones, zfloor)))

        if not passes(U[i]):
            backup[i] = True
            best, esc = np.inf, np.zeros(3)
            for j in others:
                _, _, ci, cj, d = core.seg_seg(T[i], hold, T[j], Q[j])
                if d - sh.d_hard < best:
                    best, esc = d - sh.d_hard, core.unit(ci - cj)
            for x, R, _, hard in sh.zones:
                _, cp, d = core.seg_point(T[i], hold, x)
                if d - R - hard < best:
                    best, esc = d - R - hard, core.unit(cp - x)
            U[i] = next((k * step * esc for k in (1.0, 0.5) if esc.any() and passes(k * step * esc)), np.zeros(3))
        Q[i] = sh.plant(i, P[i] + U[i])
    return U, np.linalg.norm(U - U0, axis=1) > 1e-9, backup


def test_shield_reference(rng, episodes):
    n = nb = bad = 0
    for N in (3, 4):
        cfg = de.CfgD(N=N)
        env = de.DVRKTeamEnv(cfg, True)
        for e in range(episodes):
            env.reset(3_100_000 + e, certify=False)                 # uncertified starts reach the backup branch
            for t in range(25):
                mov = ~env.parked
                U = rng.normal(0.0, 1.0, (env.M, 3)) * cfg.step * 3
                if t % 3 == 0:
                    U[:env.N] += np.sign(env.P[:env.N]) * np.array([1.0, 1.0, -1.0]) * cfg.step * 2
                U[env.parked] = 0.0
                a, ia = env.shield.filter(U, env.P, env.T, mov, cfg.step)
                b, ib, bb = reference_filter(env.shield, U, env.P, env.T, mov, cfg.step)
                bad += int(not np.array_equal(a, b) or (ia != ib).any() or (env.shield.backup != bb).any())
                nb += int(bb.any())
                n += 1
                env.step(rng.uniform(-1.0, 1.0, (env.N, 3)))
    check("the shield computes exactly the paper's pair-by-pair algorithm (including its verified backup)",
          bad == 0 and nb > 0, '%d states, %d through the backup, %d differ' % (n, nb, bad))


def test_guarantee(episodes):
    """Theorem 1 on the dVRK plant: from a certified start, under any policy, no shaft pair falls below d_hard and no
    shaft comes closer to a forbidden zone than its hard floor, so no safety event happens."""
    t0, worst, worst_z, events, steps = time.time(), np.inf, np.inf, 0, 0
    for N in (3, 4):
        cfg = de.CfgD(N=N)
        ll = de.PLowLevel(cfg)
        env = de.DVRKTeamEnv(cfg, True)
        for e in range(episodes):
            for run in (lambda sc: de.run_prim(env, de.random_policy, sc),
                        lambda sc: de.run_hier(env, de.approach_only, ll, sc),
                        lambda sc: de.run_prim(env, lambda env_: -de.potential_field(env_), sc)):
                s = run(3_200_000 + e)
                worst, events, steps = min(worst, s['clr']), events + s['coll'], steps + s['steps']
                if s['zclr'] == s['zclr']:
                    worst_z = min(worst_z, s['zclr'])
    cfg = de.CfgD()
    check('shield guarantee (3 and 4 PSMs, the ECM, moving zones; random, approach and adversarial policies): no '
          'shaft pair below d_hard, no zone closer than its hard floor, no safety event',
          events == 0 and worst >= cfg.d_hard - 1e-9 and worst_z >= cfg.zone_hard - 1e-9,
          '%d steps in %.0f s, closest shafts %.3f cm (d_hard %.2f), closest zone %.3f cm beyond its radius'
          % (steps, time.time() - t0, worst, cfg.d_hard, worst_z))


# ------------------------------------------------------------------ scenarios
def test_scenarios(rng):
    ok_cert = same = True
    for N in (3, 4):
        env = de.DVRKTeamEnv(de.CfgD(N=N), True)
        r = np.random.default_rng(N)
        for _ in range(40):
            S, G, Z, amp = env.sample(r)
            ok_cert &= env.certified(S, G, Z, amp)
        env.reset(4321)
        a = (env.S.copy(), env.g.copy(), env.Z.copy())
        env.reset(4321)
        same &= all(np.array_equal(x, y) for x, y in zip(a, (env.S, env.g, env.Z)))
    check('scenarios: every sampled scenario passes the certificate (3 and 4 PSMs); a scenario seed always gives the '
          'same scenario', ok_cert and same)
    seeds = list(range(45, 55)) + [90, 91, 92]
    train = [(core.train_scenario(st, s, 0), core.train_scenario(st, s, core.SEED_BLOCK - 1))
             for st in core.TRAIN_STREAMS for s in seeds]
    held = [(1000 * s, 1000 * s + 999) for s in seeds] + [(3_000_000, 3_000_999), (3_100_000, 3_200_999),
                                                         (5_500_000, 5_500_999)]
    iv = sorted(train + held)
    overlap = sum(1 for (a, b), (c, d) in zip(iv, iv[1:]) if c <= b)
    check('scenario streams: no two training blocks (learner, seed) overlap, and none meets an evaluation, validation, '
          'audit or check scenario', overlap == 0, '%d training blocks of %d scenarios, %d held-out ranges; %d overlaps'
          % (len(train), core.SEED_BLOCK, len(held), overlap))


def test_env(rng):
    ok = True
    for N in (3, 4):
        cfg = de.CfgD(N=N)
        env = de.DVRKTeamEnv(cfg, True)
        O = env.reset(77)
        ecm = env.P[env.N].copy()
        ok &= O.shape == (N, de.obs_dim(cfg)) and env.M == N + 1 and bool(env.parked[env.N])
        for _ in range(30):
            O, r, c, done, info = env.step(rng.uniform(-1.0, 1.0, (N, 3)))
            ok &= O.shape == (N, de.obs_dim(cfg)) and np.array_equal(env.P[env.N], ecm)
            ok &= all(np.array_equal(env.plant(i, env.P[i]), env.P[i]) for i in range(N))
            if done:
                break
        s = env.summary()
        import experiment
        ok &= set(experiment.episode_record(s)) <= set(s)
    check('environment: observation sizes, the endoscope never moves, the plant holds every state it produced (as the '
          "shield's guarantee requires), episode records complete", ok)


def test_controllers(episodes):
    cfg = de.CfgD()
    ll = de.PLowLevel(cfg)
    res = {}
    for name, sh, run in (('scripted', True, lambda env, sc: de.run_hier(env, de.Scripted(cfg), ll, sc)),
                          ('approach', True, lambda env, sc: de.run_hier(env, de.approach_only, ll, sc)),
                          ('sequential', True, lambda env, sc: de.run_prim(env, de.Sequential(cfg), sc)),
                          ('pf', False, lambda env, sc: de.run_prim(env, de.potential_field, sc))):
        env = de.DVRKTeamEnv(cfg, sh)
        res[name] = [run(env, 3_300_000 + e) for e in range(episodes)]
    succ = {k: float(np.mean([x['success'] for x in v])) for k, v in res.items()}
    check('controllers without learning run; the scripted teacher with the shield solves the scene (at least 80%)',
          succ['scripted'] >= 0.8, ', '.join('%s %.0f%%' % (k, 100 * v) for k, v in succ.items()))


# ------------------------------------------------------------------ statistics and the training rule
def test_stats(rng):
    a = [rng.random(200) < 0.9 for _ in range(10)]
    b = [rng.random(200) < 0.7 for _ in range(10)]
    same = core.cluster_bootstrap_test(a, a, n_boot=2000)
    eff = core.cluster_bootstrap_test(a, b, n_boot=2000)
    s0 = core.seed_bootstrap_test([0.5, 0.6, 0.55], [0.5, 0.6, 0.55], n_boot=2000)
    s1 = core.seed_bootstrap_test([0.9, 0.92, 0.88, 0.91], [0.5, 0.55, 0.52, 0.6], n_boot=2000)
    h = core.holm([0.01, 0.04, 0.03, float('nan')])
    ok = (same[0] == 0.0 and same[3] == 1.0 and eff[0] > 15 and eff[1] > 0 and eff[3] <= 0.001
          and s0[0] == 0.0 and s0[3] > 0.5 and s1[3] <= 0.001 and abs(h[0] - 0.03) < 1e-12 and abs(h[1] - 0.06) < 1e-12
          and abs(h[2] - 0.06) < 1e-12 and np.isnan(h[3]))
    lo, hi = core.wilson(0, 20)
    check('statistics: two-level and seed-level bootstrap tests (no difference -> p = 1; a large one -> p at its '
          'floor), Holm, Wilson', ok and lo == 0.0 and 0 < hi < 20, 'effect %.1f [%.1f, %.1f] p %.4f' % eff[:4])


def test_training_rule(rng):
    n = 300

    def curve(succ, coll, ret):
        return [dict(episode=e, success=int(s), coll=float(c), ret=float(r), steps=200 * (e + 1))
                for e, (s, c, r) in enumerate(zip(succ, coll, ret))]
    falling = curve(np.zeros(n), np.maximum(0.0, np.linspace(10, 2, n) + rng.normal(0, 1, n)),
                    -50 + 10 * rng.normal(0, 1, n))
    flat = curve(rng.random(n) < 0.6, np.zeros(n), 20 + 5 * rng.normal(0, 1, n))
    stuck0 = curve(np.zeros(n), np.ones(n), -5.0 * np.ones(n))
    e = [core.next_budget(falling, 300, 300, 1200, stuck=True)[0], core.next_budget(falling, 1200, 300, 1200)[0],
         core.next_budget(flat, 300, 300, 1200, stuck=True)[0], core.next_budget(stuck0, 300, 300, 1200, stuck=True)[0],
         core.next_budget(stuck0, 300, 300, 1200)[0]]
    check('training to convergence: extends by half the base budget while improving or without a success, stops when '
          'converged or at the cap', e == [450, 1200, 300, 450, 300] and de.CfgD().budget_stuck, str(e))


# ------------------------------------------------------------------ the pipeline
def test_pipeline():
    import tempfile
    import experiment as ex
    import fitcheck as fc
    import study
    rows = [dict(candidate=0, succ=90.0, steps=30.0), dict(candidate=1, succ=90.5, steps=25.0),
            dict(candidate=2, succ=95.0, steps=40.0)]
    tie = [dict(candidate=0, succ=95.0, steps=30.0), dict(candidate=1, succ=95.5, steps=25.0)]
    same = [dict(candidate=0, succ=95.0, steps=30.0), dict(candidate=1, succ=95.0, steps=30.0)]
    choice_ok = (ex.tune_choice(rows)['candidate'] == 2 and ex.tune_choice(tie)['candidate'] == 1
                 and ex.tune_choice(same)['candidate'] == 0)
    names = ex.method_names()
    names_ok = (len(names) == 14 and names[0] == ex.OURS and all(ex.shielded_of(m) for m in names[:8])
                and not any(ex.shielded_of(m) for m in names[8:]) and ex.key_of('MAPPO') == 'mappo')
    with tempfile.TemporaryDirectory() as d:
        p = ex.Partial(d, dict(a=1))
        p.save('x', [1, 2])
        part_ok = p.load('x') == [1, 2] and ex.Partial(d, dict(a=2)).load('x') is None and p.load('y') is None

        class Record:
            def __init__(self):
                self.cmds = []

            def __call__(self, cmd, outputs=(), code=(), inputs=(), **k):
                self.cmds.append((cmd, tuple(inputs)))
                return True

            def many(self, items, *a, **k):
                self.cmds += [(it['cmd'], tuple(it.get('inputs', ()))) for it in items]
                return []
        s = study.Study('quick', jobs=2, work=d)
        s.step = Record()
        with contextlib.redirect_stdout(io.StringIO()):
            waited = not s.tune()                                      # no audit yet: tuning waits
            s.audit()
            os.makedirs(os.path.join(d, 'runs', 'audit'))
            open(os.path.join(d, 'runs', 'audit', 'audit.json'), 'w').write('{}')
            s.tune()
            os.makedirs(os.path.join(d, 'runs', 'tuning'))
            open(os.path.join(d, 'runs', 'tuning', 'choice.json'), 'w').write('{}')
            s.train(3)
            s.train(4)
        cmds = [c for c, _ in s.step.cmds]
        tune = [x for x in s.step.cmds if ' tune ' in x[0]]
        train = [x for x in s.step.cmds if ' train ' in x[0]]
        cmd_ok = (waited and ' audit' in cmds[0] and len(tune) == 1 and '--seeds 91 92' in tune[0][0]
                  and tune[0][1] == ('runs/audit/audit.json',) and len(train) == 2 and '--arms 3' in train[0][0]
                  and '--arms 4' in train[1][0] and all(x[1] == ('runs/tuning/choice.json',) for x in train)
                  and sum(' eval ' in c for c in cmds) == len(s.seeds[3]) + len(s.seeds[4]))
    check('pipeline: the tuning rule; 14 methods, shielded first; partial results reused only with their key; the audit '
          'comes first and the tuning and training wait for what they use', choice_ok and names_ok and part_ok and cmd_ok,
          'rule %s, names %s, partial %s, commands %s' % (choice_ok, names_ok, part_ok, cmd_ok))
    z = fc.pooled_gap([(100, 100, 0, 200)] * 4)

    def entry(tr, ho, last, prev, window=120, budget=None, overfit=False):
        return dict(generalization=dict(train=tr, heldout=ho, n_train=100, n_heldout=200, overfit=overfit),
                    convergence=dict(short=False, last=last, prev=prev, window=window, still_improving=False),
                    budget=dict(dict(used=250000, base=250000, cap=1000000, at_cap=False, still_improving_at_end=False,
                                     improving_in=[], no_success_at_end=last == 0), **(budget or {})))
    with tempfile.TemporaryDirectory() as d:
        for s_ in range(10):
            ls = {'fine': entry(95.0 if s_ else 99.0, 94.5 if s_ else 82.0, 95.0, 94.0, overfit=not s_),
                  'memorizes': entry(98.0, 85.0, 96.0, 95.0),
                  'rising': entry(90.0, 90.0, 92.5, 80.0),
                  'never': entry(0.0, 0.0, 0.0, 0.0, budget=dict(used=1000000, at_cap=True))}
            os.makedirs(os.path.join(d, 'runs', 'arms3', 'seed%d' % s_))
            with open(os.path.join(d, 'runs', 'arms3', 'seed%d' % s_, 'diagnostics.json'), 'w') as f:
                json.dump(dict(learners=ls, low_level=dict(reach=0.98, reach_p=0.98, ok=True),
                               warnings=['fine: overfitting'] if not s_ else []), f)
        with contextlib.redirect_stdout(io.StringIO()):
            rows, rep = fc.check(d, range(10))
        r = {x['learner']: x for x in rows}
        ok = (not r['fine']['overfitting'] and r['fine']['seed_overfit_warnings'] == 1 and r['memorizes']['overfitting']
              and r['rising']['underfitting'] and r['never']['no_success_runs'] == 10 and len(rep['warnings']) == 2
              and os.path.exists(os.path.join(d, 'results', 'fit_checks.csv')))
    check('pooled under- and overfitting checks (fitcheck.py): flag systematic gaps and rises, note failing runs, '
          'ignore a chance gap in one seed', ok and z == (100.0, 100.0, 100.0))


def test_resume():
    """lab.Steps: a finished step is skipped only while its command (up to --jobs), code, inputs and outputs are
    unchanged; MODE 'results' never runs an unfinished step with outputs."""
    import tempfile
    import lab
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'in.txt'), 'w') as f:
            f.write('1')
        py = '"%s"' % sys.executable if ' ' in sys.executable else sys.executable

        def cmd(jobs, tag='a'):
            return ('%s -c "import shutil; shutil.copy(\'in.txt\', \'out.txt\'); open(\'n_%s.txt\', \'a\').write(\'x\')"'
                    ' --jobs %d' % (py, tag, jobs))
        st = lab.Steps(d, resume=True)
        with contextlib.redirect_stdout(io.StringIO()):
            ran = [st(cmd(1), outputs=('out.txt',), code='fit', inputs=('in.txt',)),
                   st(cmd(4), outputs=('out.txt',), code='fit', inputs=('in.txt',))]
            with open(os.path.join(d, 'in.txt'), 'w') as f:
                f.write('2')
            ran.append(st(cmd(4), outputs=('out.txt',), code='fit', inputs=('in.txt',)))
            os.remove(os.path.join(d, 'out.txt'))
            ran.append(st(cmd(4), outputs=('out.txt',), code='fit', inputs=('in.txt',)))
            ran.append(st(cmd(4, 'b'), outputs=('out.txt',), code='fit', inputs=('in.txt',)))
            ro = lab.Steps(d, resume=False, only_finished=True)
            reused = ro(cmd(4, 'b'), outputs=('out.txt',), code='fit', inputs=('in.txt',))
            blocked = ro(cmd(4, 'e'), outputs=('out_e.txt',), code='fit', inputs=('in.txt',))
        n_a = len(open(os.path.join(d, 'n_a.txt')).read())
        check('resume: a finished step is skipped only while command, code, inputs and outputs are unchanged; results '
              'only never runs an unfinished step', ran == [True, False, True, True, True] and n_a == 3 and not reused
              and not blocked and not os.path.exists(os.path.join(d, 'n_e.txt')), 'ran %s' % ran)


def test_stop():
    """Stopping a step (the notebook's stop button raises KeyboardInterrupt) stops its command with every process it
    started; on Windows a kernel ended outright takes them with it (job object)."""
    import _thread
    import subprocess
    import tempfile
    import threading
    import lab
    with tempfile.TemporaryDirectory() as d:
        marker = os.path.join(d, 'grandchild_survived.txt')
        with open(os.path.join(d, 'grandchild.py'), 'w') as f:
            f.write('import sys, time\ntime.sleep(3)\nopen(sys.argv[1], "w").write("1")\n')
        with open(os.path.join(d, 'child.py'), 'w') as f:
            f.write('import os, subprocess, sys, time\n'
                    'subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), "grandchild.py"), '
                    'sys.argv[1]])\nfor k in range(150):\n    print(k, flush=True)\n    time.sleep(0.2)\n')
        cmd = '"%s" "%s" "%s"' % (sys.executable, os.path.join(d, 'child.py'), marker)
        timer = threading.Timer(1.5, _thread.interrupt_main)
        stopped = False
        with contextlib.redirect_stdout(io.StringIO()):
            timer.start()
            try:
                lab.run(cmd)
            except KeyboardInterrupt:
                stopped = True
            finally:
                timer.cancel()
        time.sleep(3.5)
        survived = os.path.exists(marker)
        check('stopping a step stops its command and every process it started', stopped and not survived,
              'interrupted %s, grandchild %s' % (stopped, 'survived' if survived else 'stopped'))
        if sys.platform != 'win32':
            return
        marker2 = os.path.join(d, 'grandchild2_survived.txt')
        with open(os.path.join(d, 'kernel.py'), 'w') as f:
            f.write('import sys\nsys.path.insert(0, %r)\nimport lab\nlab.run(sys.argv[1])\n' % os.path.dirname(lab.__file__))
        kernel = subprocess.Popen([sys.executable, os.path.join(d, 'kernel.py'),
                                   '"%s" "%s" "%s"' % (sys.executable, os.path.join(d, 'child.py'), marker2)],
                                  stdout=subprocess.DEVNULL)
        time.sleep(2.0)
        kernel.kill()
        time.sleep(3.5)
        survived2 = os.path.exists(marker2)
    check('a kernel ended outright (VS Code closed) takes its step and every process it started with it (job object)',
          not survived2, 'grandchild %s' % ('survived' if survived2 else 'ended with its kernel'))


# ------------------------------------------------------------------ learners (torch)
def test_learners(fast):
    try:
        import torch
    except ImportError:
        check('torch installed (requirements.txt)', False)
        return
    import tempfile
    import experiment as ex
    import learners as lr
    core.torch_setup(1)
    cfg = replace(de.CfgD(), steps=1500, ll_steps=600, ppo_rollout=500, n_eval=3)
    t0 = time.time()
    ll, st_ll = lr.pretrain_ll(cfg, 7, log=lambda *a: None)
    W, budgets, events = {'ll': ll.state()}, {}, {}
    for task in lr.LEARNERS:
        _, w, curve, st = lr.train_task(task, asdict(cfg), 7, ll.state(), st_ll)
        W[task], budgets[task], events[task] = w, st['budget'], st['events']
    check('every learner trains within its budget (the hierarchy counting its low level), and no learner trained under '
          'the shield has a safety event',
          all(cfg.steps <= b['used'] <= b['cap'] for b in budgets.values()) and st_ll['events'] == 0
          and all(events[k] == 0 for k, v in lr.LEARNERS.items() if v[2]),
          ', '.join('%s %d' % (k, b['used']) for k, b in budgets.items()))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'models.pt')
        lr.save_models(path, cfg, W)
        names = ex.method_names()
        res = {nm: ex.eval_task(path, asdict(cfg), 7, nm, 2, scene=False) for nm in names}
        rows = ex.table_rows(res)
        _, M = lr.load_models(path)
        O = np.random.default_rng(1).normal(size=(5, cfg.N, de.obs_dim(cfg))).astype(np.float32)
        same_act = all(np.array_equal(M[k].act(O[0]), M[k].act(O[0])) for k in lr.LEARNERS)
    check('learners save, load and act greedily; all 14 methods evaluate', len(rows) == 14 and same_act,
          '%.0f s' % (time.time() - t0))
    if fast:
        return
    import random
    torch.manual_seed(12345)
    np.random.seed(54321)
    random.seed(99)
    ll2, _ = lr.pretrain_ll(cfg, 7, log=lambda *a: None)
    same = [all(torch.equal(x, y) for x, y in zip(ll.actor.state_dict().values(), ll2.actor.state_dict().values()))]
    for task in ('hmarl', 'ppo_sh', 'ippo', 'mappo_sh'):
        torch.manual_seed(len(task))
        np.random.seed(len(task))
        _, w2, _, _ = lr.train_task(task, asdict(cfg), 7, ll.state(), st_ll)
        w1, w2 = (W[task], w2) if task == 'hmarl' else (W[task]['mu'], w2['mu'])
        same.append(all(torch.equal(x, y) for x, y in zip(w1.values(), w2.values())))
    check('every learner depends on its seed only: retrained after moving the global random generators, the low level, '
          'HMARL, PPO, IPPO and MAPPO come out identical', all(same), 'identical: %s' % same)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    eps = 6 if a.fast else 20
    t0 = time.time()
    test_geometry(rng)
    test_kinematics(rng)
    test_mujoco(rng)
    test_shield_reference(rng, 20 if a.fast else 60)
    test_guarantee(eps)
    test_scenarios(rng)
    test_env(rng)
    test_controllers(10 if a.fast else 30)
    test_stats(rng)
    test_training_rule(rng)
    test_pipeline()
    test_resume()
    test_stop()
    test_learners(a.fast)
    print('\n%d check(s) failed%s; %.0f s' % (len(FAIL), (': ' + ', '.join(FAIL)) if FAIL else '', time.time() - t0))
    return len(FAIL)


if __name__ == '__main__':
    sys.exit(main())

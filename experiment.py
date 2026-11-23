"""experiment.py -- the experiment of PREREGISTRATION.md: difficulty audit, tuning, training, paired evaluation,
under- and overfitting checks, pooled statistics and figures (CPU).

  python experiment.py audit    [--quick] [--jobs 10]                  the difficulty audit, before any learning run
  python experiment.py tune     --seeds 91 92 [--quick] [--jobs 10]    each learner's learning rate, on validation
  python experiment.py train    --seeds 45 46 ... [--arms 3] [--quick] [--jobs 10]
  python experiment.py eval     --seed 45 [--arms 3] [--quick] [--jobs 5]
  python experiment.py diagnose --seed 45 [--arms 3] [--quick] [--jobs 5]
  python experiment.py pool     --seeds 45 46 ... [--arms 3]
  python experiment.py figures  --seeds 45 46 ... [--arms 3]
  python experiment.py scene    [--arms 3]                             a rendered figure of the dVRK team (MuJoCo)

Outputs go to the current folder: runs/audit/, runs/tuning/, runs/arms<N>/seed<S>/ (models, curves, episodes,
tables, diagnostics), runs/arms<N>/pooled/ (the pooled statistics) and figures/. --arms is the number of controlled
PSMs (3, the main experiment; 4, the scaling experiment); the ECM is always there. --quick shrinks every budget for a
smoke test: its numbers are not results. --jobs spreads independent learners or methods over worker processes; every
task seeds itself, so results do not depend on --jobs. Every learner is trained with and without the shield, for the
same budget in environment steps, with the learning rate that its own tuning chose (runs/tuning/choice.json).
Scenario seeds: evaluation 1000*seed + e (e < 1000), validation the same scenarios of the tuning seeds (91, 92),
audit 3,000,000 + e, training core.train_scenario (a block per learner and seed): no two of them meet.
"""
import argparse
import json
import os
import time
import warnings
from dataclasses import asdict, replace

import numpy as np

import dvrk_env as de
from core import (SLOTS, apply_overrides, budget_note, cluster_bootstrap_test, first_cross,
                  generalization, holm, newcombe_paired, plot_style, pmap, provenance, read_csv, read_json, risk_profile,
                  risk_verdict, save_fig, seed_bootstrap_test, stuck_note, train_scenario, training_check,
                  underfit_verdict, verdict, wilson,
                  write_csv, write_json, z_bonferroni)

OURS = 'HMARL + shield (ours)'
# The learned methods (learners.LEARNERS) and the controllers without learning: name -> (controller, shielded)
NONLEARNED = {
    'Approach only + shield': ('approach', True),     # the options without a manager: what the shield alone achieves
    'Scripted teacher + shield': ('scripted', True),   # a hand-designed manager over the same options
    'Sequential PF + shield': ('sequential', True),     # prioritized planning, one arm at a time
    'Potential field + shield': ('pf', True),
    'Approach only': ('approach', False),
    'Potential field': ('pf', False),
}
QUICK = dict(steps=8000, ll_steps=2000, ppo_rollout=1000, n_eval=20)
LL_SEED = 90                       # the audit's low level
AUDIT_BASE = 3_000_000             # audit scenarios 3,000,000 + e
N_VALIDATION = 100                 # validation scenarios per tuning seed
# Tuning: three learning rates per learner, the family's usual default first (PREREGISTRATION.md); each candidate is
# trained for the base budget on each tuning seed and run greedily on that seed's validation scenarios.
TUNE = {'hmarl': [dict(lr=1e-3), dict(lr=3e-4), dict(lr=1e-4)],
        'ppo': [dict(ppo_lr=3e-4), dict(ppo_lr=1e-3), dict(ppo_lr=1e-4)]}
TUNE_TIE = 1.0                     # validation success within this many points of the best counts as tied
# The order train starts learners in, the longest first (the PPO family tends to train to its cap).
LONGEST_FIRST = ('ppo', 'ippo', 'mappo', 'ppo_sh', 'ippo_sh', 'mappo_sh', 'hmarl_ns', 'hmarl')
COMPARATORS = ('ppo', 'ippo', 'mappo')


def learners():
    import learners as lr
    return lr.LEARNERS


def method_names():
    """Every method, shielded ones first: the learned methods (ours first), then the controllers without learning."""
    L = learners()
    learned = [L[k][0] for k in L]
    sh = [m for m in learned if 'shield' in m] + [m for m, (_, s) in NONLEARNED.items() if s]
    ns = [m for m in learned if 'shield' not in m] + [m for m, (_, s) in NONLEARNED.items() if not s]
    return sh + ns


def shielded_of(name):
    L = learners()
    for k, (nm, _, sh) in L.items():
        if nm == name:
            return sh
    return NONLEARNED[name][1]


def key_of(name):
    """The learner key of a learned method's name (None for a controller without learning)."""
    return next((k for k, (nm, _, _) in learners().items() if nm == name), None)


def candidates(task):
    return TUNE['hmarl' if learners()[task][1] == 'hmarl' else 'ppo']


# ----------------------------------------------------------------- settings and folders
def base_cfg(arms, quick=False, sets=()):
    cfg = de.CfgD(N=arms)
    if quick:
        cfg = replace(cfg, **QUICK)
    return apply_overrides(cfg, list(sets)) if sets else cfg


def arm_dir(arms):
    return 'runs/arms%d' % arms


def seed_dir(arms, seed):
    return '%s/seed%d' % (arm_dir(arms), seed)


def model_path(arms, seed):
    return '%s/models.pt' % seed_dir(arms, seed)


def load(arms, seed):
    import learners as lr
    path = model_path(arms, seed)
    if not os.path.exists(path):
        raise SystemExit('%s not found: run "python experiment.py train --seeds %d --arms %d" first'
                         % (path, seed, arms))
    return lr.load_models(path)


def _torch_setup():
    from core import torch_setup
    torch_setup(1)


def code_hashes():
    from core import file_hashes
    return {k: v for k, v in file_hashes().items() if k in ('core.py', 'dvrk.py', 'dvrk_env.py', 'learners.py',
                                                          'experiment.py')}


# ----------------------------------------------------------------- methods and evaluation
def controller(cfg, kind, ll):
    """A controller without learning: run(env, scenario seed) -> episode summary."""
    if kind == 'approach':
        return lambda env, sc: de.run_hier(env, de.approach_only, ll, sc)
    if kind == 'scripted':
        return lambda env, sc: de.run_hier(env, de.Scripted(cfg), ll, sc)
    if kind == 'sequential':
        return lambda env, sc: de.run_prim(env, de.Sequential(cfg), sc)
    if kind == 'pf':
        return lambda env, sc: de.run_prim(env, de.potential_field, sc)
    raise ValueError(kind)


def policies(cfg, M):
    """Method name -> run(env, scenario seed) -> episode summary; the shield belongs to the env. Learned methods act
    greedily; stateful controllers are rebuilt every episode."""
    run = {}
    for k, (name, family, _) in learners().items():
        if k not in M:
            continue
        if family == 'hmarl':
            run[name] = (lambda mgr: lambda env, sc: de.run_hier(env, lambda env_, O: mgr.act(O), M['ll'], sc))(M[k])
        else:
            run[name] = (lambda ag: lambda env, sc: de.run_prim(env, lambda env_: ag.act(env_.O), sc))(M[k])
    for name, (kind, _) in NONLEARNED.items():
        run[name] = controller(cfg, kind, M['ll'])
    return run


def episode_record(x):
    """The fields of an episode summary that the outputs use."""
    keys = ('success', 'coll', 'zev', 'to', 'steps', 'n_int', 'n_mov', 'n_backup', 'clr', 'zclr', 'nz', 'nmov',
            'zblock', 'forced', 'parked', 'mj_in', 'mj_out', 'mj_zone', 'ret')
    return {k: x[k] for k in keys}


def eval_task(path, cfg_dict, seed, name, n, scene=True):
    """One method on paired scenarios 1000*seed + e, e < n, in a worker process: the same scenarios for every
    method; with scene=True the MuJoCo observer counts link-level contacts."""
    import learners as lr
    _torch_setup()
    _, M = lr.load_models(path)
    cfg = de.CfgD(**cfg_dict)
    assert n <= 1000, 'scenario seeds 1000*seed + e would overlap the next seed'
    env = de.DVRKTeamEnv(cfg, shielded_of(name), scene=scene)
    run = policies(cfg, M)[name]
    return [episode_record(run(env, 1000 * seed + e)) for e in range(n)]


def table_rows(res, ref=OURS):
    """Per-method metrics of one seed. Against ref (paired): the success difference (ref minus method) with
    Newcombe's interval."""
    o = res.get(ref)
    rows = []
    for name, s in res.items():
        sh = shielded_of(name)
        k, n = sum(x['success'] for x in s), len(s)
        lo, hi = wilson(k, n)
        won = [x['steps'] for x in s if x['success']]
        mov = max(1, sum(x['n_mov'] for x in s))
        gap = glo = ghi = float('nan')
        if o is not None and name != ref:
            gap, glo, ghi = newcombe_paired([x['success'] for x in o], [x['success'] for x in s])
        rows.append(dict(
            method=name, shielded=int(sh), episodes=n, succ=100.0 * k / n, ci_lo=lo, ci_hi=hi,
            events=float(np.mean([x['coll'] for x in s])), zone_events=float(np.mean([x['zev'] for x in s])),
            event_free=100.0 * float(np.mean([x['coll'] == 0 for x in s])), timeouts=100.0 * float(np.mean([x['to'] for x in s])),
            steps_success=float(np.mean(won)) if won else float('nan'),
            interventions=100.0 * sum(x['n_int'] for x in s) / mov if sh else float('nan'),
            backups=100.0 * sum(x['n_backup'] for x in s) / mov if sh else float('nan'),
            clearance=float(np.mean([x['clr'] for x in s])),
            mj_inside=float(np.mean([x['mj_in'] for x in s])), mj_outside=float(np.mean([x['mj_out'] for x in s])),
            mj_zone=float(np.mean([x['mj_zone'] for x in s])),
            mj_any=100.0 * float(np.mean([(x['mj_in'] + x['mj_out'] + x['mj_zone']) > 0 for x in s])),
            gap_vs_ours=gap, gap_lo=glo, gap_hi=ghi))
    return rows


def print_rows(rows):
    for r in rows:
        print('  %-28s success %5.1f%% [%4.1f, %5.1f]  events/ep %5.2f  timeouts %5.1f%%  steps %5.1f  '
              'MuJoCo contacts/ep in %.2f out %.2f zone %.2f' % (
                  r['method'], r['succ'], r['ci_lo'], r['ci_hi'], r['events'], r['timeouts'], r['steps_success'],
                  r['mj_inside'], r['mj_outside'], r['mj_zone']), flush=True)


# ----------------------------------------------------------------- audit
def audit_task(cfg_dict, ll_state, name, n):
    """A controller without learning on the audit scenarios 3,000,000 + e, with the audit's learned low level."""
    import learners as lr
    _torch_setup()
    cfg = de.CfgD(**cfg_dict)
    ll = lr.LowLevel.from_state(cfg, ll_state)
    kind, sh = NONLEARNED[name]
    env = de.DVRKTeamEnv(cfg, sh, scene=True)
    run = controller(cfg, kind, ll)
    return [episode_record(run(env, AUDIT_BASE + e)) for e in range(n)]


def ll_task(cfg_dict, seed):
    """Low-level pretraining of one seed (worker): (LowLevel.state(), stats, seconds)."""
    import learners as lr
    _torch_setup()
    t0 = time.time()
    ll, st = lr.pretrain_ll(de.CfgD(**cfg_dict), seed, log=lambda *a: None)
    return ll.state(), st, time.time() - t0


def sampling_cost(cfg, n=100):
    env, rng = de.DVRKTeamEnv(cfg, True), np.random.default_rng(0)
    env.draws = 0
    t0 = time.time()
    for _ in range(n):
        env.sample(rng)
    return dict(ms=1e3 * (time.time() - t0) / n, draws=env.draws / n)


def cmd_audit(quick, jobs, sets=()):
    """The difficulty audit (PREREGISTRATION.md), run before any learner: the controllers without learning, with the
    learned low level of seed 90 that the evaluation's hierarchical controllers use, on 200 audit scenarios of the main
    (3 PSMs) and the scaling (4 PSMs) scene, and the pre-registered criteria: C1 room for coordination (approach only +
    shield completes at most 90% of the episodes, or needs at least 15% more steps than the scripted teacher on the
    episodes both complete), C2 the task is solvable (scripted teacher + shield at least 90%), C3 the shield (no safety
    event in any shielded episode), C4 certified sampling below 20 ms per scenario. The audit only reports: it changes
    nothing in the design."""
    n = 30 if quick else 200
    out, rows, crit = 'runs/audit', [], {}
    os.makedirs(out, exist_ok=True)
    for arms in (3, 4):
        cfg = base_cfg(arms, quick, sets)
        state, st, _ = ll_task(asdict(cfg), LL_SEED)
        print('[audit] %d PSMs: low level of seed %d: reach %.0f%% (proportional %.0f%%)'
              % (arms, LL_SEED, 100 * st['reach'], 100 * st['reach_p']), flush=True)
        res = dict(zip(NONLEARNED, pmap(audit_task, [(asdict(cfg), state, nm, n) for nm in NONLEARNED], jobs)))
        tab = table_rows(res, ref='Scripted teacher + shield')
        print_rows(tab)
        for r in tab:
            rows.append(dict(arms=arms, **r))
        samp = sampling_cost(cfg, 30 if quick else 100)
        ap, sc = res['Approach only + shield'], res['Scripted teacher + shield']
        both = [(a['steps'], b['steps']) for a, b in zip(ap, sc) if a['success'] and b['success']]
        ratio = float(np.mean([a for a, _ in both]) / np.mean([b for _, b in both])) if both else float('nan')
        succ = {m: 100.0 * float(np.mean([x['success'] for x in res[m]])) for m in res}
        c = dict(C1=bool(succ['Approach only + shield'] <= 90.0 or ratio >= 1.15),
                 C2=bool(succ['Scripted teacher + shield'] >= 90.0),
                 C3=bool(all(x['coll'] == 0 for m in res if NONLEARNED[m][1] for x in res[m])),
                 C4=bool(samp['ms'] <= 20.0))
        crit[arms] = dict(criteria=c, approach_success=succ['Approach only + shield'],
                          scripted_success=succ['Scripted teacher + shield'], steps_ratio_approach_to_scripted=ratio,
                          n_both=len(both), sampling=samp, low_level=st, episodes=n)
        for k, v in c.items():
            print('[audit] %d PSMs: %s %s' % (arms, k, 'PASS' if v else 'FAIL'), flush=True)
        print('[audit] %d PSMs: approach only + shield %.1f%%, scripted teacher + shield %.1f%%, steps ratio %.2f '
              '(%d episodes both complete); sampling %.1f ms, %.0f draws per certified scenario'
              % (arms, succ['Approach only + shield'], succ['Scripted teacher + shield'], ratio, len(both), samp['ms'],
                 samp['draws']), flush=True)
    write_csv('%s/audit.csv' % out, rows)
    write_json('%s/audit.json' % out, dict(episodes=n, scenarios='%d + e' % AUDIT_BASE, low_level_seed=LL_SEED,
                                           results=crit, cfg={a: asdict(base_cfg(a, quick, sets)) for a in (3, 4)}))
    write_json('%s/provenance_audit.json' % out, provenance(quick=quick))


# ----------------------------------------------------------------- tuning
def tune_task(cfg_dict, seed, task, k, ll_state, ll_stats, n):
    """Candidate k of one learner on one tuning seed (worker): trained for the base budget (no extension), then run
    greedily on the seed's n validation scenarios 1000*seed + e. Returns (task, k, seed, episodes, training stats)."""
    import learners as lr
    _torch_setup()
    cfg = replace(de.CfgD(**cfg_dict), budget_max=1.0, **candidates(task)[k])
    _, w, _, st = lr.train_task(task, asdict(cfg), seed, ll_state, ll_stats)
    name, family, sh = lr.LEARNERS[task]
    if family == 'hmarl':
        mgr = lr.Manager(cfg)
        mgr.actor.load_state_dict(w)
        ll = lr.LowLevel.from_state(cfg, ll_state)
        run = lambda env, sc: de.run_hier(env, lambda env_, O: mgr.act(O), ll, sc)   # noqa: E731
    else:
        ag = lr.PPOAgent.from_state(cfg, w)
        run = lambda env, sc: de.run_prim(env, lambda env_: ag.act(env_.O), sc)       # noqa: E731
    env = de.DVRKTeamEnv(cfg, sh)
    eps = [run(env, 1000 * seed + e) for e in range(n)]
    return task, k, seed, [dict(success=x['success'], coll=x['coll'], steps=x['steps']) for x in eps], \
        dict(steps=st['steps'], events=st['events'])


def tune_choice(rows, tie=TUNE_TIE):
    """Highest validation success; within `tie` points of it, fewest mean steps of the successful episodes; then
    the earlier candidate."""
    best = max(r['succ'] for r in rows)
    tied = [r for r in rows if r['succ'] >= best - tie - 1e-9]
    return min(tied, key=lambda r: (r['steps'], r['candidate']))


class Partial:
    """Results saved one by one as they finish (folder/<tag>.pt), each with a key of the settings and the code that
    produced it: a restart reuses what matches and redoes the rest."""

    def __init__(self, folder, key):
        self.folder, self.key = folder, key
        os.makedirs(folder, exist_ok=True)

    def load(self, tag):
        from core import torch_load
        p = os.path.join(self.folder, tag + '.pt')
        rec = torch_load(p) if os.path.exists(p) else None
        return rec['value'] if rec and rec.get('key') == self.key else None

    def save(self, tag, value):
        import torch
        p = os.path.join(self.folder, tag + '.pt')
        torch.save(dict(value=value, key=self.key), p + '.tmp')
        os.replace(p + '.tmp', p)


def _run_pool(jobs, first, then, on_first, on_then, label):
    """Run `first` (low levels) then `then` (tasks needing them) in one pool of worker processes. A failure does not
    stop the others: each result is handed over as it finishes, and the failures are raised together at the end."""
    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from core import _worker_init
    failed = []
    with ProcessPoolExecutor(max_workers=max(1, jobs), mp_context=mp.get_context('spawn'),
                             initializer=_worker_init) as ex:
        for tag, f in [(tag, ex.submit(*job)) for tag, job in first]:
            try:
                on_first(tag, f.result())
            except Exception as e:                            # reported below
                failed.append('%s: %s: %s' % (tag, type(e).__name__, e))
                print('[%s] FAILED: %s' % (label, failed[-1]), flush=True)
        pending = {}
        for tag, job in then():
            pending[ex.submit(*job)] = tag
        total, done = len(pending), 0
        while pending:
            fin, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for f in fin:
                tag = pending.pop(f)
                try:
                    r = f.result()
                except Exception as e:                        # reported below
                    failed.append('%s: %s: %s' % (tag, type(e).__name__, e))
                    print('[%s] FAILED: %s' % (label, failed[-1]), flush=True)
                    continue
                done += 1
                on_then(tag, r, done, total)
    return failed


def cmd_tune(cfg, seeds, jobs):
    """Each learner's learning rate (TUNE), chosen on validation scenarios of the tuning seeds. Writes
    runs/tuning/tuning.csv and choice.json. Each low level and each candidate's result is saved as it finishes
    (runs/tuning/partial/), so an interruption costs only what was running."""
    out = 'runs/tuning'
    n = 10 if cfg.n_eval < 200 else N_VALIDATION
    L = learners()
    part = Partial(os.path.join(out, 'partial'), dict(cfg=asdict(cfg), n=n, tune=repr(TUNE), code=code_hashes()))
    lls = {s: part.load('ll_seed%d' % s) for s in seeds}
    got = {(t, k, s): part.load('%s_%d_seed%d' % (t, k, s)) for t in L for k in range(len(candidates(t))) for s in seeds}
    print('[tune] %d learners x %d candidates x seeds %s, %d validation scenarios per seed; reused: %d low level(s), '
          '%d of %d runs' % (len(L), len(TUNE['ppo']), seeds, n, sum(v is not None for v in lls.values()),
                             sum(v is not None for v in got.values()), len(got)), flush=True)
    t0 = time.time()

    def on_ll(s, r):
        lls[s] = r
        part.save('ll_seed%d' % s, r)

    def jobs_then():
        return [((t, k, s), (tune_task, asdict(cfg), s, t, k, lls[s][0], lls[s][1], n))
                for t in LONGEST_FIRST for k in range(len(candidates(t))) for s in seeds
                if got[(t, k, s)] is None and lls[s] is not None]

    def on_run(tag, r, done, total):
        got[tag] = r
        part.save('%s_%d_seed%d' % tag, r)
        print('[tune] %s %s seed %d: validation success %.0f%% (%d of %d done, %.0f min)'
              % (tag[0], json.dumps(candidates(tag[0])[tag[1]]), tag[2], 100 * np.mean([x['success'] for x in r[3]]),
                 done, total, (time.time() - t0) / 60), flush=True)

    failed = _run_pool(jobs, [(s, (ll_task, asdict(cfg), s)) for s in seeds if lls[s] is None], jobs_then, on_ll,
                       on_run, 'tune')
    if failed:
        raise SystemExit('[tune] %d task(s) failed; every other one is saved in %s/partial, so running the same '
                         'command again runs only these:\n  %s' % (len(failed), out, '\n  '.join(failed)))
    rows, choice = [], {}
    for t in L:
        cand_rows = []
        for k, settings in enumerate(candidates(t)):
            eps = [x for s in seeds for x in got[(t, k, s)][3]]
            won = [x['steps'] for x in eps if x['success']]
            cand_rows.append(dict(learner=t, candidate=k, settings=json.dumps(settings), validation_episodes=len(eps),
                                  succ=100.0 * float(np.mean([x['success'] for x in eps])),
                                  steps=float(np.mean(won)) if won else float('inf'),
                                  validation_events=int(sum(x['coll'] for x in eps)),
                                  train_steps=int(sum(got[(t, k, s)][4]['steps'] for s in seeds)),
                                  train_events=int(sum(got[(t, k, s)][4]['events'] for s in seeds))))
        best = tune_choice(cand_rows)
        choice[t] = candidates(t)[best['candidate']]
        for r in cand_rows:
            r['chosen'] = int(r is best)
            rows.append(r)
            print('  %-9s %-18s validation success %5.1f%%  steps(won) %5.1f%s'
                  % (t, r['settings'], r['succ'], r['steps'], '  <- chosen' if r['chosen'] else ''))
    write_csv('%s/tuning.csv' % out, rows)
    write_json('%s/choice.json' % out, dict(choice=choice, seeds=list(seeds), validation='1000*seed + e, e < %d' % n,
                                           tie_points=TUNE_TIE, rule='highest validation success; within %.1f points '
                                           'of it, fewest mean steps of successful episodes; then the earlier '
                                           'candidate' % TUNE_TIE, low_level=[lls[s][1] for s in seeds],
                                           cfg=asdict(cfg)))
    write_json('%s/provenance_tune.json' % out, provenance(seeds=list(seeds), n=n))


def tuned_settings():
    path = 'runs/tuning/choice.json'
    if not os.path.exists(path):
        raise SystemExit('%s not found: run "python experiment.py tune --seeds 91 92" first' % path)
    return read_json(path)['choice']


# ----------------------------------------------------------------- training
def learner_job(task, cfg_dict, seed, ll_state, ll_stats):
    import learners as lr
    t0 = time.time()
    r = lr.train_task(task, cfg_dict, seed, ll_state, ll_stats)
    return r + (time.time() - t0,)


def cmd_train(cfg, seeds, jobs):
    """Every learner of every seed from one pool of worker processes: the low levels first, then the learners, the
    longest first. Each finished learner is saved at once (runs/arms<N>/seed<S>/partial/) and a restart reuses what
    was saved with the same settings and code, so an interruption costs only the learners that were running."""
    L = learners()
    settings = tuned_settings()
    arms = cfg.N
    part = {s: Partial(os.path.join(seed_dir(arms, s), 'partial'),
                       dict(cfg=asdict(cfg), settings=settings, code=code_hashes())) for s in seeds}
    ll = {s: part[s].load('ll') for s in seeds}
    got = {(s, t): part[s].load(t) for s in seeds for t in L}
    todo = sum(v is None for v in got.values())
    print('[train] %d PSMs, seeds %s; settings %s; tuned %s' % (arms, seeds, json.dumps(asdict(cfg)),
                                                                 json.dumps(settings)), flush=True)
    print('[train] to train: %d low level(s), %d learner(s); reused from an earlier run: %d low level(s), %d learner(s);'
          ' %d worker processes' % (sum(v is None for v in ll.values()), todo, sum(v is not None for v in ll.values()),
                                    len(got) - todo, jobs), flush=True)
    t0, finished = time.time(), set()

    def finish(s):
        if s not in finished and ll[s] is not None and all(got[(s, t)] is not None for t in L):
            finish_seed(cfg, s, ll[s], {t: got[(s, t)] for t in L}, settings)
            finished.add(s)

    def on_ll(s, r):
        ll[s] = dict(state=r[0], stats=r[1], seconds=r[2])
        part[s].save('ll', ll[s])
        print('[train] seed %d low level: %d steps, reach %.0f%% (%.1f min)'
              % (s, r[1]['steps'], 100 * r[1]['reach'], r[2] / 60), flush=True)

    def jobs_then():
        return [((s, t), (learner_job, t, asdict(replace(cfg, **settings[t])), s, ll[s]['state'], ll[s]['stats']))
                for t in LONGEST_FIRST for s in seeds if got[(s, t)] is None and ll[s] is not None]

    def on_run(tag, r, done, total):
        s, t = tag
        _, w, curve, st, sec = r
        got[(s, t)] = dict(weights=w, curve=curve, stats=st, seconds=sec)
        part[s].save(t, got[(s, t)])
        print('[train] seed %d %-9s done in %5.1f min (%s steps, %d training events%s); %d of %d learners, %.0f min'
              % (s, t, sec / 60, '{:,}'.format(st['steps']), st['events'], budget_note(st['budget']), done, total,
                 (time.time() - t0) / 60), flush=True)
        finish(s)

    failed = _run_pool(jobs, [(s, (ll_task, asdict(cfg), s)) for s in seeds if ll[s] is None], jobs_then, on_ll,
                       on_run, 'train')
    for s in seeds:
        finish(s)
    if failed:
        raise SystemExit('[train] %d task(s) failed; every other one is saved in %s/seed*/partial/, so running the '
                         'same command again trains only these:\n  %s' % (len(failed), arm_dir(arms),
                                                                        '\n  '.join(failed)))
    print('[train] all %d seeds trained (%.0f min)' % (len(seeds), (time.time() - t0) / 60), flush=True)


def finish_seed(cfg, s, ll, recs, settings):
    """Save one seed's models, curves and training statistics."""
    import learners as lr
    out = seed_dir(cfg.N, s)
    os.makedirs(out, exist_ok=True)
    W = dict(ll=ll['state'], **{t: r['weights'] for t, r in recs.items()})
    lr.save_models(model_path(cfg.N, s), cfg, W)
    for t, r in recs.items():
        write_csv('%s/curve_%s.csv' % (out, t), r['curve'])
    stats = dict(seed=s, low_level=ll['stats'], low_level_seconds=ll['seconds'], settings=settings,
                 learners={t: dict(r['stats'], seconds=r['seconds']) for t, r in recs.items()}, cfg=asdict(cfg))
    write_json('%s/train_stats.json' % out, stats)
    write_json('%s/provenance_train.json' % out, provenance(seed=s))
    ev = sum(r['stats']['events'] for t, r in recs.items() if lr.LEARNERS[t][2]) + ll['stats']['events']
    print('[train] seed %d saved; shielded training: %d safety events (Theorem 1 predicts 0)%s'
          % (s, ev, '' if ev == 0 else ' -- WARNING'), flush=True)


# ----------------------------------------------------------------- evaluation
def cmd_eval(arms, seed, quick, jobs):
    """Every method on the same n held-out scenarios of the seed, with link-level contacts counted in MuJoCo.
    Writes episodes.json and table.csv."""
    cfg, M = load(arms, seed)
    if quick:
        cfg = replace(cfg, n_eval=min(cfg.n_eval, QUICK['n_eval']))
    names = [m for m in method_names() if key_of(m) is None or key_of(m) in M]
    print('[eval] %d PSMs, seed %d: %d methods on %d paired scenarios' % (arms, seed, len(names), cfg.n_eval), flush=True)
    out = pmap(eval_task, [(model_path(arms, seed), asdict(cfg), seed, nm, cfg.n_eval) for nm in names], jobs)
    res = dict(zip(names, out))
    rows = table_rows(res)
    print_rows(rows)
    d = seed_dir(arms, seed)
    write_json('%s/episodes.json' % d, res)
    write_csv('%s/table.csv' % d, rows)
    write_json('%s/provenance_eval.json' % d, provenance(seed=seed, quick=quick))


# ----------------------------------------------------------------- under- and overfitting
def train_scenarios_task(path, cfg_dict, seed, name, episodes):
    """The greedy policy of one learner on its own training scenarios `episodes` (worker)."""
    import learners as lr
    _torch_setup()
    _, M = lr.load_models(path)
    cfg = de.CfgD(**cfg_dict)
    env = de.DVRKTeamEnv(cfg, shielded_of(name))
    run = policies(cfg, M)[name]
    return [episode_record(run(env, train_scenario(key_of(name), seed, e))) for e in episodes]


def cmd_diagnose(arms, seed, quick, jobs):
    """Under- and overfitting checks of every learner of one seed, after train and eval. Underfitting: the low level
    against the analytic controller; training curves still improving when training stopped; the shielded hierarchy
    below the scripted teacher. Overfitting: greedy success on the learner's own most recent training scenarios (its
    last 100) against the held-out evaluation scenarios. Intervals Bonferroni-adjusted over the learners. Writes
    diagnostics.json."""
    cfg, M = load(arms, seed)
    d = seed_dir(arms, seed)
    path = '%s/episodes.json' % d
    if not os.path.exists(path):
        raise SystemExit('%s not found: run "python experiment.py eval --seed %d --arms %d" first' % (path, seed, arms))
    eps, st = read_json(path), read_json('%s/train_stats.json' % d)
    L = learners()
    names = [L[k][0] for k in L if k in M]
    curves = {m: read_csv('%s/curve_%s.csv' % (d, key_of(m))) for m in names}
    small = quick or cfg.steps < 250_000
    print('[diagnose] %d PSMs, seed %d%s' % (arms, seed, ' -- reduced budgets: underfitting warnings are expected'
                                             if small else ''), flush=True)
    tasks = [(model_path(arms, seed), asdict(cfg), seed, m, [int(float(x['episode'])) for x in curves[m][-100:]])
             for m in names]
    train_eps = dict(zip(names, pmap(train_scenarios_task, tasks, jobs)))
    z = z_bonferroni(len(names))
    rep, lines = dict(seed=seed, arms=arms, reduced_budgets=small, learners={}, z=z), []
    ok = st['low_level']['reach'] >= st['low_level']['reach_p'] - 0.05
    lines.append(verdict(ok, 'low level: reaches %.0f%% of held-out solo goals, analytic controller %.0f%%%s'
                         % (100 * st['low_level']['reach'], 100 * st['low_level']['reach_p'],
                            '' if ok else ' -> underfitting: raise ll_steps')))
    rep['low_level'] = dict(st['low_level'], ok=ok)
    for m in names:
        k = key_of(m)
        cv, g = training_check(curves[m], z=z), generalization(train_eps[m], eps[m], z=z)
        budget = st['learners'][k]['budget']
        lines.append(underfit_verdict(m, cv, budget, 'environment steps'))
        rp, rh = risk_profile(curves[m]), risk_profile(eps[m])
        lines.append(risk_verdict(m, rp, rh, shielded=shielded_of(m)))
        lines.append(verdict(not g['overfit'],
                             '%s: success %.0f%% on %d of its training scenarios, %.0f%% on %d held-out ones '
                             '(gap %+.1f points [%.1f, %.1f])%s'
                             % (m, g['train'], g['n_train'], g['heldout'], g['n_heldout'], g['gap'], g['gap_lo'],
                                g['gap_hi'], ' -> better on scenarios it was trained on: overfitting'
                                if g['overfit'] else '')))
        note = stuck_note(m, cv, g)
        if note:
            lines.append(note)
        rep['learners'][m] = dict(key=k, convergence=cv, generalization=g, never_succeeded=bool(note), budget=budget,
                                  risk_training=rp, risk_evaluation=rh)
    gap, lo, hi = newcombe_paired([x['success'] for x in eps[OURS]], [x['success'] for x in eps['Scripted teacher + shield']])
    ok = not hi < 0
    lines.append(verdict(ok, 'shielded hierarchy against the scripted teacher on the held-out scenarios: %+.1f points '
                             '[%.1f, %.1f]%s' % (gap, lo, hi, '' if ok else ' -> below a hand-designed manager over the '
                                                 'same options: underfitting, see the training curves')))
    rep['against_teacher'] = dict(gap=gap, gap_lo=lo, gap_hi=hi, ok=ok)
    rep['warnings'] = [x[6:] for x in lines if x.startswith('WARN')]
    rep['notes'] = [x[6:] for x in lines if x.startswith('NOTE')]
    write_json('%s/diagnostics.json' % d, rep)
    write_json('%s/provenance_diagnose.json' % d, provenance(seed=seed, quick=quick))
    print('[diagnose] %d warning(s); details in %s/diagnostics.json' % (len(rep['warnings']), d))


# ----------------------------------------------------------------- pooled statistics
def _per_seed(eps, name, key):
    return [np.array([float(x[key]) for x in e[name]]) for e in eps]


def _both_steps(eps, a, b):
    """Per seed, the steps of a and of b on the episodes both complete."""
    A, B = [], []
    for e in eps:
        pairs = [(x['steps'], y['steps']) for x, y in zip(e[a], e[b]) if x['success'] and y['success']]
        A.append(np.array([p for p, _ in pairs], float))
        B.append(np.array([q for _, q in pairs], float))
    return A, B


def _rate(x):
    return x['n_int'] / max(1, x['n_mov'])


def learning_stats(arms, seeds, cfg):
    """Per learner and seed: safety events during training, environment steps until the rolling success over 100
    episodes first reaches 80%, and the area under the learning curve over the base budget (mean rolling success)."""
    L = learners()
    grid = np.linspace(0, cfg.steps, 101)
    rows = []
    for k, (name, _, sh) in L.items():
        for s in seeds:
            p = '%s/curve_%s.csv' % (seed_dir(arms, s), k)
            if not os.path.exists(p):
                continue
            cv = read_csv(p)
            st = read_json('%s/train_stats.json' % seed_dir(arms, s))['learners'][k]
            succ = np.array([float(x['success']) for x in cv])
            steps = np.array([float(x['steps']) for x in cv])
            roll = np.array([succ[max(0, i - 99):i + 1].mean() for i in range(len(succ))])
            auc = float(np.mean(np.interp(grid, steps, roll, left=0.0))) if len(steps) else float('nan')
            cross = first_cross(cv, 0.8, w=100)
            rows.append(dict(method=name, learner=k, shielded=int(sh), seed=s, train_steps=int(st['steps']),
                             train_events=int(st['events']), events_per_1000=1000.0 * st['events'] / max(1, st['steps']),
                             steps_to_80=cross if cross is not None else float('nan'), auc=auc,
                             final_success=100.0 * float(succ[-100:].mean()) if len(succ) else float('nan'),
                             at_cap=int(st['budget']['at_cap'])))
    return rows


NI_MARGIN = 2.0      # non-inferiority margin of HMARL + shield against each flat learner + shield, points


def _verdict(r, alpha=0.05):
    """The verdict of a test row: which side the Holm-adjusted p-value favours, if any."""
    if not r['p_holm'] < alpha:
        return 'no difference shown'
    good = r['diff'] > 0 if r['better'] == 'higher' else r['diff'] < 0
    return '%s better' % (r['a'] if good else r['b'])


def _row(family, outcome, condition, a, b, better, res, unit):
    est, lo, hi, p = res[:4]
    return dict(family=family, outcome=outcome, condition=condition, a=a, b=b, better=better, unit=unit, diff=est,
                lo=lo, hi=hi, p=p, per_seed=list(res[4]) if len(res) > 4 else [])


def cmd_pool(arms, seeds):
    """The pre-registered analysis (PREREGISTRATION.md) over the seeds. Family P (primary, Holm over its 9 tests):
    learning speed with the shield (area under the learning curve over the base budget; per-seed values, seeds
    resampled within each learner), safe success and safety events per episode without the shield (two-level bootstrap:
    seeds, then paired held-out episodes within a seed), each of HMARL against PPO, IPPO and MAPPO. Family S
    (secondary, Holm over its tests): safe success with the shield (with the non-inferiority margin), learning speed
    without the shield, safety events during training, HMARL + shield against the controllers without learning
    (success and steps to complete), shield interventions. 10,000 resamples, two-sided p-values. Writes
    runs/arms<N>/pooled/."""
    L = learners()
    out = '%s/pooled' % arm_dir(arms)
    eps = [read_json('%s/episodes.json' % seed_dir(arms, s)) for s in seeds]
    cfg = load(arms, seeds[0])[0]
    names = [m for m in method_names() if all(m in e for e in eps)]
    mrows = []                                                             # every method, pooled
    for m in names:
        per = [100.0 * float(np.mean([x['success'] for x in e[m]])) for e in eps]
        allx = [x for e in eps for x in e[m]]
        k, n = sum(x['success'] for x in allx), len(allx)
        lo, hi = wilson(k, n)
        won = [x['steps'] for x in allx if x['success']]
        mov = max(1, sum(x['n_mov'] for x in allx))
        mrows.append(dict(method=m, shielded=int(shielded_of(m)), seeds=len(eps), episodes=n, succ=100.0 * k / n,
                          succ_lo=lo, succ_hi=hi, succ_seed_mean=float(np.mean(per)),
                          succ_seed_sd=float(np.std(per, ddof=1)) if len(per) > 1 else 0.0,
                          events=float(np.mean([x['coll'] for x in allx])),
                          zone_events=float(np.mean([x['zev'] for x in allx])),
                          event_free=100.0 * float(np.mean([x['coll'] == 0 for x in allx])),
                          timeouts=100.0 * float(np.mean([x['to'] for x in allx])),
                          steps_success=float(np.mean(won)) if won else float('nan'),
                          interventions=100.0 * sum(x['n_int'] for x in allx) / mov if shielded_of(m) else float('nan'),
                          mj_inside=float(np.mean([x['mj_in'] for x in allx])),
                          mj_outside=float(np.mean([x['mj_out'] for x in allx])),
                          mj_zone=float(np.mean([x['mj_zone'] for x in allx])),
                          mj_any=100.0 * float(np.mean([(x['mj_in'] + x['mj_out'] + x['mj_zone']) > 0 for x in allx]))))
    learn = learning_stats(arms, seeds, cfg)

    def per_learner(k, key):
        return [r[key] for r in learn if r['learner'] == k]

    hm, hm_ns = L['hmarl'][0], L['hmarl_ns'][0]
    P, S = [], []
    for c in COMPARATORS:                                                  # family P
        P.append(_row('P', 'learning speed: area under the learning curve, base budget', 'with shield', hm,
                      L[c + '_sh'][0], 'higher',
                      seed_bootstrap_test(100 * np.array(per_learner('hmarl', 'auc')),
                                          100 * np.array(per_learner(c + '_sh', 'auc'))), 'points'))
    for c in COMPARATORS:
        P.append(_row('P', 'safe success on held-out scenarios', 'without shield', hm_ns, L[c][0], 'higher',
                      cluster_bootstrap_test(_per_seed(eps, hm_ns, 'success'), _per_seed(eps, L[c][0], 'success')),
                      'points'))
    for c in COMPARATORS:
        P.append(_row('P', 'safety events per held-out episode', 'without shield', hm_ns, L[c][0], 'lower',
                      cluster_bootstrap_test(_per_seed(eps, hm_ns, 'coll'), _per_seed(eps, L[c][0], 'coll'), scale=1.0),
                      'events'))
    for c in COMPARATORS:                                                  # family S
        r = _row('S', 'safe success on held-out scenarios', 'with shield', hm, L[c + '_sh'][0], 'higher',
                 cluster_bootstrap_test(_per_seed(eps, hm, 'success'), _per_seed(eps, L[c + '_sh'][0], 'success')),
                 'points')
        r['non_inferior'] = bool(r['lo'] > -NI_MARGIN)
        S.append(r)
    for c in COMPARATORS:
        S.append(_row('S', 'learning speed: area under the learning curve, base budget', 'without shield', hm_ns,
                      L[c][0], 'higher', seed_bootstrap_test(100 * np.array(per_learner('hmarl_ns', 'auc')),
                                                             100 * np.array(per_learner(c, 'auc'))), 'points'))
    for c in COMPARATORS:
        S.append(_row('S', 'safety events per 1000 training steps', 'without shield', hm_ns, L[c][0], 'lower',
                      seed_bootstrap_test(per_learner('hmarl_ns', 'events_per_1000'),
                                          per_learner(c, 'events_per_1000')), 'events'))
    for other in ('Approach only + shield', 'Scripted teacher + shield'):
        S.append(_row('S', 'safe success on held-out scenarios', 'with shield', hm, other, 'higher',
                      cluster_bootstrap_test(_per_seed(eps, hm, 'success'), _per_seed(eps, other, 'success')),
                      'points'))
        A, B = _both_steps(eps, hm, other)
        r = _row('S', 'steps to complete, episodes both complete', 'with shield', hm, other, 'lower',
                 cluster_bootstrap_test(A, B, scale=1.0), 'steps')
        r['n'] = int(sum(len(x) for x in A))
        S.append(r)
    for c in COMPARATORS:
        a = [np.array([_rate(x) for x in e[hm]]) for e in eps]
        b = [np.array([_rate(x) for x in e[L[c + '_sh'][0]]]) for e in eps]
        S.append(_row('S', 'shield interventions, share of moving arm-steps', 'with shield', hm, L[c + '_sh'][0],
                      'lower', cluster_bootstrap_test(a, b), 'points'))
    for fam in (P, S):
        for r, q in zip(fam, holm([r['p'] for r in fam])):
            r['p_holm'] = float(q)
            r['verdict'] = _verdict(r)
    lrows = []
    for k, (name, _, sh) in L.items():
        r = [x for x in learn if x['learner'] == k]
        if not r:
            continue
        cr = [x['steps_to_80'] for x in r if x['steps_to_80'] == x['steps_to_80']]
        lrows.append(dict(method=name, shielded=int(sh), seeds=len(r),
                          train_events=int(sum(x['train_events'] for x in r)),
                          events_per_1000=float(np.mean([x['events_per_1000'] for x in r])),
                          auc=100 * float(np.mean([x['auc'] for x in r])),
                          auc_sd=100 * float(np.std([x['auc'] for x in r])),
                          reached_80=len(cr), steps_to_80_median=float(np.median(cr)) if cr else float('nan'),
                          final_success=float(np.mean([x['final_success'] for x in r])),
                          at_cap=int(sum(x['at_cap'] for x in r)),
                          train_steps=float(np.mean([x['train_steps'] for x in r]))))
    os.makedirs(out, exist_ok=True)
    write_csv('%s/methods.csv' % out, mrows)
    write_csv('%s/tests.csv' % out, [dict(r, per_seed=json.dumps([round(v, 2) for v in r['per_seed']]))
                                     for r in P + S])
    write_csv('%s/learning.csv' % out, lrows)
    write_csv('%s/learning_per_seed.csv' % out, learn)
    write_json('%s/results.json' % out, dict(
        arms=arms, seeds=list(seeds), primary=P, secondary=S, methods=mrows, learning=lrows, ni_margin=NI_MARGIN,
        bootstrap='held-out outcomes: two-level (seeds, then paired episodes); per-seed learning measures: seeds '
                  'resampled within each learner; 10000 resamples, seed 12345; two-sided p; Holm within P and within S'))
    write_json('%s/provenance_pool.json' % out, provenance(seeds=list(seeds), arms=arms))
    print('[pool] %d PSMs, %d seeds, %d paired held-out episodes per method' % (arms, len(seeds), mrows[0]['episodes']))
    for m in mrows:
        print('  %-28s safe success %5.1f%% [%4.1f, %5.1f] (seeds %.1f +- %.1f)  events/ep %5.2f  steps %5.1f  '
              'MuJoCo contacts: %.1f%% of episodes' % (m['method'], m['succ'], m['succ_lo'], m['succ_hi'],
                                                     m['succ_seed_mean'], m['succ_seed_sd'], m['events'],
                                                     m['steps_success'], m['mj_any']))
    for title, fam in (('primary family P (Holm over %d)' % len(P), P),
                       ('secondary family S (Holm over %d)' % len(S), S)):
        print('[pool] %s:' % title)
        for r in fam:
            ni = ''
            if 'non_inferior' in r:
                ni = ('; non-inferior (margin %.0f points)' % NI_MARGIN if r['non_inferior']
                      else '; non-inferiority not shown')
            print('  %s, %s: %s - %s = %+.2f %s [%.2f, %.2f], p %.4f, Holm %.4f -> %s%s' % (
                r['outcome'], r['condition'], r['a'], r['b'], r['diff'], r['unit'], r['lo'], r['hi'], r['p'],
                r['p_holm'], r['verdict'], ni))
    print('[pool] learning:')
    for r in lrows:
        print('  %-24s training events %6d (%.2f per 1000 steps)  AUC %.1f  reached 80%% in %d seeds (median %s steps)'
              '  final %.1f%%  at cap %d' % (r['method'], r['train_events'], r['events_per_1000'], r['auc'],
                                              r['reached_80'], '{:,.0f}'.format(r['steps_to_80_median'])
                                              if r['steps_to_80_median'] == r['steps_to_80_median'] else '-',
                                              r['final_success'], r['at_cap']))


# ----------------------------------------------------------------- figures
def cmd_figures(arms, seeds):
    """figures/arms<N>_learning (success during training against environment steps, mean over seeds with the band
    of +- one standard deviation; with and without the shield), _training_events (cumulative safety events of the
    learners trained without the shield), _results (safe success of every method with its 95% interval) and
    _effects (the primary and E comparisons with their bootstrap intervals)."""
    plt = plot_style()
    L = learners()
    res = read_json('%s/pooled/results.json' % arm_dir(arms))
    cfg = load(arms, seeds[0])[0]
    cap = int(round(cfg.budget_max * cfg.steps))
    grid = np.linspace(0, cap, 200)
    colors = {'hmarl': SLOTS[0], 'ppo': SLOTS[1], 'ippo': SLOTS[2], 'mappo': SLOTS[3]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, sh in zip(axes, (True, False)):
        for k, (name, fam, s) in L.items():
            if s != sh:
                continue
            ys = []
            for seed in seeds:
                cv = read_csv('%s/curve_%s.csv' % (seed_dir(arms, seed), k))
                succ = np.array([float(x['success']) for x in cv])
                steps = np.array([float(x['steps']) for x in cv])
                roll = np.array([succ[max(0, i - 99):i + 1].mean() for i in range(len(succ))])
                y = np.interp(grid, steps, roll, left=0.0, right=np.nan)
                y[grid > steps[-1]] = np.nan
                ys.append(y)
            Y = np.array(ys) * 100
            with warnings.catch_warnings():                       # steps no seed reached: nan, not a warning
                warnings.simplefilter('ignore', RuntimeWarning)
                mu, sd = np.nanmean(Y, 0), np.nanstd(Y, 0)
            ax.plot(grid / 1000, mu, color=colors[fam], label=name, lw=1.6)
            ax.fill_between(grid / 1000, mu - sd, mu + sd, color=colors[fam], alpha=0.15, lw=0)
        ax.axvline(cfg.steps / 1000, color='0.6', lw=0.8, ls='--')
        ax.set_title('trained with the shield' if sh else 'trained without the shield')
        ax.set_xlabel('environment steps (thousands)')
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('safe success, last 100 training episodes (%)')
    save_fig(fig, 'figures/arms%d_learning' % arms)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for k, (name, fam, s) in L.items():
        if s:
            continue
        ys = []
        for seed in seeds:
            cv = read_csv('%s/curve_%s.csv' % (seed_dir(arms, seed), k))
            steps = np.array([float(x['steps']) for x in cv])
            cum = np.cumsum([float(x['coll']) for x in cv])
            ys.append(np.interp(grid, steps, cum, left=0.0))
        ax.plot(grid / 1000, np.mean(ys, 0) / 1000, color=colors[fam], label=name, lw=1.6)
    ax.set_xlabel('environment steps (thousands)')
    ax.set_ylabel('safety events during training (thousands)')
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, 'figures/arms%d_training_events' % arms)
    plt.close(fig)
    m = res['methods']
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(m) + 0.8))
    for i, r in enumerate(m):
        col = SLOTS[0] if 'HMARL' in r['method'] else ('0.35' if r['shielded'] else '0.6')
        ax.errorbar(r['succ'], i, xerr=[[max(0.0, r['succ'] - r['succ_lo'])], [max(0.0, r['succ_hi'] - r['succ'])]],
                    fmt='o', color=col, ms=4, capsize=2)          # max: a bound at 0% can round to 2e-17
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels([r['method'] for r in m], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('safe success on held-out scenarios (%), 95% Wilson interval')
    save_fig(fig, 'figures/arms%d_results' % arms)
    plt.close(fig)
    outcomes = list(dict.fromkeys(r['outcome'] for r in res['primary']))
    fig, axes = plt.subplots(1, len(outcomes), figsize=(4.2 * len(outcomes), 2.6))
    for ax, oc in zip(np.atleast_1d(axes), outcomes):
        rows = [r for r in res['primary'] if r['outcome'] == oc]
        for i, r in enumerate(rows):
            ax.errorbar(r['diff'], i, xerr=[[max(0.0, r['diff'] - r['lo'])], [max(0.0, r['hi'] - r['diff'])]],
                        fmt='o', color=SLOTS[0], ms=4, capsize=2)   # a percentile interval may miss the estimate
        ax.axvline(0, color='0.5', lw=0.8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(['vs %s' % r['b'] for r in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_title('%s (%s)' % (oc, rows[0]['condition']), fontsize=8)
        ax.set_xlabel('HMARL minus comparator (%s)' % rows[0]['unit'], fontsize=8)
    save_fig(fig, 'figures/arms%d_effects' % arms)
    plt.close(fig)
    tests = res['primary']
    print('[figures] figures/arms%d_learning, _training_events, _results, _effects (.png, .pdf); %d tests drawn'
          % (arms, len(tests)))


def cmd_scene(arms):
    """figures/scene_arms<N>: the dVRK team in MuJoCo (SurRoL's PSM and ECM models) at the start and at the targets of
    an evaluation scenario: forbidden zones in amber, targets in green."""
    plt = plot_style()
    cfg = de.CfgD(N=arms)
    env = de.DVRKTeamEnv(cfg, True, scene=True)
    env.reset(1000 * 45)
    az = np.sort(np.mod(de.port_azimuths(cfg), 360.0))           # the camera looks in through the widest gap
    gaps = np.diff(np.append(az, az[0] + 360.0))
    k = int(np.argmax(gaps))
    view = float(az[k] + gaps[k] / 2.0 - 180.0)                  # MuJoCo's camera sits at its azimuth + 180 degrees
    imgs = []
    for P in (env.S, env.g):
        env.scene.update(P, env.zone_pos(), markers=env.g[:env.N])
        imgs.append(env.scene.render(900, 700, lookat=(0.0, 0.0, 0.06), distance=0.42, azimuth=view, elevation=-25))
    env.scene.update(env.S, env.zone_pos(), markers=env.g[:env.N])
    wide = env.scene.render(900, 700, lookat=(0.0, 0.0, 0.2), distance=1.9, azimuth=125, elevation=-30)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, im, t in zip(axes, [wide] + imgs, ('the dVRK team (%d PSMs and the ECM)' % arms, 'start', 'targets')):
        ax.imshow(im)
        ax.set_title(t, fontsize=9)
        ax.axis('off')
    save_fig(fig, 'figures/scene_arms%d' % arms)
    plt.close(fig)
    print('[scene] figures/scene_arms%d (.png, .pdf)' % arms)


# ----------------------------------------------------------------- command line
def main():
    ap = argparse.ArgumentParser(description='dVRK team experiment')
    ap.add_argument('cmd', choices=['audit', 'tune', 'train', 'eval', 'diagnose', 'pool', 'figures', 'scene'])
    ap.add_argument('--seed', type=int)
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--arms', type=int, default=3, choices=[3, 4])
    ap.add_argument('--quick', action='store_true', help='smoke test: small budgets (numbers are not results)')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--set', nargs='*', default=[], help='NAME=VALUE settings of CfgD, fixed before training')
    a = ap.parse_args()
    if a.cmd == 'audit':
        cmd_audit(a.quick, a.jobs, a.set)
    elif a.cmd == 'tune':
        cmd_tune(base_cfg(3, a.quick, a.set), a.seeds, a.jobs)
    elif a.cmd == 'train':
        cmd_train(base_cfg(a.arms, a.quick, a.set), a.seeds, a.jobs)
    elif a.cmd == 'eval':
        cmd_eval(a.arms, a.seed, a.quick, a.jobs)
    elif a.cmd == 'diagnose':
        cmd_diagnose(a.arms, a.seed, a.quick, a.jobs)
    elif a.cmd == 'pool':
        cmd_pool(a.arms, a.seeds)
    elif a.cmd == 'figures':
        cmd_figures(a.arms, a.seeds)
    else:
        cmd_scene(a.arms)


if __name__ == '__main__':
    main()

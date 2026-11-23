#!/usr/bin/env python3
"""extend.py -- sensitivity analysis (exploratory, declared in PREREGISTRATION.md on 2026-11-12): every learner held to
the same training-to-convergence rule with a cap of 2,000,000 environment steps instead of 1,000,000.

Every learner is a function of its seed, so under the higher cap a learner that stopped before 1,000,000 steps, or at
it without improving, would stop at the same point: it is copied unchanged. A learner that the rule extends at
1,000,000 steps is retrained from its seed: it repeats its first 1,000,000 steps exactly (checked on its training
curve) and trains on. The extended learners are evaluated on the same held-out scenarios; then the per-seed checks,
the pooled checks, the tests and the figures are recomputed in experiment_cap2m/ with experiment.py's own commands.
The pre-registered results in experiment/ are never written.

  python extend.py [--jobs 15]            resumable: each retrained learner is saved as it finishes
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, replace

import numpy as np

import experiment as ex
import lab
from core import next_budget, read_csv, read_json, write_csv, write_json

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, DST = os.path.join(HERE, 'experiment'), os.path.join(HERE, 'experiment_cap2m')
SEEDS = {3: list(range(45, 55)), 4: list(range(45, 50))}
CAP = 8.0                                  # cap = 8 x the base budget of 250,000 steps = 2,000,000


def seed_rel(arms, s):
    return os.path.join('runs', 'arms%d' % arms, 'seed%d' % s)


def copy_main():
    """The main run's per-seed records into DST (never the partial checkpoints)."""
    for p in ('runs/tuning/choice.json', 'runs/audit/audit.json', 'runs/audit/audit.csv'):
        os.makedirs(os.path.dirname(os.path.join(DST, p)), exist_ok=True)
        if not os.path.exists(os.path.join(DST, p)):
            shutil.copy2(os.path.join(SRC, p), os.path.join(DST, p))
    for arms, seeds in SEEDS.items():
        for s in seeds:
            src, dst = os.path.join(SRC, seed_rel(arms, s)), os.path.join(DST, seed_rel(arms, s))
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                if os.path.isfile(os.path.join(src, f)) and not os.path.exists(os.path.join(dst, f)):
                    shutil.copy2(os.path.join(src, f), os.path.join(dst, f))


def to_extend():
    """[(arms, seed, learner key)] that the training rule extends at the old cap when the cap is CAP x base."""
    out = []
    for arms, seeds in SEEDS.items():
        for s in seeds:
            st = read_json(os.path.join(SRC, seed_rel(arms, s), 'train_stats.json'))
            cfg = st['cfg']
            for k, v in st['learners'].items():
                b = v['budget']
                if not b['at_cap']:
                    continue
                curve = read_csv(os.path.join(SRC, seed_rel(arms, s), 'curve_%s.csv' % k))
                end, _ = next_budget(curve, b['used'], cfg['steps'], int(round(CAP * cfg['steps'])), cfg['budget_step'],
                                     stuck=cfg['budget_stuck'])
                if end > b['used']:
                    out.append((arms, s, k))
    return out


def same_start(old, new):
    """Largest difference between the old curve and the first rows of the new one (0.0: identical)."""
    if len(new) < len(old):
        return float('inf')
    worst = 0.0
    for a, b in zip(old, new):
        for f in ('episode', 'success', 'coll', 'ret', 'steps', 'n_int', 'n_mov'):
            worst = max(worst, abs(float(a[f]) - float(b[f])))
    return worst


def main():
    ap = argparse.ArgumentParser(description='sensitivity analysis: a cap of 2,000,000 steps for every learner')
    ap.add_argument('--jobs', type=int, default=15)
    a = ap.parse_args()
    import learners as lr
    copy_main()
    tasks = to_extend()
    print('[extend] %d learner(s) extended by the rule under a cap of %s steps: %s'
          % (len(tasks), '{:,}'.format(int(CAP * 250_000)), ', '.join('%d PSMs seed %d %s' % t for t in tasks)),
          flush=True)
    choice = read_json(os.path.join(SRC, 'runs/tuning/choice.json'))['choice']
    cfgs = {}
    for arms, s, k in tasks:
        base = lr.load_models(os.path.join(SRC, seed_rel(arms, s), 'models.pt'))[0]
        cfgs[(arms, s, k)] = asdict(replace(base, budget_max=CAP, **choice[k]))
    part = ex.Partial(os.path.join(DST, 'partial'), dict(cap=CAP, code=ex.code_hashes(), cfgs=repr(sorted(cfgs.items()))))
    got = {t: part.load('arms%d_seed%d_%s' % t) for t in tasks}
    t0 = time.time()

    def jobs_then():
        return [(t, (ex.learner_job, t[2], cfgs[t], t[1], None, None)) for t in tasks if got[t] is None]

    def on_run(tag, r, done, total):
        _, w, curve, st, sec = r
        got[tag] = dict(weights=w, curve=curve, stats=st, seconds=sec)
        part.save('arms%d_seed%d_%s' % tag, got[tag])
        print('[extend] %d PSMs seed %d %-6s done in %5.1f min: %s steps; %d of %d (%.0f min)'
              % (tag[0], tag[1], tag[2], sec / 60, '{:,}'.format(st['steps']), done, total, (time.time() - t0) / 60),
              flush=True)

    print('[extend] to train: %d; reused from an earlier run: %d; %d worker processes'
          % (sum(v is None for v in got.values()), sum(v is not None for v in got.values()), a.jobs), flush=True)
    with lab.keep_awake():
        failed = ex._run_pool(a.jobs, [], jobs_then, None, on_run, 'extend')
    if failed:
        raise SystemExit('[extend] %d learner(s) failed; the others are saved, so running extend.py again trains only '
                         'these:\n  %s' % (len(failed), '\n  '.join(failed)))
    # replace the extended learners in DST: weights, curve, statistics; check the repeated first part
    import torch
    from core import torch_load
    checks, evals = [], []
    for (arms, s, k), r in got.items():
        d = os.path.join(DST, seed_rel(arms, s))
        old = read_csv(os.path.join(SRC, seed_rel(arms, s), 'curve_%s.csv' % k))
        write_csv(os.path.join(d, 'curve_%s.csv' % k), r['curve'])
        diff = same_start(old, read_csv(os.path.join(d, 'curve_%s.csv' % k)))
        checks.append(dict(arms=arms, seed=s, learner=k, old_steps=int(float(old[-1]['steps'])),
                           new_steps=r['stats']['steps'], repeat_difference=diff))
        print('[extend] %d PSMs seed %d %-6s: first %s steps repeated %s; trained to %s'
              % (arms, s, k, '{:,}'.format(int(float(old[-1]['steps']))), 'exactly' if diff == 0.0
                 else 'with difference %g' % diff, '{:,}'.format(r['stats']['steps'])), flush=True)
        mp = os.path.join(d, 'models.pt')
        m = torch_load(mp)
        m[k] = r['weights']
        m['cfg'] = dict(m['cfg'], budget_max=CAP)
        torch.save(m, mp)
        st = read_json(os.path.join(d, 'train_stats.json'))
        st['learners'][k] = dict(r['stats'], seconds=r['seconds'], extended=True)
        st['cfg'] = dict(st['cfg'], budget_max=CAP)
        write_json(os.path.join(d, 'train_stats.json'), st)
        evals.append((arms, s, k))
    for arms, seeds in SEEDS.items():                         # every seed's records under the new cap
        for s in seeds:
            d = os.path.join(DST, seed_rel(arms, s))
            st = read_json(os.path.join(d, 'train_stats.json'))
            if st['cfg']['budget_max'] != CAP:
                st['cfg'] = dict(st['cfg'], budget_max=CAP)
                write_json(os.path.join(d, 'train_stats.json'), st)
                m = torch_load(os.path.join(d, 'models.pt'))
                m['cfg'] = dict(m['cfg'], budget_max=CAP)
                torch.save(m, os.path.join(d, 'models.pt'))
    write_csv(os.path.join(DST, 'results', 'repeat_check.csv'), checks)
    bad = [c for c in checks if c['repeat_difference'] != 0.0]
    print('[extend] repeat check: %d of %d extended learners repeated their first 1,000,000 steps exactly'
          % (len(checks) - len(bad), len(checks)), flush=True)
    # evaluate the extended learners on the same held-out scenarios
    names = {k: v[0] for k, v in lr.LEARNERS.items()}
    jobs = [(os.path.join(DST, seed_rel(arms, s), 'models.pt'), cfgs[(arms, s, k)], s, names[k], 200)
            for arms, s, k in evals]
    res = ex.pmap(ex.eval_task, jobs, min(a.jobs, len(jobs)))
    for (arms, s, k), eps in zip(evals, res):
        d = os.path.join(DST, seed_rel(arms, s))
        allx = read_json(os.path.join(d, 'episodes.json'))
        old = float(np.mean([x['success'] for x in allx[names[k]]]))
        allx[names[k]] = eps
        write_json(os.path.join(d, 'episodes.json'), allx)
        write_csv(os.path.join(d, 'table.csv'), ex.table_rows(allx))
        print('[extend] %d PSMs seed %d %-6s held-out safe success %.1f%% -> %.1f%%'
              % (arms, s, k, 100 * old, 100 * float(np.mean([x['success'] for x in eps]))), flush=True)
    # the checks, the tests and the figures, recomputed in DST with experiment.py's own commands
    py, exp = sys.executable, os.path.join(HERE, 'experiment.py')
    for arms, s in sorted({(t[0], t[1]) for t in evals}):
        subprocess.run([py, exp, 'diagnose', '--arms', str(arms), '--seed', str(s), '--jobs', '5'], cwd=DST, check=True)
    subprocess.run([py, os.path.join(HERE, 'fitcheck.py'), '--root', '.', '--seeds'] + [str(x) for x in SEEDS[3]]
                   + ['--seeds4'] + [str(x) for x in SEEDS[4]], cwd=DST, check=True)
    for arms in (3, 4):
        sa = [str(x) for x in SEEDS[arms]]
        subprocess.run([py, exp, 'pool', '--arms', str(arms), '--seeds'] + sa, cwd=DST, check=True)
        subprocess.run([py, exp, 'figures', '--arms', str(arms), '--seeds'] + sa, cwd=DST, check=True)
    print('[extend] finished in %.0f min; results in %s' % ((time.time() - t0) / 60, DST), flush=True)


if __name__ == '__main__':
    main()

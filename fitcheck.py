#!/usr/bin/env python3
"""fitcheck.py -- the under- and overfitting checks of the experiment, pooled over its seeds (PREREGISTRATION.md).

`experiment.py diagnose` checks every learner of one seed (runs/arms<N>/seed<S>/diagnostics.json). One seed's checks
are weak: 100 training scenarios against 200 held-out ones resolve a gap of about 10 points only. And over ten seeds
they raise false alarms: with up to 5% per seed and kind of check, ten seeds give at least one by chance in up to 40%
of studies. This module pools them per learner over the seeds, so that a systematic effect shows and a chance one does
not decide:

Overfitting   success of the greedy policy on the learner's own training scenarios minus its success on the held-out
              evaluation scenarios, pooled over the seeds, with a two-level bootstrap interval (seeds with
              replacement, then the episodes within each drawn seed; 10,000 resamples, random seed 12345; percentile
              95%). WARN when the pooled gap exceeds 5 points (the per-seed tolerance of core.generalization) and its
              interval lies above zero.
Underfitting  training success over the last fifth of each run against the fifth before it, pooled the same way.
              WARN when the pooled rise exceeds 2 points (the experiment's non-inferiority margin, the smallest
              difference its tests care about) and its interval lies above zero: on average, the learner was still
              learning when its training stopped. NOTE lines report the runs that reached the budget cap still
              improving, and the runs that ended without a success in their last window (both reported, never hidden).
The low level must reach held-out goals as often as the analytic controller (within 5 points) in every seed.

    python fitcheck.py --root . --seeds 45 46 47 48 49 50 51 52 53 54 --seeds4 45 46 47 48 49
writes fit_checks.csv and fit_checks.json (in <root>/results, or --out) and prints one PASS, WARN or NOTE line per
finding. It reads JSON only: no model is loaded and nothing is trained.
"""
import argparse
import csv
import json
import os

import numpy as np

GROUPS = (('runs/arms3', '3 PSMs'), ('runs/arms4', '4 PSMs'))
GAP_TOL = 5.0          # overfitting: points, as core.generalization's per-seed tolerance
RISE_TOL = 2.0         # underfitting: points, the experiment's non-inferiority margin
N_BOOT, BOOT_SEED = 10_000, 12345


def pooled_gap(rows, n_boot=N_BOOT, seed=BOOT_SEED, level=0.95):
    """rows: per seed (k1, n1, k2, n2), two independent samples of 0/1 outcomes. Returns 100 x (k1 / n1 - k2 / n2)
    pooled over the seeds, and the two-level bootstrap percentile interval: seeds drawn with replacement, then each
    drawn seed's two samples redrawn with replacement (a binomial draw, the same as resampling its 0/1 outcomes)."""
    a = np.array([r for r in rows if r[1] > 0 and r[3] > 0], float)
    if not len(a):
        return float('nan'), float('nan'), float('nan')
    k1, n1, k2, n2 = a.T
    est = 100.0 * (k1.sum() / n1.sum() - k2.sum() / n2.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(a), size=(n_boot, len(a)))
    b1 = rng.binomial(n1[idx].astype(np.int64), k1[idx] / n1[idx])
    b2 = rng.binomial(n2[idx].astype(np.int64), k2[idx] / n2[idx])
    d = 100.0 * (b1.sum(1) / n1[idx].sum(1) - b2.sum(1) / n2[idx].sum(1))
    lo, hi = np.quantile(d, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return float(est), float(lo), float(hi)


def _count(pct, n):
    return int(round(float(pct) * n / 100.0))


def _read(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _say(kind, text, lines):
    line = '%s  %s' % (kind, text)
    print(line, flush=True)
    lines.append(line)


def _int(x):
    return '{:,}'.format(int(x))


def _span(pcts):
    """'98%' or '96-99%'."""
    lo, hi = round(min(pcts)), round(max(pcts))
    return '%d%%' % lo if lo == hi else '%d-%d%%' % (lo, hi)


def learner_rows(reps):
    """{learner: [(seed, its diagnostics entry, the seed's warnings)]} over the seeds' diagnostics.json."""
    out = {}
    for seed, rep in reps:
        for name, d in rep['learners'].items():
            out.setdefault(name, []).append((seed, d, rep.get('warnings', [])))
    return out


def check_learner(name, runs, lines):
    """The pooled checks of one learner (runs: [(seed, diagnostics entry, warnings)]): a result row."""
    gen = [(_count(d['generalization']['train'], d['generalization']['n_train']), d['generalization']['n_train'],
            _count(d['generalization']['heldout'], d['generalization']['n_heldout']), d['generalization']['n_heldout'])
           for _, d, _ in runs]
    conv = [d['convergence'] for _, d, _ in runs]
    long_ = [c for c in conv if not c.get('short')]
    rise = [(_count(c['last'], c['window']), c['window'], _count(c['prev'], c['window']), c['window']) for c in long_]
    gap, glo, ghi = pooled_gap(gen)
    r, rlo, rhi = pooled_gap(rise) if rise else (float('nan'),) * 3
    k1, n1 = sum(g[0] for g in gen), sum(g[1] for g in gen)
    k2, n2 = sum(g[2] for g in gen), sum(g[3] for g in gen)
    overfit = bool(gap > GAP_TOL and glo > 0)
    underfit = bool(rise and r > RISE_TOL and rlo > 0)
    budgets = [d.get('budget') or {} for _, d, _ in runs]
    at_cap = [(s, b, c) for (s, _, _), b, c in zip(runs, budgets, conv) if b.get('at_cap') and b.get('still_improving_at_end')]
    meas = {}
    for _, b, _ in at_cap:
        for m in b.get('improving_in', []):
            meas[m] = meas.get(m, 0) + 1
    no_succ = [(s, b) for (s, _, _), b, c in zip(runs, budgets, conv)
               if b.get('no_success_at_end', not c.get('short') and c.get('last', 1.0) == 0.0)]
    risky = [s for s, _, warns in runs if any(w.startswith('%s trained on scenes LESS risky' % name) for w in warns)]
    seed_over = [s for s, d, _ in runs if d['generalization'].get('overfit')]
    seed_under = [s for s, d, _ in runs if d['convergence'].get('still_improving')]
    converged = sum(1 for c in conv if not c.get('short') and not c.get('still_improving'))
    n = len(runs)
    _say('WARN' if overfit else 'PASS',
         '%s, overfitting: success %.1f%% on %d of its training scenarios, %.1f%% on %d held-out ones; pooled gap '
         '%+.1f points, bootstrap 95%% [%.1f, %.1f]%s' % (name, 100.0 * k1 / max(1, n1), n1, 100.0 * k2 / max(1, n2), n2,
                                                       gap, glo, ghi, ' -> better on the scenarios it trained on'
                                                       if overfit else ''), lines)
    if rise:
        _say('WARN' if underfit else 'PASS',
             '%s, underfitting: training success over the last fifth of its runs %.1f%%, the fifth before %.1f%% '
             '(pooled change %+.1f points, bootstrap 95%% [%.1f, %.1f]); stopped improving in %d of %d runs%s'
             % (name, 100.0 * sum(x[0] for x in rise) / sum(x[1] for x in rise),
                100.0 * sum(x[2] for x in rise) / sum(x[3] for x in rise), r, rlo, rhi, converged, n,
                ' -> still learning when training stopped' if underfit else ''), lines)
    else:
        _say('NOTE', '%s, underfitting: no training curve long enough to judge (reduced budgets)' % name, lines)
    if at_cap:
        caps = sorted({_int(b['cap']) for _, b, _ in at_cap})
        _say('NOTE', '%s: %d of %d runs reached the cap (%s) still improving (%s); reported as underfitted at the cap'
             % (name, len(at_cap), n, ' / '.join(caps), ', '.join('%s in %d' % kv for kv in sorted(meas.items()))), lines)
    if no_succ:
        full = sum(1 for _, b in no_succ if b.get('at_cap'))
        _say('NOTE', '%s: %d of %d runs ended without a success in their last training episodes (%d of them trained '
             'to the cap): within its budget it does not solve the task' % (name, len(no_succ), n, full), lines)
    if risky:
        _say('WARN', '%s trained on scenes less risky than the evaluation in seed(s) %s'
             % (name, ', '.join(map(str, risky))), lines)
    return dict(learner=name, runs=n, train_success=100.0 * k1 / max(1, n1), heldout_success=100.0 * k2 / max(1, n2),
                n_train=n1, n_heldout=n2, gap=gap, gap_lo=glo, gap_hi=ghi, overfitting=overfit,
                rise=r, rise_lo=rlo, rise_hi=rhi, underfitting=underfit, converged_runs=converged,
                cap_still_improving_runs=len(at_cap), cap_measures=json.dumps(meas, sort_keys=True),
                no_success_runs=len(no_succ), less_risky_runs=len(risky), seed_overfit_warnings=len(seed_over),
                seed_underfit_warnings=len(seed_under),
                budgets_used=' '.join(_int(b['used']) for b in budgets if b.get('used') is not None))


def check(root, seeds, out=None, seeds4=None):
    """The pooled checks of each group (3 PSMs over `seeds`, 4 PSMs over `seeds4`, default the same) under root;
    returns (rows, report) and writes them to out (default root/results)."""
    out = out or os.path.join(root, 'results')
    rows, lines, rep = [], [], dict(seeds=list(seeds), seeds4=list(seeds4 or seeds), gap_tolerance=GAP_TOL,
                                    rise_tolerance=RISE_TOL, bootstrap=dict(resamples=N_BOOT, seed=BOOT_SEED), groups={})
    for group, label in GROUPS:
        reps = [(s, _read(os.path.join(root, group, 'seed%d' % s, 'diagnostics.json')))
                for s in (seeds4 or seeds if group.endswith('4') else seeds)]
        missing = [s for s, r in reps if r is None]
        reps = [(s, r) for s, r in reps if r is not None]
        if not reps:
            print('[fit] %s: no diagnostics yet' % label, flush=True)
            continue
        small = [s for s, r in reps if r.get('reduced_budgets')]
        print('[fit] %s, %d seed(s)%s%s' % (label, len(reps), ' -- reduced budgets: underfitting findings are '
                                            'expected' if small else '', ' (missing: %s)' % ' '.join(map(str, missing))
                                            if missing else ''), flush=True)
        t = dict(seeds=[s for s, _ in reps], missing=missing, reduced_budgets=bool(small), learners={})
        low = [(s, r['low_level']) for s, r in reps if 'low_level' in r]
        if low:
            bad = [s for s, x in low if not x['ok']]
            reach = [100.0 * x['reach'] for _, x in low]
            _say('WARN' if bad else 'PASS', 'low level: reaches %s of held-out solo goals over %d seed(s) (analytic '
                 'controller %s)%s' % (_span(reach), len(low), _span([100.0 * x['reach_p'] for _, x in low]),
                                       ' -> more than 5 points below it in seed(s) %s' % ', '.join(map(str, bad))
                                       if bad else ''), lines)
            t['low_level'] = dict(reach_min=min(reach), reach_max=max(reach), below_analytic=bad)
        for name, runs in learner_rows(reps).items():
            row = check_learner(name, runs, lines)
            t['learners'][name] = row
            rows.append(dict(group=label, **row))
        rep['groups'][label] = t
    rep['warnings'] = [x[6:] for x in lines if x.startswith('WARN')]
    rep['notes'] = [x[6:] for x in lines if x.startswith('NOTE')]
    rep['lines'] = lines
    os.makedirs(out, exist_ok=True)
    if rows:
        with open(os.path.join(out, 'fit_checks.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: ('%.4g' % v if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(out, 'fit_checks.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=1)
    print('[fit] %d warning(s), %d note(s) over the pooled checks; details in %s'
          % (len(rep['warnings']), len(rep['notes']), os.path.join(out, 'fit_checks.json')), flush=True)
    return rows, rep


def main():
    ap = argparse.ArgumentParser(description='under- and overfitting checks pooled over the seeds of the experiment')
    ap.add_argument('--root', default='.', help='the experiment folder (runs/, results/)')
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(45, 55)), help='seeds of the 3-PSM runs')
    ap.add_argument('--seeds4', type=int, nargs='+', default=None, help='seeds of the 4-PSM runs (default: --seeds)')
    ap.add_argument('--out', default=None, help='output folder (default: <root>/results)')
    a = ap.parse_args()
    check(a.root, a.seeds, a.out, a.seeds4)


if __name__ == '__main__':
    main()

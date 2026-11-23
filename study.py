"""study.py -- the pipeline of the experiment (PREREGISTRATION.md), shared by the notebook and run_all.py.

  0. self-test  selftest.py (the full one in MODE 'full'): nothing is trained with code that fails a check.
  1. audit      experiment.py audit: the controllers without learning on the audit scenarios, with the learned low
                level of seed 90, and the pre-registered criteria (it reports, it changes nothing). Every learning
                step waits for it.
  2. tuning     experiment.py tune: each learner's learning rate, chosen on validation scenarios of seeds 91 and 92.
  3. main       3 PSMs and the ECM, ten seeds (45 to 54): every learner with and without the shield, the paired
                evaluation of 14 methods on 200 held-out scenarios per seed (link-level contacts counted in MuJoCo),
                the under- and overfitting checks of every seed, the pooled tests, the figures.
  4. scaling    4 PSMs and the ECM, five seeds (45 to 49), the same steps (exploratory).
  5. fit        fitcheck.py: the under- and overfitting checks pooled over the seeds.
  6. figures    the rendered dVRK scenes.
Every step runs through lab.Steps in the folder experiment/ (quick/ for the smoke test): a step that finished with the
same command, code and inputs is skipped, so an interrupted run continues where it stopped, and MODE 'results' never
trains anything.

  python run_all.py                    everything (hours; resumable), the same as MODE = 'full' in the notebook
  python run_all.py --quick            a smoke test of every step in quick/ (minutes; not results)
  python study.py --mode full|quick|results     the same without run_all.py's machine profile
"""
import csv
import json
import os
import sys

import lab

SEEDS = list(range(45, 55))      # training and evaluation seeds of the main experiment (3 PSMs)
SEEDS4 = list(range(45, 50))     # the scaling experiment (4 PSMs)
QUICK_SEEDS = [45, 46]
QUICK_SEEDS4 = [45]
TUNE_SEEDS = [91, 92]            # tuning seeds; their validation scenarios are 1000 S + e, which no other seed meets
EACH = 5                         # worker processes of each per-seed command (eval, diagnose)


class Study:
    """mode: 'results' (show what finished; never trains), 'quick' (smoke test in quick/), 'full' (experiment/)."""

    def __init__(self, mode='results', jobs=None, resume=True, py=None, work=None):
        if mode not in ('results', 'quick', 'full'):
            raise ValueError("mode must be 'results', 'quick' or 'full'")
        self.mode, self.quick = mode, mode == 'quick'
        self.jobs = jobs or lab.suggest(lab.hardware())['jobs']
        exe = py or sys.executable
        self.py = '"%s"' % exe if ' ' in exe and not exe.startswith('"') else exe
        self.work = work or os.path.join(lab.HERE, 'quick' if self.quick else 'experiment')
        self.seeds = {3: QUICK_SEEDS if self.quick else SEEDS, 4: QUICK_SEEDS4 if self.quick else SEEDS4}
        self.flag = ' --quick' if self.quick else ''
        for d in ('runs', 'results', 'figures', 'logs'):
            os.makedirs(os.path.join(self.work, d), exist_ok=True)
        self.step = lab.Steps(self.work, resume=resume, only_finished=(mode == 'results'),
                              log=os.path.join(self.work, 'logs', 'study.log'))

    # ------------------------------------------------------------ helpers
    def W(self, path):
        return os.path.join(self.work, path)

    def have(self, *paths):
        return all(os.path.exists(self.W(p)) for p in paths)

    def cmd(self, script, args):
        return '%s %s %s' % (self.py, lab.script(script), args)

    def par(self, each):
        """How many per-seed commands run side by side when each one uses `each` worker processes."""
        return max(1, self.jobs // each)

    def seeds_arg(self, arms):
        return ' '.join(str(s) for s in self.seeds[arms])

    def sd(self, arms, s):
        return 'runs/arms%d/seed%d' % (arms, s)

    # ------------------------------------------------------------ 0. self-test
    def selftest(self):
        """selftest.py, the full one in MODE 'full' (--fast otherwise). A failing check raises, so nothing is trained
        with code that fails it."""
        self.step('%s %s%s' % (self.py, lab.script('selftest.py'), '' if self.mode == 'full' else ' --fast'))

    # ------------------------------------------------------------ 1. audit
    def audit(self):
        """The difficulty audit, before any learner (PREREGISTRATION.md)."""
        self.step(self.cmd('experiment.py', 'audit%s --jobs %d' % (self.flag, self.jobs)),
                  outputs=('runs/audit/audit.json', 'runs/audit/audit.csv'), code='exp')
        return self.have('runs/audit/audit.json')

    # ------------------------------------------------------------ 2. tuning
    def tune(self):
        """Each learner's learning rate, chosen on validation scenarios of the tuning seeds."""
        if not self.have('runs/audit/audit.json'):
            print('tuning waits for the audit (Sec. 1)')
            return False
        self.step(self.cmd('experiment.py', 'tune --seeds %s%s --jobs %d' % (' '.join(map(str, TUNE_SEEDS)),
                                                                           self.flag, self.jobs)),
                  outputs=('runs/tuning/choice.json', 'runs/tuning/tuning.csv'), code='exp',
                  inputs=('runs/audit/audit.json',))
        return self.have('runs/tuning/choice.json')

    # ------------------------------------------------------------ 3. and 4. train, evaluate, check, pool
    def train(self, arms):
        """Every learner of every seed (one pool of workers, longest learners first), then the paired evaluation of
        every seed."""
        if not self.have('runs/tuning/choice.json'):
            print('training waits for the tuning (Sec. 2)')
            return False
        seeds = self.seeds[arms]
        outs = [self.sd(arms, s) + '/' + f for s in seeds for f in ('models.pt', 'train_stats.json',
                                                                    'curve_hmarl.csv', 'curve_mappo.csv')]
        self.step(self.cmd('experiment.py', 'train --arms %d --seeds %s%s --jobs %d'
                           % (arms, self.seeds_arg(arms), self.flag, self.jobs)),
                  outputs=outs, code='exp', inputs=('runs/tuning/choice.json',))
        self.step.many([dict(cmd=self.cmd('experiment.py', 'eval --arms %d --seed %d%s --jobs %d'
                                          % (arms, s, self.flag, EACH)),
                             code='exp', inputs=[self.sd(arms, s) + '/models.pt'], name='arms%d_seed%d' % (arms, s),
                             outputs=[self.sd(arms, s) + '/episodes.json', self.sd(arms, s) + '/table.csv'])
                        for s in seeds], parallel=self.par(EACH), label='eval')
        return self.have(*[self.sd(arms, s) + '/episodes.json' for s in seeds])

    def checks(self, arms):
        """Under- and overfitting checks of every learner of every seed."""
        seeds = self.seeds[arms]
        if not self.have(*[self.sd(arms, s) + '/episodes.json' for s in seeds]):
            print('the checks wait for the evaluation')
            return False
        self.step.many([dict(cmd=self.cmd('experiment.py', 'diagnose --arms %d --seed %d%s --jobs %d'
                                          % (arms, s, self.flag, EACH)),
                             code='exp', name='arms%d_seed%d' % (arms, s),
                             inputs=[self.sd(arms, s) + '/models.pt', self.sd(arms, s) + '/episodes.json'],
                             outputs=[self.sd(arms, s) + '/diagnostics.json'])
                        for s in seeds], parallel=self.par(EACH), label='diagnose')
        return True

    def pool(self, arms):
        """The pre-registered tests over the seeds and the figures (recomputed from the finished runs)."""
        seeds = self.seeds[arms]
        if not self.have(*[self.sd(arms, s) + '/episodes.json' for s in seeds]):
            print('pooling waits for the evaluation of every seed')
            return False
        self.step(self.cmd('experiment.py', 'pool --arms %d --seeds %s' % (arms, self.seeds_arg(arms))))
        self.step(self.cmd('experiment.py', 'figures --arms %d --seeds %s' % (arms, self.seeds_arg(arms))))
        return self.have('runs/arms%d/pooled/results.json' % arms)

    def experiment(self, arms):
        if self.train(arms):
            self.checks(arms)
            self.pool(arms)

    # ------------------------------------------------------------ 5. under- and overfitting, over the seeds
    def diagnostics(self):
        return [p for p in (self.sd(a, s) + '/diagnostics.json' for a in (3, 4) for s in self.seeds[a])
                if self.have(p)]

    def fit_checks(self):
        """fitcheck.py: the per-seed checks pooled over the seeds (two-level bootstrap)."""
        have = self.diagnostics()
        if not have:
            print('the pooled checks wait for the per-seed checks')
            return False
        self.step(self.cmd('fitcheck.py', '--root . --seeds %s --seeds4 %s' % (self.seeds_arg(3), self.seeds_arg(4))),
                  outputs=('results/fit_checks.csv', 'results/fit_checks.json'), code='fit', inputs=have)
        return self.have('results/fit_checks.json')

    def fit_summary(self):
        p = self.W('results/fit_checks.json')
        if not os.path.exists(p):
            print('under- and overfitting, pooled over the seeds: not yet run')
            return None
        with open(p, encoding='utf-8') as f:
            rep = json.load(f)
        small = any(t.get('reduced_budgets') for t in rep['groups'].values())
        print('under- and overfitting, pooled over the seeds (%s): %d warning(s), %d note(s)%s'
              % (', '.join('%s %d seeds' % (k, len(t['seeds'])) for k, t in rep['groups'].items()),
                 len(rep['warnings']), len(rep['notes']),
                 ' -- reduced budgets: underfitting findings are expected' if small else ''))
        for w in rep['warnings']:
            print('  WARN', w)
        for n in rep['notes']:
            print('  NOTE', n)
        return rep

    # ------------------------------------------------------------ 6. scene figures
    def scenes(self):
        for arms in (3, 4):
            self.step(self.cmd('experiment.py', 'scene --arms %d' % arms),
                      outputs=('figures/scene_arms%d.png' % arms,), code='exp')

    # ------------------------------------------------------------ everything, and what it found
    def run_all(self):
        self.selftest()
        if self.audit() and self.tune():
            self.experiment(3)
            self.experiment(4)
        self.fit_checks()
        self.scenes()
        self.summary()

    def summary(self):
        """The pre-registered tests as decided by the pooled records (PREREGISTRATION.md)."""
        for arms in (3, 4):
            p = self.W('runs/arms%d/pooled/results.json' % arms)
            if not os.path.exists(p):
                print('%d PSMs: not yet pooled' % arms)
                continue
            with open(p, encoding='utf-8') as f:
                res = json.load(f)
            print('%d PSMs and the ECM, seeds %s%s' % (arms, ' '.join(map(str, res['seeds'])),
                                                     '' if arms == 3 else ' (scaling experiment, exploratory)'))
            for fam, rows in (('primary family P', res['primary']), ('secondary family S', res['secondary'])):
                print('  %s:' % fam)
                for r in rows:
                    print('    %-58s %-15s %-24s %+8.2f %-6s [%7.2f, %7.2f]  Holm p %.4f  %s' % (
                        r['outcome'], r['condition'], 'vs ' + r['b'], r['diff'], r['unit'], r['lo'], r['hi'],
                        r['p_holm'], r['verdict']))
        self.fit_summary()


def show_csv(path, cols, fmt=None, where=None):
    """Print selected columns of a CSV, rows filtered by where(row)."""
    if not os.path.exists(path):
        print('(not there yet: %s)' % path)
        return
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if where is None or where(r):
                print('  '.join(_cell((fmt or {}).get(c, '{}'), _num(r.get(c, ''))) for c in cols))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def _cell(spec, v):
    """One formatted value; an empty or non-numeric one is shown as '-'."""
    try:
        return spec.format(v)
    except (TypeError, ValueError):
        return spec.split('{')[0] + ('-' if v in ('', None) else str(v))


def main():
    import argparse
    ap = argparse.ArgumentParser(description='the experiment of PREREGISTRATION.md')
    ap.add_argument('--mode', choices=('results', 'quick', 'full'), default='results')
    ap.add_argument('--jobs', type=int, default=None)
    ap.add_argument('--no-resume', action='store_true')
    a = ap.parse_args()
    s = Study(a.mode, a.jobs, resume=not a.no_resume)
    print('mode %s, %d worker processes, outputs in %s' % (a.mode, s.jobs, s.work), flush=True)
    s.run_all()


if __name__ == '__main__':
    main()

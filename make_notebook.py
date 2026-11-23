#!/usr/bin/env python3
"""make_notebook.py -- check every project file, then write dvrk_hmarl_lab.ipynb.

The notebook is the lab: 1 setup, 2 self-test, 3 difficulty audit, 4 tuning, 5 the main experiment (3 PSMs and the
ECM), 6 the scaling experiment (4 PSMs), 7 under- and overfitting over the seeds, 8 the rendered scenes, 9 the
pre-registered decisions. All code lives in the .py files of this folder; the cells run them (each as its own process,
through lab.Steps, which skips steps that finished before) and show their results. Nothing is executed here.
    python make_notebook.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIRED = ['lab.py', 'study.py', 'core.py', 'dvrk.py', 'dvrk_env.py', 'learners.py', 'experiment.py', 'fitcheck.py',
            'selftest.py', 'run_all.py', 'PREREGISTRATION.md', 'dvrk_models/psm/psm.urdf', 'dvrk_models/ecm/ecm.urdf']
CELLS = []


def md(src):
    CELLS.append(('markdown', src))


def code(src):
    CELLS.append(('code', src))


md(r'''
# Hierarchical multi-agent learning for a da Vinci team: the experiment lab

**The question.** Three (or four) patient-side manipulators (PSMs) of the da Vinci Research Kit and its endoscope
(ECM) share a small cavity, 14 x 14 x 10 cm, with forbidden zones (critical structures, some moving with breathing).
Every instrument must reach its target and hold it, without hitting another instrument or a forbidden zone. Does a
*hierarchical* multi-agent learner (HMARL: a learned manager choosing maneuvers for each arm, over a learned reaching
skill) learn this better than *simple* reinforcement learning (one PPO agent for the whole team), *simple* multi-agent
learning (independent PPO, IPPO) and standard cooperative multi-agent learning (MAPPO)? And what does a *safety
shield* (a filter that changes any command that would collide) add to each of them?

**Neutral by design.** The hypotheses, outcomes and tests are written in `PREREGISTRATION.md` before any learning run.
Every learner gets the same observations, reward, safety cost and budget in environment steps (the hierarchy's
low-level pretraining counted), the same number of tuning candidates, and is trained with and without the shield.
Controllers without learning (the shield alone, a hand-made coordinator, potential fields, sequential planning) are
compared too, so a learned coordinator must also beat what needs no learning. All results are reported as tested,
whichever way they go.

**The simulator.** The arms are SurRoL's dVRK models (`dvrk_models/`, MIT licence): their kinematics (remote centre of
motion, joint limits, instrument length) drive the environment, and MuJoCo checks every evaluation episode with the
full link meshes: contacts inside the body, between the arms outside it, and with the forbidden zones.

**How to use it.** `MODE` is set in the first code cell; run all cells from the top.

| `MODE` | What it does | Time on this laptop |
|---|---|---|
| `'full'` (set) | the whole experiment in `experiment/`: self-test, audit, tuning, training, evaluation, checks, pooled tests, figures | about 4-6 hours |
| `'quick'` | a smoke test of every step with tiny budgets, in `quick/`; its numbers are **not** results | about 15 min |
| `'results'` | shows every finished step; trains nothing, overwrites nothing | minutes |

**Interrupted?** Run the notebook again from the top with the same `MODE`. Every step that finished with the same
command, code and inputs is skipped, and the tuning and the training keep every learner that finished, so a laptop
that slept, crashed or lost power continues where it stopped. To stop a run, use the notebook's Interrupt button: it
stops the running step with all its worker processes (closing VS Code or restarting the kernel does the same). If one
learner fails, the others still finish and are kept, and the cell reports which one to train again. The same run
without Jupyter: `.venv\Scripts\python run_all.py` (or `run_all.py --quick`).

In VS Code, open this notebook and choose the project's `.venv` Python as the kernel.

| Part | Files |
|---|---|
| Setup, steps, resuming | `lab.py`, `study.py`, `run_all.py` |
| Self-test | `selftest.py` |
| dVRK arms: kinematics, MuJoCo scene, link-level contacts | `dvrk.py`, `dvrk_models/` |
| The surgical scene, the shield's use, maneuvers, controllers without learning | `dvrk_env.py` |
| Learners: HMARL, PPO, IPPO, MAPPO | `learners.py` |
| Audit, tuning, training, evaluation, checks, pooled tests, figures | `experiment.py` |
| Under- and overfitting over the seeds | `fitcheck.py` |
| Shared pieces (geometry, shield, statistics) | `core.py` |
''')

md(r'''
## 1. Setup
The cell reads this machine (CPU threads, RAM, GPU, disk, laptop or not), prints it with the number of worker
processes it suggests (`JOBS`), and builds the pipeline (`S`, from `study.py`) for the chosen `MODE`. The number of
worker processes never changes a result: every task seeds itself.

On a laptop, for `MODE = 'full'`: keep it on mains power with the lid open and room for air. While its steps run, the
lab asks Windows to stay awake (a training run gives no keyboard or mouse input).
''')

code(r'''
# Setup: this machine, the mode, and the pipeline that every later cell uses
import json
import os
import sys

LAB = next((d for d in (os.getcwd(), os.path.dirname(os.getcwd())) if os.path.exists(os.path.join(d, 'lab.py'))), '')
if not LAB:
    raise RuntimeError('start Jupyter in the folder of this notebook (the folder with lab.py)')
if LAB not in sys.path:
    sys.path.insert(0, LAB)
import importlib.util
MISSING = [m for m in ('numpy', 'torch', 'mujoco', 'matplotlib') if importlib.util.find_spec(m) is None]
if MISSING:
    raise RuntimeError("this kernel's Python (%s) lacks %s: choose the project's .venv Python as the kernel (VS Code: "
                       "'Select Kernel' at the top right, then .venv)" % (sys.executable, ', '.join(MISSING)))
import lab
import study

MODE = 'full'       # 'full': the whole experiment (experiment/, ~4-6 h, resumable) | 'quick': smoke test (quick/)
                    # 'results': show what is finished, train nothing
RESUME = True       # skip every step that finished before with the same command, code and inputs

HW = lab.hardware()
SUGGEST = lab.suggest(HW)
JOBS = SUGGEST['jobs']      # worker processes, from this machine's CPU threads and RAM; results do not depend on it
S = study.Study(MODE, JOBS, resume=RESUME)
W = S.W                     # W('runs/...'): a path in the experiment's folder
show_csv = study.show_csv


def show_images(*paths):
    from IPython.display import Image, display
    for p in paths:
        if os.path.exists(p):
            display(Image(p))
        else:
            print('(no figure yet: %s)' % os.path.relpath(p, LAB))


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def show_methods(arms):
    """Every method pooled over the seeds: safe success (95% Wilson interval; mean and sd over seeds), safety events,
    timeouts, steps of successful episodes, shield interventions, and MuJoCo link-level contacts."""
    show_csv(W('runs/arms%d/pooled/methods.csv' % arms),
             ['method', 'succ', 'succ_lo', 'succ_hi', 'succ_seed_mean', 'succ_seed_sd', 'events', 'timeouts',
              'steps_success', 'interventions', 'mj_inside', 'mj_outside', 'mj_zone', 'mj_any'],
             fmt=dict(method='{:<28}', succ='success {:5.1f}%', succ_lo='[{:4.1f},', succ_hi='{:5.1f}]',
                      succ_seed_mean='seeds {:5.1f}', succ_seed_sd='+- {:4.1f}', events='events/ep {:5.2f}',
                      timeouts='timeouts {:5.1f}%', steps_success='steps {:5.1f}', interventions='shield {:5.1f}%',
                      mj_inside='MuJoCo in {:5.2f}', mj_outside='out {:5.2f}', mj_zone='zone {:5.2f}',
                      mj_any='({:4.1f}% of episodes)'))


def show_tests(arms):
    """The pre-registered tests: family P (primary) and family S (secondary), Holm within each family."""
    res = load_json(W('runs/arms%d/pooled/results.json' % arms))
    if res is None:
        print('(not pooled yet)')
        return
    for fam, rows in (('P, primary', res['primary']), ('S, secondary', res['secondary'])):
        print('family %s (Holm over %d tests):' % (fam, len(rows)))
        for r in rows:
            ni = ''
            if 'non_inferior' in r:
                ni = '; non-inferior' if r['non_inferior'] else '; non-inferiority not shown'
            print('  %-56s %-15s vs %-26s %+8.2f %-6s [%7.2f, %7.2f]  p %.4f  Holm %.4f  -> %s%s' % (
                r['outcome'], r['condition'], r['b'], r['diff'], r['unit'], r['lo'], r['hi'], r['p'], r['p_holm'],
                r['verdict'], ni))


def show_learning(arms):
    """Each learner over the seeds: safety events during training, area under the learning curve over the base
    budget (AUC, in points), seeds reaching 80% training success and when, final training success, runs at the cap."""
    show_csv(W('runs/arms%d/pooled/learning.csv' % arms),
             ['method', 'train_events', 'events_per_1000', 'auc', 'auc_sd', 'reached_80', 'steps_to_80_median',
              'final_success', 'at_cap', 'train_steps'],
             fmt=dict(method='{:<24}', train_events='training events {:>7.0f}', events_per_1000='({:6.2f} per 1000)',
                      auc='AUC {:5.1f}', auc_sd='+- {:4.1f}', reached_80='80% in {:2.0f} seeds',
                      steps_to_80_median='(median {:>9,.0f} steps)', final_success='final {:5.1f}%',
                      at_cap='at cap {:2.0f}', train_steps='mean steps {:>9,.0f}'))


def show_warnings(arms):
    """The WARN and NOTE lines of the under- and overfitting checks of every seed."""
    for s in S.seeds[arms]:
        rep = load_json(W('runs/arms%d/seed%d/diagnostics.json' % (arms, s)))
        if rep is None:
            print('seed %d: no checks yet' % s)
            continue
        for w in rep['warnings']:
            print('seed %d WARN  %s' % (s, w))
        for n in rep['notes']:
            print('seed %d NOTE  %s' % (s, n))


print(lab.describe(HW, SUGGEST))
print('MODE = %r: %s' % (MODE, {'full': 'the whole experiment in experiment/ (about 4-6 hours; resumable)',
                                'quick': 'a smoke test in quick/ (about 15 min; NOT results)',
                                'results': 'show finished steps only; nothing is trained'}[MODE]))
print('worker processes: %d; outputs in %s' % (JOBS, S.work))
''')

md(r'''
## 2. Self-test
`selftest.py` checks what needs no trained model; a failing check stops the notebook, so nothing is trained with code
that fails it (the full set in `MODE = 'full'`, about 4 minutes):
- the dVRK kinematics against SurRoL's URDF files through MuJoCo (tips and remote centres to 1e-6 cm), the plant's
  projection onto the joint limits and the cavity, and the link-level contact check;
- the shield: identical to the paper's pair-by-pair algorithm, and its guarantee (no shaft pair below the hard floor,
  no forbidden zone touched) under random, approach and adversarial policies with 3 and 4 PSMs and moving zones;
- certified scenarios, and the separation of every scenario stream (training, validation, evaluation, audit);
- statistics (two-level and seed-level bootstrap tests, Holm), the training rule, the pipeline, resume and stop;
- every learner: training, save, load, evaluation, and that a learner depends on its seed only.
''')

code(r'''
S.selftest()
''')

md(r'''
## 3. Difficulty audit (before any learning run)
The controllers without learning run on 200 audit scenarios of both scenes, with the learned low level that the
evaluation's hierarchical controllers use (seed 90), and the pre-registered criteria are checked (`PREREGISTRATION.md`):
C1 room for coordination, C2 the task is solvable, C3 the shield keeps every shielded episode free of safety events,
C4 scenario sampling is fast. The audit reports; it changes nothing in the design. Every learning step waits for it.
''')

code(r'''
S.audit()
aud = load_json(W('runs/audit/audit.json'))
if aud:
    for arms, r in aud['results'].items():
        print('%s PSMs: approach only + shield %.1f%%, scripted teacher + shield %.1f%%, steps ratio %.2f; criteria %s'
              % (arms, r['approach_success'], r['scripted_success'], r['steps_ratio_approach_to_scripted'],
                 ', '.join('%s %s' % (k, 'PASS' if v else 'FAIL') for k, v in r['criteria'].items())))
show_csv(W('runs/audit/audit.csv'), ['arms', 'method', 'succ', 'events', 'timeouts', 'steps_success', 'mj_any'],
         fmt=dict(arms='{:.0f} PSMs', method='{:<28}', succ='success {:5.1f}%', events='events/ep {:5.2f}',
                  timeouts='timeouts {:5.1f}%', steps_success='steps {:5.1f}', mj_any='MuJoCo contacts {:4.1f}%'))
''')

md(r'''
## 4. Tuning
Each learner gets three learning rates (its family's usual default first), each trained for the base budget on the
tuning seeds 91 and 92 and run greedily on their 100 validation scenarios each, which no evaluation seed meets. Rule:
the highest validation success; within 1 point of it, the fewest steps of successful episodes; then the earlier
candidate.
''')

code(r'''
S.tune()
show_csv(W('runs/tuning/tuning.csv'), ['learner', 'settings', 'succ', 'steps', 'validation_events', 'chosen'],
         fmt=dict(learner='{:<9}', settings='{:<20}', succ='validation success {:5.1f}%', steps='steps(won) {:5.1f}',
                  validation_events='events {:>5.0f}', chosen='chosen {:.0f}'))
''')

md(r'''
## 5. The main experiment: 3 PSMs and the ECM, ten seeds
Every learner with and without the shield on seeds 45 to 54 (one pool of worker processes; each learner is saved as
it finishes), then the paired evaluation of the 14 methods on the same 200 held-out scenarios per seed with the
MuJoCo contact check, the under- and overfitting checks of every seed, and the pooled tests. This is the long cell.
''')

code(r'''
S.experiment(3)
''')

md(r'''
### 5.1 Results
The methods pooled over the seeds, then the pre-registered tests. Family P (primary): learning speed with the shield,
and safe success and safety events without the shield, HMARL against each of PPO, IPPO and MAPPO; family S
(secondary) the rest. Two-level bootstrap (seeds, then paired episodes) for held-out outcomes, seed-level bootstrap for
learning measures; 10,000 resamples; two-sided; Holm within each family.
''')

code(r'''
show_methods(3)
print()
show_tests(3)
''')

md(r'''
### 5.2 Learning
Success during training against environment steps (mean over seeds, band +- one standard deviation; the dashed line
is the base budget), the safety events of the learners trained without the shield, every method's held-out safe
success, and the primary comparisons.
''')

code(r'''
show_learning(3)
show_images(W('figures/arms3_learning.png'), W('figures/arms3_training_events.png'), W('figures/arms3_results.png'),
            W('figures/arms3_effects.png'))
''')

md(r'''
### 5.3 Under- and overfitting, per seed
For each learner and seed: training still improving when it stopped (underfitting), better on its own training
scenarios than on held-out ones (overfitting), trained on less risky scenes than the evaluation's.
''')

code(r'''
show_warnings(3)
''')

md(r'''
## 6. Scaling: 4 PSMs and the ECM, five seeds (exploratory)
The same learners, budgets and tuned settings with a fourth PSM in the same cavity: does the comparison change when the
team grows?
''')

code(r'''
S.experiment(4)
show_methods(4)
print()
show_tests(4)
show_learning(4)
show_images(W('figures/arms4_learning.png'), W('figures/arms4_results.png'))
show_warnings(4)
''')

md(r'''
## 7. Under- and overfitting, pooled over the seeds
`fitcheck.py` pools each learner's checks over the seeds with a two-level bootstrap, so that a systematic effect shows
and a chance one in a single seed does not decide: WARN when the pooled gap (training scenarios minus held-out) exceeds
5 points with its interval above zero (overfitting), or the pooled rise over the last fifth of training exceeds 2
points with its interval above zero (underfitting); NOTE lines for runs at the cap still improving and runs that ended
without a success.
''')

code(r'''
S.fit_checks()
S.fit_summary()
''')

md(r'''
## 8. The scenes
The dVRK team in MuJoCo (SurRoL's PSM and ECM models) in an evaluation scenario: the whole team, the start and the
targets, forbidden zones in amber.
''')

code(r'''
S.scenes()
show_images(W('figures/scene_arms3.png'), W('figures/scene_arms4.png'))
''')

md(r'''
## 9. The pre-registered decisions
Each test of `PREREGISTRATION.md` as the pooled records decide it. A verdict "no difference shown" is a result, not a
failure of the run.
''')

code(r'''
S.summary()
''')

md(r'''
## 10. Sensitivity analysis: a cap of 2,000,000 steps (exploratory)
In the main run some flat learners trained without the shield reached the cap of 1,000,000 steps still improving.
`extend.py` holds every learner to the same training rule with a cap of 2,000,000 steps: only the learners that the rule
extends at 1,000,000 steps change (they repeat their first 1,000,000 steps exactly and train on), and the tests are
recomputed in `experiment_cap2m/`. It is declared in `PREREGISTRATION.md` and reported next to the pre-registered results,
which it does not change. Run it once in a terminal (`.venv\Scripts\python extend.py`, about an hour); this cell shows it.
''')

code(r'''
CAP2M = os.path.join(LAB, 'experiment_cap2m')
if not os.path.exists(os.path.join(CAP2M, 'runs', 'arms3', 'pooled', 'results.json')):
    print('not run yet: in a terminal, .venv\\Scripts\\python extend.py (about an hour; resumable)')
else:
    for arms in (3, 4):
        a = load_json(W('runs/arms%d/pooled/results.json' % arms))
        b = load_json(os.path.join(CAP2M, 'runs', 'arms%d' % arms, 'pooled', 'results.json'))
        print('%d PSMs, family P: cap 1,000,000 -> cap 2,000,000 steps' % arms)
        for x, y in zip(a['primary'], b['primary']):
            print('  %-42s %-14s vs %-15s %+7.2f -> %+7.2f [%6.2f, %6.2f]  %s -> %s' % (
                y['outcome'][:42], y['condition'], y['b'], x['diff'], y['diff'], y['lo'], y['hi'], x['verdict'],
                y['verdict']))
    f = load_json(os.path.join(CAP2M, 'results', 'fit_checks.json'))
    print('under- and overfitting with the higher cap: %d warning(s), %d note(s)' % (len(f['warnings']), len(f['notes'])))
    for line in f['warnings'] + f['notes']:
        print('  ' + line)
    show_images(os.path.join(CAP2M, 'figures', 'arms3_learning.png'), os.path.join(CAP2M, 'figures', 'arms4_learning.png'))
''')


def check_files():
    """Every required file present and every Python file compiling."""
    bad = 0
    for f in REQUIRED:
        p = os.path.join(HERE, f)
        if not os.path.exists(p):
            print('MISSING  ' + f)
            bad += 1
        elif f.endswith('.py'):
            try:
                with open(p, encoding='utf-8') as fh:
                    compile(fh.read(), f, 'exec')
                print('ok       ' + f)
            except SyntaxError as e:
                print('BROKEN   %s: line %s: %s' % (f, e.lineno, e.msg))
                bad += 1
        else:
            print('ok       ' + f)
    return bad


def build(dst='dvrk_hmarl_lab.ipynb'):
    if check_files():
        sys.exit('fix the files marked MISSING or BROKEN, then rerun')
    cells, bad = [], 0
    for k, (kind, src) in enumerate(CELLS):
        lines = src.strip('\n').split('\n')
        c = {'cell_type': kind, 'id': f'c{k:03d}', 'metadata': {},
             'source': [line + '\n' for line in lines[:-1]] + [lines[-1]]}
        if kind == 'code':
            c['execution_count'], c['outputs'] = None, []
            try:
                compile('\n'.join(lines), c['id'], 'exec')
            except SyntaxError as e:
                bad += 1
                print(f'syntax error in notebook cell {k} ({lines[0][:60]}), line {e.lineno}: {e.msg}')
        cells.append(c)
    if bad:
        sys.exit('make_notebook.py is damaged: fix the cells above, then rerun')
    nb = {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                       'language_info': {'name': 'python'}}}
    path = os.path.join(HERE, dst)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(f'\nwrote {path}: {len(cells)} cells')
    for c in cells:
        if c['cell_type'] == 'markdown' and c['source'][0].startswith('#'):
            print('  ' + c['source'][0].strip())


if __name__ == '__main__':
    build()

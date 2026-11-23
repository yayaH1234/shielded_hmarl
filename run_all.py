#!/usr/bin/env python3
"""run_all.py -- the whole experiment without Jupyter, resumable (study.py, PREREGISTRATION.md).

  python run_all.py                    everything, in experiment/ (hours); run it again after an interruption and it
                                       continues from the first unfinished step (--no-resume: run everything again)
  python run_all.py --quick            a smoke test of every step (minutes; NOT results), in quick/
  python run_all.py --profile          this machine's profile and the settings it suggests, then stop
  python run_all.py --jobs 10          worker processes (default: from the profile)

Quick runs work in their own folder, so their models and tables never mix with real runs. Every command is logged to
<folder>/logs/; the run stops at the first failure. A finished step is recorded in <folder>/.steps/ with its command,
the SHA-256 of its code and of its inputs (lab.py): it is skipped on a later run only if all of them are unchanged and
its outputs are still there.
"""
import argparse
import sys
import time

import lab


def main():
    hw = lab.hardware()
    sg = lab.suggest(hw)
    ap = argparse.ArgumentParser(description='the experiment of PREREGISTRATION.md, resumable')
    ap.add_argument('--quick', action='store_true', help='smoke test (not results), in quick/')
    ap.add_argument('--no-resume', dest='resume', action='store_false', help='run every step again')
    ap.add_argument('--profile', action='store_true', help='print the machine profile and stop')
    ap.add_argument('--jobs', type=int, default=sg['jobs'], help='worker processes (default: from the profile)')
    ap.add_argument('--python', default=sys.executable, help='the Python that runs the steps (default: this one)')
    a = ap.parse_args()
    print(lab.describe(hw, sg), flush=True)
    if a.profile:
        return 0
    import study
    s = study.Study('quick' if a.quick else 'full', a.jobs, resume=a.resume, py=a.python)
    print('%s, %d worker processes, outputs in %s' % ('smoke test' if a.quick else 'full runs', s.jobs, s.work),
          flush=True)
    t0 = time.time()
    s.run_all()
    print('\nrun_all.py finished in %.1f h: %d step(s) run, %d skipped (finished before)'
          % ((time.time() - t0) / 3600, len(s.step.ran), len(s.step.skipped)))
    return 0


if __name__ == '__main__':
    sys.exit(main())

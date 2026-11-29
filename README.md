# Shielded hierarchical multi-agent learning for a team of da Vinci arms

Three (or four) patient-side manipulators (PSMs) of the da Vinci Research Kit and its endoscope arm (ECM) share a
small cavity (14 x 14 x 10 cm) with forbidden zones, some of them moving with breathing. Each instrument must reach its
target and hold it without touching another instrument or a forbidden zone. The experiment compares, neutrally and
with the same budgets, a **hierarchical multi-agent learner** (HMARL) with **single-agent PPO**, **independent PPO
(IPPO)** and **MAPPO**, each trained with and without a **safety shield**, and with controllers that need no learning.
Hypotheses, outcomes and tests are fixed in [PREREGISTRATION.md](PREREGISTRATION.md) before any learning run.

## Run it

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     (torch: the CPU build is enough)
```

Then open [dvrk_hmarl_lab.ipynb](dvrk_hmarl_lab.ipynb) in VS Code with the `.venv` kernel and run all cells. `MODE` is
set in its first code cell:

| `MODE` | What it does | Time on this laptop (20 threads, 10 workers) |
|---|---|---|
| `'full'` (set) | the whole experiment in `experiment/`: self-test, audit, tuning, training, evaluation, checks, pooled tests, figures | about 4-6 hours |
| `'quick'` | a smoke test of every step with tiny budgets, in `quick/`; its numbers are **not** results | about 15 min |
| `'results'` | shows every finished step; trains nothing | minutes |

Without Jupyter: `.venv\Scripts\python run_all.py` (or `--quick`, or `--profile` for the machine profile).

**Interrupted?** Run it again with the same `MODE`: every step that finished with the same command, code and inputs is
skipped, and the tuning and the training keep every learner that finished. The notebook's Interrupt button stops a
step with all its worker processes; closing VS Code does the same. Keep a laptop on mains power with the lid open.

## What is compared

| | With the shield | Without the shield |
|---|---|---|
| HMARL (ours): a learned manager picks a maneuver per arm (approach, yield, circumvent, hold) every 8 steps over a pretrained TD3 + HER reaching skill | yes | yes |
| PPO: one agent, the joint action of all arms | yes | yes |
| IPPO: independent learners, a decentralized value | yes | yes |
| MAPPO: a shared actor, a centralized value | yes | yes |
| Approach only (the shield alone), scripted right-of-way teacher, sequential planning, potential field | yes | approach only and potential field |

Fairness: the same observations, reward and safety cost; the same budget in environment steps for every learner
(250,000, extended while still improving up to 1,000,000; the hierarchy's pretraining counted); three tuned learning
rates for every learner, chosen on validation scenarios; ten training seeds; 200 paired held-out scenarios per seed.

Primary tests (Holm over 9): HMARL against PPO, IPPO and MAPPO in learning speed with the shield, and in safe success
and safety events without it. Statistics: two-level bootstrap over seeds and paired episodes.

## The simulator

The arms are SurRoL's dVRK models (Xu et al. 2021; [dvrk_models/](dvrk_models/), MIT licence,
[LICENSE_SurRoL.txt](dvrk_models/LICENSE_SurRoL.txt)). Their kinematics (remote centre of motion, joint limits,
instrument length) drive the environment, and the self-test checks them against the URDF files in MuJoCo to 1e-6 cm.
MuJoCo also replays every evaluation episode with the full link meshes and counts contacts inside the body, between the
arms outside it, and with the forbidden zones, independently of the shield's own geometry.

Why not SurRoL's own simulator, SonoGym or Isaac Lab on this machine: SurRoL runs on PyBullet, which has no Windows
package for Python 3.12 and would need a C++ compiler; SonoGym and Isaac Lab need Isaac Sim, whose minimum is an RTX
GPU with 8 GB (this laptop's RTX 3060 has 6 GB). MuJoCo installs as a package and runs on the CPU.

## Files

| File | What it holds |
|---|---|
| [dvrk.py](dvrk.py) | dVRK kinematics (PSM, ECM), the reachable-set projection, the MuJoCo scene (contacts, rendering) |
| [dvrk_env.py](dvrk_env.py) | the surgical scene: ports, certified scenarios, forbidden zones, reward, safety events, maneuvers, controllers without learning |
| [learners.py](learners.py) | HMARL (low level and manager), PPO, IPPO, MAPPO; budgets and training to convergence |
| [experiment.py](experiment.py) | audit, tuning, training, paired evaluation, under- and overfitting checks, pooled tests, figures |
| [core.py](core.py) | geometry, the shield, replay, statistics (bootstrap tests, Holm, Wilson), the training rule |
| [study.py](study.py), [run_all.py](run_all.py), [lab.py](lab.py) | the pipeline: steps, resume, stop, machine profile |
| [fitcheck.py](fitcheck.py) | the under- and overfitting checks pooled over the seeds |
| [selftest.py](selftest.py) | checks that need no trained model (kinematics against the URDFs, the shield's guarantee, scenario streams, statistics, pipeline, learners) |
| [extend.py](extend.py) | sensitivity analysis: every learner held to a cap of 2,000,000 steps (exploratory), in `experiment_cap2m/` |
| [ablations.py](ablations.py) | exploratory additions of 2026-11-23: a flat off-policy baseline (MATD3), the reaching skill trained without the shield, the scripted teacher without the shield and a random manager; outputs in `experiment_ablation/` |
| [make_notebook.py](make_notebook.py) | writes the notebook |
| [PREREGISTRATION.md](PREREGISTRATION.md) | the design, hypotheses, analysis, audit and pilots, fixed before learning |

The manuscript has its own folder beside this project, `C:\pythontest\shielded_hmarl_paper`. Its `paper_numbers.py`
reads `experiment/` and `experiment_cap2m/` from here (and `experiment_ablation/` once `ablations.py` has run), so
every number in the paper comes from these runs.

## Outputs (in `experiment/`)

`runs/audit/` the difficulty audit; `runs/tuning/` the tuning; `runs/arms3/seed*/` (and `arms4`) models, training
curves, held-out episodes, tables and diagnostics; `runs/arms*/pooled/` the pooled methods table (`methods.csv`), the
tests (`tests.csv`, `results.json`) and the learning measures (`learning.csv`); `results/fit_checks.*`; `figures/`
(learning curves, training safety events, results, effects, rendered scenes; .png and .pdf); `logs/`.

`experiment_cap2m/` holds the same records, tests and figures for the sensitivity analysis with the higher cap
(`results/repeat_check.csv`: every extended learner repeated its first 1,000,000 steps exactly).

The earlier kinematic studies of this project (Studies 1 and 2, the eye-hand and SonoGym tiers, the Isaac Lab code and
the paper drafts) were moved out of this folder to `C:\pythontest\shielded_hmarl_archive_2026-11-11`.

## License

The code is released under the MIT license ([LICENSE](LICENSE)). The SurRoL arm models in `dvrk_models/` keep their
own MIT license ([LICENSE_SurRoL.txt](dvrk_models/LICENSE_SurRoL.txt)).

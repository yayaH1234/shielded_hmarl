# Pre-registration: hierarchical multi-agent learning for a team of da Vinci arms

Registered on 2026-11-11, before any learning run of this experiment. The code that implements every item below is in
this folder (`experiment.py`, `learners.py`, `dvrk_env.py`, `dvrk.py`, `core.py`); `selftest.py` checks it. Any change
after registration is added at the end as a dated amendment with its reason; nothing above it is edited.

## 1. Question

A team of patient-side manipulators (PSMs) of the da Vinci Research Kit (dVRK) shares a small cavity with the passive
endoscope arm (ECM) and with forbidden zones (critical structures). Each PSM must bring its instrument tip to its
target and hold it there without a safety event. We ask whether a **hierarchical** multi-agent learner (HMARL) learns
this task better than **single-agent** reinforcement learning (PPO on the joint action of the team), **simple
multi-agent** learning (independent PPO, IPPO) and **cooperative multi-agent** learning with a centralized critic
(MAPPO), with and without a **safety shield**, and whether any learner does better than controllers that need no
learning.

The comparison is meant to be decided by the data, whichever way it goes. HMARL brings prior structure that the flat
learners do not have (four hand-designed maneuvers per arm and a pretrained reaching skill); this is the method under
test, and it is reported as such.

## 2. Simulator and scene

* **Arms.** SurRoL's dVRK models (Xu et al. 2021; `dvrk_models/`, MIT licence): PSM with a Large Needle Driver and
  ECM, their remote centres of motion (RCM), joint limits (PSM yaw +-91 deg, pitch +-53 deg, insertion 0-24 cm) and
  instrument geometry. The environment moves each instrument tip by at most s = 0.4 cm per step (10 Hz) and projects
  every command onto the arm's reachable set (joint limits and the cavity); the instrument is the segment from its RCM
  to its tip (8-mm shafts, wrist straight). `selftest.py` checks this kinematics against the URDF files in MuJoCo
  (tips and RCMs agree to 1e-6 cm).
* **Independent contact check.** Every evaluation episode is mirrored in MuJoCo with the full link meshes of the arms
  (convex hulls; SurRoL's PSM gives collision geometry only to the last 2 cm of the instrument, so every link's mesh is
  used): contacts between different arms inside the body (below the ports), between the arms outside it
  (parallelograms, carriages), and of any link with a forbidden zone.
* **Scene.** A 14 x 14 x 10 cm cavity; ports (RCMs) on a ring of radius 6 cm, 2 cm above it, spread evenly: the ECM at
  90 deg and the PSMs on the rest (main experiment: 3 PSMs, ports 8.5 cm apart; scaling experiment: 4 PSMs, 7.1 cm
  apart). Starts beneath each arm's own port; targets uniform over the central 8 x 8 cm, 1.5 to 4.5 cm above the floor;
  the endoscope's tip near (0, 2.75, 7.25) cm; 1 to 3 forbidden zones (balls of radius 1 cm) placed beside a goal
  shaft so that the straight sweep to it passes through them, half of them moving with breathing (+-0.4 cm, 4 s
  period). Start and goal configurations are drawn uniformly over those that pass the shaft-level certificate (every
  start-start, goal-goal, start-goal and goal-start shaft pair, the endoscope's included, at least d_feas = 2.2 cm
  apart; rejection sampling), and the zones are then drawn for them (up to 50 times) until every start and goal shaft
  clears every zone's motion envelope by its margin.
* **Task and outcomes per episode.** Horizon T = 200 steps. An arm within 0.5 cm of its target parks there and stays
  as an obstacle. **Safety event**: a pair of shafts with centre lines closer than d_coll = 1.2 cm (a surface gap
  below 4 mm; SurRoL's shaft mesh is 11.4 mm across), or a shaft inside a forbidden zone, counted per step.
  **Safe success**: every PSM parked within T steps and no safety event in the episode.
* **Shield.** The decentralized shaft-level filter of `core.py` (barrier rows, then a verified one-step backup),
  d_hard = 1.45 cm, d_margin = 1.8 cm, zones' hard floor 0.25 cm, margin 0.5 cm. From a certified start it keeps every
  shaft pair at or above d_hard and every shaft at or above the zones' hard floor for any policy; `selftest.py` checks
  that it is the paper's algorithm exactly and checks the guarantee under random, approach and adversarial policies.

## 3. Methods

Learned, each trained and evaluated **with** and **without** the shield (8 learners per seed):

| Learner | Structure |
|---|---|
| HMARL (ours) | every K = 8 steps a shared option actor picks one of four maneuvers per arm (approach, yield, circumvent, hold), centralized twin critics on the joint observation and joint option, Gumbel-Softmax actor updates, semi-Markov targets, near-miss prioritized replay; a shared TD3 + HER reaching skill, pretrained for 15,000 steps on solo reaching and frozen |
| PPO | one policy on the joint observation that outputs the joint action of all PSMs, a joint value |
| IPPO | an actor shared across arms on each arm's own observation, a decentralized value V(o_i) |
| MAPPO | the shared actor of IPPO, a centralized value on the joint observation |

Without learning (6): approach only + shield (every arm approaches its target: the options without a manager, i.e.
what the shield alone achieves), scripted teacher + shield (a hand-designed right-of-way manager over the same
options), sequential prioritized planning + shield, potential field with and without the shield, approach only without
the shield.

## 4. Fairness rules

* The same per-arm observation (own state, every other shaft including the endoscope's, time, arm identity, the
  nearest zone), the same reward (progress, a reach bonus, time pressure, a soft proximity term) and the same safety
  cost with dual ascent on its Lagrange multiplier, for every learner.
* The same budget in **environment steps**: a base budget of 250,000 steps; a learner still improving at the end of
  its budget (training success, safety events or return; `core.training_check`) or without a success in the last
  fifth of its training trains on, 125,000 steps at a time, up to a cap of 1,000,000 steps. The hierarchy's low-level
  pretraining steps count toward its budget.
* The same tuning: three learning rates per learner, its family's usual default first (HMARL manager 1e-3, 3e-4,
  1e-4; PPO family 3e-4, 1e-3, 1e-4), each trained for the base budget on tuning seeds 91 and 92 and run greedily on
  their 100 validation scenarios each. Rule: the highest validation safe success; within 1 point of it, the fewest
  mean steps of successful episodes; then the earlier candidate. Every learner, shielded and unshielded, is tuned
  separately.
* No demonstrations for any learner.

## 5. Seeds and scenarios

Main experiment: 3 PSMs, training seeds 45 to 54 (ten). Scaling experiment: 4 PSMs, seeds 45 to 49 (five), with the
settings tuned on the main scene. Each learner trains on its own stream of training scenarios (a block of 100,000 per
learner and seed); evaluation on 200 held-out scenarios per seed (1000 x seed + e), the same for every method (paired);
validation scenarios are those of the tuning seeds; audit scenarios 3,000,000 + e. `selftest.py` checks that no two of
these meet.

## 6. Outcomes

* **Safe success** on held-out scenarios (per episode, 0/1).
* **Safety events per held-out episode.**
* **Learning speed**: area under the learning curve over the base budget, the mean of the training success over the
  last 100 episodes, sampled on 101 points from 0 to 250,000 environment steps (0 before the first episode), in
  points; per seed and learner.
* **Safety events during training**, per 1,000 training steps.
* **Steps to complete** on episodes both compared methods complete; **shield interventions** (share of moving
  arm-steps whose command the shield changed).
* **MuJoCo link-level contacts** (inside, outside, zone) per episode.
* Environment steps until the training success over 100 episodes first reaches 80%.

## 7. Analysis

Held-out outcomes: a two-level bootstrap of the paired difference (seeds resampled with replacement, then the paired
episodes within each drawn seed). Per-seed learning measures (learning speed, training events): each learner's seeds
resampled with replacement (learners are not paired: each has its own training scenarios). 10,000 resamples, random
seed 12345; 95% percentile intervals; two-sided p-values (twice the smaller share of resampled differences on either
side of zero).

**Family P (primary; Holm over its 9 tests)**, HMARL against each of PPO, IPPO and MAPPO:

| | Outcome | Condition | HMARL is better when |
|---|---|---|---|
| H1 | learning speed | with the shield | higher |
| H2 | safe success on held-out scenarios | without the shield | higher |
| H3 | safety events per held-out episode | without the shield | lower |

A test **supports** its hypothesis when the Holm-adjusted p < 0.05 and the estimate is in the stated direction,
**contradicts** it when Holm p < 0.05 in the other direction, and leaves it **undecided** otherwise.

**Family S (secondary; Holm over its 16 tests):** safe success with the shield, HMARL + shield against each flat
learner + shield, also read as non-inferiority with a margin of 2 points (the lower interval bound above -2); learning
speed without the shield; safety events during training without the shield; HMARL + shield against approach only +
shield and against the scripted teacher + shield, in safe success and in steps to complete; shield interventions
against each flat learner + shield.

**Safety check (descriptive):** zero safety events in every shielded training run and every shielded evaluation
episode, as the shield's guarantee predicts; MuJoCo contacts of the shielded methods reported beside it.

**Exploratory:** the 4-PSM experiment (the same tests, five seeds), steps to 80%, the MuJoCo contacts of every method,
per-seed variation, and the under- and overfitting checks (`experiment.py diagnose` per seed, `fitcheck.py` pooled).

## 8. Difficulty audit

Run before any learner (`experiment.py audit`): the controllers without learning on 200 audit scenarios of both scenes,
with the learned low level of seed 90 that the evaluation's hierarchical controllers use. Criteria: **C1** room for
coordination (approach only + shield completes at most 90% of the episodes, or needs at least 15% more steps than the
scripted teacher on the episodes both complete); **C2** the task is solvable (scripted teacher + shield at least 90%);
**C3** no safety event in any shielded episode; **C4** certified sampling below 20 ms per scenario. The audit reports;
it changes nothing in the design.

Results: see the addendum below.

## 9. Pilots before registration (disclosed)

No evaluation, validation or audit scenario was used in any pilot.

* **Scene design** (controllers without learning, proportional low level, 60 to 100 scenarios 3,000,000 + e): the
  first thresholds (d_coll 1.5 cm, d_feas 2.75 cm, taken from the earlier kinematic study's 20-cm cavity) admitted no
  certified 4-PSM scenario at all and no crossing layout; the thresholds were scaled to 8-mm instruments in a small
  cavity (d_coll 1.2, d_hard 1.45, d_margin 1.8, d_feas 2.2 cm; step 0.4 cm). Clustered ('site') and crossing
  ('cross') target layouts were tried and are kept in the code but not used. With the uniform layout, approach only +
  shield completed 95 to 97% of the pilot scenarios: the shield alone leaves little room for coordination in success,
  which the audit checks again with the learned low level.
* **Implementation check of the PPO family** (training scenarios of seed 7 only, one base budget, no extension): with
  the shield, PPO, IPPO and MAPPO reached 100% training success by 150,000 to 200,000 steps; without it they reached
  0 to 13% in 250,000 steps with 5,500 to 6,900 safety events. This check showed that the baselines learn when
  learning is safe, and that safe success with the shield would sit near the ceiling for every learner; learning speed
  with the shield was therefore made the primary outcome of that condition (H1), and safe success with the shield a
  secondary one (with non-inferiority).

## 10. Deviations

A learner that fails to train is retrained with the same settings (the pipeline keeps every learner that finished). A
learner that reaches the cap still improving, or without a success, is reported as such. Any other deviation is added
below as a dated amendment, with its reason, before the results it affects are looked at.

## Addendum: audit results

Written on 2026-11-11 after the audit run (`experiment/runs/audit/`), before any learning run.

**3 PSMs and the ECM** (200 audit scenarios; low level of seed 90: reaches 99% of held-out solo goals, the
proportional controller 99%; sampling 8.2 ms and 9 candidate draws per certified scenario):

| Controller | Safe success (95% Wilson) | Safety events per episode | Timeouts | Steps (successful) | MuJoCo contacts (% of episodes) |
|---|---|---|---|---|---|
| Approach only + shield | 99.5% [97.2, 99.9] | 0.00 | 0.5% | 23.2 | 0.5 |
| Scripted teacher + shield | 99.5% [97.2, 99.9] | 0.00 | 0.5% | 25.0 | 0.0 |
| Sequential PF + shield | 26.0% [20.4, 32.5] | 0.00 | 74.0% | 55.9 | 1.5 |
| Potential field + shield | 26.0% [20.4, 32.5] | 0.00 | 74.0% | 30.2 | 1.5 |
| Approach only | 37.5% [31.1, 44.4] | 4.91 | 0.0% | 16.7 | 73.5 |
| Potential field | 26.0% [20.4, 32.5] | 0.00 | 74.0% | 30.2 | 1.5 |

Criteria: C1 FAIL (approach only + shield 99.5%; on the 198 episodes both complete it needs 0.93 times the steps of
the scripted teacher), C2 PASS, C3 PASS, C4 PASS.

**4 PSMs and the ECM** (200 audit scenarios; low level of seed 90: reaches 92% of held-out solo goals, the
proportional controller 92%; sampling 4.2 ms and 129 candidate draws per certified scenario):

| Controller | Safe success (95% Wilson) | Safety events per episode | Timeouts | Steps (successful) | MuJoCo contacts (% of episodes) |
|---|---|---|---|---|---|
| Approach only + shield | 98.5% [95.7, 99.5] | 0.00 | 1.5% | 22.0 | 3.5 |
| Scripted teacher + shield | 99.0% [96.4, 99.7] | 0.00 | 1.0% | 28.0 | 3.0 |
| Sequential PF + shield | 23.0% [17.7, 29.3] | 0.00 | 77.0% | 68.5 | 7.0 |
| Potential field + shield | 23.0% [17.7, 29.3] | 0.00 | 77.0% | 30.6 | 8.0 |
| Approach only | 40.0% [33.5, 46.9] | 4.43 | 0.0% | 17.1 | 74.0 |
| Potential field | 23.0% [17.7, 29.3] | 0.00 | 77.0% | 30.5 | 8.0 |

Criteria: C1 FAIL (approach only + shield 98.5%; on the 195 episodes both complete it needs 0.79 times the steps of
the scripted teacher), C2 PASS, C3 PASS, C4 PASS.

**What the audit means for the tests (no test is changed).** In both scenes the shield alone, with every arm going
straight to its target, completes almost every episode and is faster than the hand-designed coordinator: there is no
room for learned coordination to complete more episodes or finish sooner under the shield. The comparisons of HMARL +
shield with approach only + shield in family S can therefore show at most non-inferiority. The primary family P is
unaffected: it compares learners with each other (learning speed with the shield; success and safety events without
it). The MuJoCo check found link contacts outside the body (parallelograms, carriages) in a few shielded episodes, which
a shield on the instrument shafts does not model; they are reported as an exploratory outcome.

## Note of 2026-11-12: a plotting error, fixed without rerunning anything

After every learning run, evaluation, check and pooled test had finished, the pipeline stopped while drawing the 4-PSM
results figure: the 95% Wilson interval of a method with 0% success had a lower bound of 2e-17 instead of 0 (floating
point rounding), and matplotlib refuses a negative error bar. The figure code (`experiment.py`, function `cmd_figures`
only, checked on the code's syntax tree) now clamps error bars at zero. Because no training, evaluation or test code
changed, the step records were given the new hash of `experiment.py` (a copy of the old records was kept) and the
finished steps were reused; the self-test passed again before the figures and the pooled checks were completed. No
number of any result changed.

## Note of 2026-11-12: a sensitivity analysis with a higher cap (exploratory, declared before it was run)

In the main run, 19 learners (all PPO, IPPO or MAPPO trained without the shield) reached the cap of 1,000,000 steps;
15 of them were still improving there (the pooled checks flag IPPO and MAPPO with 4 PSMs as underfitted). As a
sensitivity analysis, not part of the pre-registered tests, every learner is held to the same training-to-convergence
rule with a cap of 2,000,000 steps (`extend.py`, outputs in `experiment_cap2m/`). Because every learner is a function of
its seed, only the 15 learners that the rule extends at 1,000,000 steps change; they are retrained from their seed,
repeat their first 1,000,000 steps exactly (checked on their training curves) and train on. They are evaluated on the
same held-out scenarios, and the checks, the tests and the figures are recomputed with the same code. The
pre-registered results in `experiment/` are not changed; both are reported.

## Note of 2026-11-23: three exploratory additions (declared before they were run)

A review of the manuscript raised three questions that the pre-registered design cannot answer. Three additions answer
them; they are exploratory, not part of the pre-registered tests, and use the main experiment's scene (3 PSMs), its
ten training seeds (45 to 54) and its 200 held-out scenarios per seed, with the MuJoCo check (`ablations.py`, outputs in
`experiment_ablation/`). The pre-registered results in `experiment/` and `experiment_cap2m/` are only read.

* **A. Off-policy flat baseline.** HMARL learns off-policy; PPO, IPPO and MAPPO learn on-policy, so part of HMARL's
  sample efficiency may come from off-policy learning rather than from the hierarchy. MATD3 (Ackermann et al. 2019) is
  added, with and without the shield: an actor shared by the arms on each arm's own observation (tip displacement in
  the unit ball) and centralized twin critics on the joint observation and the joint action; clipped double
  Q-learning, target smoothing (noise 0.2, clipped at 0.5), actor and target updates every second critic update
  (tau 0.005), uniform replay of 200,000 joint transitions, random actions for the first 5,000 steps, then Gaussian
  exploration noise 0.1, one critic update per environment step, batch 128, gamma 0.98, networks 128 x 128. It uses
  the same reward, safety cost and Lagrange multiplier as every learner, the same budget rule (base 250,000 steps,
  training to convergence up to 1,000,000) and the same tuning rule: learning rates 1e-3, 3e-4, 1e-4 (the off-policy
  family's candidates, as for HMARL's manager), each trained for the base budget on tuning seeds 91 and 92 and run
  greedily on their 100 validation scenarios each. Its training scenarios come from two new streams (100,000,000 and
  110,000,000), which meet no other scenario.
* **B. Reaching skill trained without the shield.** HMARL without the shield used a reaching skill trained under the
  shield. The skill is trained again without the shield, with the same seed, the same scenarios (stream `ll`) and the
  same updates; its safety events are counted. HMARL without the shield is then retrained on this skill with the same
  scenarios (stream `hmarl_ns`) and the same learning rate (1e-3). Its training events include those of the skill.
* **C. Controllers without training.** The scripted teacher without the shield, and a random manager that picks one of
  the four maneuvers uniformly at random for each arm every K steps (its own generator per scenario), with and without
  the shield. Both use the reaching skill of the seed's main run.

**Exploratory family E (Holm over its 14 tests; the same bootstraps, 10,000 resamples, seed 12345).** MATD3 against
HMARL: learning speed with and without the shield; safe success with the shield (also read as non-inferiority with a
margin of 2 points); safe success, safety events per episode and safety events per 1,000 training steps without the
shield. HMARL against HMARL on the skill trained without the shield: safe success, safety events per episode, learning
speed and safety events per 1,000 training steps, all without the shield. HMARL against the scripted teacher without
the shield: safe success and safety events per episode. HMARL against the random manager: safe success with and
without the shield. The same verdict rule as for families P and S.

A smoke test of `ablations.py` ran on 2026-11-23 with tiny budgets (8,000 steps, one seed) on scenarios 9,000,000 + e,
outside every training, validation, evaluation and audit stream; its numbers are not results and were not used.
Further smoke tests on 2026-11-24, on the same scenarios, checked the launcher (`run_ablations.cmd`) and the run log.
Only the logging, the comments and the launcher changed; the method above did not.

## Note of 2026-11-29: how this plan was recorded

This file was written and dated in the project folder; it was not deposited in a public registry. The git repository
was created on 2026-11-23, after the main runs and the sensitivity analysis, and its first commit holds this file up to
the notes of 2026-11-12. The note of 2026-11-23 was first committed on 2026-11-29, after the exploratory additions had
run, and the repository was made public on that day. The dates in this file therefore cannot be checked independently,
and the paper calls the analysis pre-specified rather than pre-registered. Nothing above this note was changed.

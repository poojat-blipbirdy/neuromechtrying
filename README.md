# MuJoCo neuromechanics: implementation and training status

## Current hexapod walking baseline

The `cpg-rbfn` hexapod uses an outward-bending knee model
(`morf-like-hexapod-outward-knee-v2`) and alternating tripods: legs 0/2/4
and 1/3/5. Its CPG drives a two-output, 20-kernel RBFN for foot stride and
lift; inverse kinematics maps that trajectory to joint targets. The RBFN's
40 initial weights fit a low-clearance walking trajectory and may be trained.
Foot contact can increase swing clearance after an unexpected collision;
terrain ahead of the foot can increase clearance for an upcoming rise. A
median of the terrain heights below the six nominal footholds provides a
terrain reference, so an isolated high tile below the body does not force
the other legs to overextend.
The controller uses direct simulator terrain heights and the robot pose to
locate them; it does not use vision, joint/body-state feedback, or the
legacy shared sensory/postural feedback. Other observation channels are
zero in this controller's recorded observation vector. Physics and contact
measurements are still recorded for evaluation.

Foot and terrain geometry already have sliding friction coefficient 1.0.
The hexapod uses a MuJoCo friction-to-normal impedance ratio of 3 to reduce
numerical tangential compliance without increasing that coefficient or
stiffening normal impacts. These contact settings are not calibrated to a
specific robot or surface.

The robot starts on the flat approach so its legs do not initially intersect
the first terrain tile. On `randomized` terrain seeds 0–9, 12-second
rollouts advanced 0.75–0.81 m without a measured fall, with alternating-tripod
coordination above 0.8 and no measured non-foot ground contact. Each foot
made at least 11 measured forward swings; two runs also had one nonforward
swing each. Flat-ground peak foot clearance was about 2.3 cm.
Measured tangential contact slip was at most about 8 mm per completed swing in
those runs, and about 3 mm on flat ground, so slip is reduced, not eliminated.
This limited check does not establish general terrain robustness or biological fidelity.
The baseline is slower than the existing 0.4 leg-lengths/s progress criterion,
so `locomotion_constraints_satisfied` remains false even on those runs.

Run from `final_locomotor/`:

```bash
../.venv/bin/python -m neuromechanics.run --morphology hexapod \
  --controller cpg-rbfn --terrain randomized --seed 0 --duration 6 \
  --output results/hexapod-walking
```

Train with `python -m neuromechanics.train --morphology hexapod --controller
cpg-rbfn` and load the resulting checkpoint with `run --checkpoint`.
The hexapod baseline does not accept `--policy`; the old reference-policy
weights and old hexapod checkpoints are incompatible with this geometry and
readout; checkpoints from the previous hexapod walking controller are also
rejected because its foot mapping changed. Seeded morphology variants are
not supported by this controller.
The legacy `--diagonal-vision` option still selects its training objective,
but does not enable vision for this hexapod controller.

Hexapod metrics report forward and nonforward swings, their minimum forward
displacement, and tangential contact slip. A measured swing requires at least
0.1 s without ground contact and 0.02 leg lengths of clearance; 50 ms contact
bins filter short contact chatter. Slip integrates the tangential velocity at
loaded foot-ground contact points and is reported as total distance and total
distance divided by completed swings. The per-swing figure includes partial
stances at the start and end of the rollout. NPZ traces include foot positions,
loaded contacts and contact-point slip speeds; these are evaluation telemetry,
not additional feedback to the controller.

## Hexapod CTRNN + CPG

For `--morphology hexapod --controller ctrnn-cpg`, the runner, trainer,
evaluator, and animator use a hexapod-specific hybrid controller. The
reference-60Hz CPG schedules alternating tripods: `(0, 2, 4)` (front-left,
rear-left, middle-right) and `(1, 3, 5)` (middle-left, front-right,
rear-right), with 180-degree phase separation and a 50% stance phase. The
terrain-aware inverse-kinematics path supplies nominal joint
targets. During stance, measured foot positions become fixed world-space
anchors; the CTRNN residual is smoothly gated off in stance and shared within
each tripod during swing. Its six-unit network receives normalized joint,
trunk, contact, support-load, and terrain signals. The 46 CTRNN parameters
are trainable; sensory weights and nominal foot trajectory are fixed. Checkpoints
from the previous diagonal-pair hybrid are rejected because their gait changed.

On one 6-second randomized-terrain seed-0 rollout, the untrained hybrid
advanced 0.450 m, stayed upright with no non-foot ground contact, and achieved
0.808 tripod-coordination fraction. Maximum integrated contact slip was about
9.6 mm per swing. World-space anchoring reduces commanded stance drift, but
the simulator still shows residual physical slip; this one seed does not
establish slip-free or robust locomotion.

Run or train it with:

```bash
../.venv/bin/python -m neuromechanics.run --morphology hexapod \
  --controller ctrnn-cpg --terrain randomized --seed 0 --duration 6 \
  --output results/hexapod-ctrnn-cpg
../.venv/bin/python -m neuromechanics.train --morphology hexapod \
  --controller ctrnn-cpg --iterations 8 --population 4 \
  --output-dir neuromechanics/results/hexapod-ctrnn-cpg
```

This is a biologically motivated engineering hybrid, not a biologically
accurate animal model: it retains MuJoCo position servos, uses simulator
terrain geometry, and has no calibrated neural, muscle, tendon, or sensory
physiology. Training/evaluation results must be measured for this controller
version; historical generic `ctrnn-cpg` hexapod checkpoints are rejected.

## Hexapod CTRNN only

For `--morphology hexapod --controller ctrnn`, a six-state autonomous,
sensory CTRNN drives the foot trajectory directly; there is no separate CPG,
phase clock, or RBFN. Its initial recurrent network contains two
three-neuron inhibitory rings. Differences between their activities drive
fore-aft motion and lift, with opposite signs for tripods `(0, 2, 4)` and
`(1, 3, 5)`. The existing terrain/contact-aware inverse kinematics maps these
signals to joint targets. The network's 43 recurrent, readout, and time
constant parameters are trainable; sensory weights are fixed. Rhythmic
activity is generated by the recurrent network itself and is not guaranteed
after parameter changes. Generic historical hexapod CTRNN checkpoints are
incompatible and rejected.

In 6-second flat and randomized seed 0, 1, 4, and 7 rollouts, the untrained
controller advanced 0.406–0.412 m without a measured fall or non-foot ground
contact. Tripod coordination was 0.867–0.967; maximum integrated loaded-contact
slip was about 3.1 mm per swing on flat ground and 7.2 mm across those rough
seeds. The stance trajectory is not anchored: in these trials, the existing
anchor implementation increased slip and non-foot contact. Physical slip
therefore remains, and these trials do not establish general robustness or
biological accuracy.

```bash
../.venv/bin/python -m neuromechanics.run --morphology hexapod \
  --controller ctrnn --terrain randomized --seed 0 --duration 6 \
  --output results/hexapod-ctrnn
../.venv/bin/python -m neuromechanics.train --morphology hexapod \
  --controller ctrnn --iterations 8 --population 4 \
  --output-dir neuromechanics/results/hexapod-ctrnn
```

## Experimental quadruped walking

The opt-in quadruped CPG-RBFN uses alternating diagonal pairs, a longer
stance phase, a wider foot placement, and direct terrain height and foot
contact feedback. The feet lift before moving forward; terrain heights are
queried at the wider foot positions using the body pose. It uses no vision or
body-velocity feedback. The front knees bend forward, away from the torso.
The separate `custom-quadruped-type-b-walking-v2` model starts on the flat approach and uses
position actuator gains 36 and 1.5, a 12 N m force limit, and a friction
impedance ratio of 3; these settings are not calibrated to a physical robot.
The existing quadruped model and its other controllers remain unchanged.

On `randomized` terrain seeds 0–9, 24-second runs stayed upright without
measured non-foot ground contact and advanced 1.9–2.3 m. Every foot made at
least 24 forward swings, but some runs also had nonforward swings. Tangential
slip reached about 10 mm per completed swing on these terrains, compared with
about 3.5 mm on flat ground. Slip is reduced but not eliminated; these
measurements do not establish reliability on all terrains.

Run from `final_locomotor/`:

```bash
../.venv/bin/python -m neuromechanics.run --morphology quadruped \
  --controller cpg-rbfn --experimental-quadruped-walking \
  --terrain randomized --seed 0 --duration 8 --output results/quadruped-walking
```

The experimental flag is available in `run`, `train`, and `evaluate` for a
specific quadruped walking controller. It rejects legacy policies, seeded
morphology variants, and incompatible checkpoints, including those for the
earlier quadruped walking model.

### Quadruped CTRNN + CPG

The same flag with `ctrnn-cpg` selects a sensory CTRNN hybrid on the walking
quadruped. Front-left/rear-right and front-right/rear-left are the alternating
diagonal groups. Each pair shares its swing-gated neural residual, while the
CPG/RBFN supplies the nominal trajectory. During stance a measured-foot anchor
provides a partial fore-aft correction; the nominal stance trajectory remains
necessary to drive the body forward. The generic quadruped postural reflex is
disabled for this hybrid; it was not used by the contact-only walking baseline.
The hybrid uses full contact-terrain sensory feedback and 46 trainable CTRNN
parameters. Its controller version rejects incompatible generic checkpoints.

In 8-second tests on flat terrain and randomized seeds 0, 1, 4 and 7, it
advanced 0.699–0.739 m without a measured fall or non-foot ground contact.
The measured contact coordination fraction was 0.525–0.556. The existing
0.60 gait gate is not met: the 70% stance duty cycle intentionally includes
periods when both pairs are in contact. Maximum integrated loaded-contact
slip was 4.5 mm per swing on flat ground and 8.4 mm across those randomized
seeds. This reduces sliding but does not eliminate it; these few trials do not
establish robust or biologically accurate locomotion.

```bash
../.venv/bin/python -m neuromechanics.run --morphology quadruped \
  --controller ctrnn-cpg --experimental-quadruped-walking \
  --terrain randomized --seed 0 --duration 8 --output results/quadruped-ctrnn-cpg
../.venv/bin/python -m neuromechanics.train --morphology quadruped \
  --controller ctrnn-cpg --experimental-quadruped-walking \
  --iterations 8 --population 4 --output-dir neuromechanics/results/quadruped-ctrnn-cpg
../.venv/bin/python -m neuromechanics.evaluate --morphology quadruped \
  --controller ctrnn-cpg --experimental-quadruped-walking \
  --training-dir neuromechanics/results/quadruped-ctrnn-cpg \
  --terrain randomized --seed 0 --output results/quadruped-ctrnn-cpg-evaluation.json
```

### Quadruped CTRNN only

The same flag with `ctrnn` selects a six-state autonomous sensory CTRNN on
the walking quadruped. There is no separate CPG, oscillator state, or RBFN.
A nonlinear foot readout uses the current recurrent activity to schedule
opposite diagonal pairs; the readout's angular coordinate is calculated from
neural activity rather than advanced by a clock. It shapes a 70% stance
interval and swing clearance before the terrain-aware inverse kinematics.
Stance feet are not anchored, and the generic postural reflex is disabled.
The recurrent weights, readout parameters, and time constant are trainable
(43 parameters); changing them does not guarantee rhythmic activity. Old
generic CTRNN checkpoints are incompatible and rejected.

On flat terrain and randomized seeds 0, 1, 4 and 7, 8-second untrained
rollouts advanced 0.581–0.600 m without a measured fall or non-foot ground
contact. Contact coordination was 0.512–0.544, below the existing 0.60
gait gate; the 70% stance schedule includes periods of four-foot support.
Maximum integrated loaded-contact slip was about 5.3 mm per swing on flat
ground and 10.7 mm across the randomized seeds. This is not slip-free
walking or evidence of general robustness or biological accuracy.

```bash
../.venv/bin/python -m neuromechanics.run --morphology quadruped \
  --controller ctrnn --experimental-quadruped-walking \
  --terrain randomized --seed 0 --duration 8 --output results/quadruped-ctrnn
../.venv/bin/python -m neuromechanics.train --morphology quadruped \
  --controller ctrnn --experimental-quadruped-walking \
  --iterations 8 --population 4 --output-dir neuromechanics/results/quadruped-ctrnn
../.venv/bin/python -m neuromechanics.evaluate --morphology quadruped \
  --controller ctrnn --experimental-quadruped-walking \
  --training-dir neuromechanics/results/quadruped-ctrnn \
  --terrain randomized --seed 0 --output results/quadruped-ctrnn-evaluation.json
```

The existing multi-model animation and iteration-evaluation tools do not
support this experimental quadruped model.

The remaining sections describe historical comparisons and other morphologies;
their old hexapod checkpoints, examples and results do not describe the new
model. Biped walking has not yet been fixed.

The experiment package wires three controller variants to three custom
MuJoCo MJCF morphologies: a MORF-like hexapod, a four-legged quadruped, and a
two-legged biped. None of these models is loaded from a robot URDF. They are
engineering prototypes, not calibrated animals or validated
morphology-invariant models. No CoppeliaSim runtime is available here.

The hexapod is not the paper's original CoppeliaSim MORF. The quadruped is a
new custom model with its own torso, four 3-DOF legs, mass/inertia, links,
contacts, and actuators; it does not use Solo12 dimensions or assets. The
biped is a generated minimal two-leg model, not the repository's full
humanoid. All dimensions, inertias, joint mappings, and servo gains are
explicit modeling assumptions requiring calibration.

## What is connected

| Component | Hexapod | Custom quadruped | Generated biped |
|---|---|---|---|
| Model | Floating-base MJCF, `nq=25`, `nv=24` | From-scratch MJCF, 4 × 3-DOF legs, `nq=19`, `nv=18` | Two 3-joint legs + floating torso, `nq=13`, `nv=12` |
| Controlled joints | 18 position actuators | 12 position actuators: abduction/hip/knee on each leg | 6 actuators: R/L × HAA/HFE/KFE |
| Sensors | Joint state, body state, per-foot contact/normal force | Same, four legs mapped into canonical slots | Same, two legs mapped into canonical slots |
| Controllers | CPG-RBFN, CTRNN+CPG, CTRNN | CPG-RBFN, CTRNN+CPG, CTRNN | CPG-RBFN, CTRNN+CPG, CTRNN |

All controllers emit canonical `(6, 3)` joint-position targets in radians.
Morphology adapters map those targets to physical joints and map physical
observations into the shared 57-channel sensory vector except for the
contact-and-terrain-only hexapod walker above. The quadruped legs map
to canonical slots `(0, 3, 5, 2)`; the biped legs map to `(0, 1)` so their
explicit-CPG phase inputs are opposite. Unused canonical leg channels are zero.
Each adapter defines actuator names, joint order/limits/signs, reference pose,
foot contacts, characteristic length, and a model version. Checkpoints are
tagged with both morphology and model version; the CLI rejects mismatches.
Quadruped checkpoints use the `custom-quadruped-v1` model tag.

## Seeded morphology and terrain creators

The creator generates variants of the existing 2-, 4-, and 6-legged body
plans. A morphology seed independently varies overall size, density,
actuator strength, and each anterior/posterior **pair's** leg scale. Matching
left and right legs share the same scale; their masses, inertias, joint
limits and actuator parameters remain paired. Body and leg dimensions,
mass and inertia are scaled consistently. These limited procedural variants
are not species models, do not vary every anatomical parameter independently,
and are not demonstrated to walk. Neural organization remains the existing
choice of three controllers. The generated model version includes a hash of
the actual variation so an incompatible checkpoint is rejected.

Terrain creation already existed in `world.py`; the creator exposes it as
standalone MJCF as well as embedding it in generated bodies. `randomized`
generates discrete box tiles and `randomized_steps` generates discrete steps;
their seed and characteristic-length scale are separate from the morphology
seed. Other existing terrain families are also available. Example commands
from `final_locomotor/`:

```bash
../.venv/bin/python -m neuromechanics.generate morphology \
  --morphology quadruped --morphology-seed 42 \
  --terrain randomized --terrain-seed 11 --output results/variant.xml
../.venv/bin/python -m neuromechanics.generate terrain \
  --terrain randomized_steps --seed 23 --characteristic-length-m 0.34 \
  --output results/terrain.xml
../.venv/bin/python -m neuromechanics.run \
  --morphology quadruped --morphology-seed 42 --terrain randomized \
  --seed 11 --controller ctrnn --duration 6 --output results/variant_rollout
```

The generator writes an XML model and a JSON manifest next to it.
`run`, `train`, `evaluate`, and checkpoint-based `animate` accept
`--morphology-seed` to reconstruct the matching body and adapter. Pass the
same seed at each stage and use a separate output directory: checkpoints from
the original body are incompatible. One training run uses one morphology
variant per body plan; it does not yet train across multiple morphology seeds.
The creator does not impose biological calibration.

The position-servo command-to-force law is an engineering choice, not a
biological actuator model. Hexapod settings are `kp=24 N m/rad`, `kv=1.5
N m s/rad`, `±6 N m`; the custom quadruped uses `18`, `0.7`, `±5.5 N m`;
the generated biped uses `18`, `0.8`, `±5 N m`. Actuator settings are not calibrated or
equivalent across robots. Muscle excitation and motor-unit force generation
are not modeled.

## Controllers and what training means

* **`cpg-rbfn` (historical paper-inspired baseline for the other morphologies):** this uses the base/walking policy
  from `CPG-RBFN-framework/data/RL_job_base.json`: a 20-kernel Gaussian RBFN
  driven by an SO(2)-style oscillator, with 60 output weights. It is **not**
  one of the paper's eight behavior-specific modules. In this implementation
  sensory observations are ignored by this controller; only the 60 RBF output
  weights are fine-tuned. The paper repository has separate saved behavior
  policies (for example direction, obstacle, tilt, high/low step, narrow,
  pipe, and wall variants) and behavioral wiring not reproduced here. No
  behavior-module selector or composition is implemented.
* **`ctrnn-cpg`:** on the hexapod, uses the terrain-aware tripod CPG gait above
  and trains a sensory CTRNN as a bounded joint-target residual; on the
  quadruped it also offers the opt-in diagonal walking hybrid described above.
  The default quadruped and biped use the generic six-state continuous-time
  network with explicit phase coupling. In these architectures, recurrent
  weights, readout, time constant, oscillator coupling/frequency, and sensory
  gain are trainable.
* **`ctrnn`:** trains the six-state recurrent weights, readout, and time
  constant of the autonomous CTRNN. The hexapod and the opt-in walking
  quadruped use the specialized foot readouts above; the other morphologies
  retain the generic readout. Oscillation is not guaranteed by the architecture.

Training uses an antithetic elitist evolution strategy (ES), a black-box
parameter-search method. At each iteration it samples eight random parameter
perturbations and evaluates both `theta + noise` and `theta - noise` for each
one, hence "antithetic." It averages the top quarter of candidates with the
current center (elitist selection), then shrinks the perturbation scale. It
does not backpropagate through the simulator. The shared objective returned
after each rollout serves as a scalar fitness signal.

This is not supervised learning and there is no labeled dataset. The CTRNN
weights and time constants are optimized directly from episode outcomes. This
is an RL-like episodic policy search, but not a conventional actor-critic or
Q-learning implementation: there is no value function, temporal-difference
target, replay buffer, or per-step policy-gradient update. Each pair's search
starts from its own initialization. The speed-training pilot uses 64
iterations and 8 antithetic pairs for every controller, evaluating 1 initial
policy plus 64 × 8 × 2 = 1,025 candidates on each training scenario.

## Current discrete-terrain speed-training protocol

The current protocol uses a shared physical forward-speed target of
`0.20 m/s`, scored in non-overlapping 0.5 s windows with a tolerance of
`0.05 m/s`. Overspeed and underspeed are both penalized. This is an
engineering setpoint, **not an empirically validated speed for any animal**.
The custom morphologies are not calibrated models of a ladybug, hornbug,
cat, dog, horse, hyena, human, ostrich, or sandpiper.

To keep training tractable, this pilot used the original short-search budget
(8 ES iterations, 2 s episodes) on `randomized` seeded box-tile terrain only;
the additional `randomized_steps` family was not used in these results.
Terrain is algorithmically discretized, not smoothed: tile width is
`0.5 * characteristic leg length`, height levels are
`0.06 * characteristic leg length`, with adjacent levels differing by at most
one. The three training seeds are 11, 23, and 37. The v5 held-out check uses
the same tile family with disjoint seeds 404, 505, and 606. The seeded
generator is in [world.py](world.py).
The `terrain-generation` folder in this workspace is an OpenCV/Unity tool,
not a ready MuJoCo locomotor terrain generator, so the terrain is generated
directly in MJCF.

All nine morphology/controller pairs were trained independently with the same
ES budget and population:

| Morphology | CPG-RBFN | CTRNN + CPG | CTRNN |
|---|---:|---:|---:|
| Hexapod | 8 iterations | 8 iterations | 8 iterations |
| Custom quadruped | 8 iterations | 8 iterations | 8 iterations |
| Generated biped | 8 iterations | 8 iterations | 8 iterations |

The reduced ES population is 4. Each run therefore evaluates
`3 * (1 + 2 * 4 * 8) = 195` simulator episodes; all nine runs evaluate 1,755
episodes. Each candidate is scored on all three fixed terrain seeds using
0.5 s speed windows, so the objective rewards sustained velocity rather than
only net displacement. Iterations are not supervised-learning epochs. The
same search budget does not remove the initialization advantage of CPG-RBFN's
saved walking policy.

Reproduce the latest equal-budget training and held-out check:

```bash
cd /home/poojat/protloco/final_locomotor
../.venv/bin/python -m neuromechanics.train \
  --morphology all --controller all \
  --iterations 8 --population 4 --duration 2 \
  --training-terrains randomized \
  --training-terrain-seeds 11 23 37 --target-speed-m-s 0.20 \
  --seed 41 --output-dir neuromechanics/results/speed_track_discrete_stability_v5

../.venv/bin/python -m neuromechanics.evaluate \
  --morphology all --controller all --terrain randomized \
  --training-dir neuromechanics/results/speed_track_discrete_stability_v5 \
  --duration 6 --seed 404 \
  --output neuromechanics/results/speed_track_discrete_stability_v5/evaluation_randomized_seed404.json

../.venv/bin/python -m neuromechanics.evaluate \
  --morphology all --controller all --terrain randomized \
  --training-dir neuromechanics/results/speed_track_discrete_stability_v5 \
  --duration 6 --seed 505 \
  --output neuromechanics/results/speed_track_discrete_stability_v5/evaluation_randomized_seed505.json

../.venv/bin/python -m neuromechanics.evaluate \
  --morphology all --controller all --terrain randomized \
  --training-dir neuromechanics/results/speed_track_discrete_stability_v5 \
  --duration 6 --seed 606 \
  --output neuromechanics/results/speed_track_discrete_stability_v5/evaluation_randomized_seed606.json

../.venv/bin/python -m neuromechanics.animate \
  --checkpoint-dir neuromechanics/results/speed_track_discrete_stability_v5 \
  --training-through-testing --training-seed 11 \
  --terrain randomized --seed 404 --duration 6 \
  --output neuromechanics/results/speed_track_discrete_stability_v5/training_through_testing.gif
```

The animation reconstructs the best-so-far policy saved at iterations 0--8
on training seed 11, followed by the final checkpoint on held-out seed 404.
It is a replay, not footage captured during optimization; candidate rollouts
are not shown. Training scores are averages across all three training
scenarios, while displayed speed and fall labels describe the full replayed
episode on the shown seed. Replayed training distance and fall results are
checked against the saved records.

The earlier `quick_v1` results are historical. The operational fall rule
(height below 0.10 m at any sample or roll/pitch outside 60 degrees for over
5% of samples) is not a biological definition. Compare speed traces, falls,
posture, lateral drift, contact and actuator saturation—not distance alone.

## Biped stability correction and equal-budget rerun

The v4 fall-focused rerun showed that posture penalties and a root-height
correction alone did not fix biped falls. Inspection found a model anatomy
error: hip flexion had been placed at the knee, and knee flexion at the ankle.
Model version `generated-biped-v3` puts HAA and HFE at the hip and KFE at the
knee, with foot-ground contact and no shin penetration at initialization.
Older biped checkpoints are rejected for this model version.

Because the reference CPG-RBFN ignores sensory observations, biped and
quadruped controllers now share fixed vestibular-style postural feedback. The
biped adds `1.0 * pitch + 0.1 * body_angular_velocity_y` to both hip-flexion
targets. The
quadruped adds the same pitch term differentially to fore- and hindlimb
hip-flexion targets, and `-1.0 * roll - 0.1 * body_angular_velocity_x` differentially to
left- and right-limb abduction targets. These reflexes are not trained or
biologically calibrated; they are engineering assumptions applied consistently
to all three controllers of each morphology. Hexapod control is unchanged. The
training objective also retains its posture-failure and low-height penalties.

The v5 comparison gives all nine pairs the same budget: 8 ES iterations,
population 4, 2 s episodes, and randomized terrain seeds 11, 23, and 37. The
three unchanged hexapod checkpoints are reused from v4 (their parameters
and training scores are identical); the quadruped and biped controllers are
retrained with the shared reflexes. Outputs and held-out evaluations are
under `results/speed_track_discrete_stability_v5/`. The held-out fall rate—not
the presence of the reflex or successful training rollouts—determines whether
falling has been fixed.

## Diagonal gait, vision and terrain contact experiment

The optional `--diagonal-vision` training mode uses `vision-contact-v1` for legacy controller
types, except for the current hexapod CPG-RBFN described above. For the legacy controllers,
joint position/velocity, body orientation/velocity and
per-foot load/contact observations remain available. It adds a simplified
visual proximity signal: three forward/downward terrain-only ray casts in the
body frame, with a range of 2.5 characteristic leg lengths. This replaces the
old direct terrain-geometry lookup in the existing scalar terrain channel.
It is **not** an eye, image, or calibrated model of animal vision. Contact in
this mode means a foot touching static ground, not another body part.

All three controller types also receive the same fixed post-controller
feedback: during swing, visual proximity adds `0.08 * proximity` to each
canonical knee/third-joint target, and foot load subtracts `0.03 * load`
(load normalized to body weight per leg, capped at 2). The CPG-RBFN oscillator
and RBFN still do not process sensory input internally. The new shared
feedback, like the existing posture reflexes, is an uncalibrated engineering
assumption, not a biologically established reflex. Checkpoints record the
sensory protocol; older checkpoints retain their legacy behavior.

Each episode now reports actual **foot** contact with raised tiles separately
from the older any-body-part terrain-interaction metric. The diagonal-gait
test bins ground contact into 50 ms windows and checks that opposing groups
are in opposite support phases: quadruped front-left/rear-right versus
front-right/rear-left; hexapod legs 0/2/4 versus 1/3/5; biped left versus
right. A pass requires at least one touchdown and one liftoff for each foot,
and matching phases in at least 60% of the windows. This is a task-specific,
coarse gait criterion, not a validated universal animal gait.

The progress criterion is at least **0.4 leg lengths per second** in net
forward displacement. A combined episode pass also requires the gait
criterion, foot contact with raised terrain when applicable, no operational
fall, and at most 1% of samples with non-foot ground contact. The optimizer
penalizes violations and rewards partial coordination; the pass flag is a
strict measurement, not a guarantee that evolutionary search will find a
passing policy. Position and contact can still be artificial or unbiological.

New `diagonal-vision-v2` runs also sample foot clearance above the terrain
every 50 ms. For each foot, at least one sampled swing must clear the surface
by 0.02 characteristic leg lengths while no non-foot body part touches ground.
The objective rewards partial clearance and penalizes missing clearance.
This coarse maximum does not establish regular steps, and airborne feet during
a fall can still appear lifted; the combined criterion separately rejects
falls and excessive body contact. Legacy sensory runs do not measure this
clearance. The original operational `fell` flag is retained for compatibility,
but a low body-contact fraction is separately required for locomotion success.

The original CPG-RBFN implementation advances its discrete oscillator at
every controller update and ignores `dt`. With 2 ms controller steps this is
approximately 3.75 nominal cycles/s. The reference project's recorded
behavior data has approximately 16.7 ms intervals and its controller advances
once per simulator trigger, so `--reference-cpg-timing` instead holds the
output between 60 Hz oscillator updates. This is a reference-based timing
approximation, not a measured frequency for every animal. Old checkpoints
retain their original timing; the selected timing is stored in new CPG
checkpoints and used by evaluation and animation. Reusing the earlier trained
weights at the corrected timing did not fix the quadruped or biped and often
made them worse, so retiming requires new training and testing.

Run a short equal-budget v2 experiment without overwriting prior results:

```bash
../.venv/bin/python -m neuromechanics.train \
  --morphology all --controller all --diagonal-vision --reference-cpg-timing \
  --iterations 8 --population 4 --duration 2 \
  --training-terrains randomized --training-terrain-seeds 11 23 37 \
  --seed 41 --output-dir neuromechanics/results/diagonal_vision_v2
```

The earlier v1 nine runs each used 8 iterations, population 4, and 195
two-second rollouts on randomized tile seeds 11, 23, and 37. These are equal
budgets, but not a long training campaign. No final policy passed all
criteria on any of its three training terrains.

On six-second held-out randomized tile seeds 707, 808, and 909, results were:

| Morphology | Controller | Falls / 3 | Forward displacement range (m) | Gait passes / 3 | Raised-tile foot contact / 3 | Combined passes / 3 |
|---|---|---:|---:|---:|---:|---:|
| Hexapod | CPG-RBFN | 0 | 0.059 to 0.552 | 1 | 3 | 0 |
| Hexapod | CTRNN-CPG | 0 | 0.007 to 0.029 | 1 | 3 | 0 |
| Hexapod | CTRNN | 0 | -0.085 to -0.058 | 0 | 3 | 0 |
| Quadruped | CPG-RBFN | 0 | 0.125 to 0.536 | 0 | 3 | 0 |
| Quadruped | CTRNN-CPG | 2 | 0.174 to 0.323 | 0 | 2 | 0 |
| Quadruped | CTRNN | 3 | 0.081 to 0.095 | 0 | 0 | 0 |
| Biped | CPG-RBFN | 3 | 0.469 to 0.638 | 0 | 0 | 0 |
| Biped | CTRNN-CPG | 2 | 0.431 to 0.656 | 0 | 0 | 0 |
| Biped | CTRNN | 2 | 0.487 to 0.544 | 0 | 0 | 0 |

There were 12 operational falls in 27 tests, and no test reached the
0.4-leg-lengths/s progress criterion. Non-foot contact or sliding may
contribute to displacement. Thus the new sensors and penalties did **not**
establish stable, coordinated walking. Per-episode metrics are in
`results/diagonal_vision_v1/evaluation_*.json`. The checkpoints from this run
record the correct numeric `speed_tolerance_m_s`; their textual objective
description incorrectly says 0.05 m/s rather than the scaled tolerance.

Checkpoint-based animation accepts `--require-regular-walking`. With that
option it refuses to save a GIF unless every displayed held-out episode passes
the combined criteria above, has no posture-failure samples, stays within the
straightness limit, and has at least two touchdowns and liftoffs per foot.
After the first 0.5 s startup window, every speed window must be within
0.1 leg lengths/s of the 0.4 leg lengths/s target. This is a stringent
engineering check, not a proof of biological gait regularity; it evaluates
only the specific test terrain and duration rendered.
Training-through-testing animations replay at most nine evenly spaced
best-so-far iterations by default, including the first and last; use
`--max-training-replays` to change this limit.

### Longer equal-budget campaign

A longer campaign was started in `results/diagonal_long_v2/` using 64 ES
iterations, population 8, six-second episodes, and seeds 11/23/37 on both
randomized tiles and randomized steps. Each of the nine pairs has the same
6,150-rollout budget. The campaign logs completed iterations to
`campaign.log` and writes each checkpoint only when that pair finishes; it
does not resume a partially completed pair after interruption. It was stopped
after nine iterations of the first pair to avoid mixing the old simulator and
fitness with the revised code. It produced no checkpoint.

Its planned evaluation would have tested all nine pairs on seeds
1103/1207/1301 for each terrain family, saving `regular_walking.gif` only if
all 54 held-out episodes passed. That evaluation and GIF were not run.

A replacement campaign using v2 clearance, reference CPG timing and the same
64-iteration/population-8/six-second budgets is running in
`results/diagnostic_fix_v2/`. It writes optimizer progress after the baseline
and each iteration. The `--resume` flag restores the best policy, search
center, random-generator state, and matching training configuration; completed
iterations do not need to be repeated. The final checkpoints still require
all iterations to finish. It will evaluate 54 held-out episodes and produce a
successful-walking GIF only if every one passes the regular-walking checks.
This campaign is a test of the changes, not evidence that falling is fixed.

### Supported-walking objective

The v2 gait calculation can count foot movements while the body is resting on
the terrain. For example, an intermediate experimental biped candidate on
randomized seed 1103 spent about 74% of the episode in non-foot contact while
its unrestricted gait check passed. That seed has now been inspected and
should not be treated as a fresh held-out test for this investigation.

The opt-in `--supported-walking-objective` (requires `--diagonal-vision`)
selects `supported-walking-v3`: speed, gait events, swing clearance, and
raised-foot contact are credited only while the body is upright and has no
non-foot ground contact. A gait bin is valid only when all its samples are
supported; transitions across invalid bins do not count, and coordination is
measured over the whole episode. The objective also penalizes the fraction of
non-foot contact, rather than only penalizing whether it exceeds a threshold.
The evaluation and animation tools recognize this objective in checkpoints.
Old runs keep their original objective and legacy metrics. This is a more
relevant search signal, not proof that the optimizer finds stable walking.

A new nine-pair campaign in `results/supported_walking_v3/` uses the flat-foot
experimental biped and the same 64 iterations, population 8 and six terrain
scenarios for every controller/body pair. On completion, a separate
supervisor checks simulator code hashes, evaluates both terrain families on
previously uninspected seeds 2107/2203/2309, and saves a training-through-test
animation only if all 54 episodes satisfy the strict regular-walking gate.
The prior v2 campaigns remain separate. This campaign still needs to finish;
it is not a demonstrated solution.

### Experimental biped standing support

The original biped can collapse while its `fell` flag remains false: in a
six-second flat-ground standing test, non-foot body parts touched the ground
for about 88% of samples. Its initial center of mass is approximately 0.077 m
ahead of its spherical feet. The legacy fall flag only measures height and
posture, so check `nonfoot_ground_contact_fraction` and
`nonfoot_support_failure` as well.

`make_flat_foot_standing_biped()` in `morphology.py` provides a separately
versioned, experimental flat-ground biped with symmetric straight legs and
flat box feet. With a fixed standing target it maintains an upright posture
for six seconds without non-foot ground contact. This is only a standing
test, not a walking or species-validated model; the feet are rigidly attached
to the shins, with no ankle joints.

The existing three biped checkpoints, tested experimentally on this changed
body with legacy sensory feedback, all fell and failed the gait criterion.
These weights were trained for a different morphology; their use here does not
establish what retraining could achieve. A small exploratory search for a
sinusoidal gait also found no forward stepping solution. A separate limited
probe of spring-damped passive ankle joints likewise did not find supported
walking. A further small search with actuated ankle joints also fell in a
six-second test; neither unvalidated ankle change was adopted.

A separate flat-ground diagnostic subsequently tried two actuated ankle
axes per foot with trunk-angle and angular-rate feedback. In one six-second
search, its best-scoring candidate remained upright without detected
non-foot contact, moved 0.268 m, and had 10 sampled touchdown/liftoff events
per foot. However, its peak supported swing clearance was only 3.9 mm on
one foot and 6.4 mm on the other, below the project's 10 mm biped threshold.
Its mean speed was also below the regular-walking target. These are
development-only probe measurements, not the project controllers or
held-out terrain results; the ankle model and feedback were not adopted.

### Experimental articulated-ankle biped

The opt-in `--experimental-ankle-biped` model is separate from both the
original biped and the fixed-foot experimental biped. It adds actuated ankle
roll and pitch joints to each flat foot while keeping the neural controller's
existing three-joint-per-leg output unchanged. A contact-gated, fixed trunk
angle/angular-rate reflex drives the ankle targets; this is an engineering
control hypothesis, not a learned module or a biologically calibrated reflex.
Version `experimental-flat-foot-articulated-ankle-biped-v2` uses ankle
position actuators with 18 N m/rad stiffness, 0.8 N m s/rad damping and a
3 N m force limit. The contact-gated reflex uses protocol
`contact-gated-trunk-angle-rate-v2`; the pitch target has the polarity measured
to stabilize this model. The six-second standing test passes with this
protocol, but walking remains unvalidated. The v1 pilot below used weaker ankle
servos and the earlier pitch polarity, so it is retained as a historical failed
run. The model version and actuator/reflex settings are recorded in
checkpoints, and loaders reject checkpoints trained for a different biped.

Use the flag consistently with `train`, `run`, `evaluate`,
`evaluate_iterations`, and checkpoint-based `animate`. It cannot be combined
with `--experimental-flat-foot-biped` or `--morphology-seed`. The ankle
mechanism can improve support, but does not by itself establish walking;
require held-out upright support, alternating touchdown/liftoff, swing
clearance, and forward progress before calling a policy a walking result.

The first recorded pilot is in `results/ankle_biped_pilot_v1/`: an 8-iteration,
population-2 `ctrnn-cpg` search over randomized terrain seeds 11 and 23. Its
mean training speed rose from 0.056 to 0.231 m/s, but every training terrain
still fell and none passed the walking constraints. The six held-out tests
(randomized and randomized-step terrain, seeds 101/202/303) all fell; mean
non-foot ground contact was 83.6% and mean supported fraction was 16.1%.
Applying the existing support gate did not change that conclusion. This is a
failed v1 development pilot, not evidence that the v2 ankle model solves
walking.

The v2 pitch-feedback polarity was corrected after a six-second standing test
showed that the earlier sign drove the trunk into the ground. With the corrected
`contact-gated-trunk-angle-rate-v2` protocol, the six-second nominal stand test
passes; that is a mechanics/control sanity check, not a gait result.

Two v2 training pilots are retained under `results/ankle_biped_pilot_v2/` and
`results/ankle_biped_pilot_v3/`. The 8-iteration v2 pilot used the supported
walking objective but still fell in all six held-out evaluations. The larger
v3 pilot used 24 iterations, population 4, four-second episodes, randomized
and randomized-step terrain, and training seeds 11/23/37. Its training fall
fraction was zero, but no training episode passed all walking constraints.
On the six held-out terrain/seed combinations (101/202/303), five episodes
reported a fall and all six failed the locomotion constraints. Mean forward
speed was 0.119 m/s and mean non-foot ground contact was 33.2%; even the
episode not marked as a fall had substantial body contact and negligible foot
clearance. The ankle model therefore still does **not** provide verified
walking without falling.

A one-seed hybrid diagnostic wrapped the v3 policy with contact-triggered knee
lift and a hip target shift. On randomized seed 101 it reached 0.216 m/s and
about 0.40 m maximum swing clearance per foot, but still fell, reached a
180-degree roll, and had 31.8% non-foot ground contact. Tested hip-abduction
feedback signs, stronger ankle-roll gains, and a stand-posture recovery mode
did not meet the walking constraints. This was an exploratory probe, not an
adopted controller; a more fundamental lateral balance/foot-placement design
is needed.

The opt-in `model-based-biped` controller uses contact-triggered stance/swing,
anchored-foot inverse kinematics, capture-point-inspired placement, and a
gradual ankle-roll reference shift toward the support foot. Run it with
`--morphology biped --experimental-ankle-biped`; it does not load a policy
checkpoint. A six-second flat-ground seed-0 trial still fell, had 83.5%
non-foot ground contact, and moved backward at an average 0.024 m/s. Neither
the lean probe nor this controller has demonstrated walking; the controller
remains experimental pending stable, forward, supported steps and held-out
terrain checks.

The opt-in `--experimental-flat-foot-biped` switch selects this model in
`train`, `evaluate`, `run`, and checkpoint-based `animate`; it does not change
the other two body plans. It cannot be combined with `--morphology-seed`.
The original campaign still uses its original biped and original protocol.
Checkpoints record the model version and reject a mismatched model. The
vision/contact protocol measures a box foot's minimum Euclidean distance to
terrain geometry, rather than a vertical ray under its center; this
conservatively accounts for the rotated sole and nearby step edges. Sphere
clearance retains its existing vertical-ray behavior. Both measurements are
engineering proxies, not evidence of animal gait. Successful walking would
still require a suitable balance/gait controller, retraining, and held-out
verification.

A separate experimental-biped campaign in `results/flatfoot_biped_v1/` trains
all three controllers with the same 64 iterations, population 8, six-second
episodes and six training terrain scenarios used for each pair in the original
campaign. Each biped controller therefore has the same 6,150-rollout budget.
After all three finish, a separate supervisor checks that the simulator code
has not changed and evaluates each on both terrain families with held-out
seeds 1103/1207/1301. This is an experiment, not evidence that the biped can
walk; it does not replace the original campaign's biped checkpoints.

### Experimental biped support constraint

`--biped-balance --experimental-flat-foot-biped` enables the
`biped-support-gate-v2` protocol for the biped, for each of the three
controllers. It uses exact simulator center-of-mass position and velocity,
foot contacts, and box-foot geometry to estimate a capture point
\(p_{\rm COM}+v_{\rm COM}\sqrt{h/g}\). If a planted foot's requested joint
targets would lift it while the other foot is not in contact or the capture
point is outside a conservative projected area of that foot, the gate scales
back the requested joint movement. During double support it also applies a
bounded hip-roll target adjustment toward the prospective support foot.
This is a kinematic approximation, not a guarantee of balance, a hard
contact constraint, or a biologically calibrated sensory system. It adds no
external support forces. Box feet are required; the prototype has no ankles.
The v2 protocol refreshes MuJoCo kinematics and contacts before the gate
reads them; older v1 probe checkpoints retain their original timing.

The protocol is recorded in biped checkpoints and restored on load. The
baseline in paired evaluations uses the same protocol; legacy checkpoints and
the other morphologies remain unchanged. Resume rejects a biped progress
snapshot from a different balance protocol. `balance_blocked_lift_fraction_per_foot`
reports how often it intervened; walking checks still require forward
progress, real steps and clearance. For example:

```bash
python -m neuromechanics.train --morphology biped --controller all \
  --experimental-flat-foot-biped --biped-balance \
  --diagonal-vision --supported-walking-objective --reference-cpg-timing \
  --iterations 64 --population 8 --duration 6 \
  --training-terrains randomized randomized_steps \
  --training-terrain-seeds 11 23 37 --seed 41 \
  --output-dir neuromechanics/results/biped_balance_v1
```

In an initial v1 comparison using previously trained policies rather than
retraining, all nine ungated runs on randomized seeds 707/808/909 fell.
With the gate, the CTRNN avoided falling but made only about 0.026 m of
forward progress and did not pass the gait check; both CPG-based controllers
still fell in all three tests. These are development tests, not independent
validation, and the gate cannot be claimed to fix walking.

A very short equal-budget v1 probe in `results/biped_balance_gate_probe/`
(one iteration, population two, two three-second training scenarios per
controller) was subsequently evaluated for six seconds on each of seeds
707/808/909 for both terrain families. The CPG--RBFN and CTRNN fell in all
six tests each; CTRNN--CPG avoided falls and non-foot contact in all six but
moved only about 0.042 m. None of the 18 tests passed the supported gait or
forward-progress criteria. The fixed gate can therefore also suppress
stepping and needs further work; a short probe is not long training.
The same equal-budget probe with the refreshed v2 protocol is in
`results/biped_balance_gate_v2_probe/` and yielded the same pass/fall counts
across the 18 development tests: no supported gait or progress passes.

The v1 and supported-walking campaigns stopped before completion, with
progress saved at biped CTRNN--CPG iteration 23 and hexapod CPG--RBFN
iteration 33 respectively. Their source hashes no longer match the current
files after the balance changes; do not silently resume or evaluate them
under different code. Default-protocol replay checks still match saved
samples, but compatibility must be explicitly established or the original
source restored before proceeding.

### Earlier stability-v5 held-out evaluation

The earlier seed set 101/202/303 was used for development while selecting the
shared reflexes. Final held-out results use the disjoint seeds 404, 505, and
606:

| Morphology | Controller | Mean forward speed (m/s) | Falls | Upright passes |
|---|---|---:|---:|---:|
| Hexapod | CPG-RBFN | +0.009 | 0/3 | 3/3 |
| Hexapod | CTRNN + CPG | +0.000 | 0/3 | 3/3 |
| Hexapod | CTRNN | +0.005 | 0/3 | 3/3 |
| Custom quadruped | CPG-RBFN | +0.022 | 0/3 | 3/3 |
| Custom quadruped | CTRNN + CPG | +0.030 | 0/3 | 3/3 |
| Custom quadruped | CTRNN | −0.004 | 3/3 | 0/3 |
| Generated biped | CPG-RBFN | +0.082 | 2/3 | 1/3 |
| Generated biped | CTRNN + CPG | +0.062 | 2/3 | 1/3 |
| Generated biped | CTRNN | +0.074 | 1/3 | 2/3 |

Falling is reduced but **not fixed**: 8 of 27 held-out episodes still fell.
The quadruped reflex stabilized the CPG-RBFN and CTRNN+CPG cases in these
three seeds, but CTRNN fell in all three. Biped falls also remain. None of the
nine mean speeds reached the 0.20 m/s target, so stability alone is not a
successful locomotion result. The earlier v4 table below reports its own
historical seeds and model versions and is not directly paired with this test.

Older checkpoints and the results table below use the historical
`forward-upright-straight-v4` flat-ground displacement objective. They are
retained for context and are **not** outcomes of the current experiment.

Each morphology/controller pair gets an independently trained checkpoint.
Thus, these are morphology-specific policies, **not one shared controller
that has demonstrated morphology invariance**. The CTRNN runs begin as
hand-designed starter networks, not pretrained recurrent networks; the short
search budget is not evidence that these architectures cannot locomote. No
classification "accuracy" was measured. Neither the objectives nor this
training setup reproduce the paper's RL procedure.

## Run policies

```bash
../.venv/bin/python -m neuromechanics.run \
  --morphology hexapod --controller cpg-rbfn \
  --terrain randomized --seed 404 --duration 6 --output results/hexapod-cpg

../.venv/bin/python -m neuromechanics.run \
  --morphology quadruped --controller ctrnn-cpg \
  --checkpoint neuromechanics/results/speed_track_discrete_stability_v5/quadruped/ctrnn-cpg_8iter.json \
  --terrain randomized --seed 404 --duration 6 --output results/custom-quadruped-ctrnn-cpg-trained

../.venv/bin/python -m neuromechanics.run \
  --morphology biped --controller ctrnn \
  --checkpoint neuromechanics/results/speed_track_discrete_stability_v5/biped/ctrnn_8iter.json \
  --terrain randomized --seed 404 --duration 6 --output results/biped-ctrnn-trained
```

`--controller` accepts `cpg-rbfn`, `ctrnn-cpg`, `ctrnn`; `--morphology`
accepts `hexapod`, `quadruped`, `biped`; and `--terrain` accepts `flat`,
`randomized`, `randomized_steps`, `ramp`, `steps`, `rough`. `--seed` selects a
terrain realization. `--render` opens the interactive
MuJoCo viewer. Results are saved as NPZ time series, CSV kinematics, and JSON
metrics. The ramp is a terraced approximation (16.5 mm increments), not a
smooth ramp.

The prior Solo12-derived files in `results/training*/solo12/` are historical
artifacts and are not used by the custom quadruped runner. The previous v4
animation is also historical and is not a visualization of the current
random-grid/speed-tracking experiment.

The previous v4 best-so-far policy performance on held-out rough tests
(means over seeds 101, 202, and 303):

| Morphology | Controller | Mean forward displacement | Mean lateral RMS / leg length | Falls | Straightness passes |
|---|---|---:|---:|---:|---:|
| Hexapod | CPG-RBFN | +0.731 m | 0.298 | 0/3 | 0/3 |
| Hexapod | CTRNN + CPG | +0.001 m | 0.024 | 0/3 | 3/3 |
| Hexapod | CTRNN | +0.025 m | 0.011 | 0/3 | 3/3 |
| Custom quadruped | CPG-RBFN | +0.208 m | 0.276 | 3/3 | 0/3 |
| Custom quadruped | CTRNN + CPG | +0.350 m | 0.045 | 3/3 | 3/3 |
| Custom quadruped | CTRNN | +0.422 m | 0.415 | 2/3 | 1/3 |
| Generated biped | CPG-RBFN | −0.005 m | 0.406 | 3/3 | 0/3 |
| Generated biped | CTRNN + CPG | −0.584 m | 0.276 | 3/3 | 0/3 |
| Generated biped | CTRNN | +0.680 m | 0.375 | 3/3 | 1/3 |

These are not successful cross-terrain results: rough terrain caused falls
in all biped tests and most quadruped tests. A straightness pass means lateral
RMS is at most 0.25 characteristic leg lengths; it does not mean the policy
walked well or remained upright.

The next table reports a **historical 6 s evaluation**, not the 2 s
training-rollout distances. It predates the v4 objective and is retained only
to explain earlier reported values. "Base" means the original policy
initialization; "trained" means the then-selected checkpoint. It is not a
result of the current v4 experiment.

| Morphology | Controller | Base displacement | Trained displacement | Base fell? | Trained fell? |
|---|---|---:|---:|:---:|:---:|
| Hexapod | CPG-RBFN base-policy fine-tune | +1.428 m | +2.727 m | No | No |
| Hexapod | CTRNN + CPG | −0.024 m | +0.039 m | No | No |
| Hexapod | CTRNN | −0.001 m | +0.029 m | No | No |
| Custom quadruped | CPG-RBFN base-policy fine-tune | +0.144 m | +2.404 m | Yes | No |
| Custom quadruped | CTRNN + CPG | +0.022 m | +0.393 m | No | No |
| Custom quadruped | CTRNN | −0.104 m | +0.398 m | No | No |
| Generated biped | CPG-RBFN base-policy fine-tune | −0.366 m | +0.854 m | No | No |
| Generated biped | CTRNN + CPG | +0.756 m | +0.934 m | No | No |
| Generated biped | CTRNN | +0.643 m | +0.655 m | No | No |

For the historical custom quadruped's 2 s training rollouts, initial-to-best
displacement was +0.144 to +1.189 m (CPG-RBFN), +0.022 to +0.399 m
(CTRNN+CPG), and −0.059 to +0.399 m (CTRNN). The CPG-RBFN base policy fell
in its 6 s evaluation, while its trained counterpart did not. These results
do not establish that CPG is universally superior. The CTRNNs were starter
networks with a small search budget, not equivalently pretrained alternatives.
Nor do lateral drift or falling by themselves validate the claim that
modularity is necessary: this comparison confounds architecture, initialization,
policy pretraining, and optimizer search. A matched modularity ablation is
required to test that hypothesis.

The old figure command below uses the historical best-so-far training objective and paired 6 s test
displacements; falling runs are marked:

```bash
../.venv/bin/python -m neuromechanics.visualize \
  --training-dir neuromechanics/results/training \
  --training-dir neuromechanics/results/training_custom_quadruped_v1 \
  --evaluation neuromechanics/results/training_custom_quadruped_v1/evaluation_flat_6s_all_current_models.json \
  --output neuromechanics/results/training_custom_quadruped_v1/training_testing_overview.png
```

The figure is saved at
`results/training_custom_quadruped_v1/training_testing_overview.png`.
These are single-seed results on the training terrain, not held-out
generalization, statistical evidence, or proof of morphology invariance.
Distance does not by itself establish a stable gait or biological plausibility.

## Validation and current limits

The biological plausibility audit in [mathematical_model.tex](mathematical_model.tex)
contrasts the implementation with vertebrate and insect locomotor-control
literature and muscle models. The models are biologically inspired, not
validated animal models: their servo actuation, perfect sensors, postural
feedback and generic morphologies cannot establish accuracy for any listed
species. The audit identifies the measurements needed for validation.

Run tests with:

```bash
../.venv/bin/python -m unittest neuromechanics.test_simulator -v
```

Tests check model dimensions, finite controller actions, sensory influence,
trace shapes, the prior hexapod flat-ground result, ramp force bounds, all
nine controller/morphology pairings for six seconds, and a save/load training
checkpoint smoke test including morphology-mismatch rejection. These are
engineering checks, not scientific replicates.

Before claiming cross-morphology generalization or invariance:

* Evaluate a **single trained checkpoint on held-out morphologies** using a
  justified cross-morph action/sensor mapping. Current checkpoints are trained
  per morphology and intentionally reject other morphologies.
* Repeat training/evaluation over seeds and report uncertainty; this
  experiment uses three fixed training seeds and three held-out seeds, not
  enough replicates for strong statistical claims.
* Calibrate mass/inertia, neutral poses, gains, torque bounds, contacts, and
  sensor correspondence across morphologies.
* Train/evaluate on held-out terrains, including validated terrain sensing;
  legacy terrain-ahead feedback queries generated geometry directly, while the
  optional `vision-contact-v1` protocol uses uncalibrated terrain-only rays.
* Prespecify equivalence margins and statistical tests; do not treat a
  nonsignificant difference as evidence of invariance.
* Add a justified muscle/motor-unit model if biological actuator claims are
  desired. The current CTRNN integration is explicit Euler at the controller
  interval; adaptive ODE integration and feedback delay studies are absent.

No CoppeliaSim comparison or full paper reproduction is performed. Other robot
assets in the workspace are not automatically supported; each added
morphology needs a model, actuator/sensor adapter, and controller-by-model
tests.

# Training

```bash
sprint-train --rl_device auto --num_envs 4096 --num_threads 10
sprint-train --resume --max_iterations 1000
```

Edit the [SPRINT configuration](../legged_gym/envs/g1_sprint/config.py) before starting a new run. `--resume` continues the latest run (or `--checkpoint_path`) with its saved configuration, optimizer and curriculum; local config edits do not apply to it.

The terminal prints the rsl_rl summary every iteration (`--log_interval N` to thin it). TensorBoard (`tensorboard --logdir logs`) holds every metric; its Text tab lists the model and settings. The Viser monitor also updates every iteration.

## Policy and controller

- Actor: LSTM without gait-phase input, as in the paper. Critic: LSTM plus a `[256, 128]` head. Both normalize observations. SPRINT publishes neither critic setting.
- Rollouts: **96 steps** per environment (1.92 s), long enough for the LSTM to see the slowest (0.6 Hz) stride.
- Exploration: initial action std **0.3**, bounded to **0.1–0.5**; entropy coefficient **0.001**.
- Residual targets: **±0.5 rad**, **±0.15 rad** for shoulder roll/yaw. Wrists hold fixed PD targets.
- PD: targets at 50 Hz, feedback at 200 Hz. The D term uses the reference phase velocity, and the position target advances along it at each substep, so a zero residual tracks `q_ref(t+dt)`. SPRINT does not publish PD gains.
- Torque limits follow the MJCF actuator ranges (ankles and waist roll/pitch **50 Nm**).
- Observation noise and mass/friction randomization are on. Pushes and control latency are off; enable and validate them before robustness or hardware tests.

The prior receives the commanded speed through the paper's speed→frequency map. Its speed labels are human speeds, so on G1's shorter legs the generated cycle can move the pelvis slower than the command; the residual has to close that gap.

## Unitree actuator model

Three switches, all off by default, apply the actuator model that Unitree
publishes in `unitree_rl_lab` (`assets/robots/unitree_actuators.py`).

| Setting | Effect |
| --- | --- |
| `torque_speed_envelope` | Clip PD torque at every physics step. Driving torque (same sign as joint velocity) is limited to `y1`, braking torque to `y2`. Both are flat up to `x1` and fall linearly to zero at `x2`. The effort limit stays an outer bound. `Control/torque_saturation` counts samples at 99% of this envelope. |
| `actuator_friction` | Subtract `fs * tanh(v / 0.01) + fd * v` after clipping. |
| `actuator_armature` | Use each actuator's reflected inertia instead of the uniform `armature`. |

| Actuator | Joints | `y1` / `y2` (Nm) | `x1` / `x2` (rad/s) | `fs` (Nm), `fd` (Nm s/rad) | armature (kg m²) |
| --- | --- | --- | --- | --- | --- |
| N7520-14.3 | hip pitch, hip yaw, waist yaw | 71 / 83.3 | 22.63 / 35.52 | 1.6, 0.16 | 0.0102 |
| N7520-22.5 | hip roll, knee | 111 / 131 | 14.5 / 22.7 | 2.4, 0.24 | 0.0251 |
| N5020-16 | shoulder, elbow, wrist roll | 24.8 / 31.9 | 30.86 / 40.13 | 0.6, 0.06 | 0.0036 |
| N5020-16x2 | ankle, waist roll/pitch | 49.6 / 63.8 | 30.86 / 40.13 | 1.2, 0.12 | 0.0072 |
| W4010-25 | wrist pitch, wrist yaw | 4.8 / 8.6 | 15.3 / 24.76 | 0.6, 0.06 | 0.0043 |

`actuator_models` holds this table and `joint_actuators` maps joints to it by
regex. N5020-16x2 approximates the ankle and waist roll/pitch linkages as two
N5020-16 in parallel, as Unitree's G1 config does for effort and armature.
Some G1 builds use N7520-22.5 for hip pitch; change `joint_actuators` for those.

`--torque-speed-envelope`, `--actuator-friction` and `--actuator-armature`
(`on|off`) override these settings in training and evaluation. A saved policy
may be evaluated or resumed under any actuator model.

## Rewards

[SPRINT's reward terms and 13 published weights](https://arxiv.org/html/2605.28549v1#S3.SS3) are kept. Unpublished scales start from [RuN](https://arxiv.org/html/2509.20696v1#S3.SS3):

| Term | Weight | Setting |
| --- | ---: | --- |
| Forward velocity | 2.0 | Exponential-kernel denominator 0.1 |
| Yaw velocity | 1.0 | Exponential-kernel denominator 0.25 |
| Prior positions | 0.3 per joint | Denominator 0.03; ten kernels, maximum total 3; `q` and `q_ref` at the same instant (Eq. 11) |
| Torso pitch | −2.0 | SPRINT's speed-dependent bounds |
| Swing deficit | −0.75 | Heuristic; no RuN equivalent |

These are not the SPRINT authors' unpublished settings. Differences from the paper:

- **Foot crossing:** the close-feet term uses `max(0, 0.12 - d_y)` (weight −100), where `d_y` is the signed left-minus-right foot separation in the heading frame, so reversed foot order is also penalized. An episode ends if `d_y < −0.02 m` persists for **0.10 s**; this counts as a failure, not a timeout.
- **Swing cap:** foot clearance earns reward only while air time is within the Eq. 12 swing duration (`0.4 / f`), so holding a foot up cannot outscore velocity tracking.
- **Standing:** the foot-lift reward fades to zero at rest and reaches full strength at 0.4 m/s.

## Command curriculum

Training commands forward speed only; lateral and yaw commands stay at zero, so the policy does not learn turning or backward walking. The yaw reward stays active at a zero target.

The [forward-speed curriculum](../legged_gym/envs/curriculums/speed.py) adapts [RLvRL](https://arxiv.org/abs/2205.02824)'s reward-threshold curriculum to a single axis. RLvRL bins a (forward, yaw) grid; here only forward speed is binned.

- Start **0–0.4 m/s** plus 5% standing samples; target **0–6 m/s**.
- **30 bins of 0.2 m/s**; each command segment lasts 10 s.
- A segment succeeds when its forward tracking score is ≥0.8, it stayed settled on the command for at least 2 s, it did not fall, its command is ≥0.2 m/s and its mean forward speed is ≥50% of the command. Standing samples never count.
- The score is the tracking kernel of each gait cycle's mean speed error, averaged over the segment's completed cycles. A per-step kernel would fail at high speed from the intra-stride speed surge alone.
- A successful bin adds 0.2 sampling weight to itself and its adjacent bins (cap 1). Learned bins stay in the sampling pool.

## Metrics

- `Curriculum/*`: a single success partly opens a neighbor, so bins open before they are mastered. `Curriculum/max_command_x` is the fastest open command; `Curriculum/frontier_success_rate` is the recent success rate of the fastest open bin; `Curriculum/mastered_command` is the fastest bin with ≥20 recent segments at ≥50% success.
- `Commands/*`: command distribution and prior activation.
- `Tracking/*`: prior, forward and yaw errors.
- `Control/*`, `ResidualRMS/*`, `ResidualLimitFraction/*`, `ActionClipFraction/*`: residual size and clipping per joint (held wrists excluded).
- `TorqueSaturation/*`: fraction of physics steps at ≥99% of each joint's torque limit.
- `Gait/*`: support fractions and signed foot separation. `Episode/feet_crossing_fraction`: episodes ended by foot crossing.

A wider command range alone does not show successful locomotion; check speed, survival and episode length together.

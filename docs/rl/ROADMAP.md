# YuHou sim-to-real readiness: roadmap (gates 1-3, simulation only)

Goal set by the owner on 2026-12-20. Done means every gate below passes on one policy, measured by the fixed
evaluation (never by training reward). Runs and their results go in [RUNS.md](RUNS.md).

## Gates

| Gate | Test | Pass |
|---|---|---|
| 1 Fixed eval | DR level 1 (training ranges), pushes as in training, fixed seeds; 100 episodes for each command of a fixed set | falls < 1 %, velocity tracking error < 0.1 m/s and < 0.3 V_REF, command 0: feet never lift |
| 2 Stress | friction, mass, CoM, latency and push ranges 1.5x the training ranges; also at 1.0x and 1.25x | falls < 10 % at 1.5x, and falls grow smoothly across 1.0 / 1.25 / 1.5x (no cliff) |
| 3 Sim2sim | the ONNX through `yuhou_rl_node` at 50 Hz wall clock with real latency, MuJoCo on the other side; both without ROS (the node's core) and with ROS 2 (the real node and bridge, Docker) | gate 1 behaviour, fall rate within 2 points of gate 1, in both |
| Servo health | every gate-1 episode | peak torque < 70 % of stall, mean < 30 %, no high-frequency command chatter |
| Deploy | node in sim | FSM Passive -> FixStand -> Policy, emergency stop |

Notes on the gates (the thresholds are not lowered; anything stricter is reported next to them):
- The reference gait walks at V_REF = 0.021 m/s (top command 1.5 V_REF = 0.031 m/s), so the 0.1 m/s tracking
  threshold alone is met by a robot that stands still; the owner added < 0.3 V_REF (0.006 m/s) on 2026-12-20.
- With 100 episodes a command, 0 falls bounds the true rate under about 3 % (95 %); the report gives counts.
- "Peak torque" is the maximum over the episodes; the 99.9th percentile is reported next to it (impacts spike).
- Chatter: share of the joint-command power above 5 Hz (the gait lives under 1 Hz); threshold set in M1 from the
  reference gait itself.

## Milestones

Each task is one commit (< ~100 lines where possible), tagged `<type>/<slug>`, on main.

### M0 Close the open work (no new behaviour)
- T0.1 `--action-scale` plumbed into env, ONNX metadata, eval and watch; `--generations` cap for the campaign
  (written, tested, not committed).
- T0.2 Stop `s6_f2` (trained on the servo model before the deadband and kv changes; its results stay in RUNS.md).
- T0.3 This roadmap and RUNS.md, with every run so far.

### M1 The yardstick: gate evaluation
- T1.1 `eval_gates.py` gate 1: the fixed command set (stand; forward 0.5 / 1 / 1.5 V_REF; back 1 V_REF; sidestep
  left / right; turn left / right; walk + turn) x 100 episodes, worker processes, fixed seeds; falls, tracking
  (m/s and V_REF), sole lift at command 0.
- T1.2 Servo health in the same rollouts: peak, p99.9 and mean |torque| / stall per joint; command chatter.
- T1.3 Randomization beyond level 1 (`dr_level` up to 1.5 widens friction, mass, CoM, latency and push ranges,
  clipped to physical values); gate 2 sweep 1.0 / 1.25 / 1.5. Checked: every range already scales linearly about
  nominal with the level (`toward`, `Realism.randomize`, push force), so 1.5 extrapolates; floor friction needs a
  clip (1 + (0.2 - 1) x 1.5 < 0), and the probabilities (hurdle, slope, payload) stay at level 1, since gate 2
  names only friction, mass, CoM, latency and pushes.
- T1.4 Baselines in RUNS.md: s3_omni, s4_mlp512 @3000, s6_f2 gen 0, the zero-action reference gait.
- Boundary: report, approval for M2.

### M2 Observation noise audit (rule: every actor channel has a noise model, or it moves to the critic)
- T2.1 `docs/rl/obs_noise.md`: the 64 channels, their sensor, noise model, and the test that covers it.
- T2.2 A test that perturbs the realism off/on and checks every non-command actor channel changes (catches a
  channel without a model).
- T2.3 Close the gaps found. Known: obs 58 (camera angle) is always 0, obs 57 / 59 derive from the ToF
  (noisy already, deterministic proxy); command, clock and previous action are exact by nature (no noise needed).
- Boundary: report, approval for M3.

### M3 Train to gates 1 and 2
- T3.1 R6 A/B: action scale 0.08 vs 0.057, two campaigns x 6 generations, no distillation (the teacher learned at
  0.08), same tag (~2 h CPU).
- T3.2 Campaign with the winner until it stalls; read `diagnosis.md`, change one group of things at a time
  (reward weights, randomization, curriculum), each a tagged run. Expected first gap: falls (today 13-19 % under
  random commands at DR 1, the eval scenarios fall 50 % on pushes and slopes).
- T3.3 Servo health fixes if gate shows them (action-rate / torque penalties, from the reward groups).
- Any run or series over 6 h CPU: ask first. Big behaviour changes (reference gait, network, dropping a sensor):
  ask first.
- Boundary: report, approval for M4.

### M4 Deploy path: FSM and sim2sim (can start while M3 trains; it uses little CPU)
- T4.1 ROS-free `RobotFSM`: Passive (servos limp / hold) -> FixStand (2 s blend to the stand pose) -> Policy;
  emergency stop from any state to Passive; refuses Policy before FixStand settles; unit tests.
- T4.2 `yuhou_rl_node` runs the FSM (service or topic for the state, e-stop topic).
- T4.3 Sim2sim without ROS: MuJoCo in one process at real time, `PolicyRunner` + FSM in another at 50 Hz wall
  clock, messages over a socket with the measured latency; logs timing jitter; a pytest runs it short.
- T4.4 Sim2sim with ROS 2: a Docker ROS 2 Jazzy image (no ROS on this Mac) runs `yuhou_mujoco_bridge` and
  `yuhou_rl_node` with the FSM; a launch test (skipped where ROS is absent) runs it short.
- T4.5 Gate 3: the gate-1 command set through both, compared with gate 1.
- Boundary: report.

### M5 Final check
- T5.1 All gates on the final policy, one tag; servo health table; RUNS.md and DECISIONS.md updated.

## Decisions taken without asking (with reasons)
- 2026-12-20: gate 1 includes the training pushes (every 5-6 s): a policy that only walks undisturbed is not ready.
- 2026-12-20: the A/B runs train from scratch: distilling a 0.08-scale teacher would favour A.
- 2026-12-20 (T1.1): tracking is the episode's mean body-frame velocity after the first second against the command,
  RMS over episodes. The filtered instantaneous speed put even the reference gait 0.9 V_REF off: the quasi-static
  gait surges and stops within each 2.7 s step. Turns are held to < 0.3 W_REF, the analogue of the owner's 0.3 V_REF.
  "Feet never lift" at command 0 means no sole 5 mm or more above where it stood after the first second (pushes on).
- 2026-12-20 (T1.2): servo load is |actuator force| / catalogue stall at 1 kHz over whole episodes (spawn drop,
  pushes, payload included); the worst joint is gated. Chatter is gated on the policy's part of the commands
  (command - reference gait): deg RMS above 5 Hz < 0.25 deg, half the servo deadband. The reference gait itself
  carries ~0.25-0.6 deg there (corners between smoothstep segments, the fast knee swing), reported only.
  Found: under DR the reference gait alone (action 0) already saturates hip yaw (0.216 N.m servo) and the knees
  ~1-6 % of the time (pushes, payload, torque sag); nominal, it peaks at 0.77 stall. Servo health is a gate risk.
- 2026-12-20 (T1.3): gate 2 is `env.stress` (default 1, training unchanged): floor friction spread about nominal
  x stress, clipped at 0.05; link mass and CoM offsets x stress; latency spread about its 20 ms mean x stress
  (5-35 ms at 1.5); push force x stress. Payload, slope, hurdle and spawn-drop odds stay at level 1. No cliff
  means the 1.25x -> 1.5x rise in falls is at most max(2 x the 1x -> 1.25x rise, 3 points).
- 2026-12-20 (M2): every sensor channel had a model except the IMU mounting tilt, added (+-1 deg about x and y
  per episode, gravity and gyro). Obs 58 (camera angle) and 60-63 read 0 on the robot as in sim: kept, no gap.
  Nothing moved to the critic. Table: [obs_noise.md](obs_noise.md).
- 2026-12-20 (T4.1-T4.2): PASSIVE sends the measured joint angles as targets (a position servo then pushes
  nothing; `enabled` False lets the firmware cut the PWM later). A fall (tilt > 60 deg) drops to PASSIVE and
  autostart then waits for a person. The node's old switch (hold the stand pose and reset the policy whenever the
  command was near 0) is gone: since F2 the policy stands by itself, and the switch would differ from training.
- 2026-12-20 (T4.3): `sim2sim_rt.py` pairs a real-time MuJoCo process (sensors every 5 ms, the servo latency model
  on arrival) with the FSM + PolicyRunner on a 50 Hz wall-clock timer. An episode is FixStand, then 10 s of policy.
  First run (reference gait, 10 episodes, CPU shared with an eval): period 20.0 ms mean, 25 ms p99, 73 ms max;
  sensor-to-command latency 8 ms mean; no falls.
- 2026-12-20 (T1.4): gate episodes start standing on the floor, without the training spawn drop (1-6 cm, tilt up
  to 11 deg, 45 % of episodes). Measured on the reference gait: with the drop, 2 of 30 episodes fell at ~1 s
  whatever the command or pushes; standing, none did without pushes and 0-2 of 30 did with them, each ~1 s after
  a 4-7 N push. The robot starts from FixStand (gate 3 cannot drop it either, and gate 3 is compared with gate 1).
  Training keeps the drop. The thresholds are unchanged.
- 2026-12-21: gate-1 tracking averages over whole gait cycles (5.4 s, from the first second; was 1-10 s). The pelvis
  sways +-3.5 cm sideways once a cycle, so the 9 s window (1.67 cycles) always ended on the other side and read
  -0.3 to -0.4 V_REF of sideways speed with sd 0.03 for every walking command, the reference gait and every policy
  alike: a measurement artefact, not a drift (nominal 30 s walk: 4 cm). Reference gait, 20 episodes: fwd_1 0.39 ->
  0.20 V_REF, side_l / side_r 0.72 / 0.14 -> 0.42 / 0.42 (it does not step sideways at all: vy is not in the
  reference). Thresholds unchanged. Found with it: s6_f2 gen 0 ignores the vy command (side_l vy = side_r vy), and
  falls 22/50 at fwd_1.5, 19 of them 6-9 s in without a push, where the reference's weight shift falls short.
- 2026-12-21 (T3.2, reward group): a commanded sidestep pays vy as vx is paid (tracking 2.5 + progress 1.2, x 1.5),
  instead of tracking alone at weight 1 with a 1 V_REF kernel, under which standing still kept 85 % of the term
  at 0.4 V_REF. The reference gait has no vy, so the residual must find the sideways step; every policy so far
  ignored the vy command. Trained on the A/B winner's action scale.
- 2026-12-21 (T3.1): action scale 0.057 wins the R6 A/B (equal budget cut short by the campaign's regression rule
  in both arms after gens 2-3): ahead in composite at every generation and in gate 1 at gen 2 (110 vs 141 falls in
  1000, chatter 0.43 vs 0.66 deg). Both peaked at iteration 500 and slid after; neither falls less than the
  reference gait alone (gate 1, action 0: 81 in 1000). That is the gap to close next.
- 2026-12-21 (bug): the simulated IMU read gravity as the world -z, but a slope is simulated by tilting the model's
  gravity, so no policy ever saw a slope (the real MPU6050 does). Found from the falls of s7_b057's best policy:
  downhill (gravity forward) 19 of 60 walking episodes with a slope fell against 7 of 190 without, every one
  downhill, none uphill; its ankle-pitch action barely changed with the slope (-0.16 at +8 deg, -0.29 at -8 deg,
  the wrong way), while a fixed +0.06 rad ankle offset saved 7 of its 12 fwd_1.5 falls. The IMU now reads the
  model's gravity (observation and the sim2sim sensors); the fall test stays on the floor normal.
- 2026-12-23 (feasibility, the reference gait vs s9 gen 0, 8 s episodes, one 60 ms push at 4 s in 8 directions):
  gate 1 is not out of reach. The reference gait (action 0) never fell under pushes up to 6 N, standing or walking,
  DR on or off (7.5 N: 4-12 %), nor on slopes from -8 to +6 deg with DR on; it fell at +-10 deg (83-100 %), and
  even nominal (mu 1.0, no DR) it cannot stand on a 9-10 deg downhill: standing square to the floor puts the CoM
  past the toes, and leaning back 0.17 rad exceeds the 0.057 rad residual. s9 gen 0 is no better anywhere and worse
  downhill (fwd_1 at -8 deg: 100 % vs 0 %); its gate 1 falls are 105 in 1000 against the reference gait's 81.
  The gate-1 falls come from the tail (slopes past 8 deg, 7.5 N pushes, their mixes), which needs more authority
  than the residual gives. See [LITERATURE.md](LITERATURE.md).
- 2026-12-23 (owner: an agent loop, no human in the loop): opt-in absolute action mode, ONNX key `action_bound`
  (rad, 0 = today's residual). Leg targets = reference + a x min(room to the joint limit, action_bound); the
  reference still drives the posture (imitation) reward. Old ONNX files read 0 and evaluate as before. Reason: the
  0.057 rad residual cannot lean the 0.17 rad a 9-10 deg downhill needs (feasibility entry above).
- 2026-12-23 (agent audit of the reward): opt-in `--reward minimal` (8 terms + FALL: velocity tracking over the last
  gait cycle with vy in the same kernel, turn, foot-height gap from the reference, posture imitation, feet tilt and
  crossing, alive, upright, action rate). Found with it: the full set's action_rate always read 0 (prev_action was
  overwritten before the reward), seven of its terms carry under 0.005 a step, lateral_sway and roll_vel punish the
  gait's own sway, straight_y/yaw score what no sensor sees. The full set is unchanged (identical on 600 states).

- 2026-12-23 — `--symmetry` (opt-in): each PPO minibatch is joined by its left/right mirror (obs and action
  mirrored, same advantage), so the policy learns one gait for both sides. With `--residual`, only samples after
  the first 5.4 s cycle mirror cleanly (~45 % of walking samples); the absolute mode mirrors all.

- 2026-12-23 — `--realism2` (opt-in), from the electrical review: the command is held until the next 20 ms
  PCA9685 frame (random phase per episode) after the U(10,30) ms transport delay, so the total is 10–50 ms (mean
  ~30, as measured on paper); the IMU and pots read 5–15 ms old; stall torque is scaled per joint by U(0.75,1.05)
  every episode. Critic-only power model now uses per-servo A/N.m (hardware.py) and LOGIC_A 0.55 A, batt 6.6–8.4 V.

- 2026-12-23 — `--symmetry` is now a mirror loss (Mittal et al. 2024), `--symmetry-coef` 100: coef × MSE(μ(Mo),
  M·μ(o)) per minibatch, target held fixed. The batch augmentation it replaces gave mirrored actions log-probs in
  the tail (46 % of mirrors > 3σ, 10.5 nats below real samples), clip fraction 0.35 and a NaN at iter ~486 (s13).
  A/B: realism2 alone stays at s12's clip fraction; s13b gen 0 gate 1 = 28 falls (reference gait 36, same twin).

- 2026-12-24 — Minimal reward: lin_vel and ang_vel pay only once the tracking window holds a whole gait cycle
  (5.4 s), as gate 1's cycle_mean does. The partly filled window scored distance over the full 5.4 s, so a 20 mm
  lead gained at 0.5–3 s was worth +13 to +31 discounted; now +0.6 to +8. s13b's gen 0 → gen 1 regression (28 → 51
  gate-1 falls) was a hip-flexion drift (+0.03 → +0.07 rad) that tips the robot at a fixed gait phase 6–8 s in,
  invisible behind γ = 0.99's ~2 s horizon. Mechanics: reference gait 81 → 36 → 8 falls over the three twins;
  s13c gen 0 (realism2 + mirror-loss symmetry, HPS twin) 0/1000, tracking side/turn still 0.37–0.43 V_REF.

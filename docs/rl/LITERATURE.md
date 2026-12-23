# What working small humanoids did, against YuHou (2026-12-23)

Read for the stall of the RL work (every policy since s3 falls 8-11 % in gate 1, about as often as the reference
gait with action 0). Sources are open access; numbers are theirs, marked (summary) where they come from a reader's
extraction rather than the text itself.

| | OP3 soccer [1] | ToddlerBot [2] | G1 / T1, 15 min [3] | Humanoid-Gym [4] | YuHou today |
|---|---|---|---|---|---|
| Mass, height | 3.5 kg, 0.51 m | 3.4 kg, 0.56 m | 35 kg class | 1.2-1.65 m | 1.8 kg |
| Leg actuator, N.m / kg | Dynamixel XM430, ~1.2 | Dynamixel 1.5-3.0, ~0.9 | brushless | brushless | hobby servo ~2.0, ~1.1 (hip yaw 0.216) |
| Actuator model | sysID: damping, armature, friction, torque, P gain | test stand with torque sensor, 9 parameters, 1.3 deg sim-real error | randomized dynamics | calibrated | 23 constants marked MEASURE, none measured |
| Policy rate | 40 Hz | 50 Hz | (not read) | 100 Hz | 50 Hz |
| Action | absolute joint targets, EMA 0.8 | PD setpoints, imitation reward to a closed-form ZMP reference | absolute, bounds = joint limits | absolute PD targets, sinusoidal reference in the reward | residual +-0.057 rad around a quasi-static gait |
| Reward terms | 9 | ~10 (imitation, regularization, survival) | < 10, "add a term only if needed" | ~10 | ~20 |
| Samples to a walk | 2.4e8 (get-up) to 2e9 | 3e8 (summary) | 15 min on one RTX 4090 | (not read) | 2e6-6e6 a run |
| Discount | 0.99 | (not read) | 0.97 for velocity tracking | (not read) | 0.99 |
| Pushes | every 1-3 s, 0.05-0.15 s (summary) | (not read) | every 1-3 s ("Push-Strong") or 5-10 s | randomized | every 5-6 s, 1-7.5 N, 40-80 ms |
| Result | walk 0.57 m/s on hardware (scripted walk 0.20) | 19 min stepping in place without a fall | robust walk on rough ground | zero-shot on two robots | 0.021 m/s in sim, not on hardware |

## What this says about YuHou

1. **The speed and fall limit is ours, not the servos'.** Per kilogram the leg servos are as strong as OP3's,
   whose scripted walk alone made 0.20 m/s (ten times ours). A 2.7 s quasi-static step cannot catch a push; a
   policy that may move each joint only +-3.3 deg about that step cannot change it. No source uses a residual
   this small: they give absolute targets and pull toward a reference through the reward [2, 4], or none [1, 3].
2. **Nothing in our actuator model is measured.** ToddlerBot's transfer rests on a test stand and nine fitted
   parameters [2]; OP3 fitted its servos from sine tests and found direct torque control did not transfer [1].
   Our deadband, backlash, latency, friction and kv are guesses. Until one real servo is measured, sim-to-real
   numbers, gate 3 included, measure the guess.
3. **We train with 50-100 times too few samples.** Working walks used 1e8 to 1e9 steps; our runs stop at a few
   million, and every one peaked at iteration ~500. On this Mac (~4k steps/s) 1e8 steps is ~7 h; [3] does it
   in 15 min on a rented GPU with off-policy RL (FastSAC / FastTD3).
4. **Fewer reward terms.** [3] walks robustly with under ten (velocity tracking, foot height, default pose, feet
   orientation, alive, upright, action rate); ours has about twenty, several fighting each other.
5. **Nobody reports a < 1 % fall gate under pushes.** The sources report speed, tracking error and survival time
   on hardware. Checked on 2026-12-23 (ROADMAP): our gate 1 is within reach of the reference gait except its tail
   (slopes past 8 deg, 7.5 N pushes), and that tail needs the authority of point 1.

## Proposed order

1. Measure one leg servo (MG996R class) and the hip-yaw servo: step and sine response, deadband, backlash,
   latency, torque-speed. Replace the MEASURE constants.
2. Rework the policy: absolute targets (bounded by joint limits), a reference only through an imitation term,
   a reward of < 10 terms, discount 0.97. Keep the quasi-static gait as the reference to start from.
3. Train to 1e8 steps: overnight on AC power, or one rented GPU with MJX.
4. Hardware first, gates second: the reference gait on the real robot, then the policy.

## Sources
1. Haarnoja et al., Learning Agile Soccer Skills for a Bipedal Robot with Deep RL, Science Robotics 2024,
   https://arxiv.org/abs/2304.13653
2. Shi et al., ToddlerBot: Open-Source ML-Compatible Humanoid Platform for Loco-Manipulation, CoRL 2025,
   https://arxiv.org/abs/2502.00893
3. Seo et al., Learning Sim-to-Real Humanoid Locomotion in 15 Minutes, 2025, https://arxiv.org/abs/2512.01996
4. Gu et al., Humanoid-Gym: RL for Humanoid Robot with Zero-Shot Sim2Real Transfer, 2024,
   https://arxiv.org/abs/2404.05695

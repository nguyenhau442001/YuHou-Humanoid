#!/usr/bin/env python3
"""The numbers of the RL task, apart from the code that uses them: reward weights in two groups (yuhou_rl_reward)
and randomization ranges (yuhou_rl_randomize). Tune here."""

# Reward, task group: what the policy is paid for. Speeds are scored in units of io.V_REF and io.W_REF.
REWARD_TASK = {
    "lin_vel": 1.5,             # forward speed, made of:
    "vel_track": 2.5,           # exp(-err^2) tracking of the step-averaged vx
    "vel_progress": 1.2,        # progress toward the command, -0.5..1 of it
    "ang_vel": 0.8,             # exp(-err^2) tracking of wz
    "lat_vel": 1.5,             # vy, when a sidestep is commanded: vel_track and vel_progress, as vx
    "alive": 1.0,
}

# Reward, style group: how the robot moves. Positive: exp kernels paid; negative: penalties.
REWARD_STYLE = {
    "upright": 1.5,             # exp(-(pitch err^2 + roll err^2) / 0.025)
    "height": 1.0,              # exp(-(base z - nominal)^2 / 0.002)
    "clearance": 0.4,           # swing foot above half the gait's lift
    "lateral_sway": -0.5,       # bounded sideways speed, when no sidestep is commanded
    "action_rate": -0.08,
    "action_mag": -0.05,
    "roll_tilt": -0.50,
    "roll_vel": -0.05,
    "pitch_tilt": -0.40,
    "pitch_vel": -0.05,
    "straight_y": -3.5,         # drift off the start line, when walking straight
    "straight_yaw": -1.2,
    "posture": 1.0,             # exp(-mean((joint - reference command) / POSTURE_STD)^2), all 20 joints
    "foot_slip": -0.05,         # horizontal speed of the feet that bear weight, in V_REF
    "stand_still": -1.0,        # command ~0: share of feet off the floor + 1 - exp(-mean((joint - stand) / 0.05)^2)
}
CONTACT_N = 1.0                 # N: a foot bears weight above this normal force (heel + toe pads)

# Reward, minimal set (--reward minimal; after Seo et al. 2025): replaces both groups above, FALL stays.
# lin_vel and ang_vel pay 0 until one whole gait cycle (2 T_STEP) has passed since the reset.
REWARD_MINIMAL = {
    "lin_vel": 2.0,             # exp(-|(vx, vy) over the last gait cycle - command|^2 / (lin_sigma V_REF)^2)
    "ang_vel": 1.0,             # exp(-(wz over the last gait cycle - command)^2 / W_REF^2)
    "foot_height": 1.0,         # exp(-((sole z gap - reference's planned gap) / (0.5 LIFT))^2)
    "posture": 1.5,             # imitation of the reference gait, as "posture" above (stands to the default pose)
    "feet": -1.0,               # soles' tilt (rad^2, summed) + crossing (share of HIP_Y the feet come too close)
    "alive": 1.0,
    "upright": 1.0,             # as "upright" above (slope and the reference's roll allowed)
    "action_rate": -0.05,       # sum((action - previous action)^2)
    # Walk These Ways (Margolis & Agrawal 2022) feet_slip, linear in speed as eval_yuhou_policy's slip criterion: the
    # summed horizontal speed (V_REF) of the feet bearing weight. Eval's zero-score slip (40 mm/s) on the ~1.3 stance
    # feet of the dynamic gait (0.21 V_REF) costs 0.32 a step, a tenth of lin_vel + ang_vel; s15 gen 0 (10 mm/s) 0.08.
    "feet_slip": -1.5,
    # Walk These Ways action_smoothness_2 (also Humanoid-Gym, Gu et al. 2024): sum over the 12 leg actions of
    # (a_t - 2 a_t-1 + a_t-2)^2, a high-pass of power gain 16 sin^4(pi f dt): 0.15 at 5 Hz, 0.004 at 1 Hz, so it
    # bites above eval_gates' 5 Hz chatter band and leaves the gait. Policy means (12 eps): s15 gen 0 at 0.19 deg
    # RMS above 5 Hz reads 0.019, gen 2 at 0.44 deg (gate 0.25) 0.055. Exploration (std 0.1) adds 6 std^2 x 12 =
    # 0.72, a step cost of 0.72 (~10 % of the step's reward, the share legged_gym's action_rate takes at std 1).
    "action_smooth": -1.0,
    # legged_gym _reward_stand_still (Rudin et al. 2022): sum |leg joint - reference| (rad) under a command ~0 (every
    # component under 0.1 V_REF / W_REF). Linear, so a small clock-locked sway still costs; s17 gen 3 at stand 0.73.
    "stand_still": -1.0,
    # legged_gym _reward_torque_limits (Rudin et al. 2022): sum over the 12 leg servos of max(|torque| / its stall -
    # TORQUE_SOFT, 0) at the control step's end. s22 gen 0 (sim_dt 4 ms, realism2, 8 eps per command): 0.035 a step
    # walking, half of it the stance hip yaw (MG92B, 3.3 deg off target is its stall), the reference gait 0.001; x 10
    # = 0.35, 5 % of the step's 6.6. Judged by gate 1's servo p99.9 and the hip yaw's share of time at stall.
    "torque_limits": -10.0,
    # legged_gym _reward_ang_vel_xy (Rudin et al. 2022): base roll rate^2 + pitch rate^2 (rad^2/s^2, body frame).
    # s23 gen 0 (realism2, eval_paired seeds): 0.11-0.26 walking, < 0.01 standing; 1.5-2.8 over the ~2 s from a
    # 4.5-5.4 N push toward the stance foot to the fall (fwd_1 seeds 11, 12: a roll rocking that grows +6, -13, +14,
    # -58 deg; seed 11 falls with every servo twice as strong, no servo at stall). x 0.5: 1-2 % of a walking step's ~7,
    # ~1 a step on the way to such a fall (~75 steps, 15 x FALL): a dense credit for damping the rocking.
    "ang_vel_xy": -0.5,
    "lin_sigma": 0.5,          # standing keeps 2 % of lin_vel under a 1 V_REF command, 53 % under 0.4
}

# Posture: how far (rad) each joint may stray from the reference gait's command, by regime. The command sets the
# regime: stand (every component under 0.1 V_REF / W_REF), run (|vx| over RUN_VX V_REF), else walk. The leg
# residual reaches ACTION_SCALE (0.08 rad), the arms 1.5 times that; the servo sag the command carries is
# <= 0.012 rad (2026-12-19), well inside every std.
RUN_VX = 1.2
POSTURE_STD = {
    "stand": {j: 0.05 for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll",
                                "shoulder_pitch", "shoulder_roll", "elbow", "neck_yaw", "head_pitch")},
    "walk": {"hip_yaw": 0.05, "hip_roll": 0.06, "hip_pitch": 0.10, "knee": 0.10, "ankle_pitch": 0.08,
             "ankle_roll": 0.04, "shoulder_pitch": 0.12, "shoulder_roll": 0.06, "elbow": 0.10, "neck_yaw": 0.08,
             "head_pitch": 0.08},
    "run": {"hip_yaw": 0.08, "hip_roll": 0.09, "hip_pitch": 0.15, "knee": 0.15, "ankle_pitch": 0.12,
            "ankle_roll": 0.06, "shoulder_pitch": 0.18, "shoulder_roll": 0.09, "elbow": 0.15, "neck_yaw": 0.10,
            "head_pitch": 0.10},
}
FALL = -5.0                     # the reward of the step that ends in a fall

# Command curriculum (--cmd-curriculum): every sampled speed is scaled by scale_start at command level 0, rising to
# 1 at level 1. The level climbs after the randomization level reaches 1, by the same fall-rate rule.
COMMAND = {"scale_start": 0.6}

# Randomization: (probability per episode, range). Every range is pulled toward nominal by dr_level.
RANDOMIZE = {
    "friction": (0.2, 1.2),             # floor sliding friction
    "drop_prob": 0.45,                  # spawn dropped and tilted
    "drop_m": (0.01, 0.06),
    "drop_tilt_rad": 0.20,              # +- pitch and roll
    "slope_prob": 0.30,
    "slope_deg": 10.0,                  # +-
    "payload_prob": 0.30,
    "payload_kg": (0.05, 0.25),         # on the base
    "torque_sag_prob": 0.25,
    "torque_sag": 0.75,                 # force range scaled down to this
    "torque_scale2": (0.75, 1.05),      # realism2: stall torque scale per joint, every episode
    "obs_delay_s": (0.005, 0.015),      # realism2: IMU and pot readings this old (s), per episode
    "hurdle_prob": 0.45,
    "push_interval_s": (5.0, 6.0),      # one push every so often (the trainer's --perturb-prob > 0 turns it on)
    "push_n": (1.0, 7.5),
    "push_steps": (2, 5),               # duration, control steps (upper bound excluded)
    "kick_interval_s": (3.0, 5.0),      # --push-kick: one base velocity kick every so often instead of the push
}

# Terrain (--terrain, yuhou_rl_terrain): the floor a heightfield redrawn every episode, kinds by probability. Ranges
# run from [0] at difficulty 0 to [1] at 1 (difficulty = the robot's terrain level x the randomization level).
TERRAIN = {
    "kinds": {"flat": 0.15, "rough": 0.25, "ramp": 0.35, "cross": 0.25},
    "slope_deg": (3.0, 10.0),           # ramp and cross slope
    "bump_m": (0.002, 0.008),           # under the dynamic gait's 15 mm swing lift
    "size_m": 8.0,                      # square field, the spawn at its centre
    "cell_m": 0.10,                     # grid (legged_gym's horizontal scale); finer multiplies the foot contacts
    "pad_m": 0.30,                      # flat spawn pad, half width
    "ramp_m": 0.8,                      # ramp run, then a plateau top_m long, then the ramp back
    "top_m": 0.4,
    "twist_m": 0.3,                     # the cross slope fades in over this length past the pad
    "level_step": 0.1,                  # curriculum: per episode survived (+) or fallen (-)
    "random_level": 0.1,                # chance per episode of a random level instead
}

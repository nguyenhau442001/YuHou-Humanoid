#!/usr/bin/env python3
"""The numbers of the RL task, apart from the code that uses them: reward weights in two groups (yuhou_rl_reward)
and randomization ranges (yuhou_rl_randomize). Tune here."""

# Reward, task group: what the policy is paid for. Speeds are scored in units of io.V_REF and io.W_REF.
REWARD_TASK = {
    "lin_vel": 1.5,             # forward speed, made of:
    "vel_track": 2.5,           # exp(-err^2) tracking of the step-averaged vx
    "vel_progress": 1.2,        # progress toward the command, -0.5..1 of it
    "ang_vel": 0.8,             # exp(-err^2) tracking of wz
    "lat_vel": 1.0,             # exp(-err^2) tracking of vy, when a sidestep is commanded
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
}
FALL = -5.0                     # the reward of the step that ends in a fall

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
    "rough_prob": 0.45,
    "rough_m": (0.004, 0.014),
    "hurdle_prob": 0.45,
    "push_n": (1.0, 7.5),               # per control step with the trainer's --perturb-prob
    "push_steps": (2, 5),               # duration, control steps (upper bound excluded)
}

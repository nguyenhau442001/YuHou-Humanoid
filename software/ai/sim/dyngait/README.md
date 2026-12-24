# Dynamic reference gait (LIPM / ZMP)

`yuhou_dyngait.reference(t, command)` returns the 12 leg targets in `io.LEG_JOINTS` order, the same call as
`yuhou_policy_io.reference`; `targets()` adds the arms (swing opposite to the legs). The CoM is the bounded LIPM
solution for a heel-to-toe ZMP, 0.45 s steps, 20 % double support, 15 mm swing lift, pelvis 0.255 m.
Envelope: up to 0.244 m/s forward (12× the quasi-static gait), 0.067 m/s sideways, 0.556 rad/s turning; the limit
is joint speed (≈ 70 % of servo no-load at V_MAX), not torque.

    python3 check_dyngait.py --envelope     # step time × length vs servo torque-speed and ZMP margin
    python3 check_dyngait.py --validate     # open loop in the twin, realism on, with and without DR
    python3 check_dyngait.py --frames DIR   # frame strip and GIF

Training uses it with `train_yuhou_ppo.py --gait dynamic` (the ONNX metadata records the gait; the default stays `quasi`).

# Training runs

Every run trains from a detached worktree at a tag (`/Users/haunguyen/GitHub/YuHou-runs/<run>`, `runs/` symlinked).
Scores are the fixed ten-criterion evaluation (`eval_yuhou_policy.py`, 64 episodes, DR 1.0, seed 0) unless a gate
evaluation is named. Scores from different code versions are not comparable; the tag says which code scored it.

| Run | Tag | Change tested | Result | Status |
|---|---|---|---|---|
| s3_omni | (before the tags) | omnidirectional commands, transformer era | composite 66.2 (fall 84.4, vx 53.7, vy 61.0, wz 6.5, slip 56.0, push 50, slope 50) on `feat/rl-eval-10`; 66.0 on `feat/rl-f2-stand-still` | teacher |
| s4_mlp512 | (before the tags) | MLP 512-256-128 | @3000: fall 0.141, track (0.35, 0.55, 0.71) V_REF, slip 11.4 mm/s on `feat/rl-r4-f1` | stopped at 3001 |
| s5_r3 | `feat/rl-posture-slip` | posture and slip rewards, old push regime | DR stuck at 0.7 from iteration 500, clip 0.43-0.5 at lr 3e-4 | stopped at 3463 |
| s6_f2_nopush | `feat/rl-f2-stand-still` | F2, distill 300 from s3, lr 1e-4, no pushes (omitted by mistake) | gen 0 (iter 800): composite 71.3 | stopped |
| s6_f2 | `feat/rl-f2-stand-still` | as above with `--perturb-prob 0.06` | gen 0 (iter 800): composite 69.9 (fall 85.9, push 33.3, slope 50; training fall rate 0.156) | stopped at 1146 (M0): trained before the deadband and kv-per-stall servo model |
| s7_a080 | `fix/rl-gate-start-standing` | R6 A/B arm A: action scale 0.08, from scratch, 4 workers | composite 70.3 / 70.8 / 70.1 / 68.5 (gens 0-3); gate 1 gen 2: falls 8-35 %, 141 in 1000, chatter 0.66 deg | stopped by the regression rule (wz 53.9 -> 37.1) |
| s7_b057 | `fix/rl-gate-start-standing` | R6 A/B arm B: action scale 0.057 | composite 76.8 / 73.0 / 71.7; gate 1 gen 2: falls 7-29 %, 110 in 1000, fwd tracking 0.14 V_REF, chatter 0.43 deg | winner; stopped by the regression rule (slope 87.5 -> 50, 8 episodes) |
| s8_sidestep | `feat/rl-sidestep-reward` | s7_b057 with vy paid as vx under a sidestep command | composite 76.4 / 70.6; gate 1 gen 0 against s7_b057 gen 0: falls 82 vs 102 in 1000, chatter 0.08 vs 0.19 deg (passes), sidestep still not learned (side_l 0.47 vs 0.45 V_REF) | stopped at 1100 for s10's CPU; s9 carries the change |
| s9_imu_slope | `fix/rl-imu-slope` | s8 with the IMU seeing slopes | composite 77.0 (gen 0, best so far); gate 1 gen 0: 105 falls in 1000 (reference gait 81) | stopped at ~650 by the owner (feasibility first) |
| s10_batch16k | `fix/rl-imu-slope` | s9 with 256 envs (16k samples an iteration, was 4k), generations of 125 iterations (same samples) | composite 75.1 (gen 0) | stopped at ~150 (battery). Control: s9. Every run so far peaks at iteration ~500, when the curriculum tops out, and its training reward stays flat after |

Command of s6_f2:

```bash
python3 software/ros2/src/humanoid_control/scripts/train_campaign.py --tag feat/rl-f2-stand-still --name s6_f2 \
  --teacher software/ai/runs/s3_omni/policy_latest.onnx --distill-iters 300 -- --arch mlp --privileged-critic \
  --perception --residual --domain-rand --perturb-prob 0.06 --dr-curriculum --dr-start 0.2 --cmd-curriculum \
  --gpu-learner --num-envs 64 --workers 9 --constant-lr --lr 1e-4
```

# Servo and sensor identification: bench protocol (2026-12-23)

Replaces the guesses marked MEASURE in `sim_realism.py` (and `KP_PER_NM`, `KV_PER_NM`, `ARMATURE`) with numbers,
as ToddlerBot / Open Duck do (see [LITERATURE.md](LITERATURE.md)). Servos per `hardware.py`: DS3218 1.961 N.m (hip
roll/pitch, ankles), DS3225 2.157 N.m (knee), MG90S 0.216 N.m (hip yaw). Logs come from `yuhou_link.py monitor
--csv` (State at 100 Hz: q_cmd, raw mux ADC, INA226, MPU6050) with no firmware change.

## Kit (~270k VND)
Servo clamped at a table edge (axis horizontal for gravity load, vertical for inertia only); a 40 mm drum on the
horn with line and weighed masses (constant torque m g r; 10 mm drum for the MG90S); a lever with clamp-on masses
(known inertia); an AS5600 magnetic encoder in analog mode on a free mux input (output shaft angle outside the
servo loop); a laser pointer on the lever at 2 m (0.03 deg); a 10 kg luggage scale (stall); optional logic
analyzer on UART RX and PWM (latency split). Keep large errors under 0.4 s (the 15 deg / 500 ms JAM fault).

## Experiments, by impact on the current failures
| | What | Signal | Fit -> constant |
|---|---|---|---|
| E1 | static stiffness and load hysteresis | drum load staircase 0 -> +-0.6 stall and back, 3 angles | delta = tau/kp + s db/2 - s b Fc/kp (lstsq) -> KP_PER_NM, DEADBAND, FRICTION; also limp breakaway, pot vs rail voltage |
| E2 | end-to-end latency | 100 random-phase +-8 deg steps as 20 ms Traj points (as the node sends), 100 with 5 ms | clock alignment by lower envelope, FOPDT dead time, replay through Realism -> LATENCY (p5, p95) and its parts; PCA quantization (0.44 deg a count) |
| E3 | torque-speed, stall at 6.0 and 5.6 V | 90 deg steps lifting / lowering 0-0.65 stall; scale stall | v = w0 (1 - tau/tau_s); I = I0 + tau/Kt -> stall, w0 (to mech-cad), torque from current |
| E4 | dynamics | log chirp 0.3-12 Hz, 3 and 6 deg, two inertias; steps | Welch H(jw), fit kp e^-jwT / (-J w^2 + j w c + kp) -> ARMATURE, KV_PER_NM |
| E5 | play | reverse in single PCA counts; flip the load +-0.1 stall | R - (db + 2 Fc/kp) -> BACKLASH; AS5600 minus pot -> horn/spline play |
| E6 | pots | 60 s holds (limp, powered, loaded); 9-angle check vs AS5600 | POT_NOISE (and its autocorrelation), POT_LSB, POT_OFFSET, nonlinearity |
| E7 | global fit, ToddlerBot style | 1-joint MJCF + Realism replaying the logged PWM series | CMA-ES then least squares on E1-E5; held out: reference-gait ankle and hip-roll streams under their rms load; target <= 1.3 deg RMS |
| E8 | IMU (assembled robot) | six-face accel calibration; level-plate tilt with a 180 deg flip; 1 h rest and harness walking | accel offset (50 mg = 3 deg of slope), IMU_TILT, gyro noise / bias / walk (Allan) |
| E9 | FSR402 | 0-15 N load steps up and down, re-seated 5x, 10 min hold | gain, offset, hysteresis, noise, drift |
| E10 | VL53L0X | wall at 0.1-1.2 m, two surfaces | gain, noise, drop |

Units: one DS3218 through E1-E7; one DS3225, one MG90S and two more DS3218 through E1, E3 (spread -> RAND ranges at
+-2 sigma). About 2.5 days for the first servo.

Which constants decide which failure: the weight shift falling short -> E1, E3, E5; downhill -> E1, E3, E8 (the
accelerometer offset is the size of the 8 vs 10 deg boundary); pushes -> E2, E3, E4.

## Model gaps the bench will expose (not yet in the sim)
1. Command quantization: 4.88 us a PCA9685 count at 50 Hz = 0.44 deg on the legs, the size of DEADBAND.
2. The command path is a 20 ms MCU ramp then a 50 Hz sample-and-hold, not a pure delay.
3. No sensor-side delay (pot scan, State at 100 Hz, IMU DLPF ~5 ms, ROS hop).
4. Backlash sits on the command in the sim; real gear play is inside the pot loop (E5 decides).
5. The pot may read the servo rail voltage (E1 side check).

Scripts to write when the bench exists (software/ai/sim/sysid/): `bench_run.py` (signals through `yuhou_link`),
`fit_bench.py` (E1-E6 closed forms with bootstrap intervals), `fit_sim.py` (E7).

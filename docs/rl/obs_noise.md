# Actor observation: noise model of every channel

Rule (ROADMAP M2): every channel the actor reads has a noise model, or it is exact on the robot too, or it moves
to the critic. Channels from `OBS_64_NAMES` (`yuhou_policy_io.py`); models in `sim_realism.py` (on with
`domain_rand`, or `realism=True`). `test_yuhou_rl.py::test_every_sensor_channel_of_the_actor_is_noisy` checks that
each sensor channel below changes over 60 reads of one physics state, and that the exact ones do not.

| obs | Channels | Source on the robot | Model in sim | Constants |
|---|---|---|---|---|
| 0-2 | projected gravity | MPU6050 accelerometer, torso | mounting tilt per episode, white noise, renormalised | IMU_TILT 1 deg, GRAVITY_NOISE 0.02 |
| 3-5 | gyro | MPU6050 gyro | the same mounting tilt, white noise + start bias + bias random walk | GYRO_NOISE 0.01 rad/s, GYRO_BIAS 0.01, GYRO_WALK 0.002 |
| 6 | vertical acceleration | MPU6050 accelerometer z | white noise | ACC_NOISE 0.3 m/s^2 |
| 7-18 | leg joint position error | 12 servo pots, 12-bit ADC via mux | noise, calibration offset per joint and episode, 12-bit quantisation | POT_NOISE 0.3 deg, POT_OFFSET 1 deg, POT_LSB 270/4096 deg |
| 19-30 | leg joint velocity | difference of the pot readings | the difference of the noisy, quantised pots (as on the robot) | (from the pots) |
| 31-34 | arm targets sent | the robot's own command (arm servos have no pot) | exact by nature | - |
| 35-46 | previous leg action | the policy's own output | exact by nature | - |
| 47-49 | velocity command | operator / planner | exact by nature | - |
| 50-51 | gait clock sin, cos | the node's clock | exact by nature (timing jitter: gate 3) | - |
| 52-55 | FSR402 heel / toe forces | FSR divider, ADC via mux | gain and offset per pad and episode, drift, noise, hysteresis, 0.2 N activation, saturation, dead pad per episode, dropouts | FSR_GAIN 0.7-1.3, FSR_OFFSET 0.3 N, FSR_DRIFT 0.1 N/sqrt(s), FSR_NOISE 0.2 N, FSR_HYST 0.5 N, FSR_DEAD 0.05, FSR_DROP 0.01 |
| 56 | VL53L0X distance | ToF sensor | gain per episode, noise, dropouts read the maximum range; out of range reads the maximum (as the sensor) | TOF_GAIN 0.97-1.03, TOF_NOISE 0.01 m, TOF_DROP 0.02 |
| 57, 59 | camera target detected, distance | `CameraProxy` on the ToF reading, same code on the robot | 59 carries the ToF noise; 57 is a debounced threshold on it (noise flips it only near 0.8 m); deterministic proxy until a detector exists | - |
| 58 | camera target angle | `CameraProxy`: always 0 on the robot too | constant 0, no sim-to-real gap (like the reserved channels) | - |
| 60-63 | reserved | read 0 on the robot | 0 (INA226 and NTC models unverified: the critic gets them) | - |

Not modelled yet (known gaps, none on an actor channel): sensor read latency (the 10-30 ms latency is on the
commands), IMU vibration spectra beyond white noise, pot nonlinearity over the 270 deg
track. All MEASURE values are replaced by the P0 bench identification (gate 4, out of scope here).

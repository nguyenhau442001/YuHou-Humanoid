#!/usr/bin/env python3
"""Projected gravity (obs[0..2]) from the MPU6050's raw accelerometer and gyro: the robot has no orientation sensor.

The MPU6050 gives specific force f (m/s^2, +9.81 on z at rest) and angular rate w (rad/s) in imu_link, nothing else
(no DMP, no magnetometer). The policy wants the unit gravity vector g in imu_link, which is yaw-free, so only roll
and pitch have to be estimated and the missing magnetometer does not matter here.

Method: the nonlinear complementary filter of Mahony, Hamel and Pflimlin (IEEE TAC 2008), in its reduced-attitude
form on the unit sphere (the state is g itself, 2 DOF). An optional gate scales the accelerometer gain down as |f|
leaves 1 g (Valenti, Dryanovski and Xiao, Sensors 2015). It is off by default: in the MuJoCo twin with the s22 gait
(eval_attitude.py, 100 episodes) gating at 15 % raised the tilt error RMS from 1.67 to 2.44 deg, since |f| leaves the
band for much of each step and the biased gyro then carries the estimate; the 44 Hz DLPF and the low kp already
reject the foot-strike spikes.

    g' = g x w_c,   w_c = w + kp * gate(|f|) * e + b,   b' = ki * gate * e,   e = g_meas x g,   g_meas = -f / |f|

The gyro integration alone would keep g; the error term turns g towards the measured direction, and the integral
b cancels the roll and pitch part of the gyro bias (the yaw part is unobservable from gravity and does not enter g).
Runs at the IMU rate (200 Hz on the STM32); the same few lines port to software/core for the MCU.
"""
import numpy as np

G0 = 9.80665
KP, KI = 1.0, 0.05           # rad/s per unit error: kp sets the crossover (~0.16 Hz), ki the bias tracking
GATE = np.inf                # |f| more than this share away from 1 g: the accelerometer weight falls to 0 (off)
ACC_RANGE = 2 * G0           # MPU6050 FS_SEL defaults the firmware leaves set (registers 0x1B, 0x1C never written)
GYRO_RANGE = np.radians(250.0)


class GravityFilter:
    def __init__(self, kp=KP, ki=KI, gate=GATE, acc_range=ACC_RANGE, gyro_range=GYRO_RANGE):
        self.kp, self.ki, self.gate, self.acc_range, self.gyro_range = kp, ki, gate, acc_range, gyro_range
        self.g, self.b, self.started = np.array([0.0, 0.0, -1.0]), np.zeros(3), False

    def reset(self, f=None, g=None):
        """Start from a known gravity direction g, else from the accelerometer f (the robot is still at power-up),
        else upright (the next update then starts from its f)."""
        self.b[:] = 0.0
        self.g = np.asarray(g, float) / np.linalg.norm(g) if g is not None else \
            -np.asarray(f, float) / np.linalg.norm(f) if f is not None else np.array([0.0, 0.0, -1.0])
        self.started = g is not None or f is not None

    def update(self, f, w, dt):
        """One IMU sample: f specific force (m/s^2), w angular rate (rad/s), both imu_link. Returns unit g."""
        f = np.clip(np.asarray(f, float), -self.acc_range, self.acc_range)     # the sensor saturates
        w = np.clip(np.asarray(w, float), -self.gyro_range, self.gyro_range)
        if not self.started:
            self.reset(f)
        n = np.linalg.norm(f)
        k = max(0.0, 1.0 - abs(n / G0 - 1.0) / self.gate) if n > 1e-6 else 0.0
        e = np.cross(-f / n, self.g) * k if k > 0.0 else np.zeros(3)
        self.b += self.ki * e * dt
        wc = w + self.kp * e + self.b
        # exact rotation of g by -wc dt (Rodrigues): the norm stays 1 without a renormalisation drift
        th = np.linalg.norm(wc) * dt
        if th > 1e-12:
            u = wc / np.linalg.norm(wc)
            self.g = self.g * np.cos(th) + np.cross(self.g, u) * np.sin(th) + u * np.dot(u, self.g) * (1 - np.cos(th))
        self.g /= np.linalg.norm(self.g)
        return self.g.copy()


def tilt_error_deg(g_est, g_true):
    """Angle between two gravity directions, deg."""
    c = np.dot(g_est, g_true) / (np.linalg.norm(g_est) * np.linalg.norm(g_true))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

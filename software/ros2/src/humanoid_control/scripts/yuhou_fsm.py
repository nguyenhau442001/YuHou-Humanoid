#!/usr/bin/env python3
"""Deploy state machine of the YuHou policy, without ROS (yuhou_rl_node and the sim2sim harness run it).

    PASSIVE --request("fixstand")--> FIXSTAND --request("policy"), once settled--> POLICY
       ^                                                                             |
       +------ estop() from any state, a fall (tilt > TILT_MAX), request("passive") -+

PASSIVE: every joint target follows the measured angle (a position servo then pushes nothing; on the robot the
firmware may also cut the PWM: `enabled` is False). FIXSTAND: the targets blend from where the joints were to the
standing pose over T_STAND (smoothstep), then hold it; settled once every leg joint is within SETTLE_RAD of it.
POLICY: the PolicyRunner, its clock restarted on entry; it stands by itself at command 0 (F2), so the FSM never
switches on the command. An emergency stop latches PASSIVE until clear_estop().
"""
import numpy as np

import yuhou_gait as gait
import yuhou_policy_io as io

T_STAND = 2.0                  # s: blend to the standing pose
SETTLE_RAD = np.radians(3.0)   # leg joints this close to the stand pose: FIXSTAND is settled
TILT_MAX = np.radians(60.0)    # torso tilt that counts as a fall: back to PASSIVE
PASSIVE, FIXSTAND, POLICY = "passive", "fixstand", "policy"


class RobotFSM:
    def __init__(self, runner, dt=0.02):
        """runner: a yuhou_rl_node.PolicyRunner (step(s) -> 20 targets, reset(), map.q_nominal)."""
        self.runner, self.dt = runner, float(dt)
        self.q_stand = np.asarray(runner.map.q_nominal, float)
        self.leg = [gait.JOINTS.index(j) for j in io.LEG_JOINTS]
        self.state, self.latched, self.t, self.q0, self.settled, self.fallen = PASSIVE, False, 0.0, None, False, False

    def request(self, state):
        """Ask for a state; returns whether it was accepted (POLICY needs a settled FIXSTAND, nothing but
        PASSIVE while the emergency stop is latched)."""
        ok = state == PASSIVE or (not self.latched and (
            (state == FIXSTAND and self.state != POLICY) or (state == POLICY and self.state == FIXSTAND
                                                             and self.settled)))
        if ok and state != self.state:
            self._enter(state)
        return ok

    def estop(self):
        self.latched = True
        self._enter(PASSIVE)

    def clear_estop(self):
        self.latched = False

    def autostart(self):
        """Walk the order by itself (sim, tests): PASSIVE -> FIXSTAND, then POLICY once settled. Never after an
        emergency stop or a fall: those wait for a person."""
        if self.state == PASSIVE and not self.latched and not self.fallen:
            self.request(FIXSTAND)
        elif self.state == FIXSTAND and self.settled:
            self.request(POLICY)

    def _enter(self, state):
        self.state, self.t, self.q0, self.settled = state, 0.0, None, False
        if state == POLICY:
            self.runner.reset()

    def step(self, s):
        """One control period. s: the sensor dict of PolicyRunner.step. Returns (20 joint targets, enabled)."""
        q = np.asarray(s["q"], float)
        if self.state != PASSIVE and np.arccos(np.clip(-s["gravity"][2] / np.linalg.norm(s["gravity"]), -1, 1)) \
                > TILT_MAX:
            self._enter(PASSIVE)                                     # fallen: stop pushing
            self.fallen = True
        if self.state == PASSIVE:
            return q.copy(), False
        self.t += self.dt
        if self.state == FIXSTAND:
            self.q0 = q.copy() if self.q0 is None else self.q0
            u = min(self.t / T_STAND, 1.0)
            w = u * u * (3 - 2 * u)
            self.settled = u >= 1.0 and bool(np.all(np.abs(q[self.leg] - self.q_stand[self.leg]) < SETTLE_RAD))
            return self.q0 + w * (self.q_stand - self.q0), True
        return self.runner.step(s), True

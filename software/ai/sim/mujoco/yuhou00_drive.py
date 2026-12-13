#!/usr/bin/env python3
"""Drive YuHou-00 in MuJoCo without ROS: a command (vx, vy, wz) -> 20 joint targets at 50 Hz -> YuHou00Sim.

The same pipeline as yuhou00_mujoco_bridge.py + yuhou00_rl_node.py, in one process:
    --model policy.onnx   PolicyRunner from yuhou00_rl_node.py (observation, ActionMap and settings from the file)
    no model              the policy's residual base with zero action: the reference gait io.reference(), stride
                          from vx (forward and back). It turns left only and does not step sideways: that is
                          what yuhou00_gait plans; a trained policy adds the rest.
Below 20 % of the reference speed the reference gait freezes in its current pose (it is quasi-static); a policy
goes back to the standing pose and restarts its clock, as the node does.

    mjpython sim/mujoco/yuhou00_drive.py                 # viewer; gamepad (hold LB / L1) or arrow keys, X = stop
    mjpython sim/mujoco/yuhou00_drive.py --model p.onnx  # the same with a trained policy (macOS: mjpython)
    python3 sim/mujoco/yuhou00_drive.py --check          # headless: walk 6 s at V_REF, print distance and tilt
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE
while REPO.parent != REPO and not (REPO / ".git").exists() and not (REPO / "AGENTS.md").exists():
    REPO = REPO.parent
sys.path.insert(0, str(REPO / "software" / "ros2" / "src" / "humanoid_control" / "scripts"))
import yuhou00_gait as gait  # noqa: E402
import yuhou00_mujoco as mm  # noqa: E402
import yuhou00_policy_io as io  # noqa: E402
import yuhou00_rl_node as rl  # noqa: E402


def sim_state(sim, command):
    """The sensor dict PolicyRunner.observe() reads, filled from the sim the way the bridge's topics fill it."""
    acc, gyro, (w, x, y, z) = sim.imu()
    return dict(q=sim.joint_positions(), dq=sim.joint_velocities(), effort=sim.joint_efforts(),
                gravity=rl.quat_to_rot_matrix(x, y, z, w).T @ np.array([0.0, 0.0, -1.0]),
                gyro=np.asarray(gyro), acc_z=float(acc[2]), foot_forces=np.asarray(sim.foot_forces(), float),
                tof_m=min(float(sim.tof_range()), io.TOF_MAX), command=np.asarray(command, float))


def moving(c):
    """The rl_node's test: does the command ask the gait to run?"""
    return abs(c[0]) > 0.2 * io.V_REF or abs(c[1]) > 0.2 * io.V_REF or abs(c[2]) > 0.2 * io.W_REF


class Controller:
    """Command + sensors -> 20 joint targets, one call per control period (io.CONTROL_DT)."""

    def __init__(self, model_path=None):
        if model_path:
            import onnxruntime as ort
            self.runner = rl.PolicyRunner(ort.InferenceSession(str(model_path)))
            self.map, self.dt = self.runner.map, self.runner.meta["control_dt"]
        else:
            self.runner = None
            self.map, self.dt = io.ActionMap(residual=True, straight_line=True), io.CONTROL_DT
        self.t, self.walking = 0.0, False
        self.q_last = self.map.q_nominal.copy()
        self.name = Path(model_path).name if model_path else "reference gait (zero action)"

    def __call__(self, s):
        if self.runner:
            return self._policy(s)
        # Reference gait: quasi-static, the CoM is over the support at every instant, so a stop freezes the gait
        # clock and holds the pose. Jumping back to the standing pose drags the split feet: 9-11 deg of yaw per
        # stop in the twin, against 0.5 deg when frozen.
        if moving(s["command"]):
            self.q_last = self.map(np.zeros(12), self.t, s["command"])
            self.t += self.dt
        return self.q_last.copy()

    def _policy(self, s):
        if not moving(s["command"]):                    # as yuhou00_rl_node: stand, restart the clock
            if self.walking:
                self.walking = False
                self.runner.reset()
            return self.map.q_nominal.copy()
        self.walking = True
        return self.runner.step(s)


class Drive:
    """YuHou00Sim + Controller: tick(command) advances the physics by one control period."""

    def __init__(self, model_path=None, sim=None):
        self.sim = sim or mm.YuHou00Sim(mm.cad_mjcf())
        self.ctrl = Controller(model_path)
        self.steps = max(1, int(round(self.ctrl.dt / self.sim.model.opt.timestep)))
        self.reset()

    def reset(self):
        self.sim.reset(pose=gait.crouch_pose(1.0)[0])
        self.sim.set_target(self.ctrl.map.q_nominal)
        self.ctrl.t, self.ctrl.walking, self.ctrl.q_last = 0.0, False, self.ctrl.map.q_nominal.copy()
        self.ctrl.map.reset()
        if self.ctrl.runner:
            self.ctrl.runner.reset()

    def tick(self, command):
        self.sim.set_target(self.ctrl(sim_state(self.sim, command)))
        self.sim.step(self.steps)

    def fallen(self):
        return self.sim.tilt() > math.radians(45)


def check(model_path=None, seconds=6.0, vx=io.V_REF):
    d = Drive(model_path)
    for _ in range(int(1.0 / d.ctrl.dt)):              # settle 1 s standing
        d.tick((0.0, 0.0, 0.0))
    x0 = d.sim.base_pose()[0]
    tilt = 0.0
    for _ in range(int(seconds / d.ctrl.dt)):
        d.tick((vx, 0.0, 0.0))
        tilt = max(tilt, d.sim.tilt())
    dx = d.sim.base_pose()[0] - x0
    print(f"{d.ctrl.name}: vx {vx * 1e3:.1f} mm/s for {seconds:.0f} s -> moved x {dx[0] * 1e3:+.0f} mm, "
          f"y {dx[1] * 1e3:+.0f} mm, max tilt {math.degrees(tilt):.1f} deg, fallen {d.fallen()}")
    return dx, tilt, d.fallen()


class Keyboard:
    """The MuJoCo viewer reports key presses only, no releases, so the keys move a virtual stick in quarter steps
    and X centres it. Its output has joy_node's layout, dead man held, so Teleop treats it like a gamepad."""
    UP, DOWN, LEFT, RIGHT = 265, 264, 263, 262            # GLFW key codes
    STEP = 0.25

    def __init__(self, cfg):
        self.cfg, self.vx, self.wz = cfg, 0.0, 0.0

    def press(self, key):
        if key in (ord('x'), ord('X')):
            self.vx = self.wz = 0.0
            return True
        d = {self.UP: (1, 0), self.DOWN: (-1, 0), self.LEFT: (0, 1), self.RIGHT: (0, -1)}.get(key)
        if d is None:
            return False
        self.vx = max(-1.0, min(1.0, self.vx + d[0] * self.STEP))
        self.wz = max(-1.0, min(1.0, self.wz + d[1] * self.STEP))
        return True

    def read(self):
        c = self.cfg
        axes = [0.0] * 6
        axes[c["axis_vx"]], axes[c["axis_wz"]] = self.vx, self.wz
        buttons = [0] * 21
        buttons[c["deadman"]] = 1
        return axes, buttons


def view(model_path=None, gamepad=True):
    """Viewer + teleop: a gamepad when one is connected (hold LB / L1), else the arrow keys (X = stop)."""
    import time

    import mujoco.viewer
    import yuhou00_teleop as tp
    import yuhou00_viewer as yv

    d, cfg = Drive(model_path), dict(tp.DEFAULTS)
    teleop, keys = tp.Teleop(cfg), Keyboard(cfg)
    pad = None
    if gamepad:
        try:
            pad = tp.SdlGamepad()
        except (ImportError, RuntimeError) as e:          # no pysdl2: keyboard only
            print(f"gamepad off ({e}); pip install pysdl2 pysdl2-dll")
    print(f"{d.ctrl.name}. Arrow keys: up/down speed, left/right turn, X stop. Gamepad: hold LB / L1.")

    with mujoco.viewer.launch_passive(d.sim.model, d.sim.data, key_callback=keys.press) as v:
        v.opt.geomgroup[0] = 0                            # hide the collision boxes
        yv.configure_camera(v, d.sim.model, False)
        wall0, sim0, last_print = time.monotonic(), d.sim.time, 0.0
        while v.is_running():
            now = time.monotonic() - wall0
            joy = pad.read() if pad else None
            teleop.on_joy(*(joy or keys.read()), now)
            cmd = teleop.tick(now, d.ctrl.dt)
            with v.lock():
                d.tick(cmd)
            v.cam.lookat[:] = d.sim.base_pose()[0] + [0, 0, 0.03]
            v.sync()
            if now - last_print > 0.25:
                src = pad.name() if joy else "keyboard"
                print(f"\r{src[:16]:16s} vx {cmd[0] * 1e3:+5.1f} mm/s  vy {cmd[1] * 1e3:+5.1f} mm/s  "
                      f"wz {math.degrees(cmd[2]):+5.2f} deg/s  tilt {math.degrees(d.sim.tilt()):4.1f} deg ",
                      end="", flush=True)
                last_print = now
            time.sleep(max(0.0, (d.sim.time - sim0) - (time.monotonic() - wall0)))
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", help="ONNX policy trained on yuhou00_cad (default: reference gait)")
    ap.add_argument("--check", action="store_true", help="headless walk test")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--no-gamepad", action="store_true", help="keyboard only")
    a = ap.parse_args()
    if a.check:
        check(a.model, a.seconds)
    else:
        view(a.model, not a.no_gamepad)


if __name__ == "__main__":
    main()

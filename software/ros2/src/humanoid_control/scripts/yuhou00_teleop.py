#!/usr/bin/env python3
"""Gamepad teleop for YuHou-00: stick -> (vx, vy, wz), with a dead-man button, a stick dead zone, the speed range
the policy was trained on, an acceleration limit and a stop when the gamepad goes quiet.

Two modes, one logic (class Teleop) and one button map:
    --mode ros     /joy -> /cmd_vel (default when rclpy is installed)
    --mode local   no ROS: reads the gamepad itself through SDL2 (pip install pysdl2 pysdl2-dll), the library
                   joy_node uses, so axes and buttons come in the same order. Prints the command; other Python
                   code (a MuJoCo loop) imports Teleop and SdlGamepad and calls them each tick.

ROS mode subscribes:
    /joy        sensor_msgs/Joy (joy_node, SDL2 game-controller order: Xbox, PlayStation and 8BitDo pads alike)
Publishes:
    /cmd_vel    geometry_msgs/Twist at `rate` Hz: linear.x, linear.y (m/s), angular.z (rad/s)

Default mapping (joy_node on Jazzy; up and left are +1):
    hold LB / L1 (button 9)       dead man: release it and the command ramps to zero
    left stick up/down (axis 1)   forward / back
    left stick left/right (axis 0) sideways
    right stick left/right (axis 2) turn (left = counter-clockwise)

    ros2 run joy joy_node &
    ros2 run humanoid_control yuhou00_teleop.py
    python3 yuhou00_teleop.py --mode local          # no ROS: check the pad, print the command
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import yuhou00_policy_io as io  # noqa: E402

# Speed range the PPO command sampler covers (yuhou00_rl_env.py): never ask for more than the policy learned.
MAX_FWD, MAX_BACK, MAX_SIDE, MAX_TURN = 1.5 * io.V_REF, 1.0 * io.V_REF, 0.5 * io.V_REF, 1.0 * io.W_REF


def dead_zone(x, dz):
    """0 inside +-dz, then rescaled so the output still reaches +-1 at full stick (no jump at the edge)."""
    if abs(x) <= dz:
        return 0.0
    return (abs(x) - dz) / (1.0 - dz) * (1.0 if x > 0 else -1.0)


def stick_to_cmd(axes, buttons, cfg):
    """One /joy message -> (vx, vy, wz) target. Zero when the dead man is not held or the message is too short."""
    need_axes = max(cfg["axis_vx"], cfg["axis_vy"], cfg["axis_wz"])
    if len(buttons) <= cfg["deadman"] or not buttons[cfg["deadman"]] or len(axes) <= need_axes:
        return 0.0, 0.0, 0.0
    sx = dead_zone(axes[cfg["axis_vx"]], cfg["dead_zone"])
    sy = dead_zone(axes[cfg["axis_vy"]], cfg["dead_zone"])
    sw = dead_zone(axes[cfg["axis_wz"]], cfg["dead_zone"])
    vx = sx * (cfg["max_fwd"] if sx > 0 else cfg["max_back"])
    return vx, sy * cfg["max_side"], sw * cfg["max_turn"]


def ramp(current, target, max_step):
    """Move each component toward its target by at most max_step (the acceleration limit for one tick)."""
    return tuple(c + max(-s, min(s, t - c)) for c, t, s in zip(current, target, max_step))


class Teleop:
    """The node's logic without ROS: feed /joy messages and clock ticks, read the command to publish."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.target = (0.0, 0.0, 0.0)
        self.cmd = (0.0, 0.0, 0.0)
        self.last_joy = None

    def on_joy(self, axes, buttons, now):
        self.target = stick_to_cmd(axes, buttons, self.cfg)
        self.last_joy = now

    def tick(self, now, dt):
        if self.last_joy is None or now - self.last_joy > self.cfg["timeout"]:
            self.target = (0.0, 0.0, 0.0)                    # gamepad unplugged or joy_node died
        c = self.cfg
        step = (c["max_fwd"] / c["ramp_time"] * dt, c["max_side"] / c["ramp_time"] * dt,
                c["max_turn"] / c["ramp_time"] * dt)
        self.cmd = ramp(self.cmd, self.target, step)
        return self.cmd


DEFAULTS = {
    "deadman": 9, "axis_vx": 1, "axis_vy": 0, "axis_wz": 2,
    "dead_zone": 0.1,          # cheap sticks rest a few % off centre
    "max_fwd": MAX_FWD, "max_back": MAX_BACK, "max_side": MAX_SIDE, "max_turn": MAX_TURN,
    "ramp_time": 1.0,          # s from stop to full speed: a step change would kick the gait
    "timeout": 0.5,            # s without /joy -> stop (joy_node repeats at 20 Hz by default)
    "rate": 50.0,              # Hz, the policy's control rate
}


def sdl_to_joy(raw_axes, raw_buttons):
    """SDL game-controller readings -> joy_node's message layout: sticks as -raw/32767 so up and left are +1, in
    [-1, 1]; buttons 0/1 in SDL order (A B X Y Back Guide Start LS RS LB RB ...). Triggers are not used here."""
    return [max(-1.0, min(1.0, -a / 32767.0)) for a in raw_axes], [1 if b else 0 for b in raw_buttons]


class SdlGamepad:
    """The first game controller SDL sees, read without ROS. read() -> (axes, buttons), or None when none is open."""

    def __init__(self):
        import sdl2
        self.sdl = sdl2
        sdl2.SDL_SetHint(sdl2.SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, b"1")   # a terminal app has no window
        if sdl2.SDL_Init(sdl2.SDL_INIT_GAMECONTROLLER) != 0:
            raise RuntimeError(sdl2.SDL_GetError().decode())
        self.pad = None

    def _open(self):
        s = self.sdl
        for i in range(s.SDL_NumJoysticks()):
            if s.SDL_IsGameController(i):
                self.pad = s.SDL_GameControllerOpen(i)
                return

    def read(self):
        s = self.sdl
        s.SDL_GameControllerUpdate()
        if self.pad is not None and not s.SDL_GameControllerGetAttached(self.pad):
            s.SDL_GameControllerClose(self.pad)
            self.pad = None
        if self.pad is None:
            self._open()
            if self.pad is None:
                return None
        return sdl_to_joy([s.SDL_GameControllerGetAxis(self.pad, i) for i in range(s.SDL_CONTROLLER_AXIS_MAX)],
                          [s.SDL_GameControllerGetButton(self.pad, i) for i in range(s.SDL_CONTROLLER_BUTTON_MAX)])

    def name(self):
        return self.sdl.SDL_GameControllerName(self.pad).decode() if self.pad else "none"


def run_local(cfg):
    """No ROS: poll the pad at cfg['rate'] Hz and print the command. Ctrl+C to stop."""
    pad, logic, dt = SdlGamepad(), Teleop(cfg), 1.0 / cfg["rate"]
    print(f"hold button {cfg['deadman']} (LB / L1) to drive; Ctrl+C to quit")
    t0 = time.monotonic()
    try:
        while True:
            now = time.monotonic() - t0
            joy = pad.read()
            if joy is not None:                              # unplugged: no update, the timeout stops it
                logic.on_joy(*joy, now)
            vx, vy, wz = logic.tick(now, dt)
            print(f"\r{pad.name()[:24]:24s} vx {vx:+.4f} m/s  vy {vy:+.4f} m/s  wz {wz:+.4f} rad/s ",
                  end="", flush=True)
            time.sleep(max(0.0, dt - (time.monotonic() - t0 - now)))
    except KeyboardInterrupt:
        print()


def make_node():
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from sensor_msgs.msg import Joy

    class YuHou00Teleop(Node):
        def __init__(self):
            super().__init__("yuhou00_teleop")
            cfg = {k: self.declare_parameter(k, v).value for k, v in DEFAULTS.items()}
            self.logic = Teleop(cfg)
            self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
            self.create_subscription(Joy, "/joy", self.on_joy, 10)
            self.dt = 1.0 / cfg["rate"]
            self.create_timer(self.dt, self.tick)
            self.Twist = Twist
            self.get_logger().info(f"hold button {cfg['deadman']} to drive: vx {-cfg['max_back']:.3f}.."
                                   f"{cfg['max_fwd']:.3f} m/s, vy +-{cfg['max_side']:.3f}, "
                                   f"wz +-{cfg['max_turn']:.3f} rad/s")

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_joy(self, msg):
            self.logic.on_joy(list(msg.axes), list(msg.buttons), self.now())

        def tick(self):
            vx, vy, wz = self.logic.tick(self.now(), self.dt)
            t = self.Twist()
            t.linear.x, t.linear.y, t.angular.z = vx, vy, wz
            self.pub.publish(t)

    return YuHou00Teleop()


def main():
    try:
        import rclpy
    except ImportError:
        rclpy = None
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("ros", "local"), default="ros" if rclpy else "local")
    args, ros_args = ap.parse_known_args()                  # --ros-args ... passes through to rclpy
    if args.mode == "local":
        return run_local(dict(DEFAULTS))
    if rclpy is None:
        sys.exit("rclpy not found: source ROS 2, or run with --mode local")
    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = make_node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():                                       # after Ctrl+C the context is gone: the rl_node's
            node.pub.publish(node.Twist())                   # own /cmd_vel timeout stops the robot instead
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""YuHou copies a person in MuJoCo with physics, no ROS: MediaPipe-like landmark clips (pose_clips.py) go through
pose_retarget.Retargeter, the same code as the webcam node, and become servo targets for the arms and head while the
legs hold the gait's start pose. Reports whether the robot stays up, its tilt and CoM shift, how closely the arm
servos follow, and the servo loads against stall. --video writes an MP4: the robot, with the person inset.
    python3 software/ai/sim/mujoco/check_imitation.py                     # every clip in a row
    python3 software/ai/sim/mujoco/check_imitation.py --clip wave --video out/imitation_wave.mp4
Exit code 1 if the robot falls.
"""
import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yuhou_mjcf import REPO, mm  # noqa: E402

sys.path.insert(0, str(REPO / "software" / "ros2" / "src" / "humanoid_perception" / "scripts"))
import pose_clips  # noqa: E402
import pose_retarget as pr  # noqa: E402

gait = mm.gait
FALLEN_Z = 0.6 * (gait.SOLE + gait.ROLL_DOWN + gait.H0)
FPS = 30.0
ARM = ("l_shoulder_pitch", "l_shoulder_roll", "l_elbow", "r_shoulder_pitch", "r_shoulder_roll", "r_elbow")
BONES = [(pr.L_SHOULDER, pr.R_SHOULDER), (pr.L_SHOULDER, pr.L_HIP), (pr.R_SHOULDER, pr.R_HIP), (pr.L_HIP, pr.R_HIP),
         (pr.L_SHOULDER, pr.L_ELBOW), (pr.L_ELBOW, pr.L_WRIST), (pr.R_SHOULDER, pr.R_ELBOW),
         (pr.R_ELBOW, pr.R_WRIST)]


class Video:
    """Robot view (front, like facing the robot) with the person, selfie view, in the top-left corner."""

    def __init__(self, path, sim, w=640, h=480):
        import cv2
        import mujoco
        self.cv2, self.w, self.h = cv2, w, h
        self.ren = mujoco.Renderer(sim.model, h, w)
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 180.0, -10.0, 1.15
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        ff = shutil.which("ffmpeg")
        if ff:
            self.proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                          f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset",
                                          "veryfast", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
            self.writer = None
        else:
            self.proc = None
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))

    def frame(self, sim, lm, vis, label):
        cv2 = self.cv2
        self.cam.lookat[:] = sim.base_pose()[0] + np.array([0.0, 0.0, -0.05])
        self.ren.update_scene(sim.data, self.cam)
        img = np.ascontiguousarray(self.ren.render())
        R = pr.torso_frame(lm, vis, 0.5)
        if R is not None:                                  # selfie view: the person's right on the image right
            c = (lm[pr.L_HIP] + lm[pr.R_HIP]) / 2
            loc = (lm - c) @ R
            s, ox, oy = 130.0, 80, 150
            px = lambda i: (int(ox - s * loc[i][1]), int(oy - s * loc[i][2]))  # noqa: E731
            cv2.rectangle(img, (5, 5), (155, 185), (255, 255, 255), -1)
            for a, b in BONES:
                cv2.line(img, px(a), px(b), (31, 95, 168), 3, cv2.LINE_AA)
            cv2.circle(img, px(pr.NOSE), 6, (224, 123, 0), -1, cv2.LINE_AA)
            cv2.putText(img, "you (mirror)", (12, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(img, label, (170, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 2, cv2.LINE_AA)
        if self.proc:
            self.proc.stdin.write(img.tobytes())
        else:
            self.writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.writer.release()


def run(clip="all", mirror=True, video=None, seed=0):
    sim = mm.YuHouSim(mm.cad_mjcf())
    stance, _ = gait.crouch_pose(1.0)
    sim.reset(stance)
    sim.step(int(1.0 / sim.model.opt.timestep))                     # settle on the stance
    rt = pr.Retargeter(pr.load_limits(Path(gait.URDF).read_text()), mirror=mirror)
    stall = np.abs(sim.model.actuator_forcerange[sim.act, 1])
    idx = {j: gait.JOINTS.index(j) for j in gait.JOINTS}
    arm = [idx[j] for j in ARM]
    base = sim.model.body("base_link").id
    vid = Video(video, sim) if video else None
    steps = int(round(1.0 / (FPS * sim.model.opt.timestep)))
    loads, err, tilt, com_off, fell = [], [], 0.0, 0.0, None
    names = list(pose_clips.CLIPS) if clip == "all" else [clip]
    bounds = np.cumsum([pose_clips.CLIPS[n][0] for n in names])
    for t, lm, vis in pose_clips.frames(clip, FPS, seed=seed):
        q = rt.update(lm, vis, t)
        target = np.array([q.get(j, stance[j]) for j in gait.JOINTS])
        sim.set_trajectory(gait.JOINTS, [1.0 / FPS], [target])          # ramp to it over one frame, as the
        for k in range(steps):                                          # firmware's 200 Hz interpolation does
            sim.step()
            if k % 10 == 0:
                loads.append(np.abs(sim.joint_efforts()) / stall)
                err.append(np.abs(sim.joint_positions()[arm] - target[arm]))
                xyz, _ = sim.base_pose()
                tilt = max(tilt, sim.tilt())
                feet = [sim.data.xpos[sim.model.body(s).id][:2] for s in ("l_sole", "r_sole")]
                com_off = max(com_off, float(np.linalg.norm(sim.data.subtree_com[base][:2] - np.mean(feet, axis=0))))
                if fell is None and (xyz[2] < FALLEN_Z or sim.tilt() > math.radians(45)):
                    fell = t
        if vid:
            vid.frame(sim, lm, vis, f"YuHou imitation: {names[int(np.searchsorted(bounds, t, side='right'))]}")
    if vid:
        vid.close()
    loads, err = np.array(loads), np.degrees(np.array(err))
    return {"fell": fell, "tilt": math.degrees(tilt), "com_off": com_off,
            "p99": dict(zip(gait.JOINTS, np.percentile(loads, 99, axis=0))),
            "rms": dict(zip(gait.JOINTS, np.sqrt((loads ** 2).mean(axis=0)))),
            "over": dict(zip(gait.JOINTS, (loads > 1 / 3).mean(axis=0) * len(loads) * 0.01)),
            "err95": dict(zip(ARM, np.percentile(err, 95, axis=0)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default="all", choices=["all"] + list(pose_clips.CLIPS))
    ap.add_argument("--no-mirror", action="store_true", help="the person's left arm drives the robot's left arm")
    ap.add_argument("--video", help="write an MP4 here (ffmpeg H.264 when available)")
    args = ap.parse_args()
    r = run(args.clip, not args.no_mirror, args.video)
    print("fell: no" if r["fell"] is None else f"fell: yes, at {r['fell']:.1f} s")
    print(f"max tilt {r['tilt']:.1f} deg, CoM up to {r['com_off'] * 1e3:.0f} mm from the middle of the feet")
    print("arm tracking error, 95th percentile: " + ", ".join(f"{j} {v:.0f} deg" for j, v in r["err95"].items()))
    print("servo load against stall: 99th percentile, RMS (time above 1/3 stall)")
    for j in sorted(r["p99"], key=r["p99"].get, reverse=True)[:8]:
        print(f"  {j:18s} {r['p99'][j] * 100:5.1f}%  {r['rms'][j] * 100:5.1f}%  ({r['over'][j]:.1f} s)")
    if args.video:
        print(f"wrote {args.video}")
    return 0 if r["fell"] is None else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""YuHou copies you from the Mac webcam in MuJoCo, no ROS: MediaPipe Pose -> pose_retarget (shoulder pitch and
roll, elbow per arm, neck yaw, head pitch: the same retarget as pose_imitation_node) -> the yuhou00.xml twin, posed
kinematically (no physics; the legs hold zero; check_imitation.py runs it with physics). One window: you (selfie
view, landmarks drawn) beside the robot seen from the front, so with mirror on it moves like your reflection. On
exit it prints the frame rate and the processing latency per stage, from the frame leaving the camera to the robot
on screen (the camera's own exposure and transfer, ~1-2 frames, comes on top).

Needs: python3 -m pip install "mediapipe==0.10.*" mujoco opencv-python. The MediaPipe Pose model (~10 MB) is
downloaded once to ~/.cache/yuhou. macOS asks for camera access for the terminal app on the first run.
    python3 software/ai/sim/mujoco/yuhou_webcam.py                  # q or Esc quits
    python3 software/ai/sim/mujoco/yuhou_webcam.py --pose-model lite
    python3 software/ai/sim/mujoco/yuhou_webcam.py --source clip.mp4 --seconds 20 --headless   # benchmark
    python3 software/ai/sim/mujoco/yuhou_webcam.py --record wave --seconds 20      # takes/wave.npz (landmark_log)
    python3 software/ai/sim/mujoco/yuhou_webcam.py --replay wave --headless        # no camera, no MediaPipe
A replay runs as fast as it can (retarget and render only), on the time stamps of the take.
    python3 software/ai/sim/mujoco/yuhou_webcam.py --replay wave --headless --out wave.mp4   # H.264, real speed
"""
import argparse
import signal
import sys
import time
import urllib.request
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "ros2" / "src" / "humanoid_perception" / "scripts"))
import landmark_log as ll  # noqa: E402
import pose_retarget as pr  # noqa: E402
from yuhou00_mjcf import mm  # noqa: E402

MJCF = HERE / "yuhou00.xml"
TAKES = HERE / "takes"                    # recorded landmark takes (landmark_log), kept in the repo
CACHE = Path("~/.cache/yuhou").expanduser()
URL = "https://storage.googleapis.com/mediapipe-models/"
POSE_URL = URL + "pose_landmarker/pose_landmarker_{0}/float16/latest/pose_landmarker_{0}.task"
STAGES = ("pose", "retarget", "render", "total")
LAST = CACHE / "last_frame.jpg"           # the last view, saved on exit: what the camera gave and what the robot did
CANVAS = (1600, 1000)                     # w, h: 16:10 like the MacBook screen; camera 800x600 over the angle panel
ROBOT_RENDER = (800, 1000)                # full size: measured only ~2 ms slower than 480x600 scaled up
FRAME_BODIES = ("world", "base_link", "head_pitch_link",
                *(f"{s}_{b}" for s in "lr" for b in ("shoulder_roll_link", "elbow_link")))
# MediaPipe Pose bones (arms, legs, feet, hands) and the torso outline
BONES = ((11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (17, 19), (16, 18), (16, 20), (18, 20),
         (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32))
TORSO = (11, 12, 24, 23)


def ensure_model(url):
    """Local path of a MediaPipe model, downloaded on first use."""
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"downloading {path.name} to {CACHE}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return str(path)


def pose_of(result, min_vis):
    """(33x3 world landmarks, visibilities, {"Left"/"Right": image xy of the visible wrists}, 33x2 image xy) of the
    first person, or None."""
    if not result.pose_world_landmarks:
        return None
    world, img = result.pose_world_landmarks[0], result.pose_landmarks[0]
    lm = np.array([(p.x, p.y, p.z) for p in world])
    vis = np.array([1.0 if p.visibility is None else p.visibility for p in img])
    xy = np.array([(p.x, p.y) for p in img])
    wrists = {s: xy[i] for s, i in (("Left", pr.L_WRIST), ("Right", pr.R_WRIST)) if vis[i] >= min_vis}
    return lm, vis, wrists, xy


class Robot:
    """The twin posed from joint targets, rendered from the front, with optional body frames (x red, y green,
    z blue) and joint axis arrows."""

    def __init__(self, w, h):
        self.model = mujoco.MjModel.from_xml_path(str(MJCF))
        self.data = mujoco.MjData(self.model)
        self.adr = {self.model.joint(j).name: self.model.jnt_qposadr[j] for j in range(self.model.njnt)}
        g = self.model.vis.global_
        g.offwidth, g.offheight = max(g.offwidth, w), max(g.offheight, h)
        self.ren = mujoco.Renderer(self.model, h, w)
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 180.0, -5.0, 1.0
        self.cam.lookat[:] = (0.0, 0.0, 0.22)
        self.opt = mujoco.MjvOption()
        self.frames = [(self.model.body(b).id, 0.10 if b == "world" else 0.06) for b in FRAME_BODIES]
        self.axes = False                 # solid shell; key a shows the body frames, see-through

    def toggle_axes(self):
        """Body frames on or off; with them on the shell turns see-through, the frames sit inside it."""
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] ^= 1
        self.axes = bool(self.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT])

    def toggle_joints(self):
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] ^= 1

    def show(self, q):
        for j, v in q.items():
            self.data.qpos[self.adr[j]] = v
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.ren.update_scene(self.data, self.cam, self.opt)
        scn = self.ren.scene
        for b, length in self.frames if self.axes else ():
            p, rot = self.data.xpos[b], self.data.xmat[b].reshape(3, 3)
            for k in range(3):
                if scn.ngeom >= scn.maxgeom:
                    break
                rgba = np.array([k == 0, k == 1, k == 2, 1], np.float32)
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.012, p, p + length * rot[:, k])
                scn.ngeom += 1
        return self.ren.render()


def panel(cv2, robot, w, h):
    """The retargeted joint angles in degrees, each with a bar across its MJCF range; red within 5 % of a limit,
    where the retarget is clamped and the robot cannot follow."""
    img = np.full((h, w, 3), 28, np.uint8)
    cols = [pr.UPPER_JOINTS[:3], pr.UPPER_JOINTS[3:]]
    rows = max(len(c) for c in cols) + 1
    rh, cw = h // (rows + 1), w // 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    for c, (joints, head) in enumerate(zip(cols, ("robot LEFT  (l_)", "robot RIGHT  (r_)"))):
        x0 = c * cw + 10
        cv2.putText(img, head, (x0, rh - 8), font, 0.5, (220, 220, 220), 1)
        for i, j in enumerate(joints, 1):
            lo, hi = robot.model.jnt_range[robot.model.joint(j).id]
            v = float(robot.data.qpos[robot.adr[j]])
            u = (v - lo) / (hi - lo) if hi > lo else 0.5
            color = (60, 60, 255) if min(u, 1 - u) < 0.05 else (90, 200, 90)
            y = (i + 1) * rh - 8
            name = j[2 if j[1] == "_" else 0:]
            cv2.putText(img, name, (x0, y), font, 0.42, color, 1)
            cv2.putText(img, f"{np.degrees(v):6.1f}", (x0 + 125, y), font, 0.42, color, 1)
            bx, bw = x0 + 200, cw - 225
            cv2.rectangle(img, (bx, y - 9), (bx + bw, y), (70, 70, 70), 1)
            cv2.rectangle(img, (bx, y - 9), (bx + int(bw * np.clip(u, 0, 1)), y), color, -1)
            if lo < 0 < hi:
                zx = bx + int(bw * -lo / (hi - lo))
                cv2.line(img, (zx, y - 12), (zx, y + 3), (230, 230, 230), 2)
    cv2.putText(img, "deg, bar = joint range (white tick 0) | keys: a axes  j joint arrows  f fullscreen  q quit",
                (10, h - 10), font, 0.42, (160, 160, 160), 1)
    return img


def fit(cv2, img, w, h):
    """img scaled to fit w x h, centred on black."""
    s = min(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def draw(cv2, img, pts, color):
    h, w = img.shape[:2]
    for x, y in pts:
        cv2.circle(img, (int((1 - x) * w), int(y * h)), 3, color, -1)       # selfie view: x flipped


def draw_body(cv2, img, found, min_vis, solid):
    """The person as a figure from the landmarks: torso, head and limbs (selfie view: x flipped).
    solid: a filled silhouette for a replay on black; otherwise thin bones over the camera image."""
    h, w = img.shape[:2]
    px = (lambda xy: (int((1 - xy[0]) * w), int(xy[1] * h)))
    body, bone = ((200, 200, 200), 14) if solid else ((0, 200, 0), 2)
    if found:
        _, vis, _, xy = found
        seen = vis >= min_vis
        if solid and seen[list(TORSO)].all():
            cv2.fillPoly(img, [np.array([px(xy[i]) for i in TORSO], np.int32)], (120, 120, 120))
        for a, b in BONES + tuple(zip(TORSO, TORSO[1:] + TORSO[:1])):
            if seen[a] and seen[b]:
                cv2.line(img, px(xy[a]), px(xy[b]), body, bone, cv2.LINE_AA)
        if seen[pr.NOSE]:
            ears = [xy[i] for i in (pr.L_EAR, pr.R_EAR) if seen[i]]
            r = int(0.7 * w * abs(ears[0][0] - ears[1][0])) if len(ears) == 2 else bone * 2
            cv2.circle(img, px(xy[pr.NOSE]), max(r, 6), body, -1 if solid else 2, cv2.LINE_AA)


def draw_torso(cv2, img, found, min_vis, length=80):
    """The person's torso frame as the retarget sees it (pr.torso_frame: x forward red, y left green, z up blue),
    at the shoulder centre, projected orthographically: MediaPipe world x, y run along image right, down, so an
    axis pointing at the camera (x, facing it) draws short. Without both hips, z is the camera's up made square to
    the shoulders (pr.torso_frame), drawn thin: a forward bend is then not seen."""
    lm, vis, _, xy = found
    R = pr.torso_frame(lm, vis, min_vis)
    if R is None:
        return
    h, w = img.shape[:2]
    c = (xy[pr.L_SHOULDER] + xy[pr.R_SHOULDER]) / 2
    o = np.array([(1 - c[0]) * w, c[1] * h])                            # selfie view: x flipped
    hips = vis[pr.L_HIP] >= min_vis and vis[pr.R_HIP] >= min_vis
    for k, color in reversed(list(enumerate(((0, 0, 255), (0, 200, 0), (255, 80, 0))))):   # x on top
        tip = o + length * np.array([-R[0, k], R[1, k]])
        thick = 1 if k == 2 and not hips else 3
        cv2.arrowedLine(img, tuple(int(v) for v in o), tuple(int(v) for v in tip), color, thick, tipLength=0.2)
        cv2.putText(img, "xyz"[k], tuple(int(v) + 4 for v in tip), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if not hips:
        cv2.putText(img, "hips hidden: z from camera up, bending forward not seen", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 80, 0), 2)


def take_path(name):
    """A bare name is a take in TAKES; anything with a directory is used as given."""
    p = Path(name)
    return (TAKES / p if p.parent == Path(".") else p).with_suffix(".npz")


def report(times, wall, seen):
    n = len(times["total"])
    if n < 2:
        print("no frames processed")
        return
    src = "replayed take" if seen["size"] == "replay" else \
        f"camera {seen['size']}, brightness {seen['light'] / n:.0f}/255"
    print(f"{n} frames in {wall:.1f} s: {n / wall:.1f} fps; person in {seen['person']} frames; {src}")
    if seen["size"] == "replay":
        pass
    elif seen["light"] / n < 15:
        print("  the camera frames are black: restart the terminal after allowing camera access, or pick another "
              "camera with --source 1")
    elif seen["person"] < n / 2:
        print(f"  few frames with a person: is the whole upper body (shoulders, hips) in view? see {LAST}")
    for s in STAGES:
        ms = 1000 * np.array(times[s])
        print(f"  {s:9s} median {np.median(ms):6.1f} ms   p95 {np.percentile(ms, 95):6.1f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default="0", help="camera index or video file (default 0)")
    ap.add_argument("--pose-model", default="full", choices=("lite", "full", "heavy"))
    ap.add_argument("--no-mirror", action="store_true", help="your right drives the robot's right")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0: until q)")
    ap.add_argument("--headless", action="store_true", help="no window (benchmark)")
    ap.add_argument("--min-vis", type=float, default=0.5)
    take = ap.add_mutually_exclusive_group()
    take.add_argument("--record", metavar="TAKE", help="save the landmarks to TAKE (a bare name: takes/TAKE.npz)")
    take.add_argument("--replay", metavar="TAKE", help="run a recorded take instead of the camera")
    ap.add_argument("--out", metavar="MP4", help="with --replay: save the view as an H.264 video at the take's pace")
    args = ap.parse_args()
    if args.out and not args.replay:
        ap.error("--out needs --replay")

    import cv2
    rec = ll.Recorder() if args.record else None
    pose = cap = None
    if args.replay:
        path = take_path(args.replay)
        if not path.exists():
            have = ", ".join(sorted(t.stem for t in TAKES.glob("*.npz"))) or "none yet"
            sys.exit(f"no take {path}; record it first with --record {args.replay} (takes in {TAKES}: {have})")
        meta, log = ll.load(path)
        blank = np.zeros((*meta.get("size", (640, 480))[::-1], 3), np.uint8)
        span = log[-1][0] - log[0][0] if len(log) > 1 else 0.0
        out_fps = (len(log) - 1) / span if span > 0 else 30.0
    else:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        video = vision.RunningMode.VIDEO
        pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model(POSE_URL.format(args.pose_model))),
            running_mode=video, num_poses=1))

        src = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            sys.exit(f"cannot open {args.source} (macOS: allow camera access for the terminal app in System "
                     "Settings > Privacy & Security > Camera, then restart the terminal)")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    robot = Robot(*ROBOT_RENDER)
    mirror = not args.no_mirror
    body = pr.Retargeter(pr.load_limits(Path(mm.gait.URDF).read_text()), mirror, args.min_vis)
    times, seen = {s: [] for s in STAGES}, {"person": 0, "light": 0.0, "size": None}
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))     # Ctrl-C ends the loop, then MediaPipe closes cleanly
    view = None
    t0, last_ms = time.perf_counter(), -1
    title = "YuHou imitation (q quits)"
    full = True
    if not args.headless:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.moveWindow(title, 0, 0)       # the main (built-in) display, so full screen lands there
        cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cw, ch = CANVAS
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"avc1"), out_fps, CANVAS) if args.out else None
    try:
        while not stop and (not args.seconds or time.perf_counter() - t0 < args.seconds):
            if args.replay:
                if len(times["total"]) == len(log):
                    break
                t, found, _, _ = log[len(times["total"])]
                frame, seen["size"] = blank.copy(), "replay"
                t_cap = t_pose = time.perf_counter()
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                seen["size"] = f"{frame.shape[1]}x{frame.shape[0]}"
                seen["light"] += float(frame.mean())
                t_cap = time.perf_counter()
                t = t_cap - t0
                last_ms = max(int(t * 1000), last_ms + 1)          # VIDEO mode needs increasing timestamps
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                found = pose_of(pose.detect_for_video(image, last_ms), args.min_vis)
                t_pose = time.perf_counter()
                if rec:
                    rec.add(t, found, {}, [])
            q = body.update(found[0], found[1], t) if found else dict(body.q)
            seen["person"] += found is not None
            t_ret = time.perf_counter()
            robot_img = robot.show(q)
            t_ren = time.perf_counter()
            img = cv2.flip(frame, 1)
            s = min(cw / 2 / img.shape[1], ch * 0.6 / img.shape[0])
            img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
            draw_body(cv2, img, found, args.min_vis, solid=bool(args.replay))
            if found:
                draw(cv2, img, found[3][:25], (0, 200, 0))
                if robot.axes:
                    draw_torso(cv2, img, found, args.min_vis)
            fps = len(times["total"]) / max(t, 1e-6)
            lat = 1000 * np.median(times["total"][-30:]) if times["total"] else 0.0
            status = "person" if found else "NO PERSON"
            cv2.putText(img, f"{status}  {fps:4.1f} fps  {lat:3.0f} ms  mirror {mirror}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0) if found else (0, 0, 255), 2)
            left = np.vstack([fit(cv2, img, cw // 2, ch * 6 // 10), panel(cv2, robot, cw // 2, ch - ch * 6 // 10)])
            view = np.hstack([left, fit(cv2, cv2.cvtColor(robot_img, cv2.COLOR_RGB2BGR), cw - cw // 2, ch)])
            if writer:
                writer.write(view)
            if not args.headless:
                cv2.imshow(title, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("a"):
                    robot.toggle_axes()
                elif key == ord("j"):
                    robot.toggle_joints()
                elif key == ord("f"):
                    full = not full
                    cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            t_end = time.perf_counter()
            for s, dt in zip(STAGES, (t_pose - t_cap, t_ret - t_pose, t_ren - t_ret, t_end - t_cap)):
                times[s].append(dt)
    finally:
        wall = time.perf_counter() - t0
        if view is not None:
            cv2.imwrite(str(LAST), view)
            print(f"last view saved to {LAST}")
        if writer:
            writer.release()
            print(f"video saved to {Path(args.out).resolve()}")
        if rec and rec.rows:
            path = take_path(args.record)
            path.parent.mkdir(parents=True, exist_ok=True)
            rec.save(path, pose_model=args.pose_model, hands=False, min_vis=args.min_vis,
                     size=[int(v) for v in seen["size"].split("x")], source=args.source,
                     mediapipe=mp.__version__, date=time.strftime("%Y-%m-%d %H:%M:%S"))
            print(f"{len(rec.rows)} frames recorded to {path}")
        if cap:
            cap.release()
            pose.close()
        cv2.destroyAllWindows()
    report(times, wall, seen)


if __name__ == "__main__":
    main()

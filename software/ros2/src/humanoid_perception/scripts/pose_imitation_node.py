#!/usr/bin/env python3
"""YuHou copies your upper body from a webcam: MediaPipe Pose -> pose_retarget.Retargeter -> /joint_states.

The legs come from another JointState source (base_topic, e.g. yuhou_playback.py in the standing pose, remapped);
this node overrides the arm and head joints and republishes all of them on /joint_states. Without a base source it
publishes the arm and head joints only. With output:=commands it drives the MuJoCo bridge (or the robot) instead:
each frame becomes a one-point JointTrajectory for the arm and head joints, reached in one frame period, on
/joint_trajectory_controller/joint_trajectory; the legs keep their own targets.

Needs MediaPipe (pip install mediapipe, 0.10.x Tasks API) and the Pose Landmarker model, downloaded once to
model_path. On macOS run it natively (not in a container) so it can open the camera.
    ros2 launch humanoid_perception yuhou_imitation.launch.py             # RViz only, no physics
    ros2 launch humanoid_perception yuhou_imitation_mujoco.launch.py      # MuJoCo physics
"""
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

import pose_retarget as pr

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/"
             "pose_landmarker_lite.task")
MODEL_PATH = "~/.cache/yuhou/pose_landmarker_lite.task"


def ensure_model(path, url, log):
    """Path of the Pose Landmarker model, downloaded on first use."""
    path = Path(os.path.expanduser(path))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log(f"downloading the pose model to {path}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return str(path)


def landmarks_of(result):
    """(33x3 world landmarks in m, 33 visibilities) of the first person, or None."""
    if not result.pose_world_landmarks:
        return None
    pts = result.pose_world_landmarks[0]
    lm = np.array([(p.x, p.y, p.z) for p in pts])
    vis = np.array([1.0 if p.visibility is None else p.visibility for p in pts])
    return lm, vis


def make_node():
    """ROS and MediaPipe imports live here so pose_retarget stays importable without them."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from rclpy.node import Node
    from builtin_interfaces.msg import Duration
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    class PoseImitation(Node):
        def __init__(self):
            super().__init__("pose_imitation")
            p = self.declare_parameter
            p("robot_description", "")
            p("camera", 0)
            p("model_path", MODEL_PATH)
            p("model_url", MODEL_URL)
            p("mirror", True)
            p("min_visibility", 0.5)
            p("min_cutoff", 1.0)
            p("beta", 0.3)
            p("speed_scale", 0.5)
            p("head_pitch_offset", 0.0)
            p("rate", 30.0)
            p("base_topic", "/stand/joint_states")
            p("preview", True)
            p("output", "joint_states")                   # or "commands": drive the bridge / robot
            g = self.get_parameter

            urdf = g("robot_description").value
            if not urdf:
                raise RuntimeError("parameter robot_description is empty")
            self.retarget = pr.Retargeter(pr.load_limits(urdf), g("mirror").value, g("min_visibility").value,
                                          g("min_cutoff").value, g("beta").value, g("speed_scale").value,
                                          g("head_pitch_offset").value)

            model = ensure_model(g("model_path").value, g("model_url").value, self.get_logger().info)
            self.landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model),
                running_mode=vision.RunningMode.VIDEO, num_poses=1))
            self.mp_image, self.image_format = mp.Image, mp.ImageFormat.SRGB
            self.cv2 = cv2
            self.cap = cv2.VideoCapture(g("camera").value)
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open camera {g('camera').value} (macOS: allow camera access for the "
                                   "terminal app in System Settings > Privacy & Security > Camera)")
            self.preview = g("preview").value
            self.t0 = time.monotonic()
            self.last_ms = -1
            self.base = {}
            self.create_subscription(JointState, g("base_topic").value, self.on_base, 10)
            self.commands = g("output").value == "commands"
            if self.commands:
                self.pub = self.create_publisher(JointTrajectory, "/joint_trajectory_controller/joint_trajectory", 10)
                ns = int(1e9 / g("rate").value)
                self.point = lambda q: JointTrajectoryPoint(positions=[float(q[j]) for j in pr.UPPER_JOINTS],
                                                            time_from_start=Duration(sec=0, nanosec=ns))
                self.JointTrajectory = JointTrajectory
            else:
                self.pub = self.create_publisher(JointState, "/joint_states", 10)
            self.JointState = JointState
            self.create_timer(1.0 / g("rate").value, self.tick)
            self.get_logger().info(f"imitating from camera {g('camera').value}, mirror={g('mirror').value}")

        def on_base(self, msg):
            self.base = dict(zip(msg.name, msg.position))

        def tick(self):
            ok, frame = self.cap.read()
            if not ok:
                self.get_logger().warn("no camera frame", throttle_duration_sec=2.0)
                return
            t = time.monotonic() - self.t0
            ms = max(int(t * 1000), self.last_ms + 1)          # VIDEO mode needs increasing timestamps
            self.last_ms = ms
            rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
            found = landmarks_of(self.landmarker.detect_for_video(
                self.mp_image(image_format=self.image_format, data=rgb), ms))
            q = self.retarget.update(*found, t) if found else self.retarget.q
            if self.commands:                            # zero stamp: the goal starts on arrival
                self.pub.publish(self.JointTrajectory(joint_names=list(pr.UPPER_JOINTS), points=[self.point(q)]))
            else:
                self.publish_states(q)
            if self.preview:
                self.show(frame, found is not None, q)

        def publish_states(self, q):
            joints = {**self.base, **q}
            js = self.JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = list(joints)
            js.position = [float(v) for v in joints.values()]
            self.pub.publish(js)

        def show(self, frame, tracking, q):
            cv2 = self.cv2
            img = cv2.flip(frame, 1)                            # selfie view
            status = "tracking" if tracking else "no person"
            cv2.putText(img, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0) if tracking else
                        (0, 0, 255), 2)
            for i, j in enumerate(pr.UPPER_JOINTS):
                cv2.putText(img, f"{j:17s} {np.degrees(q[j]):6.1f}", (10, 50 + 20 * i), cv2.FONT_HERSHEY_PLAIN,
                            1.1, (255, 255, 255), 1)
            cv2.imshow("yuhou pose imitation (q to quit)", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

        def destroy_node(self):
            self.cap.release()
            self.landmarker.close()
            if self.preview:
                self.cv2.destroyAllWindows()
            super().destroy_node()

    return PoseImitation()


def main():
    import rclpy
    rclpy.init()
    node = make_node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

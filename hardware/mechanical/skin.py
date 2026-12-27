"""YuHou visual skin v0: the Design C look (design/blender/renders: rounded white shell, navy joint covers, orange
shoulder caps, knee pads and ears, LED face) wrapped around the v4 frame. One set of rounded solids per URDF link,
robot frame (mm) at the zero pose, left side; the right side is its mirror.

Visual only, for RViz2, MuJoCo and renders (gen_urdf.py turns it into the URDF's visual meshes). It is not printable
yet and is not checked against the frame or the joint sweeps: shell.py stays the printable torso and head shell.
    python skin.py      # bounding size of every piece
"""
import cadquery as cq
import numpy as np

import leg as LEG

# Drawn round the pelvis floor 89.577 (MG92B hip yaw). Torso, arms and head ride on the pelvis floor: they move up by
# DZ and the belly band stretches over the taller hip mounts (DS3218 hip yaw, 2026-12-26)
DZ = round(LEG.pelvis_floor() - 89.577, 3)
UPPER = ("l_shoulder_pitch_link", "l_shoulder_roll_link", "l_elbow_link")

COLOURS = {"white": (0.93, 0.94, 0.95, 1), "navy": (0.20, 0.30, 0.48, 1), "orange": (0.95, 0.47, 0.30, 1),
           "visor": (0.06, 0.11, 0.22, 1), "cyan": (0.45, 0.80, 0.97, 1), "red": (0.85, 0.13, 0.13, 1),
           "yellow": (1.00, 0.85, 0.10, 1), "grey": (0.74, 0.77, 0.81, 1)}


def rbox(x, y, z, r):
    """Box over the ranges x, y, z (mm) with every edge rounded by r."""
    (x0, x1), (y0, y1), (z0, z1) = x, y, z
    r = min(r, 0.45 * min(x1 - x0, y1 - y0, z1 - z0))        # a fillet must fit the thinnest side
    s = cq.Workplane().box(x1 - x0, y1 - y0, z1 - z0).edges().fillet(r)
    return s.val().moved(cq.Location(cq.Vector((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)))


def disc(c, axis, r, h, fillet=0.0):
    """Cylinder of radius r and length h centred on c along axis 'x', 'y' or 'z', edges rounded."""
    d = {"x": cq.Vector(1, 0, 0), "y": cq.Vector(0, 1, 0), "z": cq.Vector(0, 0, 1)}[axis]
    base = cq.Vector(*c) - d * (h / 2)
    s = cq.Solid.makeCylinder(r, h, base, d)
    return s.fillet(fillet, s.Edges()) if fillet else s


def oval(c, ry, rz, h):
    """Flat ellipse on a face looking +x: semi-axes ry (y) and rz (z), thickness h, centred on c."""
    s = cq.Workplane("YZ").ellipse(ry, rz).extrude(h).val()
    return s.moved(cq.Location(cq.Vector(c[0] - h / 2, c[1], c[2])))


def star(c, r, h):
    """Five-pointed star on a face looking +x (the flag's)."""
    pts = [(c[1] + (r if k % 2 == 0 else 0.4 * r) * np.sin(k * np.pi / 5),
            c[2] + (r if k % 2 == 0 else 0.4 * r) * np.cos(k * np.pi / 5)) for k in range(10)]
    s = cq.Workplane("YZ").polyline(pts).close().extrude(h).val()
    return s.moved(cq.Location(cq.Vector(c[0], 0, 0)))


def left_pieces():
    """{link: [(colour, solid)]} of the left limbs."""
    return {
        "l_shoulder_pitch_link": [("navy", disc((0, 80, 186.4), "y", 17, 26, 5)),
                                  ("orange", disc((0, 95, 186.4), "y", 12, 5, 1.5))],
        "l_shoulder_roll_link": [("white", rbox((-13, 13), (73, 99), (120, 178), 10))],
        # forearm centred under the upper arm (y 86, the U forearm of body.elbow_joint)
        "l_elbow_link": [("navy", disc((0, 86, 116.9), "y", 12.5, 30, 3)),
                         ("white", rbox((-12, 12), (77, 95), (56, 108), 8)),
                         ("navy", rbox((-12.5, 12.5), (76.5, 95.5), (47, 56), 3)),
                         ("white", rbox((-11, 11), (78, 94), (24, 48), 8))],
        "l_hip_yaw_link": [("white", rbox((-26, 30), (12, 54), (18, 60), 12))],
        "l_hip_roll_link": [("navy", rbox((-22, 26), (10, 58), (-26, 16), 12))],
        "l_hip_pitch_link": [("white", rbox((-19, 19), (9, 57), (-104, -24), 14))],
        "l_knee_link": [("navy", rbox((-20, 20), (8, 58), (-130, -100), 10)),
                        ("orange", rbox((17, 23), (24, 42), (-123, -107), 2.5)),
                        ("white", rbox((-18, 18), (10, 56), (-214, -132), 13))],
        "l_ankle_pitch_link": [("navy", rbox((-20, 22), (10, 56), (-246, -216), 8))],
        "l_ankle_roll_link": [("white", rbox((-44, 50), (11, 63), (-282, -247), 12)),
                              ("navy", rbox((-47, 53), (8, 66), (-290, -281), 3.5))],
    }


def torso_and_head():
    flag = (47.0, -34.0, 192.0)
    return {
        "base_link": [("white", rbox((-45, 46), (-58, 58), (124, 210), 18)),
                      ("navy", rbox((-41, 42), (-53, 53), (110, 124), 6)),
                      ("white", rbox((-43, 44), (-55, 55), (62 - DZ, 110), 14)),
                      ("red", rbox((45, 47.5), (-44, -24), (185, 199), 1)),
                      ("yellow", star((47.2, flag[1], flag[2]), 5, 0.8)),
                      ("grey", rbox((45, 47.5), (-16, 16), (158, 176), 2.5)),
                      ("visor", rbox((46.5, 48.2), (-13, 13), (160.5, 173.5), 1.5)),
                      ("cyan", rbox((48, 48.6), (-9, 9), (166.5, 167.5), 0.2))],
        "neck_yaw_link": [("navy", disc((-3, 0, 220), "z", 15, 22, 3))],
        "head_pitch_link": [("white", rbox((-34, 46), (-47, 47), (228, 304), 26)),
                            ("visor", rbox((42, 49.5), (-38, 38), (242, 290), 13)),
                            ("cyan", oval((49.9, 14, 268), 9.0, 11.0, 1.0)),
                            ("cyan", oval((49.9, -14, 268), 9.0, 11.0, 1.0)),
                            ("visor", oval((50.6, 14, 267), 4.2, 5.2, 0.6)),
                            ("white", oval((51.1, 16, 270), 1.5, 1.5, 0.4)),
                            ("white", oval((51.1, -12, 270), 1.5, 1.5, 0.4)),
                            ("visor", oval((50.6, -14, 267), 4.2, 5.2, 0.6)),
                            ("cyan", rbox((49.4, 50.4), (-5, 5), (251, 253), 0.3)),
                            ("orange", disc((6, 48, 266), "y", 12, 6, 2)),
                            ("orange", disc((6, -48, 266), "y", 12, 6, 2)),
                            ("visor", rbox((-14, 14), (-3, 3), (302, 305), 1))],
    }


def mirror(s):
    return s.mirror("XZ")


def skin():
    """{link: [(colour, solid)]} of the whole robot, robot frame at the zero pose."""
    up = cq.Location(cq.Vector(0, 0, DZ))
    out = {link: [(c, s.moved(up)) for c, s in pieces] for link, pieces in torso_and_head().items()}
    for link, pieces in left_pieces().items():
        out[link] = pieces = [(c, s.moved(up)) for c, s in pieces] if link in UPPER else pieces
        out["r_" + link[2:]] = [(c, mirror(s)) for c, s in pieces]
    return out


if __name__ == "__main__":
    for link, pieces in skin().items():
        bb = cq.Compound.makeCompound([s for _, s in pieces]).BoundingBox()
        print(f"{link:22s} {len(pieces)} pieces  x {bb.xmin:6.1f}..{bb.xmax:6.1f}  y {bb.ymin:6.1f}..{bb.ymax:6.1f}  "
              f"z {bb.zmin:6.1f}..{bb.zmax:6.1f}")

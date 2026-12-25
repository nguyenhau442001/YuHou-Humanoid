"""YuHou body v4: pelvis, the three-deck torso stack, board sleds, arms, neck and head, every hole placed.

Robot frame: origin midway between the two hip points H (leg.py), x forward, y left, z up, standing straight.
The legs are leg.py's legs: the left leg is the leg frame moved to y = +HIP_Y, the right its mirror.

Design rules that make it easy to change motors and boards later:

    R1  One joint, one cartridge. Every joint uses joint.py's pocket for its servo's size class (the 9 g pocket:
        MG92B / MG90S / SG90 share the case; the standard pocket: DS3218), horn plate and, where loaded, the MR63ZZ
        idler. Any servo of a class fits any joint of that class; a servo is replaced by opening only its own joint.
    R2  Boards never touch a deck. Each board sits on its own printed sled (4 bosses with M2 inserts at the board's
        holes), and each sled is held to its deck by 2 × M2×6 into a bay: two inserts 40 mm (SL-40) or 20 mm
        (SL-20) apart. A new board means a new sled (a 15-minute print), never a new deck.
    R3  The torso is a stack: pelvis plate (deck 0) + deck 1 + deck 2 on 4 nylon M3 standoffs per level. Decks
        come apart level by level; nothing is glued.
    R4  Every lead leaves its joint through the notch at the far end of the servo case and enters the torso at a
        fixed place: leg leads through the two slots in deck 0, arm and head leads through the back notch of
        decks 2 and 1.

Left side parts are drawn; the right side is the mirror in y (R_ print files).
"""
import cadquery as cq
import numpy as np

import electronics as el
import joint as J
import leg as LEG

# ------------------------------------------------------------------ the stack
HIP_Y = LEG.HIP_Y
Z0 = LEG.pelvis_floor()  # pelvis plate underside = top of the hip mounts (v3 73.032)
T0 = 4.5               # pelvis plate
TD = 3.0               # decks 1 and 2
SO_A = 40.0            # standoff deck 0 → deck 1 (PCA9685 with plugs underneath)
SO_B = 35.0            # standoff deck 1 → deck 2 (Black Pill in its headers underneath)
Z0T = Z0 + T0
Z1 = Z0T + SO_A
Z1T = Z1 + TD
Z2 = Z1T + SO_B
Z2T = Z2 + TD
DX = (-40.0, 40.0)     # deck outline, all three decks (89 -> 80 deep: slimmer belly, UBEC and buck stand upright)
DY = (-54.0, 54.0)
DECK_R = 5.0           # deck plan corners (form refinement 2026-12-24): 2.0 / 2.35 of wall round the standoffs
SO_XY = [(-36.0, 49.0), (-36.0, -49.0), (36.0, 49.0), (36.0, -49.0)]     # outside the PCA sleds (|x| <= 32)
PELVIS_SHELL_INSERTS = [(26.0, 48.0), (26.0, -48.0), (-30.0, 48.0), (-30.0, -48.0), (-37.5, 12.0), (-37.5, -12.0)]
DECK2_SHELL_INSERTS = [(26.0, 51.0), (26.0, -51.0), (-32.0, 51.0), (-32.0, -51.0), (-37.5, 25.0), (-37.5, -25.0)]
SLED_T = 4.0           # sled plate
BOSS_H = 5.0           # board boss above the sled
FLANGE_T = 3.0         # flange of the shoulder and neck mounts

# ------------------------------------------------------------------ joints above the pelvis (left side)
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
NX, NY, NZ = (-1, 0, 0), (0, -1, 0), (0, 0, -1)
SH_CT_Y = 60.5                              # shoulder pitch case top (shaft face) at y
SH_Z = Z2T + FLANGE_T + 8.3                 # shoulder pitch axis: pocket floor on the flange
SH_X = 0.0
ARM_OUT = 6.0                               # arm moved out so it clears the torso shell (YuHou v4 look)
ROLL_Y = SH_CT_Y + J.HP[1] + 8.3 + ARM_OUT  # roll pocket outboard of the shoulder horn plate
ROLL_Z = SH_Z - 14.0                        # low enough to leave the shoulder horn screw reachable
ROLL_CT_X = 9.5
ELB_CT_Y = 69.7 + ARM_OUT                   # forearm plate inner face at y = ELB_CT_Y - 11.2 = 64.5
ELB_BRIDGE_R = 30.0                         # forearm U bridge below the elbow axis: passes under the upper arm bar
UPPER_ARM_EXT = 20.0                        # longer, slimmer arms; at rest the arm hangs at the roll lower limit
FOREARM_EXT = 15.0                          # (robot.REST_ROLL) to clear the hip
ELB_Z = ROLL_Z - 35.5 - UPPER_ARM_EXT       # elbow pocket clears the roll pocket at any roll angle
NECK_X = -3.0
NECK_CT_Z = Z2T + FLANGE_T + 26.5
HEAD_Z = NECK_CT_Z + J.HP[1] + 8.3          # head pitch axis: its pocket floor on the neck horn plate
HEAD_DECK = HEAD_Z + 20.0                   # underside of the head deck


def ct_joint(name, holder, driven, ct, a, b, idler, **kw):
    """A joint given the point where its shaft crosses the servo case top."""
    o = np.asarray(ct, float) + J.CENTER * np.asarray(a, float)
    return J.Joint(name, holder, driven, tuple(o), a, b, idler=idler, **kw)


def elbow_joint():
    """Elbow: horn plate inside, idler plate outside (U forearm centred under the upper arm). Leg gap: the one-piece
    U comes off the spline along the shaft once the idler screw is out."""
    return ct_joint("elbow", "upper_arm", "forearm", (0.0, ELB_CT_Y, ELB_Z), NY, NZ, True, gap=J.LEG_GAP)


def bx(x, y, z):
    return LEG.bx(x, y, z)


def cyl(r, p0, p1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    return cq.Solid.makeCylinder(r, float(np.linalg.norm(d)), cq.Vector(*p0), cq.Vector(*(d / np.linalg.norm(d))))


fuse = LEG.fuse


class Body:
    def __init__(self):
        self.joints = {
            "shoulder_pitch": ct_joint("shoulder_pitch", "shoulder_mount", "shoulder_link", (SH_X, SH_CT_Y, SH_Z),
                                       Y, NX, False),
            "shoulder_roll": ct_joint("shoulder_roll", "shoulder_link", "upper_arm", (ROLL_CT_X, ROLL_Y, ROLL_Z),
                                      X, NZ, False),
            "elbow": elbow_joint(),
            "neck_yaw": ct_joint("neck_yaw", "neck_mount", "neck_link", (NECK_X, 0.0, NECK_CT_Z), Z, NX, False),
            "head_pitch": J.Joint("head_pitch", "neck_link", "head_frame", (NECK_X, 0.0, HEAD_Z), Y, NX, idler=True,
                                  idler_part="head_idler"),
        }
        self.extra = []          # holes that are not joint features
        self.boards = {}         # placed board envelopes, for the checks and the pictures
        self.bays = {}           # bay name -> (deck, centre, axis, pitch, sled)
        self.parts = {}
        self.parts["pelvis_plate"] = self._pelvis()
        self.parts["deck_1"] = self._deck("deck_1", Z1)
        self.parts["deck_2"] = self._deck("deck_2", Z2)
        self._sleds()
        self.parts["shoulder_mount"] = self._finish("shoulder_mount", self._shoulder_mount())
        self.parts["shoulder_link"] = self._finish("shoulder_link", self._shoulder_link())
        self.parts["upper_arm"] = self._finish("upper_arm", self._upper_arm())
        self.parts["forearm"] = self._finish("forearm", self._forearm())
        self.parts["neck_mount"] = self._finish("neck_mount", self._neck_mount())
        self.parts["neck_link"] = self._finish("neck_link", self._neck_link())
        self.parts["head_frame"] = self._finish("head_frame", self._head_frame())
        self.parts["head_idler"] = self._finish("head_idler", self._head_idler())
        self.parts["cam_mount"] = self._cam_mount()
        # access to the horn screws hidden under the next joint
        sl = self.parts["shoulder_link"].cut(cyl(3.0, (SH_X, SH_CT_Y + 5, SH_Z), (SH_X, ROLL_Y + 12, SH_Z)))
        self.parts["shoulder_link"] = sl.clean()
        nl = self.parts["neck_link"].cut(cyl(2.6,
                                             (NECK_X, 0, NECK_CT_Z + 5), (NECK_X, 0, HEAD_Z + 10.0)))
        self.parts["neck_link"] = nl.clean()
        self.extra.append(J.Hole("neck_link", "neck_yaw.service", "access",
                                 "horn screw of neck yaw: straight down through both walls of the empty "
                                 "head-pitch pocket",
                                 (NECK_X, 0.0, round(HEAD_Z + 8.3, 3)), (0, 0, -1), 5.2, 0, "neck_yaw"))
        self.extra.append(J.Hole("shoulder_link", "shoulder_pitch.service", "access",
                                 "horn screw of shoulder pitch, under the roll pocket",
                                 (SH_X, round(ROLL_Y + 8.3, 3), SH_Z), (0, -1, 0), 6.0, 0, "shoulder_pitch"))

    # ------------------------------------------------------------------ helpers
    def _hole(self, part, hid, kind, fastener, pos, d, depth, direction=(0, 0, -1), joint="body"):
        self.extra.append(J.Hole(part, hid, kind, fastener, tuple(round(float(v), 3) for v in pos), direction, d, depth,
                                 joint))

    def _finish(self, name, body):
        for j in self.joints.values():
            if j.holder == name:
                body = body.cut(j.holder_cut(name))
            if j.driven == name:
                body = body.cut(j.driven_cut(name, "horn" if j.idler_part else "both"))
            if j.idler_part == name:
                body = body.cut(j.driven_cut(name, "idler"))
        return body.clean()

    def holes(self):
        out = [h for j in self.joints.values() for h in j.holes] + self.extra
        return sorted(out, key=lambda h: (h.part, h.id))

    # ------------------------------------------------------------------ deck 0: the pelvis plate
    BATT_C = (0.0, 0.0)
    PCA_C = (0.0, 36.5)
    HIP_SCREWS = [(x, s * (HIP_Y + d)) for s in (1, -1) for x in (-20.0, 10.0) for d in (-10.0, 10.0)]

    def _pelvis(self):
        p = "pelvis_plate"
        b = el.BOARDS["BATT"]
        bx0, bx1 = self.BATT_C[0] - b.size[0] / 2 - 1.0, self.BATT_C[0] + b.size[0] / 2 + 1.0
        s = LEG.rbx(DX, DY, (Z0, Z0T), DECK_R, "Z")
        walls = [bx((bx0 - 2.0, bx0), (-12.0, 12.0), (Z0T, Z0T + 8.0)),
                 bx((bx1, bx1 + 2.0), (-12.0, 12.0), (Z0T, Z0T + 8.0))]
        for sy in (1, -1):
            for x0, x1 in ((-25.5, -19.5), (20.5, 26.5)):
                walls.append(bx((x0, x1), (16.0, 18.0) if sy > 0 else (-18.0, -16.0), (Z0T, Z0T + 8.0)))
        s = fuse(s, *walls)
        # standoffs: M3 insert through the plate, flush with the top
        for i, (x, y) in enumerate(SO_XY):
            s = s.cut(cyl(2.0, (x, y, Z0 - 1), (x, y, Z0T + 1)))
            self._hole(p, f"so{i + 1}", "ins_m3_thru", "INS-M3, then a SO40 standoff screwed in from the top",
                       (x, y, Z0T), 4.0, 0)
        # leg modules: 4 × M2×6 each, head sunk in a counterbore, into hip_mount's inserts
        for i, (x, y) in enumerate(self.HIP_SCREWS):
            s = s.cut(cyl(1.15, (x, y, Z0 - 1), (x, y, Z0T + 1))).cut(cyl(2.2, (x, y, Z0T - 2.2), (x, y, Z0T + 1)))
            side = "L" if y > 0 else "R"
            self._hole(p, f"leg{side}{i % 4 + 1}", "cb_m2", f"M2x6 into the {side} hip_mount insert (head flush)",
                       (x, y, Z0T), 2.3, 0)
        # leg cable slots and battery strap slots
        for sy in (1, -1):
            s = s.cut(bx((-38.5, -34.0), (22.0, 36.0) if sy > 0 else (-36.0, -22.0), (Z0 - 1, Z0T + 1)))
            s = s.cut(bx((-10.5, 10.5), (18.5, 21.5) if sy > 0 else (-21.5, -18.5), (Z0 - 1, Z0T + 1)))
        # PCA9685 bays (SL-40, holes on the line |y| = 30 to stay clear of the leg screws)
        for side, sy in (("L", 1), ("R", -1)):
            for k, dx in enumerate((-20.0, 20.0)):
                x, y = self.PCA_C[0] + dx, sy * 30.0
                s = s.cut(cyl(1.6, (x, y, Z0 - 1), (x, y, Z0T + 1)))
                self._hole(p, f"bay_pca{side}{k + 1}", "ins_m2_thru", f"INS-M2 for sled_pca_{side} (M2x6)",
                           (x, y, Z0T), 3.2, 0)
            self.bays[f"PCA_{side}"] = ("pelvis_plate", (self.PCA_C[0], sy * self.PCA_C[1]), "x", 40, "sled_pca")
        # shell bottom ring: inserts pressed from below
        for i, (x, y) in enumerate(PELVIS_SHELL_INSERTS):
            s = s.cut(cyl(1.6, (x, y, Z0 - 0.01), (x, y, Z0 + 4.0)))
            self._hole(p, f"shell{i + 1}", "ins_m2", "INS-M2 from below, shell bottom ring (M2x6)", (x, y, Z0), 3.2,
                       4.0, (0, 0, 1))
        return s.clean()

    # ------------------------------------------------------------------ decks 1 and 2
    DECK1_BAYS = {  # name: (centre, long axis, pitch, offset across, sled)
        "PERF": ((13.0, 0.0), "y", 40, -22.0, "sled_perf"),
        "UBEC": ((-31.0, -12.0), "y", 40, 0.0, "sled_ubec"),     # upright along the back edge: 12 deep, not 29
        "BUCK": ((-31.0, 32.5), "y", 16, 0.0, "sled_buck"),      # upright, beside the UBEC
    }
    # Radxa Zero 3W (eMMC, no microSD card): USB-C and micro HDMI face +x (front, 30 free), header on the back
    # long edge; the CSI FPC end (+y) gets 2.5 to the shoulder mount for the ribbon's upward fold
    DECK2_BAYS = {"RADXA": ((24.5, -1.0), "y", 40, -12.5, "sled_radxa"),
                  # INA226s between the neck flange (|y| <= 16) and the shoulder flanges (|y| >= 34)
                  "INA_L": ((-6.0, 25.0), "x", 20, 0.0, "sled_ina"),
                  "INA_R": ((-6.0, -25.0), "x", 20, 0.0, "sled_ina")}
    SH_FLANGE_HOLES = [(-25.0, 37.0), (-25.0, 50.0), (15.5, 37.0), (15.5, 50.0)]
    NECK_FLANGE_HOLES = [(-26.0, 12.5), (-26.0, -12.5), (2.0, 12.5), (2.0, -12.5)]

    @staticmethod
    def bay_points(c, axis, pitch, off):
        u = np.array([1.0, 0.0]) if axis == "x" else np.array([0.0, 1.0])
        v = np.array([0.0, 1.0]) if axis == "x" else np.array([1.0, 0.0])
        c = np.asarray(c, float)
        return [tuple(c + d * pitch / 2 * u + off * v) for d in (-1, 1)]

    def _deck(self, p, z):
        zt = z + TD
        s = LEG.rbx(DX, DY, (z, zt), DECK_R, "Z")
        for i, (x, y) in enumerate(SO_XY):
            s = s.cut(cyl(1.65, (x, y, z - 1), (x, y, zt + 1)))
            what = "SO35 male thread down into SO40" if p == "deck_1" else "M3x6 from the top into SO35"
            self._hole(p, f"so{i + 1}", "clr_so", what, (x, y, zt), 3.3, 0)
        s = s.cut(bx((DX[0] - 1.0, DX[0] + 2.5), (-10.0, 10.0), (z - 1, zt + 1)))  # back cable notch
        bays = self.DECK1_BAYS if p == "deck_1" else self.DECK2_BAYS
        for name, (c, axis, pitch, off, sled) in bays.items():
            for k, (x, y) in enumerate(self.bay_points(c, axis, pitch, off)):
                s = s.cut(cyl(1.6, (x, y, z - 1), (x, y, zt + 1)))
                self._hole(p, f"bay_{name.lower()}{k + 1}", "ins_m2_thru", f"INS-M2 for {sled} (M2x5)", (x, y, zt),
                           3.2, 0)
            self.bays[name] = (p, c, axis, pitch, sled)
        if p == "deck_2":
            for k, (x, y) in enumerate(self.SH_FLANGE_HOLES + [(x, -y) for x, y in self.SH_FLANGE_HOLES]):
                s = s.cut(cyl(1.6, (x, y, z - 1), (x, y, zt + 1)))
                side = "L" if y > 0 else "R"
                self._hole(p, f"shoulder{side}{k % 4 + 1}", "ins_m2_thru", f"INS-M2 for shoulder_mount {side} (M2x6)",
                           (x, y, zt), 3.2, 0)
            for k, (x, y) in enumerate(self.NECK_FLANGE_HOLES):
                s = s.cut(cyl(1.6, (x, y, z - 1), (x, y, zt + 1)))
                self._hole(p, f"neck{k + 1}", "ins_m2_thru", "INS-M2 for neck_mount (M2x6)", (x, y, zt), 3.2, 0)
            for i, (x, y) in enumerate(DECK2_SHELL_INSERTS):
                s = s.cut(cyl(1.6, (x, y, z - 1), (x, y, zt + 1)))
                self._hole(p, f"shell{i + 1}", "ins_m2_thru", "INS-M2, shell top ring (M2x6)", (x, y, zt), 3.2, 0)
        return s.clean()

    # ------------------------------------------------------------------ sleds
    SLEDS = {  # sled: (board, length along u, width across v, attach offset across, tie-mounted)
        "sled_pca": ("PCA", 64.0, 29.0, -6.5, False),
        "sled_perf": ("PERF", 72.0, 52.0, -22.0, False),
        "sled_radxa": ("RADXA", 65.0, 31.0, -12.5, False),
        "sled_ubec": ("UBEC", 64.0, 12.0, 0.0, True),     # upright: base 12 deep, the module stands on edge
        "sled_buck": ("BUCK", 24.0, 12.0, 0.0, True),
        "sled_ina": ("INA", 25.0, 17.0, 0.0, True),
    }

    UPRIGHT = {"sled_ubec", "sled_buck"}   # back wall 3 thick; the module stands against its front face, 2 ties
    UPRIGHT_WALL = 3.0

    def _sleds(self):
        """Each sled is built where it sits (the left one where there are two); its drawing uses the bay centre."""
        placed = {"sled_pca": "PCA_L", "sled_perf": "PERF", "sled_radxa": "RADXA", "sled_ubec": "UBEC",
                  "sled_buck": "BUCK", "sled_ina": "INA_L"}
        for sled, bay in placed.items():
            self.parts[sled] = self._sled(sled, bay)
        for bay in ("PCA_R", "INA_R"):                          # the right ones: board envelopes only
            self._sled(self.bays[bay][4], bay, envelope_only=True)

    def _sled(self, sled, bay, envelope_only=False):
        deck, c, axis, pitch, _ = self.bays[bay]
        code, L, W, off, tie = self.SLEDS[sled]
        b = el.BOARDS[code]
        mirror = c[1] < 0 and bay.endswith("_R")
        zt = Z0T if deck == "pelvis_plate" else (Z1T if deck == "deck_1" else Z2T)
        u = np.array([1.0, 0.0, 0.0]) if axis == "x" else np.array([0.0, 1.0, 0.0])
        v = np.array([0.0, 1.0, 0.0]) if axis == "x" else np.array([1.0, 0.0, 0.0])
        if mirror:
            v = -v if axis == "x" else v
            off_v = off
        else:
            off_v = off
        C = np.array([c[0], c[1], zt])

        def at(du, dv, dz=0.0):
            return C + du * u + dv * v + np.array([0, 0, dz])

        def rect(u0, u1, v0, v1, z0, z1):
            p0, p1 = at(u0, v0), at(u1, v1)
            return bx(sorted((p0[0], p1[0])), sorted((p0[1], p1[1])), (zt + z0, zt + z1))

        if sled in self.UPRIGHT:
            return self._upright_sled(sled, bay, code, L, W, off_v, rect, at, envelope_only)
        # board envelope above the sled
        bz0 = SLED_T + (0.0 if tie else BOSS_H) + (1.0 if tie else 0.0)
        env = rect(-b.size[0] / 2, b.size[0] / 2, -b.size[1] / 2, b.size[1] / 2, bz0 - (0 if tie else b.bottom * 0),
                   bz0 + b.pcb + b.top)
        self.boards[f"{code}_{bay}"] = env
        if envelope_only:
            return None
        s = rect(-L / 2, L / 2, -W / 2, W / 2, 0.0, SLED_T)
        p = sled
        for k, du in enumerate((-pitch / 2, pitch / 2)):
            q = at(du, off_v)
            s = s.cut(cyl(1.15, q + [0, 0, -1], q + [0, 0, SLED_T + 1])).cut(
                cyl(2.2, q + [0, 0, SLED_T - 2.2], q + [0, 0, SLED_T + 1]))
            self._hole(p, f"attach{k + 1}", "cb_m2", f"M2x5 into the {deck} bay {bay}", q + [0, 0, SLED_T], 2.3, 0,
                       joint=bay)
        if not tie:
            for k, (hu, hv) in enumerate(b.holes):
                q = at(hu, hv, SLED_T)
                s = s.fuse(cyl(3.0, q, q + [0, 0, BOSS_H]))
                s = s.cut(cyl(1.6, q + [0, 0, BOSS_H - 5.0], q + [0, 0, BOSS_H + 1]))
                self._hole(p, f"boss{k + 1}", "boss_m2", f"INS-M2 in the boss, M2x6 through the {code} board",
                           q + [0, 0, BOSS_H], 3.2, 5.0, joint=bay)
            if code == "PERF":     # wires under the perfboard: keep the attach screws in the open
                pass
        else:
            # two ties around the module, slots just outside its long sides, and four corner stops 2 high
            for k, du in enumerate((-b.size[0] / 2 + 6.0, b.size[0] / 2 - 6.0)):
                for sv in (-1, 1):
                    q = at(du, sv * (b.size[1] / 2 + 1.6))
                    s = s.cut(bx((q[0] - (1.5 if axis == "x" else 0.8), q[0] + (1.5 if axis == "x" else 0.8)),
                                 (q[1] - (0.8 if axis == "x" else 1.5), q[1] + (0.8 if axis == "x" else 1.5)),
                                 (zt - 1, zt + SLED_T + 1)))
                    self._hole(p, f"tie{k + 1}{'ab'[sv > 0]}", "tie", "cable tie around the module",
                               q + [0, 0, SLED_T], 1.6, 0, joint=bay)
            for su in (-1, 1):
                for sv in (-1, 1):
                    q0 = (su * (b.size[0] / 2 + 0.5), su * (b.size[0] / 2 + 2.0))
                    s = s.fuse(rect(min(q0), max(q0), sv * (b.size[1] / 2 - 4.0), sv * (b.size[1] / 2 + 0.5),
                                    SLED_T, SLED_T + 2.0) if sv > 0 else
                               rect(min(q0), max(q0), sv * (b.size[1] / 2 + 0.5), sv * (b.size[1] / 2 - 4.0),
                                    SLED_T, SLED_T + 2.0))
        return s.clean()

    def _upright_sled(self, sled, bay, code, L, W, off_v, rect, at, envelope_only):
        """Base plate on the deck (2 screws) and a back wall; the module stands on its long edge against the wall's
        front face (+v), held by 2 cable ties through slots in the wall. Board size (length, height), thickness
        pcb + top."""
        b = el.BOARDS[code]
        w0 = -W / 2 + self.UPRIGHT_WALL                  # wall front face
        thick = b.pcb + b.top
        env = rect(-b.size[0] / 2, b.size[0] / 2, w0 + 0.5, w0 + 0.5 + thick, SLED_T, SLED_T + b.size[1])
        self.boards[f"{code}_{bay}"] = env
        if envelope_only:
            return None
        h = b.size[1] - 2.0
        s = fuse(rect(-L / 2, L / 2, -W / 2, W / 2, 0.0, SLED_T), rect(-L / 2, L / 2, -W / 2, w0, SLED_T, SLED_T + h))
        p = sled
        for k, du in enumerate((-self.bays[bay][3] / 2, self.bays[bay][3] / 2)):
            q = at(du, off_v)
            s = s.cut(cyl(1.15, q + [0, 0, -1], q + [0, 0, SLED_T + 1])).cut(
                cyl(2.2, q + [0, 0, SLED_T - 2.2], q + [0, 0, SLED_T + 1]))
            self._hole(p, f"attach{k + 1}", "cb_m2", f"M2x5 into the deck bay {bay}", q + [0, 0, SLED_T], 2.3, 0,
                       joint=bay)
        across = tuple(float(c) for c in at(0, 1) - at(0, 0))
        for k, du in enumerate((-b.size[0] / 2 + 8.0, b.size[0] / 2 - 8.0)):
            s = s.cut(rect(du - 1.5, du + 1.5, -W / 2 - 1, w0 + 1, SLED_T + h / 2 - 0.8, SLED_T + h / 2 + 0.8))
            self._hole(p, f"tie{k + 1}", "tie", "cable tie through the wall, around the module",
                       at(du, -W / 2, SLED_T + h / 2), 1.6, 0, direction=across, joint=bay)
        return s.clean()

    # ------------------------------------------------------------------ shoulder (left)
    def _shoulder_mount(self):
        j = self.joints["shoulder_pitch"]
        f = bx((-28.0, 19.0), (34.0, 54.0), (Z2T, Z2T + FLANGE_T))
        s = fuse(j.holder_add(seat=[NZ]), f)
        for k, (x, y) in enumerate(self.SH_FLANGE_HOLES):
            s = s.cut(cyl(1.15, (x, y, Z2T - 1), (x, y, Z2T + FLANGE_T + 1)))
            self._hole("shoulder_mount", f"flange{k + 1}", "clr_m2", "M2x6 into deck_2 (head on the flange)",
                       (x, y, Z2T + FLANGE_T), 2.3, 0)
        return s

    def _shoulder_link(self):
        jp, jr = self.joints["shoulder_pitch"], self.joints["shoulder_roll"]
        y0 = SH_CT_Y + J.HP[0]
        web = LEG.rbx((-12.0, 2.7), (y0, ROLL_Y - 8.3), (ROLL_Z + 2.0, SH_Z - 4.0), LEG.ARM_R, "Y")
        return fuse(jp.horn_disc(), jr.holder_add(seat=[NY]), web)

    def _upper_arm(self):
        jr, je = self.joints["shoulder_roll"], self.joints["elbow"]
        hp = sorted(p[0] for p in jr.a_range(J.HP))
        y, r = (ROLL_Y - 3.5, ROLL_Y + 10.0), LEG.ARM_R
        bar = LEG.rbx((hp[0], hp[1]), y, (ELB_Z - 18.0, ROLL_Z), r, "X")
        web = LEG.rbx((8.3 - 0.01, hp[0] + 0.01), y, (ELB_Z - 18.0, ELB_Z + 7.0), r, "X")
        return fuse(jr.horn_disc(), je.holder_add(seat=[X]), bar, web)

    def _forearm(self):
        # U bracket: horn plate inside, idler plate outside, bridged ELB_BRIDGE_R below the axis; the bridge face
        # stays outside the upper arm bar's lower front corner (27.4 mm from the axis) over the whole elbow range
        je = self.joints["elbow"]
        y = sorted(p[1] for p in je.a_range(J.HP))
        yi = sorted(p[1] for p in je.a_range(je.IP))
        yc = (y[0] + yi[1]) / 2                   # bar and mitten centred under the upper arm
        hz = ELB_Z - FOREARM_EXT                  # hand height reference
        zb = ELB_Z - ELB_BRIDGE_R
        sides = [bx((-6.0, 6.0), yy, (zb - 6.0, ELB_Z)) for yy in (y, yi)]
        bridge = bx((-6.0, 6.0), (y[0], yi[1]), (zb - 6.0, zb))
        bar = LEG.rbx((-6.0, 6.0), (yc - 6.75, yc + 6.75), (hz - 42.0, zb), 3.0, "Z")      # R3 like the mitten
        mitten = cq.Workplane().box(18.0, 10.0, 30.0).edges().fillet(3.0).val() \
            .moved(cq.Location(cq.Vector(0.0, yc, hz - 55.0)))
        thumb = cyl(3.5, (9.0, yc, hz - 50.0), (12.0, yc, hz - 50.0))
        s = fuse(je.horn_disc(), je.idler_disc(), *sides, bridge, bar, mitten, thumb)
        # chamfer the bridge's front top edge between the plates: at full flex (-130) it would reach the upper arm
        # bar (x <= 20.7 above the axis); keep 22 mm from the axis along the bar's direction at that angle
        cut = bx((-60.0, 60.0), (y[1], yi[0]), (ELB_Z - 22.0, ELB_Z + 60.0))
        return s.cut(cut.rotate(cq.Vector(0, 0, ELB_Z), cq.Vector(0, 1, ELB_Z), 40.0))

    # ------------------------------------------------------------------ neck and head
    def _neck_mount(self):
        j = self.joints["neck_yaw"]
        f = bx((-30.0, 6.0), (-16.0, 16.0), (Z2T, Z2T + FLANGE_T))
        s = fuse(j.holder_add(seat=[NZ]), f)
        for k, (x, y) in enumerate(self.NECK_FLANGE_HOLES):
            s = s.cut(cyl(1.15, (x, y, Z2T - 1), (x, y, Z2T + FLANGE_T + 1)))
            self._hole("neck_mount", f"flange{k + 1}", "clr_m2", "M2x6 into deck_2 (head on the flange)",
                       (x, y, Z2T + FLANGE_T), 2.3, 0)
        return s

    def _neck_link(self):
        jy, jp = self.joints["neck_yaw"], self.joints["head_pitch"]
        return fuse(jy.horn_disc(), jp.holder_add(seat=[NZ]))

    HEAD_X = (-27.0, 27.0)
    HEAD_Y = (-24.0, 24.0)

    def _head_frame(self):
        jp = self.joints["head_pitch"]
        hp = sorted(p[1] for p in jp.a_range(J.HP))
        ip = sorted(p[1] for p in jp.a_range(jp.IP))
        hd = HEAD_DECK
        # the idler side is a separate part (head_idler, N3i): N3 slides onto the spline along the axis with
        # nothing in the way, then N3i goes on the idler pivot and is bolted under the deck (N3 review G-1)
        bars = [bx((NECK_X - 6.0, NECK_X + 6.0), (hp[0], hp[1]), (HEAD_Z, hd))]
        deck = bx(self.HEAD_X, self.HEAD_Y, (hd, hd + 3.0))
        face = bx((self.HEAD_X[1] - 3.0, self.HEAD_X[1]), self.HEAD_Y, (hd - 26.0, hd))
        s = fuse(jp.horn_disc(), *bars, deck, face)
        # two M2 inserts through the deck for the idler part, screws from below through its pad
        yi = (ip[0] + ip[1]) / 2
        for k, x in enumerate(self.IDLER_SCREW_X):
            s = s.cut(cyl(1.6, (x, yi, hd - 1), (x, yi, hd + 4)))
            self._hole("head_frame", f"idler{k + 1}", "ins_m2_thru", "INS-M2 for head_idler (M2x6 from below)",
                       (x, yi, hd + 3.0), 3.2, 0)
        # camera mount bay (SL-20 across y) and display ties on the face plate
        for k, y in enumerate((-10.0, 10.0)):
            x = 12.0
            s = s.cut(cyl(1.6, (x, y, hd - 1), (x, y, hd + 4)))
            self._hole("head_frame", f"bay_cam{k + 1}", "ins_m2_thru", "INS-M2 for cam_mount (M2x6)", (x, y, hd + 3.0),
                       3.2, 0)
        # slot for the camera ribbon behind cam_mount: the camera sits connector-up (image flipped by the driver,
        # libcamera rotation=180) so the FFC folds over the top of the wedge, runs down its back and through here
        s = s.cut(bx(self.CSI_SLOT[0], self.CSI_SLOT[1], (hd - 1, hd + 4)))
        self._hole("head_frame", "csi1", "cable", "slot 3.5 x 18 for the camera FFC (Pi Zero cable, 22 to 15 pin)",
                   ((self.CSI_SLOT[0][0] + self.CSI_SLOT[0][1]) / 2, 0.0, hd + 3.0), 18.0, 0, (0, 0, -1))
        s = fuse(s, self._disp_holder())
        # cable window behind the display: the GH1.25 plug and its lead go into the head, then down the neck
        x1 = self.HEAD_X[1]
        zb = hd - 26.0
        s = s.cut(bx((x1 - 3.1, x1 + 0.1), (-self.DISP_WIN / 2, self.DISP_WIN / 2), (zb + 5.0, zb + 22.0)))
        self._hole("head_frame", "disp_win1", "cable", f"window {self.DISP_WIN:.0f} x 17 for the display plug and lead",
                   (x1, 0.0, zb + 13.5), self.DISP_WIN, 0, (-1, 0, 0))
        # shell head: 4 inserts in the deck corners, from the top
        for k, (x, y) in enumerate([(-23.0, 20.0), (-23.0, -20.0), (2.0, 20.0), (2.0, -20.0)]):
            s = s.cut(cyl(1.6, (x, y, hd - 1), (x, y, hd + 4)))
            self._hole("head_frame", f"shell{k + 1}", "ins_m2_thru", "INS-M2, head shell (M2x6)", (x, y, hd + 3.0),
                       3.2, 0)
        # display envelope on the face plate (panel + PCB in front, the GH1.25 plug through the window behind)
        d = el.BOARDS["DISP"]
        xb = self.HEAD_X[1] + self.DISP_GAP
        self.boards["DISP"] = fuse(bx((xb, xb + d.top), (-d.size[0] / 2, d.size[0] / 2), (zb, zb + d.size[1])),
                                   bx((xb - d.bottom, xb), (-8.0, 8.0), (zb + 8.0, zb + 19.0)))
        return s

    # display holder on the face plate: bottom ledge, two side rails with front lips over the panel border, a
    # detent bump at the top of each rail; the module slides in from above and clicks past the bumps
    DISP_GAP = 0.3          # face plate to module back
    DISP_WALL = 1.2         # rail and ledge thickness (0.6 to the head shell)
    DISP_LIP = (0.8, 1.8)   # front lip thickness, overlap onto the panel border (active area 42.7 of 51.2)
    DISP_WIN = 32.0         # cable window width
    CSI_SLOT = ((0.5, 4.0), (-9.0, 9.0))     # x, y of the camera ribbon slot in the head deck

    def _disp_holder(self):
        d = el.BOARDS["DISP"]
        L, H = d.size
        x0 = self.HEAD_X[1]
        xf = x0 + self.DISP_GAP + d.top + 0.2               # module front + 0.2
        zb = HEAD_DECK - 26.0
        w, (lt, lo) = self.DISP_WALL, self.DISP_LIP
        yo = L / 2 + 0.2
        top = zb + H + 1.2
        parts = [bx((x0, xf + lt), (-yo - w, yo + w), (zb - w, zb))]                       # ledge
        for sy in (-1, 1):
            parts.append(bx((x0, xf + lt), sorted((sy * yo, sy * (yo + w))), (zb - w, top)))   # rail
            parts.append(bx((xf, xf + lt), sorted((sy * (L / 2 - lo), sy * (yo + w))), (zb - w, top)))   # lip
            parts.append(bx((x0, xf), sorted((sy * (yo - 0.5), sy * yo)), (zb + H + 0.2, zb + H + 1.0)))  # bump
        parts.append(bx((xf, xf + lt), (-yo - w, yo + w), (zb - w, zb + 1.5)))           # bottom lip
        s = fuse(*parts)
        # 45 deg chamfer on the two lower outer corners: the head shell narrows there
        for sy in (-1, 1):
            c = bx((x0 - 1, xf + lt + 1), (-3.0, 3.0), (-3.0, 3.0)).rotate((0, 0, 0), (1, 0, 0), 45)
            s = s.cut(c.moved(cq.Location(cq.Vector(0, sy * (yo + w), zb - w))))
        return s

    IDLER_SCREW_X = (NECK_X - 15.0, NECK_X - 10.0)     # clear of the idler disc (R7.5) for a hex key from below
    IDLER_PAD = 3.0                                    # pad under the deck that carries the two screws

    def _head_idler(self):
        """N3i: idler plate, its bar and a pad bolted under the head deck. The pad holes are clearance (Ø2.3), so
        on assembly the part takes its place from the bearing on the idler pivot: it absorbs ±0.15 mm of axial
        and radial error between the two pivots (N3 review B-1, C-1)."""
        jp = self.joints["head_pitch"]
        ip = sorted(p[1] for p in jp.a_range(jp.IP))
        hd = HEAD_DECK
        bar = bx((NECK_X - 6.0, NECK_X + 6.0), (ip[0], ip[1]), (HEAD_Z, hd - self.IDLER_PAD))
        pad = bx((self.IDLER_SCREW_X[0] - 3.0, NECK_X + 6.0), (ip[0], ip[1]), (hd - self.IDLER_PAD, hd))
        s = fuse(jp.idler_disc(), bar, pad)
        yi = (ip[0] + ip[1]) / 2
        for k, x in enumerate(self.IDLER_SCREW_X):
            s = s.cut(cyl(1.15, (x, yi, hd - self.IDLER_PAD - 1), (x, yi, hd + 1)))
            self._hole("head_idler", f"pad{k + 1}", "clr_m2", "M2x6 up into the head deck insert",
                       (x, yi, hd - self.IDLER_PAD), 2.3, 0, (0, 0, 1))
        # relief under the head-shell insert that sits over the pad (melt room)
        for x, y in [(-23.0, -20.0), (2.0, -20.0)]:
            s = s.cut(cyl(1.6, (x, y, hd - 1), (x, y, hd + 1)))
        return s

    def _cam_mount(self):
        """Wedge: base on the head deck (SL-20), front face tilted 15° down for the camera, ToF below it."""
        hd = HEAD_DECK + 3.0
        t = np.radians(15.0)
        n = np.array([np.cos(t), 0, -np.sin(t)])     # face normal, looking forward and down
        up = np.array([np.sin(t), 0, np.cos(t)])
        base = bx((6.0, 24.0), (-16.0, 16.0), (hd, hd + 3.0))
        o = np.array([22.0, 0.0, hd])                  # bottom edge of the face, inner side
        pts = [o, o + 3.0 * n, o + 3.0 * n + 34.0 * up, o + 34.0 * up]
        wp = cq.Workplane("XZ").polyline([(p[0], p[2]) for p in pts]).close().extrude(16.0, both=True)
        s = base.fuse(wp.val())
        rib = cq.Workplane("XZ").polyline([(6.0, hd + 3.0), (22.0, hd + 3.0), (22.0 + 34 * up[0], hd + 34 * up[2]),
                                           (19.0 + 34 * up[0] * 0.6, hd + 34 * up[2] * 0.6)]).close() \
            .extrude(1.5, both=True).val()
        s = s.fuse(rib.moved(cq.Location(cq.Vector(0, 14.0, 0)))).fuse(rib.moved(cq.Location(cq.Vector(0, -14.0, 0))))
        for k, y in enumerate((-10.0, 10.0)):
            q = np.array([12.0, y, hd])
            s = s.cut(cyl(1.15, q - [0, 0, 1], q + [0, 0, 4])).cut(cyl(2.2, q + [0, 0, 0.8], q + [0, 0, 4]))
            self._hole("cam_mount", f"attach{k + 1}", "cb_m2", "M2x6 into the head deck", q + [0, 0, 3.0], 2.3, 0)
        face0 = o + 3.0 * n
        cam = el.BOARDS["CAM"]
        cc = face0 + 24.0 * up
        for k, (hy, hz) in enumerate(cam.holes):
            q = cc + hy * np.array([0, 1.0, 0]) + hz * up
            s = s.fuse(cyl(2.5, q - 0.5 * n, q + 2.5 * n)).cut(cyl(1.6, q - 2.5 * n, q + 3.0 * n))
            self._hole("cam_mount", f"cam{k + 1}", "boss_m2", "INS-M2 (pressed from the front), M2x6 through the "
                       "camera", tuple(q + 2.5 * n), 3.2, 5.0, tuple(np.round(-n, 4)))
        s = s.cut(cyl(4.5, cc - 4 * n, cc + 4 * n))                       # lens and ribbon clearance
        tof = el.BOARDS["TOF"]
        tc = face0 + 7.0 * up
        for k, (hy, hz) in enumerate(tof.holes):
            q = tc + hy * np.array([0, 1.0, 0]) + hz * up
            s = s.fuse(cyl(2.5, q - 0.5 * n, q + 2.5 * n)).cut(cyl(1.6, q - 2.5 * n, q + 3.0 * n))
            self._hole("cam_mount", f"tof{k + 1}", "boss_m2", "INS-M2 (pressed from the front), M2x6 through the "
                       "ToF board", tuple(q + 2.5 * n), 3.2, 5.0, tuple(np.round(-n, 4)))
        # Cut flush at hd to eliminate knife-edge protruding below the mount base
        s = s.cut(bx((-50.0, 50.0), (-50.0, 50.0), (hd - 10.0, hd)))
        return s.clean()

    # ------------------------------------------------------------------ bought parts placed
    def servos(self, cots=False):
        return {f"servo_{n}": j.servo_solid(cots=cots) for n, j in self.joints.items()}

    def horns(self):
        return {f"horn_{n}": j.horn_solid() for n, j in self.joints.items()}

    def spacers(self):
        return {f"spacer_{n}": j.spacer_solid() for n, j in self.joints.items() if j.idler}

    def standoffs(self):
        out = {}
        for i, (x, y) in enumerate(SO_XY):
            out[f"so40_{i + 1}"] = cq.Solid.makeCylinder(3.17, SO_A, cq.Vector(x, y, Z0T))
            out[f"so35_{i + 1}"] = cq.Solid.makeCylinder(3.17, SO_B, cq.Vector(x, y, Z1T))
        return out

    def battery(self):
        b = el.BOARDS["BATT"]
        c = self.BATT_C
        return bx((c[0] - b.size[0] / 2, c[0] + b.size[0] / 2), (-b.size[1] / 2, b.size[1] / 2),
                  (Z0T + 0.01, Z0T + b.top))

    def sensors(self):
        import sensors as sens
        return sens.get_body_sensors(self)

    def summary(self):
        return dict(Z0=Z0, Z0T=round(Z0T, 2), Z1=round(Z1, 2), Z1T=round(Z1T, 2), Z2=round(Z2, 2), Z2T=round(Z2T, 2),
                    shoulder_axis_z=round(SH_Z, 2), roll_axis=(ROLL_CT_X, round(ROLL_Y, 2), round(ROLL_Z, 2)),
                    elbow_z=round(ELB_Z, 2), neck_case_top=round(NECK_CT_Z, 2), head_pitch_z=round(HEAD_Z, 2),
                    head_deck=round(HEAD_DECK, 2))


if __name__ == "__main__":
    b = Body()
    print(b.summary())
    for n, p in b.parts.items():
        bb = p.BoundingBox()
        print(f"{n:15s} vol {p.Volume() / 1000:6.2f} cm3  x {bb.xmin:6.1f}..{bb.xmax:6.1f}"
              f"  y {bb.ymin:6.1f}..{bb.ymax:6.1f}"
              f"  z {bb.zmin:6.1f}..{bb.zmax:6.1f}  valid {p.isValid()}")
    print(len(b.holes()), "holes")

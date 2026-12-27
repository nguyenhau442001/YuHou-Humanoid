"""The training worker's per-robot work in numba, the same numbers as the numpy code it stands for
(test_yuhou_rl_fastenv): step_batch's physics (_physics: each robot's decimation mj_steps, Realism's servo law before
each, back to back so its model and data stay in cache, calling MuJoCo's C mj_step on the model and data addresses),
foot forces and ToF range (_sensors), the sensor models and observation (_sense_obs), the action map (_action_map),
the thermal model, privileged values and termination (_finish_obs) and the minimal reward's row with its foot FK
(_row, _planned_lift). Op by op as numpy does them (no fastmath; libm's cos and sin; numpy's pairwise sums; the 3 x
3 matmul's fma chain); what goes through BLAS otherwise (transposed products, strided dots) stays numpy's.
Needs numba (in uv.lock through cadquery); AVAILABLE says if it imported, else the callers keep the numpy path.
"""
import math
import os
from pathlib import Path

import mujoco
import numpy as np

_REPO = next((p for p in Path(__file__).resolve().parents if (p / ".git").exists() or (p / "AGENTS.md").exists()), None)
if _REPO is not None:     # numba's cache of the kernels in the runs folder git ignores, not next to the sources
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_REPO / "software" / "ai" / "runs" / "cache" / "numba"))
try:
    from llvmlite import ir
    import numba
    from numba import types
    from numba.core import cgutils
    from numba.extending import intrinsic
except ImportError:       # the callers keep the numpy path
    numba = None
AVAILABLE = numba is not None
if AVAILABLE and _REPO is not None and not numba.config.CACHE_DIR:      # numba imported before this module
    numba.config.CACHE_DIR = os.environ["NUMBA_CACHE_DIR"]

if AVAILABLE:
    import llvmlite.binding as llvm
    _LIB = next(Path(mujoco.__file__).parent.glob("libmujoco*.dylib"), None) or \
        next(Path(mujoco.__file__).parent.glob("libmujoco.so*"))
    llvm.load_library_permanently(str(_LIB))       # MuJoCo's C functions by symbol: the kernels can be cached

    def _c_call(name, restype, argtypes):
        """An intrinsic calling the C function name (MuJoCo's, libm's) by symbol, not through a ctypes pointer (a
        dynamic global numba will not cache), nobuiltin: LLVM keeps the call as written (it fuses libm's sin and cos
        of one angle into sincos, and numba's math.cos / sin differ from CPython's in ~1 % of angles)."""
        def codegen(context, builder, signature, llargs):
            ll = context.get_value_type
            fnty = ir.FunctionType(ir.VoidType() if restype is types.none else ll(restype), [ll(t) for t in argtypes])
            fn = cgutils.get_or_insert_function(builder.module, fnty, name)
            fn.attributes.add("nobuiltin")
            cast = [context.cast(builder, v, t, u) for v, t, u in zip(llargs, signature.args, argtypes)]
            out = builder.call(fn, cast)
            return context.get_dummy_value() if restype is types.none else out
        if len(argtypes) == 1:
            def call(typingctx, a):
                return restype(a), codegen
        elif len(argtypes) == 2:
            def call(typingctx, a, b):
                return restype(a, b), codegen
        else:
            def call(typingctx, a, b, c, d, e, f, g, h, i):
                return restype(a, b, c, d, e, f, g, h, i), codegen
        return intrinsic(call)

    _u64, _f = types.uint64, types.float64
    _mj_step = _c_call("mj_step", types.none, (_u64, _u64))          # mjModel*, mjData*
    # m, d, pnt, vec, geomgroup, flg_static, bodyexclude, geomid, normal -> distance
    _mj_ray = _c_call("mj_ray", _f, (_u64,) * 5 + (types.uint8, types.int32, _u64, _u64))
    _cos, _sin = _c_call("cos", _f, (_f,)), _c_call("sin", _f, (_f,))

    def _pointer(dtype):
        @intrinsic
        def ptr(typingctx, addr):
            """The dtype pointer at address addr (uint64)."""
            sig = types.CPointer(dtype)(types.uint64)

            def codegen(context, builder, signature, args):
                return builder.inttoptr(args[0], context.get_value_type(types.CPointer(dtype)))
            return sig, codegen
        return ptr
    _f64, _i32 = _pointer(types.float64), _pointer(types.int32)

    @intrinsic
    def _fma(typingctx, a, b, c):
        """a * b + c rounded once (LLVM fma): numpy's 3 x 3 matmul (Accelerate) sums each entry so."""
        sig = types.float64(types.float64, types.float64, types.float64)

        def codegen(context, builder, signature, args):
            dbl = context.get_value_type(types.float64)
            f = cgutils.get_or_insert_function(builder.module, ir.FunctionType(dbl, [dbl] * 3), "llvm.fma.f64")
            return builder.call(f, args)
        return sig, codegen

    @numba.njit(cache=True)
    def _rot(x, y, z, a):
        """yuhou_gait._rot."""
        c, s, C = _cos(a), _sin(a), 1 - _cos(a)
        return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                         [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                         [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])

    @numba.njit(cache=True)
    def _planned_lift(parent, axis, has_axis, xyz, qi, left, right, ref, roll):
        """yuhou_rl_reward.planned_lift: yuhou_gait.Model.fk down the chain links (parent: index in the chain, -1 the
        base; qi: joint index in ref, -1 reads 0), each R = Rp @ rot (numpy's matmul: an fma chain per entry) and
        p = pp + Rp @ xyz; then |(Rx(roll) @ (p_left - p_right))[2]|."""
        n = len(parent)
        R, P = np.empty((n + 1, 3, 3)), np.zeros((n + 1, 3))
        R[n] = np.eye(3)        # the base, at index -1
        for k in range(n):
            Rp, pp = R[parent[k]], P[parent[k]]
            for r in range(3):
                P[k, r] = pp[r] + (Rp[r, 0] * xyz[k, 0] + Rp[r, 1] * xyz[k, 1] + Rp[r, 2] * xyz[k, 2])
            if not has_axis[k]:
                R[k] = Rp
                continue
            B = _rot(axis[k, 0], axis[k, 1], axis[k, 2], ref[qi[k]] if qi[k] >= 0 else 0.0)
            for r in range(3):
                for c in range(3):
                    R[k, r, c] = _fma(Rp[r, 2], B[2, c], _fma(Rp[r, 1], B[1, c], Rp[r, 0] * B[0, c]))
        X = _rot(1.0, 0.0, 0.0, roll)
        d = P[left] - P[right]
        return abs(X[2, 0] * d[0] + X[2, 1] * d[1] + X[2, 2] * d[2])

    @numba.njit(cache=True)
    def _physics(M, D, A, T, half, stall, w0, keep, kq, K, lim):
        """Robot i: decimation steps k, each the servo law on targets T[i, k] (lim: the drive share's error bound,
        Realism.reset) then mj_step(M[i], D[i]). A[i]:
        addresses of its servo qpos, qvel, ctrl, forcerange rows (n x 2), IMU site xmat (9), gyro (3), qpos[0].
        keep[i] >= 0: before step keep[i], K[i] = xmat, gyro, qpos[kq] (YuHouEnv._keep)."""
        B, dec, n = T.shape
        for i in range(B):
            q, v = numba.carray(_f64(A[i, 0]), n), numba.carray(_f64(A[i, 1]), n)
            c, f = numba.carray(_f64(A[i, 2]), n), numba.carray(_f64(A[i, 3]), (n, 2))
            h = half[i]
            for k in range(dec):
                for j in range(n):          # numpy's ops, one by one (no fastmath: the same roundings)
                    e = T[i, k, j] - q[j]
                    c[j] = q[j] + np.copysign(np.minimum(np.maximum(np.abs(e) - h, 0.0), lim[i, j]), e)
                    r = v[j] / w0[i, j]
                    f[j, 0] = -stall[i, j] * np.minimum(np.maximum(1.0 + r, 0.0), 1.0)
                    f[j, 1] = stall[i, j] * np.minimum(np.maximum(1.0 - r, 0.0), 1.0)
                if k == keep[i]:
                    x, g, p = numba.carray(_f64(A[i, 4]), 9), numba.carray(_f64(A[i, 5]), 3), _f64(A[i, 6])
                    K[i, :9], K[i, 9:12] = x, g
                    for j in range(len(kq)):
                        K[i, 12 + j] = p[kq[j]]
                _mj_step(M[i], D[i])

    @numba.njit(cache=True)
    def _sensors(M, D, X, ncon, CA, EA, off, side, soles, tof, head, tof_max, F, R):
        """yuhou_mujoco.foot_forces (pyramidal cones; ok[i] False: robot i needs the general path) and tof_range of
        every robot, from its contacts: ncon[i] of them at CA[i] (stride off[0]; geom, efc_address, dim and pos at
        off[1:5]), efc_force at EA[i], xpos and xmat at X[i]. Returns ok."""
        ok = np.ones(len(M), np.bool_)
        vec, gid = np.empty(3), np.zeros(1, np.int32)
        for i in range(len(M)):
            xp, xm = _f64(X[i, 0]), _f64(X[i, 1])
            for c in range(ncon[i]):        # the same contacts and order as np.nonzero: contact, then geom1, geom2
                a = CA[i] + np.uint64(c) * off[0]      # uint64 throughout: int64 + uint64 is a float
                g = _i32(a + off[1])
                for j in range(2):
                    sd = side[g[j]]
                    if sd < 0:
                        continue
                    adr, dim = _i32(a + off[2])[0], _i32(a + off[3])[0]
                    if dim != 3 or adr < 0:
                        ok[i] = False
                        continue
                    e = _f64(EA[i])
                    f = np.abs(((e[adr] + e[adr + 1]) + e[adr + 2]) + e[adr + 3])
                    b, p = soles[sd], _f64(a + off[4])
                    ahead = xm[9 * b] * (p[0] - xp[3 * b]) + xm[9 * b + 3] * (p[1] - xp[3 * b + 1]) + \
                        xm[9 * b + 6] * (p[2] - xp[3 * b + 2]) >= 0.0
                    F[i, 2 * sd + ahead] += f
            vec[0], vec[1], vec[2] = xm[9 * tof], xm[9 * tof + 3], xm[9 * tof + 6]
            d = _mj_ray(M[i], D[i], X[i, 0] + np.uint64(24 * tof), vec.ctypes.data, np.uint64(0), np.uint8(1),
                        np.int32(head), gid.ctypes.data, np.uint64(0))
            R[i] = d if 0.0 <= d <= tof_max else tof_max
        return ok

    @numba.njit(cache=True)
    def _sense_obs(C, grav, gyro, q, qnom, forces, acc_z, tof_m, dt, arm, prev, cmd, t, period, prob,
                   rot, bias, offset, q_prev, first, gain, foff, drift, fsr, dead, tof_gain, N, ntof, nacc, out):
        """sim_realism.Realism.sense, sense_contact, then yuhou_policy_io.CameraProxy and obs64 into out (64,
        float32), op by op as numpy does them. C: POT_LSB, FSR_HYST, FSR_MAX, FSR_ON, FSR_DROP, TOF_DROP, TOF_MAX.
        N: the step's draws in Realism.draw's order (gyro walk 3, gravity 3, gyro 3, pot 12, FSR drift 4, noise 4,
        dropout 4, ToF dropout 1). State (bias, q_prev, drift, fsr) is updated in place; returns the camera prob."""
        lsb, hyst, fmax, fon, fdrop, tdrop, tmax = C[0], C[1], C[2], C[3], C[4], C[5], C[6]
        g = np.empty(3)
        for j in range(3):
            bias[j] += N[j]
            g[j] = (rot[j, 0] * grav[0] + rot[j, 1] * grav[1] + rot[j, 2] * grav[2]) + N[3 + j]
            out[3 + j] = ((rot[j, 0] * gyro[0] + rot[j, 1] * gyro[1] + rot[j, 2] * gyro[2]) + bias[j]) + N[6 + j]
        n = math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
        for j in range(3):
            g[j] = g[j] / n
            out[j] = g[j]
        out[6] = np.minimum(np.maximum((acc_z + nacc) / 9.81 - 1.0, -1.0), 3.0) / 3.0     # accel_impact
        for j in range(12):
            qm = np.rint(((q[j] + offset[j]) + N[9 + j]) / lsb) * lsb
            out[7 + j] = qm - qnom[j]
            out[19 + j] = 0.0 if first else (qm - q_prev[j]) / dt
            q_prev[j] = qm
            out[35 + j] = prev[j]
        for j in range(4):
            out[31 + j] = arm[j]
            drift[j] += N[21 + j]
            f = ((gain[j] * forces[j] + foff[j]) + drift[j]) + N[25 + j]
            fsr[j] = np.minimum(np.maximum(fsr[j], f - hyst / 2), f + hyst / 2)
            f = np.minimum(np.maximum(fsr[j], 0.0), fmax)
            if f < fon or dead[j] or N[29 + j] < fdrop:
                f = 0.0
            out[52 + j] = 1.0 / (1.0 + np.exp(-0.8 * (f - 2.5)))
        for j in range(3):
            out[47 + j] = cmd[j]
        ph = (t % period) / period
        out[50], out[51] = np.float32(_sin(2 * math.pi * ph)), np.float32(_cos(2 * math.pi * ph))
        tof = tmax if N[33] < tdrop else tof_m * tof_gain + ntof
        tof = np.minimum(np.maximum(tof, 0.0), tmax)
        out[56] = np.minimum(np.maximum(tof * np.minimum(np.maximum(-g[2], 0.7), 1.0) / tmax, 0.0), 1.0)
        prob = min(1.0, prob + 0.25) if tof < 0.4 * tmax else max(0.0, prob - 0.05)
        out[57], out[58], out[59] = prob, 0.0, min(tof / 3.0, 1.0)
        out[60:] = 0.0
        return prob

    @numba.njit(cache=True)
    def _action_map(a_in, filt, first, alpha, qn, k, base, arm, has_arm, resid, bound, lo, hi, scale, il, ia, ine,
                    q, ref):
        """yuhou_policy_io.ActionMap.__call__'s array part (12 or 32 actions) into q and ref, op by op; filt: the
        filter state, updated in place (first: its first call). k, base, arm: the residual's amplitude, reference
        legs and arms (has_arm)."""
        n = len(a_in)
        a = np.empty(n)
        for i in range(n):
            x = np.minimum(np.maximum(a_in[i], -1.0), 1.0)
            if alpha > 0.0:
                if not first:
                    x = alpha * filt[i] + (1 - alpha) * x
                filt[i] = x
            a[i] = x
        q[:] = qn
        if has_arm:
            for j in range(len(ia)):
                q[ia[j]] += k * (arm[j] - q[ia[j]])
        B, leg = np.empty(12), np.empty(12)
        for j in range(12):
            B[j] = q[il[j]] + k * (base[j] - q[il[j]]) if resid else q[il[j]]
            if bound > 0.0:
                room = hi[j] - B[j] if a[j] >= 0.0 else B[j] - lo[j]
                leg[j] = B[j] + a[j] * np.minimum(np.maximum(room, 0.0), bound)
            else:
                leg[j] = B[j] + a[j] * scale
        if n >= 32:
            for j, i in enumerate((1, 7, 4, 10)):           # anti-backlash pre-tension
                leg[i] += a[20 + j] * 0.015
            for j in range(len(ia)):
                q[ia[j]] = q[ia[j]] + a[12 + j] * scale * 1.5
            n0, n1 = q[ine[0]] + a[18] * scale, q[ine[1]] + a[19] * scale
            gimbal = np.minimum(np.maximum(0.5 + a[31] * 0.5, 0.0), 1.0)
            n1 -= np.minimum(np.maximum(a[29] * 0.08, -0.08), 0.08) * gimbal
            q[ine[0]], q[ine[1]] = n0, n1
        ref[:] = q
        for j in range(12):
            ref[il[j]], q[il[j]] = B[j], leg[j]

    @numba.njit(cache=True)
    def _pairwise(x):
        """numpy's sum of a contiguous float64 array (pairwise: 8 partial sums, then the rest; n <= 128)."""
        n = len(x)
        if n < 8:
            res = 0.0
            for v in x:
                res += v
            return res
        r = x[:8].copy()
        i = 8
        while i < n - n % 8:
            for j in range(8):
                r[j] += x[i + j]
            i += 8
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        while i < n:
            res += x[i]
            i += 1
        return res

    @numba.njit(cache=True)
    def _ground(h, half, cell, x, y):
        """yuhou_rl_terrain.Terrain.height."""
        n = h.shape[0]
        cx, cy = (min(max(x, -half), half) + half) / cell, (min(max(y, -half), half) + half) / cell
        ix, iy = min(int(cx), n - 2), min(int(cy), n - 2)
        fx, fy = cx - ix, cy - iy
        return (1 - fy) * ((1 - fx) * h[iy, ix] + fx * h[iy, ix + 1]) + \
            fy * ((1 - fx) * h[iy + 1, ix] + fx * h[iy + 1, ix + 1])

    @numba.njit(cache=True)
    def _finish_obs(K, temps, amb, decay, hip_e, hip_s, eff, kA, batt_v, xpos, xmat, xfrc, b, soles, h, terrain, half,
                    cell, mu, dmass, dr, v, fall_h, out):
        """YuHouEnv.finish's ThermalModel.step (temps in place), _privileged into out[64:] (v: its base velocity) and
        the termination test; returns (terminated, base height over the ground). K: P_STALL_W, R_TH, IDLE_A, SERVO_V,
        UBEC_EFF, LOGIC_A, BATT_R, V_LO, V_HI, I_FULL, T_MAX."""
        for j in range(2):
            u = hip_e[j] / hip_s[j]
            st = amb + K[1] * (K[0] * (u * u))
            temps[j] = st + (temps[j] - st) * decay
        z = xpos[b, 2] - (_ground(h, half, cell, xpos[b, 0], xpos[b, 1]) if terrain else 0.0)
        i_servo = _pairwise(K[2] + kA * np.abs(eff))          # PowerModel.read
        bus = batt_v - K[6] * (i_servo * K[3] / (batt_v * K[4]) + K[5])
        priv = (v[0], v[1], v[2], z, mu, dmass, xfrc[b, 0] / 10.0, xfrc[b, 1] / 10.0, xfrc[b, 2] / 10.0, dr,
                xpos[soles[0], 2], xpos[soles[1], 2], (bus - K[7]) / (K[8] - K[7]), i_servo / K[9], temps[0] / K[10],
                temps[1] / K[10])
        for j in range(16):
            out[64 + j] = priv[j]
        return z < fall_h or -xmat[b, 8] > -0.25, z     # proj. gravity z: (R^T (0, 0, -1))[2] = -R[2, 2]

    @numba.njit(cache=True)
    def _row(xmat_b, p0, p1, y0, y1, cmd, full, g0, g2, roll, lift, ref_roll, chains, m0, m1, gap, slip, f12, s12, soft,
             q, ref, a, a1, a2, w, row):
        """yuhou_rl_reward.Reward._minimal_row's row (layout: minimal_rewards), its planned lift (_planned_lift) and
        torque over (_torque_over: f12 the leg servo torques, s12 their stall) included; w: base roll, pitch rate."""
        parent, axis, has_axis, xyz, qi, left, right = chains
        head = (g0, g2, roll, lift, _planned_lift(parent, axis, has_axis, xyz, qi, left, right, ref, ref_roll),
                m0[6], m0[7], m1[6], m1[7], gap, slip, _pairwise(np.maximum(np.abs(f12) / s12 - soft, 0.0)))
        row[:9] = xmat_b
        row[9:11], row[11:13], row[13], row[14], row[15:18], row[18] = p0, p1, y0, y1, cmd, full
        for j in range(12):
            row[19 + j] = head[j]
        n = len(q)
        row[31:31 + n], row[31 + n:31 + 2 * n] = q, ref
        k, m = 31 + 2 * n, len(a)
        row[k:k + m], row[k + m:k + 2 * m], row[k + 2 * m:k + 3 * m], row[k + 3 * m:] = a, a1, a2, w


_OFF = None     # mjContact stride and field offsets (bytes) of this MuJoCo build: geom, efc_address, dim, pos


def sensors(models, datas, M, D, X, side, soles, tof, head, tof_max):
    """Foot forces [robots, 4] and ToF ranges [robots] (yuhou_mujoco.foot_forces, tof_range: the same numbers) of
    robots one model each, after their physics, and ok: False where foot_forces' general path is needed (a cone
    other than pyramidal, a contact not 3-D)."""
    global _OFF
    ncon = np.array([d.ncon for d in datas], np.int64)
    CA, EA = np.zeros(len(datas), np.uint64), np.zeros(len(datas), np.uint64)
    for i, d in enumerate(datas):
        if ncon[i]:
            c = d.contact
            CA[i], EA[i] = c.dist.ctypes.data, d.efc_force.ctypes.data
            if _OFF is None:
                _OFF = np.array([c.dist.strides[0]] + [getattr(c, k).ctypes.data - CA[i] for k in
                                                       ("geom", "efc_address", "dim", "pos")], np.uint64)
    F, R = np.zeros((len(datas), 4)), np.empty(len(datas))
    pyr = all(m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL for m in models)
    ok = _sensors(M, D, X, ncon, CA, EA, np.zeros(5, np.uint64) if _OFF is None else _OFF, side, soles, tof, head,
                  tof_max, F, R) if pyr else np.zeros(len(datas), bool)
    return F, R, ok


def addresses(models, datas, ix, site, gyro):
    """Per robot: model and data addresses and A of _physics. ix: a Realism's (act, dof, qadr) slices; site: the IMU
    site id; gyro: its sensordata slice."""
    act, dof, qadr = ix

    def ptr(x):
        return x.ctypes.data
    M = np.array([m._address for m in models], np.uint64)
    D = np.array([d._address for d in datas], np.uint64)
    X = np.array([[ptr(d.xpos), ptr(d.xmat)] for d in datas], np.uint64)
    A = np.array([[ptr(d.qpos[qadr]), ptr(d.qvel[dof]), ptr(d.ctrl[act]), ptr(m.actuator_forcerange[act]),
                   ptr(d.site_xmat[site]), ptr(d.sensordata[gyro]), ptr(d.qpos)] for m, d in zip(models, datas)],
                 np.uint64)
    for m, d in zip(models, datas):     # rows and slices as _physics and _sensors read them: contiguous float64
        for x in (d.qpos, d.qvel, d.ctrl, m.actuator_forcerange, d.site_xmat, d.sensordata, d.xpos, d.xmat):
            assert x.dtype == np.float64 and x.flags.c_contiguous
    return M, D, A, X


def physics(M, D, A, X, T, half, stall, w0, keep, kq, lim):
    """Run _physics; returns K (rows the robots with keep >= 0 filled)."""
    K = np.empty((len(T), 12 + len(kq)))
    _physics(M, D, A, T, half, stall, w0, keep, kq, K, lim)
    return K

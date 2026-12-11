"""
Unitree G1 walking in MuJoCo (Menagerie model).

Method (model-based, not a learned policy):
  1. Measured initial foot positions -> conservative footstep/ZMP plan.
  2. LIPM preview controller -> smooth CoM reference.
  3. Low-clearance swing-foot trajectories with longer double support.
  4. Damped-least-squares IK with bounded joint updates.
  5. CoM position/velocity feedback and conservative position actuators.

Put this file in ~/unitree_simulation/scripts/ next to the folder containing
mujoco_menagerie/. Run with --headless first, then use the viewer.

Fixes relative to the previous version (which fell sideways at t~5 s):
  * ZMP timing: the ZMP was moved onto the stance foot only at ts+ds, half a
    double-support phase AFTER the swing foot had already lifted (ts+0.5*ds).
    The robot lifted a foot with its CoM still between the feet and tipped
    toward the swing side. The transfer now finishes before lift-off.
  * Lateral ZMP inset (ZMP_INSET_Y): placing the ZMP exactly under the ankle
    demanded +/-9.4 cm of CoM sway, which the compliant position-servoed robot
    overshot. A 3 cm inward offset keeps sway at ~6.5 cm.
  * Stand -> walk hand-over: the preview planner started at the keyframe CoM
    and drifted 3 cm forward during the joint-space settle, so IK jumped when it
    took over. The plan now starts at rest and q_ready targets plan CoM at
    SETTLE_TIME.
  * CoM feedback is computed relative to the measured stance feet instead of
    world coordinates, so touchdown errors cannot accumulate and saturate it.
  * Swing clearance raised (the real foot rose ~1 cm and scuffed/landed short).
  * Viewer stays open (robot holds its final stance) after the plan finishes.

Examples:
  python g1_walk.py --headless
  python g1_walk.py --steps 30 --step-length 0.08
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

try:
    import mujoco.viewer  # noqa: F401
except Exception:  # headless-only machines
    pass

# ----------------------------------------------------------------------------
# Conservative gait and controller parameters (SI units)
# ----------------------------------------------------------------------------
# Start with a short, slow gait. Increase step length only after this version
# completes several headless runs without triggering the fall monitor.
N_STEPS = 100
STEP_LENGTH = 0.10      # forward displacement per step (m); stride = 2x
STEP_TIME = 1.00         # seconds per step
DS_RATIO = 0.40          # larger double-support fraction for safer transfers
STAND_TIME = 2.5
END_TIME = 2.0
PELVIS_HEIGHT = 0.66     # preserve the height from the supplied script/model
FOOT_LIFT = 0.05         # planned clearance; the real foot rises ~half of this
                         # because of stance-hip compliance (0.025 scuffed the floor)
HALF_WIDTH = 0.1185      # fallback only; actual foot positions are read from MuJoCo
LEAN = 0.025             # small forward lean (rad)
ZMP_INSET_Y = 0.03       # move single-support ZMP this far inward of foot centre (m)
ZMP_MARGIN = 0.05        # ZMP reaches stance foot this long before lift-off (s)

# Feedback gains. The velocity term damps CoM oscillation rather than only
# reacting after the CoM has already drifted.
K_COM_X = 0.20
K_COM_Y = 0.35
KD_COM_X = 0.08          # seconds; derivative damping on CoM velocity error
KD_COM_Y = 0.12
COM_CLIP = 0.05          # maximum combined CoM target correction (m)
COM_VEL_FILTER = 0.15    # low-pass update factor for finite-difference velocity
DRIFT_FILTER = 0.01      # low-pass factor for the stance-foot drift estimate

# Gravity-sag integrator: intentionally small to avoid integral wind-up.
K_INT = 0.50
INT_LIMIT = 0.12

GRAV = 9.81
KP_LEG = 900.0
KV_LEG = 45.0
FOOT_CX = 0.035          # support-point offset ahead of the ankle body origin
IK_EVERY = 2             # IK update every 2 physics steps
IK_DAMPING = 5e-3
IK_MAX_DQ = 0.08
SETTLE_TIME = 1.5
MIN_PELVIS_Z = 0.40
MIN_UPRIGHT = 0.65


def build_model(root: Path):
    scene_path = root / "mujoco_menagerie/unitree_g1/scene.xml"
    if scene_path.is_file():
        return mujoco.MjModel.from_xml_path(str(scene_path))

    binary_path = root / "mjmodel.mjb"
    if binary_path.is_file():
        return mujoco.MjModel.from_binary_path(str(binary_path))

    raise FileNotFoundError(
        f"Cannot find G1 model: {scene_path} or compiled model {binary_path}"
    )


# ----------------------------------------------------------------------------
# Trajectory planning
# ----------------------------------------------------------------------------
def smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def smootherstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * s * (s * (6 * s - 15) + 10)


class Plan:
    """Time-parameterised CoM, ZMP and foot trajectories in world coordinates."""

    def __init__(self, dt, com_height, x_off, y_off, start_com_xy,
                 left_foot, right_foot):
        self.dt = float(dt)
        if self.dt <= 0 or com_height <= 0:
            raise ValueError("dt and effective CoM height must be positive")
        w = np.sqrt(GRAV / com_height)

        left_foot = np.asarray(left_foot, dtype=float)
        right_foot = np.asarray(right_foot, dtype=float)
        if left_foot.shape[0] < 3 or right_foot.shape[0] < 3:
            raise ValueError("Initial foot positions must contain x, y and z")

        lx0, ly = float(left_foot[0]), float(left_foot[1])
        rx0, ry = float(right_foot[0]), float(right_foot[1])
        lx, rx = lx0, rx0

        # Alternate left/right swings. The final swing closes the trailing
        # foot beside the leading foot so the robot finishes in double support.
        events = []
        for k in range(N_STEPS):
            swing_left = (k % 2 == 0)
            if k == 0:
                target = lx + STEP_LENGTH
            elif k == N_STEPS - 1:
                target = rx if swing_left else lx
            else:
                target = (lx if swing_left else rx) + 2.0 * STEP_LENGTH

            if swing_left:
                events.append(("L", lx, target))
                lx = target
            else:
                events.append(("R", rx, target))
                rx = target
        self.events = events

        total = STAND_TIME + N_STEPS * STEP_TIME + END_TIME
        self.total = total
        n = int(round(total / dt)) + 1
        t = np.arange(n, dtype=float) * dt
        self.t = t

        # Foot targets begin at the measured ankle-body positions rather than
        # assuming that the keyframe is exactly at x=0, y=+/-HALF_WIDTH.
        fl = np.zeros((n, 3), dtype=float)
        fr = np.zeros((n, 3), dtype=float)
        fl[:, 0], fl[:, 1] = lx0, ly
        fr[:, 0], fr[:, 1] = rx0, ry

        ds = DS_RATIO * STEP_TIME
        for k, (foot, x0, x1) in enumerate(events):
            ts = STAND_TIME + k * STEP_TIME
            te = ts + STEP_TIME
            sw0, sw1 = ts + 0.5 * ds, te - 0.5 * ds
            arr = fl if foot == "L" else fr
            seg = (t >= ts) & (t < te)
            phase = np.clip((t - sw0) / max(sw1 - sw0, 1e-9), 0.0, 1.0)
            s = smootherstep(phase)
            lift = FOOT_LIFT * np.sin(np.pi * phase) ** 2
            arr[seg, 0] = x0 + (x1 - x0) * s[seg]
            arr[seg, 2] = lift[seg]
            arr[t >= te, 0] = x1
        self.fl, self.fr = fl, fr

        # ZMP reference: initialize at the measured midpoint, then transfer
        # toward the stance foot during double support.
        mid_x0 = 0.5 * (lx0 + rx0) + FOOT_CX
        mid_y0 = 0.5 * (ly + ry)
        key_t = [0.0, STAND_TIME]
        key_x = [mid_x0, mid_x0]
        key_y = [mid_y0, mid_y0]
        x_l, x_r = lx0, rx0

        for k, (foot, _x0, x1) in enumerate(events):
            ts = STAND_TIME + k * STEP_TIME
            te = ts + STEP_TIME
            sw0, sw1 = ts + 0.5 * ds, te - 0.5 * ds
            if foot == "L":
                sx, sy = x_r, ry
                x_l = x1
            else:
                sx, sy = x_l, ly
                x_r = x1
            sy = sy - np.sign(sy) * ZMP_INSET_Y
            # FIX: the ZMP must already be on the stance foot when the swing
            # foot lifts (sw0) and stay there until touchdown (sw1). The
            # original held it until ts+ds, i.e. half a DS phase after lift-off.
            key_t += [sw0 - ZMP_MARGIN, sw1 + ZMP_MARGIN]
            key_x += [sx + FOOT_CX, sx + FOOT_CX]
            key_y += [sy, sy]

        walk_end = STAND_TIME + N_STEPS * STEP_TIME
        final_mid_x = 0.5 * (x_l + x_r) + FOOT_CX
        final_mid_y = mid_y0
        key_t += [walk_end + 0.5 * ds, total + 10.0]
        key_x += [final_mid_x, final_mid_x]
        key_y += [final_mid_y, final_mid_y]

        zx = np.interp(t, key_t, key_x)
        zy = np.interp(t, key_t, key_y)
        win = max(1, int(0.12 / dt) | 1)
        kernel = np.ones(win, dtype=float) / win
        zx = np.convolve(np.pad(zx, win, mode="edge"), kernel, "same")[win:-win]
        zy = np.convolve(np.pad(zy, win, mode="edge"), kernel, "same")[win:-win]
        self.zx, self.zy = zx, zy

        # FIX: start the LIPM at rest over the initial ZMP. Starting it at the
        # keyframe CoM made the plan drift 3 cm during the stand phase while the
        # robot was still on the joint-space blend, causing a jolt at hand-over.
        self.cx = self._preview_control(zx, w, dt, x_start=float(zx[0]))
        self.cy = self._preview_control(zy, w, dt, x_start=float(zy[0]))
        self.vx = np.gradient(self.cx, dt)
        self.vy = np.gradient(self.cy, dt)
        self.x_off, self.y_off = float(x_off), float(y_off)

    @staticmethod
    def _preview_control(zmp_ref, w, dt, x_start, N=800):
        """Kajita-style discrete LIPM preview reference generator."""
        try:
            from scipy.linalg import solve_discrete_are
        except ImportError as exc:
            raise ImportError(
                "SciPy is required for the ZMP preview planner. Install it with: pip install scipy"
            ) from exc

        g = GRAV
        h = g / (w * w)
        n = len(zmp_ref)
        A = np.array([
            [1.0, dt, 0.5 * dt**2],
            [0.0, 1.0, dt],
            [0.0, 0.0, 1.0],
        ])
        B = np.array([[dt**3 / 6.0], [dt**2 / 2.0], [dt]])
        C = np.array([[1.0, 0.0, -h / g]])

        A_aug = np.vstack([
            np.hstack([np.eye(1), C @ A]),
            np.hstack([np.zeros((3, 1)), A]),
        ])
        B_aug = np.vstack([C @ B, B])
        Q = np.zeros((4, 4))
        Q[0, 0] = 1.0
        R = 1e-5
        P = solve_discrete_are(A_aug, B_aug, Q, R)
        inv_term = np.linalg.inv(B_aug.T @ P @ B_aug + R)
        K = inv_term @ (B_aug.T @ P @ A_aug)
        Gi, Gx = K[0, 0], K[0, 1:]

        Np = min(N, n - 1)
        Gd = np.zeros(Np)
        Acl = A_aug - B_aug @ K
        Xp = -Acl.T @ P @ np.array([[1.0], [0.0], [0.0], [0.0]])
        for j in range(Np):
            Gd[j] = (inv_term @ (B_aug.T @ Xp)).item()
            Xp = Acl.T @ Xp

        zmp_pad = np.concatenate([zmp_ref, np.full(Np + 1, zmp_ref[-1])])
        x = np.array([[x_start], [0.0], [0.0]])
        e_sum = 0.0
        com = np.zeros(n)
        for k in range(n):
            zmp = (C @ x)[0, 0]
            e_sum += zmp - zmp_ref[k]
            preview = float(np.dot(Gd, zmp_pad[k + 1:k + 1 + Np]))
            jerk = -Gi * e_sum - float(Gx @ x.flatten()) - preview
            com[k] = x[0, 0]
            x = A @ x + B * jerk
        return com

    def at(self, i):
        i = min(max(int(i), 0), len(self.t) - 1)
        return self.cx[i], self.cy[i], self.fl[i].copy(), self.fr[i].copy()


# ----------------------------------------------------------------------------
# IK
# ----------------------------------------------------------------------------
class LegIK:
    LEG = [
        "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll",
    ]

    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.jid = {}
        self.dofs = {}
        self.qadr = {}
        for side in ("left", "right"):
            ids = []
            for n in self.LEG:
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{n}_joint")
                if j < 0:
                    raise RuntimeError(f"Missing MuJoCo joint: {side}_{n}_joint")
                ids.append(j)
            self.jid[side] = ids
            self.dofs[side] = np.array([model.jnt_dofadr[j] for j in ids])
            self.qadr[side] = np.array([model.jnt_qposadr[j] for j in ids])
        self.foot_body = {
            side: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                    f"{side}_ankle_roll_link")
            for side in ("left", "right")
        }
        self.pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        if self.pelvis < 0 or any(body < 0 for body in self.foot_body.values()):
            raise RuntimeError("Could not find pelvis/ankle body names in the G1 model")

    def solve_com(self, q_full, com_xy, pelvis_z, pelvis_pitch, foot_pos, iters=8):
        """Iteratively place the pelvis so whole-body CoM approaches com_xy."""
        # Start from the previous pelvis solution. Treating CoM coordinates as
        # pelvis coordinates creates a large avoidable initial IK displacement.
        pp = np.asarray(q_full[0:3], dtype=float).copy()
        pp[2] = pelvis_z
        desired = np.asarray(com_xy, dtype=float)
        q = q_full.copy()
        for _ in range(3):
            q, err = self.solve(q, pp, pelvis_pitch, foot_pos, iters=iters)
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            actual = self.d.subtree_com[0, :2]
            delta = np.clip(desired - actual, -0.04, 0.04)
            pp[:2] += 0.8 * delta
        q, err = self.solve(q, pp, pelvis_pitch, foot_pos, iters=iters)
        return q, err

    def solve(self, q_full, pelvis_pos, pelvis_pitch, foot_pos, iters=6):
        """q_full: nq vector (warm start incl. floating base). Returns updated copy.
        foot_pos: dict side -> world xyz of the ankle-roll body origin."""
        m, d = self.m, self.d
        d.qpos[:] = q_full
        d.qpos[0:3] = pelvis_pos
        roll, pitch, yaw = pelvis_pitch if np.ndim(pelvis_pitch) else (0.0, pelvis_pitch, 0.0)
        qr = np.array([np.cos(roll / 2), np.sin(roll / 2), 0, 0])
        qp = np.array([np.cos(pitch / 2), 0, np.sin(pitch / 2), 0])
        qy = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        q_tmp = np.zeros(4)
        q_a = np.zeros(4)
        mujoco.mju_mulQuat(q_a, qy, qp)
        mujoco.mju_mulQuat(q_tmp, q_a, qr)
        d.qpos[3:7] = q_tmp
        # pelvis rotation matrix for foot orientation error
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err_all = []
            for side in ("left", "right"):
                b = self.foot_body[side]
                e_pos = foot_pos[side] - d.xpos[b]
                R = d.xmat[b].reshape(3, 3)
                # want sole flat: foot z axis = world z
                z = R[:, 2]
                e_rot = np.cross(z, np.array([0, 0, 1.0]))
                # yaw: keep foot x pointing along world x
                xax = R[:, 0]
                e_rot[2] += np.cross(xax, np.array([1.0, 0, 0]))[2]
                jacp = np.zeros((3, m.nv))
                jacr = np.zeros((3, m.nv))
                mujoco.mj_jacBody(m, d, jacp, jacr, b)
                dofs = self.dofs[side]
                J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
                e = np.concatenate([e_pos, e_rot])
                dq = J.T @ np.linalg.solve(J @ J.T + IK_DAMPING * np.eye(6), e)
                nrm = np.abs(dq).max()
                if nrm > IK_MAX_DQ:
                    dq *= IK_MAX_DQ / nrm
                qa = self.qadr[side]
                d.qpos[qa] += dq
                # joint limits
                for k, j in enumerate(self.jid[side]):
                    lo, hi = m.jnt_range[j]
                    d.qpos[qa[k]] = np.clip(d.qpos[qa[k]], lo, hi)
                err_all.append(np.linalg.norm(e))
        return d.qpos.copy(), max(err_all)


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def run(headless=False, root=None, verbose=True, speed=2.0, params=None,
        verbose_fall=True, LOG_PRINT=False, LOG_ALL=False, LOG_PERIOD=0.1,
        csv_path=None):
    if speed <= 0:
        raise ValueError("speed must be greater than zero")
    if params:
        g = globals()
        for name, value in params.items():
            if name not in g or name.startswith("_") or not name.isupper():
                raise KeyError(f"Unknown tunable parameter: {name}")
            g[name] = type(g[name])(value)
        if N_STEPS < 2 or STEP_TIME <= 0 or not 0.0 < DS_RATIO < 1.0:
            raise ValueError("Need N_STEPS >= 2, STEP_TIME > 0 and 0 < DS_RATIO < 1")

    root = Path(root) if root else Path(__file__).resolve().parent.parent
    model = build_model(root)
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key < 0:
        raise RuntimeError("The MuJoCo model does not contain a 'stand' keyframe")
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)

    home_ctrl = model.key_ctrl[key].copy()
    dt = float(model.opt.timestep)
    if dt <= 0:
        raise RuntimeError(f"Invalid MuJoCo timestep: {dt}")
    ik = LegIK(model)

    com0 = data.subtree_com[0].copy()
    pel0 = data.xpos[ik.pelvis].copy()
    R0 = data.xmat[ik.pelvis].reshape(3, 3).copy()
    roll0 = np.arctan2(-R0[1, 2], R0[2, 2])
    pitch0 = np.arctan2(R0[0, 2], R0[2, 2])
    yaw0 = np.arctan2(R0[1, 0], R0[0, 0])

    # Read the initial ankle body positions from the actual keyframe.
    foot0 = {
        side: data.xpos[ik.foot_body[side]].copy()
        for side in ("left", "right")
    }
    com_h = PELVIS_HEIGHT - (pel0[2] - com0[2])
    if com_h <= 0.20:
        raise RuntimeError(
            f"Computed effective CoM height is implausible ({com_h:.3f} m). "
            "Check PELVIS_HEIGHT and the stand keyframe."
        )
    plan = Plan(
        dt, com_h, com0[0] - pel0[0], com0[1] - pel0[1],
        start_com_xy=com0[:2], left_foot=foot0["left"], right_foot=foot0["right"],
    )

    # Actuator-to-joint map. This model uses position actuators named after
    # their joints; fail clearly if a different actuator naming convention is used.
    act_qadr = np.zeros(model.nu, dtype=int)
    nm2act = {}
    act_names = []
    for actuator_id in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
        if not name:
            raise RuntimeError(f"Actuator {actuator_id} has no name")
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise RuntimeError(
                f"Expected actuator '{name}' to drive a same-named joint; "
                "update the actuator mapping for this model."
            )
        act_qadr[actuator_id] = model.jnt_qposadr[joint_id]
        nm2act[name] = actuator_id
        act_names.append(name)

    # Conservative position-servo gains for the 12 leg joints.
    for side in ("left", "right"):
        for joint_name in LegIK.LEG:
            actuator_name = f"{side}_{joint_name}_joint"
            if actuator_name not in nm2act:
                raise RuntimeError(f"Missing actuator: {actuator_name}")
            actuator_id = nm2act[actuator_name]
            model.actuator_gainprm[actuator_id, 0] = KP_LEG
            model.actuator_biasprm[actuator_id, 1] = -KP_LEG
            model.actuator_biasprm[actuator_id, 2] = -KV_LEG

    ctrl_lo = model.actuator_ctrlrange[:, 0].copy()
    ctrl_hi = model.actuator_ctrlrange[:, 1].copy()

    q_key = data.qpos.copy()
    q_ready = data.qpos.copy()
    for side in ("left", "right"):
        qa = ik.qadr[side]
        q_ready[qa[0]] = -0.30
        q_ready[qa[3]] = 0.60
        q_ready[qa[4]] = -0.30

    i_settle = min(int(round(SETTLE_TIME / dt)), len(plan.t) - 1)
    for _ in range(20):
        q_ready, _ = ik.solve_com(
            q_ready, (plan.cx[i_settle], plan.cy[i_settle]), PELVIS_HEIGHT,
            (roll0, pitch0 + LEAN, yaw0), foot0, iters=10,
        )

    q_ik = q_ready.copy()
    integ = np.zeros(model.nu, dtype=float)
    leg_mask = np.zeros(model.nu, dtype=float)
    for side in ("left", "right"):
        for joint_name in LegIK.LEG:
            leg_mask[nm2act[f"{side}_{joint_name}_joint"]] = 1.0

    # CoM velocity is estimated from successive MuJoCo states and filtered.
    previous_com_xy = data.subtree_com[0, :2].copy()
    com_velocity_xy = np.zeros(2, dtype=float)
    foot_drift_xy = np.zeros(2, dtype=float)
    log = dict(t=[], pz=[], upright=[], cx=[], cy=[], px=[], py=[])

    def targets(sim_t, i):
        cx, cy, fl, fr = plan.at(i)
        ramp = smoothstep(sim_t / SETTLE_TIME)
        height = (1.0 - ramp) * (pel0[2] - 0.01) + ramp * PELVIS_HEIGHT
        cx = ramp * cx + (1.0 - ramp) * com0[0]
        cy = ramp * cy + (1.0 - ramp) * com0[1]
        pelvis_pos = np.array([
            cx - plan.x_off,
            cy - plan.y_off,
            height,
        ])
        foot_pos = {
            "left": np.array([fl[0], fl[1], foot0["left"][2] + fl[2]]),
            "right": np.array([fr[0], fr[1], foot0["right"][2] + fr[2]]),
        }
        desired_pitch = pitch0 + LEAN * ramp
        return pelvis_pos, foot_pos, desired_pitch

    n_total = len(plan.t)
    fell = False
    fall_t = None
    short_names = [name.replace("_joint", "") for name in act_names]
    csv_file = open(csv_path, "w", newline="") if csv_path else None
    csv_writer = None
    if csv_file:
        import csv
        csv_writer = csv.writer(csv_file)
        header = ["time"]
        for name in short_names:
            header += [name + "_target_deg", name + "_actual_deg"]
        header += [
            "com_x", "com_y", "plan_com_x", "plan_com_y",
            "com_vx", "com_vy", "pelvis_x", "pelvis_y", "pelvis_z",
            "roll_deg", "pitch_deg", "yaw_deg", "upright",
        ]
        csv_writer.writerow(header)

    shown = [a_id for a_id in range(model.nu) if LOG_ALL or a_id < 13]

    def get_attitude():
        R = data.xmat[ik.pelvis].reshape(3, 3)
        pitch = np.arctan2(R[0, 2], R[2, 2])
        roll = np.arctan2(-R[1, 2], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
        return roll, pitch, yaw, R[2, 2]

    def log_state(i, ctrl):
        roll, pitch, yaw, upright = get_attitude()
        actual_com = data.subtree_com[0]
        pelvis = data.xpos[ik.pelvis]
        step_number = min(int(max(data.time - STAND_TIME, 0) / STEP_TIME) + 1, N_STEPS)
        print(
            f"\n=== t={data.time:6.2f}s step#{step_number} "
            f"pelvis=({pelvis[0]:+.3f},{pelvis[1]:+.3f},{pelvis[2]:.3f}) "
            f"roll={np.degrees(roll):+.1f} pitch={np.degrees(pitch):+.1f} "
            f"yaw={np.degrees(yaw):+.1f} deg"
        )
        print(
            f"    CoM=({actual_com[0]:+.3f},{actual_com[1]:+.3f}) "
            f"plan=({plan.cx[i]:+.3f},{plan.cy[i]:+.3f}) "
            f"upright={upright:.3f}"
        )
        for actuator_id in shown:
            target = np.degrees(ctrl[actuator_id])
            actual = np.degrees(data.qpos[act_qadr[actuator_id]])
            print(
                f"    {short_names[actuator_id]:<22} "
                f"target={target:+7.2f} actual={actual:+7.2f} "
                f"err={target-actual:+6.2f} "
                f"torque={data.actuator_force[actuator_id]:+7.1f} Nm"
            )

    def step_once(i):
        nonlocal q_ik, fell, fall_t, previous_com_xy, com_velocity_xy
        i = min(i, n_total - 1)   # past the plan end: hold the final stance
        sim_t = data.time
        actual_com_xy = data.subtree_com[0, :2].copy()
        raw_velocity = (actual_com_xy - previous_com_xy) / dt
        com_velocity_xy = (
            (1.0 - COM_VEL_FILTER) * com_velocity_xy
            + COM_VEL_FILTER * raw_velocity
        )
        previous_com_xy = actual_com_xy

        pelvis_pos, foot_pos, desired_pitch = targets(sim_t, i)
        ramp = smoothstep(sim_t / SETTLE_TIME)

        # Offset between where the stance feet really are and where the plan
        # put them (only feet that are planned to be on the ground count).
        stance = [
            (data.xpos[ik.foot_body[side]][:2] - planned[i, :2])
            for side, planned in (("left", plan.fl), ("right", plan.fr))
            if planned[i, 2] < 1e-4
        ]
        if stance:
            foot_drift_xy[:] = (
                (1.0 - DRIFT_FILTER) * foot_drift_xy
                + DRIFT_FILTER * np.mean(stance, axis=0)
            )

        if sim_t >= SETTLE_TIME:
            if i % IK_EVERY == 0:
                # Keep the desired torso roll and yaw aligned with the initial
                # stand keyframe. Do not feed measured tilt back into the target;
                # that would make the desired torso follow the fall.
                desired_attitude = (roll0, desired_pitch, yaw0)

                ref_xy = np.array([plan.cx[i], plan.cy[i]])
                ref_velocity = np.array([plan.vx[i], plan.vy[i]])
                # FIX: compare the CoM with the plan in the frame of the feet
                # that are actually on the ground. Small touchdown errors make
                # the robot fall behind the world-frame plan; in world frame
                # that error grows every step until the feedback saturates.
                position_error = actual_com_xy - (ref_xy + foot_drift_xy)
                velocity_error = com_velocity_xy - ref_velocity

                correction = np.array([
                    K_COM_X * np.clip(position_error[0], -0.10, 0.10)
                    + KD_COM_X * np.clip(velocity_error[0], -0.75, 0.75),
                    K_COM_Y * np.clip(position_error[1], -0.10, 0.10)
                    + KD_COM_Y * np.clip(velocity_error[1], -0.75, 0.75),
                ])
                correction = np.clip(correction, -COM_CLIP, COM_CLIP)
                corrected_com = ref_xy - correction
                q_ik, _ik_error = ik.solve_com(
                    q_ik, corrected_com, pelvis_pos[2], desired_attitude, foot_pos,
                )
            q_cmd = q_ik
        else:
            blend = ramp
            q_cmd = (1.0 - blend) * q_key + blend * q_ready

        ctrl = home_ctrl.copy()
        for side in ("left", "right"):
            for joint_name in LegIK.LEG:
                actuator_id = nm2act[f"{side}_{joint_name}_joint"]
                ctrl[actuator_id] = q_cmd[act_qadr[actuator_id]]

        # Small counter-swing only; no extra ankle/hip-roll offsets are added.
        phase_swing = plan.fl[i, 0] - plan.fr[i, 0]
        for side, sign in (("left", -1.0), ("right", 1.0)):
            actuator_id = nm2act[f"{side}_shoulder_pitch_joint"]
            ctrl[actuator_id] = home_ctrl[actuator_id] + sign * 0.4 * phase_swing

        joint_error = ctrl - data.qpos[act_qadr]
        integ[:] = np.clip(integ + K_INT * joint_error * dt, -INT_LIMIT, INT_LIMIT)
        ctrl += integ * leg_mask
        ctrl = np.clip(ctrl, ctrl_lo, ctrl_hi)
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)

        if LOG_PRINT and i % max(1, int(LOG_PERIOD / dt)) == 0:
            log_state(i, ctrl)

        roll, pitch, yaw, upright = get_attitude()
        pelvis = data.xpos[ik.pelvis]
        if (pelvis[2] < MIN_PELVIS_Z or upright < MIN_UPRIGHT) and not fell:
            fell = True
            fall_t = data.time
            if verbose_fall:
                print(
                    f"UNSTABLE/ FALL t={data.time:.3f}s "
                    f"pelvis_z={pelvis[2]:.3f} upright={upright:.3f} "
                    f"roll={np.degrees(roll):.1f}deg pitch={np.degrees(pitch):.1f}deg"
                )

        if csv_writer is not None and i % max(1, int(0.02 / dt)) == 0:
            c = data.subtree_com[0]
            p = data.xpos[ik.pelvis]
            row = [f"{data.time:.3f}"]
            for actuator_id in range(model.nu):
                row += [
                    f"{np.degrees(ctrl[actuator_id]):.2f}",
                    f"{np.degrees(data.qpos[act_qadr[actuator_id]]):.2f}",
                ]
            row += [
                f"{c[0]:.4f}", f"{c[1]:.4f}",
                f"{plan.cx[i]:.4f}", f"{plan.cy[i]:.4f}",
                f"{com_velocity_xy[0]:.4f}", f"{com_velocity_xy[1]:.4f}",
                f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}",
                f"{np.degrees(roll):.2f}", f"{np.degrees(pitch):.2f}",
                f"{np.degrees(yaw):.2f}", f"{upright:.4f}",
            ]
            csv_writer.writerow(row)
            if i % max(1, int(1.0 / dt)) == 0:
                csv_file.flush()

        return float(pelvis[2]), float(upright)

    idx = 0
    try:
        if headless:
            while idx < n_total - 1 and not fell:
                pz, upright = step_once(idx)
                if idx % max(1, int(0.1 / dt)) == 0:
                    log["t"].append(data.time)
                    log["pz"].append(pz)
                    log["upright"].append(upright)
                    log["px"].append(float(data.xpos[ik.pelvis][0]))
                    log["py"].append(float(data.xpos[ik.pelvis][1]))
                    log["cx"].append(float(plan.cx[idx]))
                    log["cy"].append(float(plan.cy[idx]))
                idx += 1
        else:
            with mujoco.viewer.launch_passive(model, data) as viewer:
                viewer.cam.distance = 3.0
                viewer.cam.elevation = -10
                viewer.cam.azimuth = 150
                wall0 = time.time()
                # Keep simulating (holding the final stance) until the window
                # is closed, instead of closing the viewer as soon as the plan ends.
                while viewer.is_running() and not fell:
                    frame_end = data.time + (1.0 / 60.0) * speed
                    while data.time < frame_end and not fell:
                        step_once(idx)
                        idx += 1
                    viewer.cam.lookat[:] = [
                        data.xpos[ik.pelvis][0], data.xpos[ik.pelvis][1], 0.6,
                    ]
                    viewer.sync()
                    lag = data.time / speed - (time.time() - wall0)
                    if lag > 0:
                        time.sleep(lag)
                if fell:
                    time.sleep(2.0)  # leave the fall visible briefly
    finally:
        if csv_file:
            csv_file.close()

    final_com = data.subtree_com[0].copy()
    final_pelvis = data.xpos[ik.pelvis].copy()
    summary = {
        "fell": fell,
        "fall_time": fall_t,
        "sim_time": float(data.time),
        "final_x": float(final_pelvis[0]),
        "final_y": float(final_pelvis[1]),
        "final_z": float(final_pelvis[2]),
        "final_com_x": float(final_com[0]),
        "final_com_y": float(final_com[1]),
        "final_left_foot": data.xpos[ik.foot_body["left"]].copy(),
        "final_right_foot": data.xpos[ik.foot_body["right"]].copy(),
        "planned_left_foot": plan.fl[-1].copy(),
        "planned_right_foot": plan.fr[-1].copy(),
        "log": log,
        "plan": plan,
    }
    if verbose:
        print(
            f"fell={fell} t={data.time:.2f}s "
            f"pelvis=({summary['final_x']:.3f},{summary['final_y']:.3f},"
            f"{summary['final_z']:.3f}) "
            f"CoM=({summary['final_com_x']:.3f},{summary['final_com_y']:.3f})"
        )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Conservative Unitree G1 MuJoCo walking test")
    ap.add_argument("--headless", action="store_true", help="run without the viewer")
    ap.add_argument("--root", default=None, help="folder containing mujoco_menagerie/")
    ap.add_argument("--speed", type=float, default=1.0, help="viewer playback speed")
    ap.add_argument("--log", action="store_true", help="print leg and waist diagnostics")
    ap.add_argument("--log-all", action="store_true", help="print all actuator diagnostics")
    ap.add_argument("--log-period", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=N_STEPS, help="number of steps")
    ap.add_argument("--step-length", type=float, default=STEP_LENGTH,
                    help="forward advance per step in m (tested up to 0.10)")
    ap.add_argument("--step-time", type=float, default=STEP_TIME,
                    help="seconds per step (tested 0.8-1.0)")
    ap.add_argument(
        "--csv", default="g1_walk_stable_log.csv",
        help="output CSV path; use an empty string to disable logging",
    )
    args = ap.parse_args()
    result = run(
        headless=args.headless,
        root=args.root,
        speed=args.speed,
        LOG_PRINT=args.log or args.log_all,
        LOG_ALL=args.log_all,
        LOG_PERIOD=args.log_period,
        csv_path=args.csv or None,
        params=dict(N_STEPS=args.steps, STEP_LENGTH=args.step_length,
                    STEP_TIME=args.step_time),
    )
    if args.csv:
        print(f"CSV log written to: {args.csv}")
    if result["fell"]:
        print("The fall monitor stopped the simulation. Review the CSV before changing gait gains.")
    else:
        print("Simulation reached the end of the planned gait.")
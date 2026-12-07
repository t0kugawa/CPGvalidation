import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np
import mujoco
from t2xcpg.analysis.mocap import MocapLoader, treadmill_surfacevel
from t2xcpg.params import PARAMS

SIDES = ("L", "R")
FRAME_KEYS = ("hip", "knee", "ankle")


class Phantom:

    def __init__(
        self,
        trial: str,
        dt_ms: float = PARAMS["model_dt_ms"],
        xml: str = "rig/phantom.xml",
        ground_z: float | None = None,
    ):
        self.dt_ms = float(dt_ms)
        self.xml_path = xml
        if not os.path.isabs(self.xml_path):
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidate = os.path.join(base_dir, self.xml_path)
            if os.path.exists(candidate):
                self.xml_path = candidate
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        self.physics_dt = self.model.opt.timestep
        self.loader = MocapLoader(trial, dt_ms=self.dt_ms)
        self.angles = self._smooth(self.loader.resample())
        self.n_frames = len(self.angles["ankle_L"])
        self.index = 0
        self.j_hip = {s: self._jid(f"hip_ref_{s}") for s in SIDES}
        self.j_knee = {s: self._jid(f"knee_ref_{s}") for s in SIDES}
        self.j_ankle = {s: self._jid(f"ankle_ref_{s}") for s in SIDES}
        self.act_hip = {s: self._aid(f"hip_ref_ctrl_{s}") for s in SIDES}
        self.act_knee = {s: self._aid(f"knee_ref_ctrl_{s}") for s in SIDES}
        self.act_ankle = {s: self._aid(f"ankle_ref_ctrl_{s}") for s in SIDES}
        self.act_toe = {s: self._aid(f"toe_ref_ctrl_{s}") for s in SIDES}
        self.pelvis = {s: self._bid(f"pelvis_ref_{s}") for s in SIDES}
        self.mocap = {s: int(self.model.body_mocapid[self.pelvis[s]]) for s in SIDES}
        self.base_y = {s: float(self.model.body_pos[self.pelvis[s], 1]) for s in SIDES}
        self.foot_bodies = {s: [self._bid(f"foot_ref_{s}"), self._bid(f"toe_ref_{s}")] for s in SIDES}
        self.toe_body = {s: self._bid(f"toe_ref_{s}") for s in SIDES}
        self.foot_geoms = {
            s: [
                gid
                for gid in range(self.model.ngeom)
                if int(self.model.geom_bodyid[gid]) in set(self.foot_bodies[s])
            ]
            for s in SIDES
        }
        self.ground_gid = self._gid("treadmill_ref")
        self.ground_z = float(PARAMS["phantom_ground_z_m"] if ground_z is None else ground_z)
        self.model.geom_pos[self.ground_gid, 2] = self.ground_z
        belt_l, belt_r = treadmill_surfacevel(self.loader.meta)
        self.model.geom_surfacevel[self.ground_gid, 0] = -0.5 * (belt_l + belt_r)
        for s in SIDES:
            self.set_lengths(
                s,
                float(np.mean(self.angles[f"seg_thigh_{s}"])) / 1000.0,
                float(np.mean(self.angles[f"seg_shank_{s}"])) / 1000.0,
                float(np.mean(self.angles[f"seg_foot_{s}"])) / 1000.0,
            )
        mujoco.mj_setConst(self.model, self.data)
        self.hip_offset = {s: np.zeros(self.n_frames) for s in SIDES}
        self._plant()
        self.reset()
        self.out = {s: {} for s in SIDES}

    def _smooth(self, angles):
        window = max(1, int(round(PARAMS["phantom_smooth_ms"] / self.dt_ms)))
        if window <= 1:
            return {k: np.asarray(v, dtype=float) for k, v in angles.items()}
        pad = window // 2
        kernel = np.ones(window, dtype=float) / window
        out = {}
        for k, v in angles.items():
            v = np.asarray(v, dtype=float)
            padded = np.pad(v, pad, mode="edge")
            out[k] = np.convolve(padded, kernel, mode="same")[pad : pad + len(v)]
        return out

    def _jid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if i < 0:
            raise ValueError(f"Joint '{name}' not found")
        return i

    def _aid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if i < 0:
            raise ValueError(f"Actuator '{name}' not found")
        return i

    def _bid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if i < 0:
            raise ValueError(f"Body '{name}' not found")
        return i

    def _gid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if i < 0:
            raise ValueError(f"Geom '{name}' not found")
        return i

    def set_lengths(self, side: str, thigh: float, shank: float, foot: float):
        kids = (
            (f"shank_ref_{side}", thigh),
            (f"foot_ref_{side}", shank),
            (f"toe_ref_{side}", foot),
        )
        ratios = {}
        for name, target in kids:
            bid = self._bid(name)
            off = self.model.body_pos[bid].copy()
            cur = float(np.linalg.norm(off))
            ratios[name] = float(target) / cur if cur > 0.0 else 1.0
            self.model.body_pos[bid] = off * ratios[name]
        ratios[f"thigh_ref_{side}"] = ratios[kids[0][0]]
        ratios[f"shank_ref_{side}"] = ratios[kids[1][0]]
        ratios[f"foot_ref_{side}"] = ratios[kids[2][0]]
        ratios[f"toe_ref_{side}"] = ratios[kids[2][0]]
        for name, ratio in ratios.items():
            bid = self._bid(name)
            for gid in range(self.model.ngeom):
                if int(self.model.geom_bodyid[gid]) == bid:
                    self.model.geom_pos[gid] *= ratio
                    self.model.geom_size[gid] *= ratio

    def set_ground_height(self, z_m: float):
        self.ground_z = float(z_m)
        self.model.geom_pos[self.ground_gid, 2] = self.ground_z
        mujoco.mj_setConst(self.model, self.data)

    def _plant(self):
        from t2xcpg.analysis.reference import locomotion_targets

        duty = locomotion_targets()["duty_factor"]
        pen = float(PARAMS["phantom_plant_pen_m"])
        window = max(1, int(round(30.0 / self.dt_ms)))
        kernel = np.ones(window, dtype=float) / window
        idx = np.arange(self.n_frames)
        for s in SIDES:
            z = np.asarray(self.angles[f"mh_z_{s}"], dtype=float)
            lo, hi = np.percentile(z, [5, 95])
            a, b = 0.01, 0.9
            for _ in range(40):
                mid = 0.5 * (a + b)
                frac = float(np.mean(z < lo + mid * (hi - lo)))
                if frac > float(duty[s]):
                    b = mid
                else:
                    a = mid
            mask = z < lo + 0.5 * (a + b) * (hi - lo)
            foot = np.empty(self.n_frames, dtype=float)
            for i in range(self.n_frames):
                self._apply_pose(i, planted=False)
                mujoco.mj_kinematics(self.model, self.data)
                foot[i] = self.foot_lowest(s)[1]
            off = np.full(self.n_frames, np.nan)
            off[mask] = self.ground_z - pen - foot[mask]
            valid = np.isfinite(off)
            if not np.any(valid):
                continue
            filled = np.interp(idx, idx[valid], off[valid])
            if window > 1:
                padded = np.pad(filled, window // 2, mode="edge")
                filled = np.convolve(padded, kernel, mode="same")[
                    window // 2 : window // 2 + self.n_frames
                ]
            self.hip_offset[s] = filled

    def _set_reference(self, i: int):
        i = int(np.clip(i, 0, self.n_frames - 1))
        nxt = min(i + 1, self.n_frames - 1)
        dt_s = self.dt_ms / 1000.0
        self.data.qfrc_applied[:] = 0.0
        for s in SIDES:
            for jid, act, key in (
                (self.j_hip[s], self.act_hip[s], f"hip_{s}"),
                (self.j_knee[s], self.act_knee[s], f"knee_{s}"),
                (self.j_ankle[s], self.act_ankle[s], f"ankle_{s}"),
            ):
                self.data.ctrl[act] = float(self.angles[key][i])
                v_des = (float(self.angles[key][nxt]) - float(self.angles[key][i])) / dt_s
                dof = int(self.model.jnt_dofadr[jid])
                self.data.qfrc_applied[dof] = PARAMS["phantom_ff_gain"] * v_des
            self.data.ctrl[self.act_toe[s]] = 0.0
            moc = self.mocap[s]
            self.data.mocap_pos[moc, 0] = float(self.angles[f"hip_x_{s}"][i]) / 1000.0
            self.data.mocap_pos[moc, 1] = self.base_y[s]
            self.data.mocap_pos[moc, 2] = (
                float(self.angles[f"hip_z_{s}"][i]) / 1000.0 + self.hip_offset[s][i]
            )
        self.index = i

    def _apply_pose(self, i: int, planted: bool = True):
        i = int(np.clip(i, 0, self.n_frames - 1))
        for s in SIDES:
            for jid, key in (
                (self.j_hip[s], f"hip_{s}"),
                (self.j_knee[s], f"knee_{s}"),
                (self.j_ankle[s], f"ankle_{s}"),
            ):
                self.data.qpos[self.model.jnt_qposadr[jid]] = float(self.angles[key][i])
            moc = self.mocap[s]
            self.data.mocap_pos[moc, 0] = float(self.angles[f"hip_x_{s}"][i]) / 1000.0
            self.data.mocap_pos[moc, 1] = self.base_y[s]
            z = float(self.angles[f"hip_z_{s}"][i]) / 1000.0
            if planted:
                z += self.hip_offset[s][i]
            self.data.mocap_pos[moc, 2] = z

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self._apply_pose(0)
        mujoco.mj_forward(self.model, self.data)

    def foot_lowest(self, side: str) -> tuple[float, float]:
        lo = np.inf
        lo_x = 0.0
        for gid in self.foot_geoms[side]:
            r = float(self.model.geom_size[gid, 0])
            if self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                axis = self.data.geom_xmat[gid].reshape(3, 3)[:, 2]
                hl = float(self.model.geom_size[gid, 1])
                s = 1.0 if float(axis[2]) >= 0.0 else -1.0
                x = float(self.data.geom_xpos[gid, 0]) + s * hl * float(axis[0])
                z = float(self.data.geom_xpos[gid, 2]) - hl * abs(float(axis[2]))
            else:
                x = float(self.data.geom_xpos[gid, 0])
                z = float(self.data.geom_xpos[gid, 2])
            if z - r < lo:
                lo = z - r
                lo_x = x
        if not np.isfinite(lo):
            return (0.0, 0.0)
        return (float(lo_x), float(lo))

    def _contacts(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        bodies = set(self.foot_bodies[side])
        positions = []
        forces = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[c.geom1])
            b2 = int(self.model.geom_bodyid[c.geom2])
            if b1 in bodies or b2 in bodies:
                positions.append(np.asarray(c.pos, dtype=float).copy())
                f = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(self.model, self.data, i, f)
                forces.append(abs(float(f[0])))
        if not positions:
            return (np.empty((0, 3), dtype=float), np.empty(0, dtype=float))
        return (np.asarray(positions, dtype=float), np.asarray(forces, dtype=float))

    def step(self):
        self._set_reference(self.index)
        n_substeps = max(1, int(round(self.dt_ms / 1000.0 / self.physics_dt)))
        for _ in range(n_substeps):
            mujoco.mj_step(self.model, self.data)
        self._read()
        self.index = min(self.index + 1, self.n_frames - 1)

    def _read(self):
        for s in SIDES:
            _, forces = self._contacts(s)
            foot_x, foot_z = self.foot_lowest(s)
            hip_x = float(self.data.mocap_pos[self.mocap[s], 0])
            self.out[s] = {
                "contact": float(np.sum(forces)),
                "foot_x": float(foot_x - hip_x),
                "foot_z": float(foot_z),
                "toe_x": float(self.data.xpos[self.toe_body[s], 0] - hip_x),
                "ankle": float(self.data.qpos[self.model.jnt_qposadr[self.j_ankle[s]]]),
                "ankle_cmd": float(self.data.ctrl[self.act_ankle[s]]),
                "hip": float(self.data.qpos[self.model.jnt_qposadr[self.j_hip[s]]]),
                "knee": float(self.data.qpos[self.model.jnt_qposadr[self.j_knee[s]]]),
            }

import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np
import mujoco
from t2xcpg.io import CPGOutput, CPGInput
from t2xcpg.rig.afferents import IaAfferent, IbAfferent, PlantarCut
from t2xcpg.params import TREADMILL_PENETRATION_M
from t2xcpg.params import PARAMS

SIDES = ("L", "R")


class Leg:

    def __init__(
        self,
        mujoco_cfg: str = "rig/model.xml",
        render_fps: int = PARAMS["render_fps"],
        dt_ms: float = PARAMS["leg_dt_ms"],
    ):
        self.time_ms = 0.0
        self.frame = 0
        self.xml_path = mujoco_cfg
        self.render_fps = int(render_fps)
        self.dt_ms = dt_ms
        if not os.path.isabs(self.xml_path):
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidate = os.path.join(base_dir, self.xml_path)
            if os.path.exists(candidate):
                self.xml_path = candidate
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        self.physics_dt = self.model.opt.timestep
        self._belt_override = None
        self.belt_z = None
        self.j_hip_m = {s: self._jid(f"hip_m_{s}") for s in SIDES}
        self.j_knee_m = {s: self._jid(f"knee_m_{s}") for s in SIDES}
        self.j_ankle_m = {s: self._jid(f"ankle_m_{s}") for s in SIDES}
        self.j_toe_m = {s: self._jid(f"toe_m_jnt_{s}") for s in SIDES}
        self.act_sol_m = {s: self._aid(f"sol_m_{s}") for s in SIDES}
        self.act_ta_m = {s: self._aid(f"ta_m_{s}") for s in SIDES}
        self.act_hip_m = {s: self._aid(f"hip_m_ctrl_{s}") for s in SIDES}
        self.act_knee_m = {s: self._aid(f"knee_m_ctrl_{s}") for s in SIDES}
        self.act_toe_m = {s: self._aid(f"toe_m_ctrl_{s}") for s in SIDES}
        self.ten_sol = {s: self._tid(f"sol_tendon_m_{s}") for s in SIDES}
        self.ten_ta = {s: self._tid(f"ta_tendon_m_{s}") for s in SIDES}
        self.foot_bodies = {
            s: [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                for n in (f"foot_m_{s}", f"toe_m_{s}")
            ]
            for s in SIDES
        }
        self.treadmill_gid = self._gid("treadmill")
        self.model_pelvis = {
            s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"pelvis_m_{s}")
            for s in SIDES
        }
        self.model_mocap = {s: int(self.model.body_mocapid[self.model_pelvis[s]]) for s in SIDES}
        self.model_base_y = {s: float(self.model.body_pos[self.model_pelvis[s], 1]) for s in SIDES}
        self.model_foot_geoms = {
            s: [
                gid
                for gid in range(self.model.ngeom)
                if int(self.model.geom_bodyid[gid]) in set(self.foot_bodies[s])
            ]
            for s in SIDES
        }
        self.j_hip_ref = {s: self._jid(f"hip_ref_{s}") for s in SIDES}
        self.j_knee_ref = {s: self._jid(f"knee_ref_{s}") for s in SIDES}
        self.j_ankle_ref = {s: self._jid(f"ankle_ref_{s}") for s in SIDES}
        self.act_hip_ref = {s: self._aid(f"hip_ref_ctrl_{s}") for s in SIDES}
        self.act_knee_ref = {s: self._aid(f"knee_ref_ctrl_{s}") for s in SIDES}
        self.act_ankle_ref = {s: self._aid(f"ankle_ref_ctrl_{s}") for s in SIDES}
        self.act_toe_ref = {s: self._aid(f"toe_ref_ctrl_{s}") for s in SIDES}
        self.ref_pelvis = {
            s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"pelvis_ref_{s}")
            for s in SIDES
        }
        self.ref_mocap = {s: int(self.model.body_mocapid[self.ref_pelvis[s]]) for s in SIDES}
        self.ref_base_y = {s: float(self.model.body_pos[self.ref_pelvis[s], 1]) for s in SIDES}
        self.ref_foot_bodies = {
            s: [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                for n in (f"foot_ref_{s}", f"toe_ref_{s}")
            ]
            for s in SIDES
        }
        self.ref_foot_geoms = {
            s: [
                gid
                for gid in range(self.model.ngeom)
                if int(self.model.geom_bodyid[gid]) in set(self.ref_foot_bodies[s])
            ]
            for s in SIDES
        }
        self.phantom_ground = self._gid("phantom_ground")
        self.phantom = None
        self.phantom_index = 0
        self.phantom_out = {}
        self.phantom_z_offset = 0.0
        self.cut_site_ids = {s: self._cut_site_ids(s) for s in SIDES}
        self.cut_site_names = {
            s: tuple(
                (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, sid)
                    for sid in self.cut_site_ids[s]
                )
            )
            for s in SIDES
        }
        self.cut_site_areas = {
            s: np.full(len(self.cut_site_ids[s]), PARAMS["cut_site_area"]) for s in SIDES
        }
        self.cut_site_density = {
            s: np.full(len(self.cut_site_ids[s]), PARAMS["cut_site_density"]) for s in SIDES
        }
        self.cut_plantar = {
            s: PlantarCut(
                self.cut_site_names[s],
                dt_ms=dt_ms,
                areas=self.cut_site_areas[s],
                density=self.cut_site_density[s],
            )
            for s in SIDES
        }
        self._applied_muscles = {s: (0.0, 0.0) for s in SIDES}
        self._emg = {s: [0.0, 0.0] for s in SIDES}
        self.cut_afferent = {s: self.cut_plantar[s].afferents for s in SIDES}
        self.ia_sol = {
            s: IaAfferent(
                l_0=PARAMS["leg_ia_sol_l0_m"],
                k_l=PARAMS["leg_ia_k_l"],
                k_v=PARAMS["leg_ia_k_v"],
                k_force=PARAMS["leg_ia_k_force"],
                r_base_hz=PARAMS["leg_ia_base_hz"],
                r_max_hz=PARAMS["leg_ia_max_hz"],
            )
            for s in SIDES
        }
        self.ia_ta = {
            s: IaAfferent(
                l_0=PARAMS["leg_ia_ta_l0_m"],
                k_l=PARAMS["leg_ia_k_l"],
                k_v=PARAMS["leg_ia_k_v"],
                k_force=PARAMS["leg_ia_k_force"],
                r_base_hz=PARAMS["leg_ia_base_hz"],
                r_max_hz=PARAMS["leg_ia_max_hz"],
            )
            for s in SIDES
        }
        self.ib_sol = {
            s: IbAfferent(
                k_force=PARAMS["leg_ib_k_force"],
                k_act=PARAMS["leg_ib_k_act"],
                r_base_hz=PARAMS["leg_ib_base_hz"],
                r_max_hz=PARAMS["leg_ib_max_hz"],
            )
            for s in SIDES
        }
        self.ib_ta = {
            s: IbAfferent(
                k_force=PARAMS["leg_ib_k_force"],
                k_act=PARAMS["leg_ib_k_act"],
                r_base_hz=PARAMS["leg_ib_base_hz"],
                r_max_hz=PARAMS["leg_ib_max_hz"],
            )
            for s in SIDES
        }
        for s in SIDES:
            self.set_limb_lengths(
                s, PARAMS["limb_thigh_m"], PARAMS["limb_shank_m"], PARAMS["limb_foot_m"]
            )
        self.calibrate_spindles()
        self.reset()
        self._phase_state = {s: "stance" for s in SIDES}
        self._phase_count = {s: 0 for s in SIDES}
        self._phase_min_steps = 20
        self._last_stance_onset_ms = {s: 0.0 for s in SIDES}
        self._cycle_period_ms = {s: 1000.0 for s in SIDES}
        self._phase_confidence = {s: 0.0 for s in SIDES}

    def _jid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if i < 0:
            raise ValueError(f"Joint '{name}' not found")
        return i

    def _cut_site_ids(self, side: str) -> tuple[int, ...]:
        bodies = set(self.foot_bodies[side])
        ids = []
        for sid in range(self.model.nsite):
            if int(self.model.site_bodyid[sid]) not in bodies:
                continue
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, sid)
            if name and name.startswith("rct_"):
                ids.append(sid)
        if not ids:
            raise ValueError(f"No rct_* plantar sites found on side {side}")
        return tuple(ids)

    def _aid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if i < 0:
            raise ValueError(f"Actuator '{name}' not found")
        return i

    def _tid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TENDON, name)
        if i < 0:
            raise ValueError(f"Tendon '{name}' not found")
        return i

    def _sensid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if i < 0:
            raise ValueError(f"Sensor '{name}' not found")
        return i

    def _gid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if i < 0:
            raise ValueError(f"Geom '{name}' not found")
        return i

    def set_treadmill_surfacevel(self, x_mps: float):
        gid = self._gid("treadmill")
        self.model.geom_surfacevel[gid, 0] = -float(x_mps)

    def _activation(self, actuator_id: int) -> float:
        adr = self.model.actuator_actadr[actuator_id]
        if adr >= 0 and adr < len(self.data.act):
            return float(self.data.act[adr])
        return 0.0

    def _contact_points(self, bodies) -> tuple[np.ndarray, np.ndarray]:
        bodies = set(bodies)
        positions = []
        forces = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[c.geom1])
            b2 = int(self.model.geom_bodyid[c.geom2])
            if b1 in bodies or b2 in bodies:
                positions.append(np.asarray(c.pos, dtype=float).copy())
                forces.append(self._contact_force_i(i))
        if not positions:
            return (np.empty((0, 3), dtype=float), np.empty(0, dtype=float))
        return (np.asarray(positions, dtype=float), np.asarray(forces, dtype=float))

    def _contact_force(self, side: str) -> float:
        _, forces = self._contact_points(self.foot_bodies[side])
        return float(np.sum(forces))

    def _contact_force_i(self, i: int) -> float:
        f = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(self.model, self.data, i, f)
        return abs(float(f[0]))

    def _foot_lowest(self, geoms) -> tuple[float, float]:
        lo = np.inf
        lo_x = 0.0
        for gid in geoms:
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

    def _foot_lowest_z(self, geoms) -> float:
        return self._foot_lowest(geoms)[1]

    def reset(self, pose=None, hip_pos=None):
        mujoco.mj_resetData(self.model, self.data)
        self.time_ms = 0.0
        self._phase_state = {s: "stance" for s in SIDES}
        self._phase_count = {s: 0 for s in SIDES}
        self._last_stance_onset_ms = {s: 0.0 for s in SIDES}
        self._cycle_period_ms = {s: 1000.0 for s in SIDES}
        self._phase_confidence = {s: 0.0 for s in SIDES}
        if pose is None:
            pose = {
                s: {
                    "hip": PARAMS["default_pose_hip_rad"],
                    "knee": PARAMS["default_pose_knee_rad"],
                    "ankle": PARAMS["default_pose_ankle_rad"],
                }
                for s in SIDES
            }
        for s in SIDES:
            self.cut_plantar[s].reset()
            p = pose[s]
            for jid, val in (
                (self.j_hip_m[s], p["hip"]),
                (self.j_knee_m[s], p["knee"]),
                (self.j_ankle_m[s], p["ankle"]),
            ):
                self.data.qpos[self.model.jnt_qposadr[jid]] = float(val)
        if hip_pos is not None:
            for s in SIDES:
                if s in hip_pos:
                    self.set_hip_position(s, float(hip_pos[s][0]), float(hip_pos[s][1]))
        mujoco.mj_forward(self.model, self.data)
        qpos_keep = self.data.qpos.copy()
        mocap_keep = self.data.mocap_pos.copy()
        self._level_treadmill()
        self.data.qpos[:] = qpos_keep
        self.data.mocap_pos[:] = mocap_keep
        mujoco.mj_forward(self.model, self.data)

    def set_hip_position(self, side: str, x_m: float, z_m: float):
        mocap_id = self.model_mocap[side]
        if mocap_id < 0:
            return
        self.data.mocap_pos[mocap_id, 0] = float(x_m)
        self.data.mocap_pos[mocap_id, 1] = self.model_base_y[side]
        self.data.mocap_pos[mocap_id, 2] = float(z_m)

    def set_treadmill_height(self, z_m: float):
        self._belt_override = float(z_m)
        self._apply_belt(self._belt_override)

    def set_ankle_range(self, lo: float, hi: float):
        lo, hi = (float(lo), float(hi))
        for s in SIDES:
            for jid in (self.j_ankle_m[s],):
                self.model.jnt_range[jid] = (lo, hi)

    def _apply_belt(self, z_m: float):
        self.belt_z = float(z_m)
        self.model.geom_pos[self.treadmill_gid, 2] = self.belt_z
        mujoco.mj_setConst(self.model, self.data)

    def _level_treadmill(self):
        if self._belt_override is not None:
            self._apply_belt(self._belt_override)
            return self.belt_z
        lo = np.inf
        for s in SIDES:
            lo = min(lo, self._foot_lowest_z(self.model_foot_geoms[s]))
        if not np.isfinite(lo):
            return float(self.model.geom_pos[self.treadmill_gid, 2])
        self._apply_belt(lo + TREADMILL_PENETRATION_M)
        return self.belt_z

    def _scale_limb(self, prefix: str, side: str, thigh: float, shank: float, foot: float):
        kids = (
            (f"shank_{prefix}_{side}", thigh),
            (f"foot_{prefix}_{side}", shank),
            (f"toe_{prefix}_{side}", foot),
        )
        ratios = {}
        for name, target in kids:
            bid = self._bodyid(name)
            off = self.model.body_pos[bid].copy()
            cur = float(np.linalg.norm(off))
            ratios[name] = float(target) / cur if cur > 0.0 else 1.0
            self.model.body_pos[bid] = off * ratios[name]
        ratios[f"thigh_{prefix}_{side}"] = ratios[kids[0][0]]
        ratios[f"shank_{prefix}_{side}"] = ratios[kids[1][0]]
        ratios[f"foot_{prefix}_{side}"] = ratios[kids[2][0]]
        ratios[f"toe_{prefix}_{side}"] = ratios[kids[2][0]]
        for name, ratio in ratios.items():
            bid = self._bodyid(name)
            for gid in range(self.model.ngeom):
                if int(self.model.geom_bodyid[gid]) == bid:
                    self.model.geom_pos[gid] *= ratio
                    self.model.geom_size[gid] *= ratio
            for sid in range(self.model.nsite):
                if int(self.model.site_bodyid[sid]) == bid:
                    self.model.site_pos[sid] *= ratio
        mujoco.mj_setConst(self.model, self.data)
        self.calibrate_spindles()

    def set_limb_lengths(self, side: str, thigh: float, shank: float, foot: float):
        self._scale_limb("m", side, thigh, shank, foot)

    def set_phantom_lengths(self, side: str, thigh: float, shank: float, foot: float):
        self._scale_limb("ref", side, thigh, shank, foot)

    def _set_ref_state(self, side: str, angles, i: int):
        for jid, key in (
            (self.j_hip_ref[side], f"hip_{side}"),
            (self.j_knee_ref[side], f"knee_{side}"),
            (self.j_ankle_ref[side], f"ankle_{side}"),
        ):
            self.data.qpos[self.model.jnt_qposadr[jid]] = float(angles[key][i])
        moc = self.ref_mocap[side]
        self.data.mocap_pos[moc, 0] = float(angles[f"hip_x_{side}"][i]) / 1000.0
        self.data.mocap_pos[moc, 1] = self.ref_base_y[side]
        self.data.mocap_pos[moc, 2] = float(angles[f"hip_z_{side}"][i]) / 1000.0 + self.phantom_z_offset

    def prepare_phantom(self, angles):
        self.phantom = angles
        self.phantom_index = 0
        self.phantom_z_offset = 0.0
        lows = []
        for s in SIDES:
            n = len(angles[f"ankle_{s}"])
            stride = max(1, n // 200)
            for i in range(0, n, stride):
                self._set_ref_state(s, angles, i)
                mujoco.mj_kinematics(self.model, self.data)
                lows.append(self._foot_lowest_z(self.ref_foot_geoms[s]))
        if lows:
            top = float(np.percentile(lows, 5))
            floor = (self.belt_z + 0.002) if self.belt_z is not None else top
            if top < floor:
                self.phantom_z_offset = floor - top
                top = floor
            self.model.geom_pos[self.phantom_ground, 2] = top - float(
                self.model.geom_size[self.phantom_ground, 2]
            )
            mujoco.mj_setConst(self.model, self.data)

    def _drive_phantom(self):
        if self.phantom is None:
            return
        i = min(self.phantom_index, len(self.phantom["ankle_L"]) - 1)
        for s in SIDES:
            self.data.ctrl[self.act_hip_ref[s]] = float(self.phantom[f"hip_{s}"][i])
            self.data.ctrl[self.act_knee_ref[s]] = float(self.phantom[f"knee_{s}"][i])
            self.data.ctrl[self.act_ankle_ref[s]] = float(self.phantom[f"ankle_{s}"][i])
            self.data.ctrl[self.act_toe_ref[s]] = 0.0
            self._set_ref_state(s, self.phantom, i)
        self.phantom_index += 1

    def _read_phantom(self):
        out = {}
        for s in SIDES:
            x, z = self._foot_lowest(self.ref_foot_geoms[s])
            _, forces = self._contact_points(self.ref_foot_bodies[s])
            out[s] = {
                "contact": float(np.sum(forces)),
                "foot_x": float(x),
                "foot_z": float(z),
                "hip_x": float(self.data.mocap_pos[self.ref_mocap[s], 0]),
                "ankle": float(self.data.qpos[self.model.jnt_qposadr[self.j_ankle_ref[s]]]),
            }
        self.phantom_out = out

    def calibrate_spindles(self):
        for s in SIDES:
            adr = int(self.model.jnt_qposadr[self.j_ankle_m[s]])
            keep = float(self.data.qpos[adr])
            self.data.qpos[adr] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self.ia_sol[s].set_reference_length(float(self.data.ten_length[self.ten_sol[s]]))
            self.ia_ta[s].set_reference_length(float(self.data.ten_length[self.ten_ta[s]]))
            self.data.qpos[adr] = keep
        mujoco.mj_forward(self.model, self.data)

    def _bodyid(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if i < 0:
            raise ValueError(f"Body '{name}' not found")
        return i

    def get_reference_kinematics(
        self, t_s: float, phase_offset: float = 0.0
    ) -> tuple[float, float, float]:
        freq = PARAMS["reference_freq_hz"]
        phase = 2.0 * np.pi * freq * t_s + phase_offset
        hip_ref = PARAMS["reference_hip_offset_rad"] + PARAMS["reference_hip_amp_rad"] * np.cos(
            phase
        )
        knee_ref = PARAMS["reference_knee_offset_rad"] + PARAMS["reference_knee_amp_rad"] * np.sin(
            phase
        )
        ankle_ref = PARAMS["reference_ankle_offset_rad"] + PARAMS[
            "reference_ankle_amp_rad"
        ] * np.sin(phase + PARAMS["reference_ankle_phase_rad"])
        return (hip_ref, knee_ref, ankle_ref)

    def contract_muscles(self, cpg_output: CPGOutput):
        for s, e_key, f_key in (("L", "mus_E_L", "mus_F_L"), ("R", "mus_E_R", "mus_F_R")):
            e = float(
                np.clip(
                    getattr(cpg_output, e_key),
                    PARAMS["muscle_drive_min"],
                    PARAMS["muscle_drive_max"],
                )
            )
            f = float(
                np.clip(
                    getattr(cpg_output, f_key),
                    PARAMS["muscle_drive_min"],
                    PARAMS["muscle_drive_max"],
                )
            )
            self.data.ctrl[self.act_sol_m[s]] = e
            self.data.ctrl[self.act_ta_m[s]] = f
            self.data.ctrl[self.act_toe_m[s]] = 0.0
            self._applied_muscles[s] = (e, f)

    def step(self, cpg_output: CPGOutput) -> CPGInput:
        self.contract_muscles(cpg_output)
        cp_phase_intent = {
            s: (
                "stance"
                if getattr(cpg_output, f"mus_E_{s}") >= getattr(cpg_output, f"mus_F_{s}")
                else "swing"
            )
            for s in SIDES
        }
        cp_phase = {}
        for s in SIDES:
            intent = cp_phase_intent[s]
            current = self._phase_state[s]
            self._phase_count[s] += 1
            if intent != current and self._phase_count[s] >= self._phase_min_steps:
                self._phase_state[s] = intent
                if intent == "stance":
                    dur = self.time_ms - self._last_stance_onset_ms[s]
                    if 200.0 <= dur <= 3000.0:
                        self._cycle_period_ms[s] = 0.8 * self._cycle_period_ms[s] + 0.2 * dur
                        self._phase_confidence[s] = min(1.0, self._phase_confidence[s] + 0.2)
                    self._last_stance_onset_ms[s] = self.time_ms
                self._phase_count[s] = 0
            cp_phase[s] = self._phase_state[s]
        phase_clock = {}
        for s in SIDES:
            elapsed = max(0.0, self.time_ms - self._last_stance_onset_ms[s])
            period = max(100.0, self._cycle_period_ms[s])
            phase_clock[s] = elapsed % period / period * 2.0 * np.pi
        t_s = self.time_ms / 1000.0
        ref = {
            s: self.get_reference_kinematics(
                t_s, 0.0 if s == "L" else PARAMS["reference_right_phase_rad"]
            )
            for s in SIDES
        }
        for s in SIDES:
            hip_ref, knee_ref, _ = ref[s]
            self.data.ctrl[self.act_hip_m[s]] = hip_ref
            self.data.ctrl[self.act_knee_m[s]] = knee_ref
        self._drive_phantom()
        n_substeps = max(1, int(round(self.dt_ms / 1000.0 / self.physics_dt)))
        for _ in range(n_substeps):
            mujoco.mj_step(self.model, self.data)
        self._read_phantom()
        self.time_ms += self.dt_ms
        sensory = {}
        for s in SIDES:
            contact_pos, contact_force = self._contact_points(self.foot_bodies[s])
            total_contact_force = float(np.sum(contact_force))
            site_pos = self.data.site_xpos[list(self.cut_site_ids[s])]
            cut = self.cut_plantar[s].update(contact_pos, contact_force, site_pos)
            cut_hz = cut["aggregate_hz"]
            phase = cp_phase[s]
            foot_x_m, foot_z_m = self._foot_lowest(self.model_foot_geoms[s])
            sol_len = float(self.data.ten_length[self.ten_sol[s]])
            sol_vel = float(self.data.ten_velocity[self.ten_sol[s]])
            ta_len = float(self.data.ten_length[self.ten_ta[s]])
            ta_vel = float(self.data.ten_velocity[self.ten_ta[s]])
            sol_force = float(abs(self.data.actuator_force[self.act_sol_m[s]]))
            ta_force = float(abs(self.data.actuator_force[self.act_ta_m[s]]))
            sol_act = self._activation(self.act_sol_m[s])
            ta_act = self._activation(self.act_ta_m[s])
            alpha = 1.0 - np.exp(-self.dt_ms / PARAMS["emg_tau_ms"])
            self._emg[s][0] += alpha * (sol_act - self._emg[s][0])
            self._emg[s][1] += alpha * (ta_act - self._emg[s][1])
            emg_e = PARAMS["emg_gain"] * self._emg[s][0]
            emg_f = PARAMS["emg_gain"] * self._emg[s][1]
            ia_rate_e = self.ia_sol[s].get_ia_hz(sol_len, sol_vel, sol_force)
            ia_rate_f = self.ia_ta[s].get_ia_hz(ta_len, ta_vel, ta_force)
            ib_rate_e = self.ib_sol[s].get_ib_hz(sol_force, sol_act)
            ib_rate_f = self.ib_ta[s].get_ib_hz(ta_force, ta_act)
            q_ankle_m = float(self.data.qpos[self.model.jnt_qposadr[self.j_ankle_m[s]]])
            q_knee_m = float(self.data.qpos[self.model.jnt_qposadr[self.j_knee_m[s]]])
            q_hip_m = float(self.data.qpos[self.model.jnt_qposadr[self.j_hip_m[s]]])
            v_ankle_m = float(self.data.qvel[self.model.jnt_dofadr[self.j_ankle_m[s]]])
            v_knee_m = float(self.data.qvel[self.model.jnt_dofadr[self.j_knee_m[s]]])
            v_hip_m = float(self.data.qvel[self.model.jnt_dofadr[self.j_hip_m[s]]])
            sensory[s] = dict(
                cut=cut_hz,
                cut_sites=cut["rates"],
                cut_active=cut["active"],
                phase=phase,
                contact=total_contact_force,
                foot_x_m=foot_x_m,
                foot_z_m=foot_z_m,
                sol_len=sol_len,
                sol_vel=sol_vel,
                ta_len=ta_len,
                ta_vel=ta_vel,
                ia_rate_e=ia_rate_e,
                ia_rate_f=ia_rate_f,
                sol_force=sol_force,
                ta_force=ta_force,
                sol_act=sol_act,
                ta_act=ta_act,
                ib_rate_e=ib_rate_e,
                ib_rate_f=ib_rate_f,
                emg_e=emg_e,
                emg_f=emg_f,
                q_ankle_m=q_ankle_m,
                q_knee_m=q_knee_m,
                q_hip_m=q_hip_m,
                v_ankle_m=v_ankle_m,
                v_knee_m=v_knee_m,
                v_hip_m=v_hip_m,
            )
        L, R = (sensory["L"], sensory["R"])
        return CPGInput(
            cut_L=L["cut"],
            cut_R=R["cut"],
            cut_sites_L=tuple((float(x) for x in L["cut_sites"])),
            cut_sites_R=tuple((float(x) for x in R["cut_sites"])),
            cut_active_L=tuple((bool(x) for x in L["cut_active"])),
            cut_active_R=tuple((bool(x) for x in R["cut_active"])),
            cut_site_names_L=self.cut_site_names["L"],
            cut_site_names_R=self.cut_site_names["R"],
            ia_len_E_L=L["sol_len"],
            ia_vel_E_L=L["sol_vel"],
            ia_rate_E_L=L["ia_rate_e"],
            ia_len_F_L=L["ta_len"],
            ia_vel_F_L=L["ta_vel"],
            ia_rate_F_L=L["ia_rate_f"],
            ia_len_E_R=R["sol_len"],
            ia_vel_E_R=R["sol_vel"],
            ia_rate_E_R=R["ia_rate_e"],
            ia_len_F_R=R["ta_len"],
            ia_vel_F_R=R["ta_vel"],
            ia_rate_F_R=R["ia_rate_f"],
            ib_act_E_L=L["sol_act"],
            ib_force_E_L=L["sol_force"],
            ib_rate_E_L=L["ib_rate_e"],
            ib_act_F_L=L["ta_act"],
            ib_force_F_L=L["ta_force"],
            ib_rate_F_L=L["ib_rate_f"],
            ib_act_E_R=R["sol_act"],
            ib_force_E_R=R["sol_force"],
            ib_rate_E_R=R["ib_rate_e"],
            ib_act_F_R=R["ta_act"],
            ib_force_F_R=R["ta_force"],
            ib_rate_F_R=R["ib_rate_f"],
            emg_E_L=L["emg_e"],
            emg_F_L=L["emg_f"],
            emg_E_R=R["emg_e"],
            emg_F_R=R["emg_f"],
            phase_L=L["phase"],
            phase_R=R["phase"],
            phase_period_L=self._cycle_period_ms["L"] / 1000.0,
            phase_period_R=self._cycle_period_ms["R"] / 1000.0,
            phase_confidence_L=self._phase_confidence["L"],
            phase_confidence_R=self._phase_confidence["R"],
            phase_clock_L=phase_clock["L"],
            phase_clock_R=phase_clock["R"],
            contact_m_L=L["contact"],
            contact_m_R=R["contact"],
            foot_x_m_L=L["foot_x_m"],
            foot_x_m_R=R["foot_x_m"],
            foot_z_m_L=L["foot_z_m"],
            foot_z_m_R=R["foot_z_m"],
            ankle_angle_m_L=L["q_ankle_m"],
            knee_angle_m_L=L["q_knee_m"],
            hip_angle_m_L=L["q_hip_m"],
            ankle_angle_m_R=R["q_ankle_m"],
            knee_angle_m_R=R["q_knee_m"],
            hip_angle_m_R=R["q_hip_m"],
            ankle_vel_m_L=L["v_ankle_m"],
            knee_vel_m_L=L["v_knee_m"],
            hip_vel_m_L=L["v_hip_m"],
            ankle_vel_m_R=R["v_ankle_m"],
            knee_vel_m_R=R["v_knee_m"],
            hip_vel_m_R=R["v_hip_m"],
            applied_mus_E_L=self._applied_muscles["L"][0],
            applied_mus_F_L=self._applied_muscles["L"][1],
            applied_mus_E_R=self._applied_muscles["R"][0],
            applied_mus_F_R=self._applied_muscles["R"][1],
        )

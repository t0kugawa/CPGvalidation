"""Single source of truth for the biomechanics / afferent initial values.

Every value that used to be a literal in ``model/*.py`` lives in one flat
``PARAMS`` dict.  Modules read their initial values from here; nothing else in
the package should define a model constant.

Row comments use a value-type shorthand:

    [ms]          simulation / time constant
    [s]           simulation duration
    [m]           length
    [rad]         angle
    [kg]          mass
    [n]           force
    [hz]          firing rate
    [fps]         render frame rate
    [px]          render pixels
    [percentile]  percentile selector
    [fraction]    normalised drive / unit prior
    [gain]        sensor gain
    [exponent]    power law exponent
    [pressure]    CUT pressure scale
    [choice]      non-numeric initial option
"""

PARAMS = {
    # ── Simulation / rig ────────────────────────────────────────────────────
    "model_dt_ms": 10.0,                        # [ms] Model control step
    "leg_dt_ms": 2.0,                           # [ms] Leg physics step
    "object_mass_kg": 300.0,                    # [kg] model object mass
    "sim_ms": 60000.0,                          # [ms] maximum simulated time
    "render_fps": 40,                           # [fps] replay / render rate
    "render_width_px": 1920,                    # [px] render width
    "render_height_px": 1080,                   # [px] render height
    "treadmill_penetration_m": 0.0035,          # [m] belt above foot rest (3.5mm ensures bilateral contact)
    "contact_z_eps_m": 0.003,                   # [m] retired contact gate
    "ankle_range_lo_rad": -0.25,                 # [rad] ankle stop, lower (rat min -0.20)
    "ankle_range_hi_rad": 2.00,                  # [rad] ankle stop, upper (rat max 1.99)
    "default_pose_hip_rad": -0.2,               # [rad] reset hip angle
    "default_pose_knee_rad": 0.6,               # [rad] reset knee angle
    "default_pose_ankle_rad": 0.3,              # [rad] reset ankle angle
    "muscle_drive_min": 0.0,                    # [fraction] drive lower clip
    "muscle_drive_max": 1.0,                    # [fraction] drive upper clip
    "emg_tau_ms": 30.0,                         # [ms] EMG envelope low-pass
    "emg_gain": 1.0,                            # [gain] EMG envelope scale

    # ── Rig geometry from the rat reference ────────────────────────────────
    # Mean segment lengths of 70 tied-belt trials (5 rats x 2 sides, zenodo
    # x1p50 T trials): thigh GT->KN, shank KN->EA, foot EA->MH. The rig limb is
    # rescaled to these at construction; muscles and CUT sites scale with it.
    "limb_thigh_m": 0.03049,                    # [m] thigh (SD 0.0020)
    "limb_shank_m": 0.03550,                    # [m] shank (SD 0.0034)
    "limb_foot_m": 0.02154,                     # [m] foot (SD 0.0010)

    # ── Target phantom (separate MuJoCo model) ──────────────────────────────
    "phantom_ground_z_m": 0.0,                  # [m] phantom belt top in the mocap lab frame
    "phantom_smooth_ms": 50.0,                  # [ms] zero-phase smoothing of the mocap replay
    "phantom_ff_gain": 0.2,                     # [gain] velocity feedforward for the phantom servos
    "phantom_plant_pen_m": 0.0035,              # [m] phantom foot penetration under its own ground

    # ── Reference gait kinematics ───────────────────────────────────────────
    "reference_freq_hz": 1.5,                   # [hz] reference cycle rate
    "reference_hip_offset_rad": -0.25,          # [rad] hip offset
    "reference_hip_amp_rad": 0.35,              # [rad] hip amplitude
    "reference_knee_offset_rad": 0.65,          # [rad] knee offset
    "reference_knee_amp_rad": 0.30,             # [rad] knee amplitude
    "reference_ankle_offset_rad": 0.40,         # [rad] ankle offset
    "reference_ankle_amp_rad": 0.45,            # [rad] ankle amplitude
    "reference_ankle_phase_rad": -0.5,          # [rad] ankle phase lag
    "reference_right_phase_rad": 3.141592653589793,  # [rad] right-leg phase shift
    "target_foot_percentile": 5.0,              # [percentile] target-foot low

    # ── Plantar CUT ─────────────────────────────────────────────────────────
    "cut_rate_max_hz": 120.0,                   # [hz] CUT saturation rate
    "cut_active_force_n": 0.01,                 # [n] site contact threshold
    "cut_dt_ms": 2.0,                           # [ms] CUT afferent step
    "cut_beta": 0.1,                            # [gain] sigmoid slope
    "cut_p_theta": 25.0,                        # [pressure] sigmoid midpoint
    "cut_tau_ms": 20.0,                         # [ms] low-pass time constant
    "cut_force_floor_n": 1e-4,                  # [n] force dead zone
    "cut_pressure_cap": 100.0,                  # [pressure] pressure cap
    "cut_pressure_gain": 20.0,                  # [gain] force -> pressure
    "cut_contact_on_n": 0.010,                  # [n] stance entry threshold
    "cut_contact_off_n": 0.005,                 # [n] stance exit threshold
    "cut_contact_initial": "stance",            # [choice] initial phase state
    "cut_site_area": 1.0,                       # [fraction] tributary area prior
    "cut_site_density": 1.0,                    # [fraction] receptor density prior

    # ── Ia (muscle spindle) ─────────────────────────────────────────────────
    "ia_default_l0_m": 0.014,                   # [m] default reference length
    "ia_default_k_l": 2000.0,                   # [gain] length gain
    "ia_default_k_v": 150.0,                    # [gain] velocity gain
    "ia_default_k_force": 6.0,                  # [gain] load gain
    "ia_default_base_hz": 10.0,                 # [hz] rest rate
    "ia_default_max_hz": 250.0,                 # [hz] saturation rate
    "ia_velocity_exponent": 0.6,                # [exponent] velocity power
    "leg_ia_sol_l0_m": 0.0142,                  # [m] SOL reference length
    "leg_ia_ta_l0_m": 0.0072,                   # [m] TA reference length
    "leg_ia_k_l": 2000.0,                       # [gain] Leg length gain
    "leg_ia_k_v": 120.0,                        # [gain] Leg velocity gain
    "leg_ia_k_force": 0.0,                      # [gain] Leg load gain (no force term)
    "leg_ia_base_hz": 10.0,                     # [hz] Leg rest rate
    "leg_ia_max_hz": 250.0,                     # [hz] Leg saturation rate

    # ── Ib (Golgi tendon organ) ─────────────────────────────────────────────
    "ib_default_k_force": 25.0,                 # [gain] default force gain
    "ib_default_k_act": 30.0,                   # [gain] default activation gain
    "ib_default_base_hz": 2.0,                  # [hz] default rest rate
    "ib_default_max_hz": 200.0,                 # [hz] default saturation rate
    "leg_ib_k_force": 15.0,                     # [gain] Leg force gain
    "leg_ib_k_act": 0.0,                        # [gain] Leg activation gain (no activation term)
    "leg_ib_base_hz": 2.0,                      # [hz] Leg rest rate
    "leg_ib_max_hz": 200.0,                     # [hz] Leg saturation rate

    # ── CPG afferent projections ────────────────────────────────────────────
    "n_cut_site": 12,                           # [n] Poisson generators per CUT site
    "cut_w_pa": 30.0,                           # [pa] CUT -> RG-E weight
    "cut_p": 0.35,                              # [fraction] CUT -> RG-E probability
    "n_ia": 100,                                # [n] Ia relay generators
    "n_ia_in": 50,                              # [n] Ia inhibitory interneurons
    "ia_hom_w_pa": 1.0,                         # [pa] Ia -> homonymous RG/MN
    "ia_hom_p": 0.40,                           # [fraction] Ia homonymous probability
    "ia_in_w_pa": 3.0,                          # [pa] Ia -> IaIN
    "ia_ant_w_pa": -2.0,                        # [pa] IaIN -> antagonist MN
    "ia_in_p": 0.40,                            # [fraction] IaIN probability
    "n_ib": 100,                                # [n] Ib relay generators
    "n_ib_in": 50,                              # [n] Ib inhibitory interneurons
    "ib_in_w_pa": 2.0,                          # [pa] Ib -> InIb
    "ib_mn_w_pa": -2.0,                         # [pa] InIb -> homonymous MN
    "ib_rg_w_pa": -2.0,                         # [pa] InIb -> antagonist RG
    "ib_p": 0.40,                               # [fraction] Ib probability
    "afferent_delay_ms": 1.0,                   # [ms] afferent synaptic delay
}

# ── Rig model constants ─────────────────────────────────────────────────────
TREADMILL_PENETRATION_M = PARAMS["treadmill_penetration_m"]
CONTACT_Z_EPS = PARAMS["contact_z_eps_m"]
ANKLE_RANGE_RAD = (PARAMS["ankle_range_lo_rad"], PARAMS["ankle_range_hi_rad"])

# ── CPG populations ─────────────────────────────────────────────────────────
SIDES = ("L", "R")
N_CUT_SITE = 12
N_SITES = 8
N_IA = 100
N_IA_IN = 50
N_IB = 100
N_IB_IN = 50
N_V = 50
N_R = 50
N_RG = 100
N_BS = 45
P = 0.5
DT = 10.0
DURATION_MS = 5000.0
T0 = 500.0
F_REF_HZ = 120.0
TAU_MS = 20.0

# ── Synaptic weights ────────────────────────────────────────────────────────
V_GAIN = 8.0
W_RGF_V2A = 0.75 * V_GAIN
W_RGF_V0D = 0.75 * V_GAIN
W_V2A_V0V = 1.2 * V_GAIN
W_V0V_IN1 = 1.3 * V_GAIN
W_IN1_RGF = -1.0 * V_GAIN
W_V0D_RGF = -1.3 * V_GAIN
W_MN_R = 3.0
W_R_MN = -4.0
CUT_W = 30.0
BS_W = 8.0
BS_RATE_HZ = 60.0
IA_WEIGHTS = dict(w_hom=1.0, w_in=3.0, w_ant=-2.0)
IB_WEIGHTS = dict(w_in=2.0, w_mn=-2.0, w_rg=-2.0)

# ── STDP (tinycpg reference values; the demo overrides are noted) ───────────
STDP_PARAMS = {
    "tau_plus": 20.0,
    "lambda": 0.001,
    "alpha": 0.95,
    "mu_plus": 0.4,
    "mu_minus": 0.4,
}
WMAX_CUT = 120.0
WMAX_BS = 30.0
LAMBDA_BS_DEMO = 0.02
WMAX_BS_DEMO = 9.0

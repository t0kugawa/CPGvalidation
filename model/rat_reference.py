"""Rat reference data for the PI task 3 comparisons.

Everything here is read from ``data/zenodo``; nothing is simulated.  The
module only provides the rat side of each comparison:

* the tied-belt locomotion parameters from ``StatisticalDataTable.csv``;
* sagittal joint angles reconstructed from the marker trajectories of one
  tied-belt trial per side;
* the published kinematic-synergy tables (temporal, spatial, contribution).
"""
import glob
import os
from functools import lru_cache

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZENODO_DIR = os.path.join(BASE_DIR, "data", "zenodo")
STATS_CSV = os.path.join(ZENODO_DIR, "DatasetStatisticalAnalysis",
                         "StatisticalDataTable.csv")
MOCAP_GLOB = os.path.join(ZENODO_DIR, "DatasetMotionCaputure", "*", "*", "*.csv")
SAMPLE_DT_MS = 2.0  # 500 Hz motion capture

PARAM_COLUMNS = {
    "duty_factor": ("LH_duty_factor", "RH_duty_factor"),
    "stride_length_mm": ("LH_stride_length", "RH_stride_length"),
    "step_length_mm": ("LH_step_length", "RH_step_length"),
    "double_support_ms": ("LH_double_support", "RH_double_support"),
}


def locomotion_targets(condition="tied"):
    """Mean and SD of the four locomotion parameters for one belt condition."""
    df = pd.read_csv(STATS_CSV)
    df = df[df["condition"].astype(str).str.lower() == condition.lower()]
    out = {"n_cycles": int(len(df))}
    for name, cols in PARAM_COLUMNS.items():
        means = [float(df[c].mean()) for c in cols]
        sds = [float(df[c].std()) for c in cols]
        out[name] = {"L": means[0], "R": means[1],
                     "sd_L": sds[0], "sd_R": sds[1]}
    return out


def _read_markers(path):
    return pd.read_csv(path)


@lru_cache(maxsize=128)
def read_marker_columns(path, side):
    """Cached (MH_x, MH_z, GT_x, GT_z) arrays of one trial and side."""
    cols = [f"MH_{side}_x", f"MH_{side}_z", f"GT_{side}_x", f"GT_{side}_z"]
    df = pd.read_csv(path, usecols=cols)
    return tuple(df[c].to_numpy(dtype=float) for c in cols)


def segment_elevation_angles(df, side="L"):
    """Sagittal elevation angles (rad) of pelvis, thigh, shank and foot."""
    def seg(a, b):
        dx = df[f"{b}_{side}_x"].to_numpy(dtype=float) - df[f"{a}_{side}_x"].to_numpy(dtype=float)
        dz = df[f"{b}_{side}_z"].to_numpy(dtype=float) - df[f"{a}_{side}_z"].to_numpy(dtype=float)
        return np.unwrap(np.arctan2(dz, dx))

    return {
        "pelvis": seg("IC", "GT"),
        "thigh": seg("GT", "KN"),
        "shank": seg("KN", "EA"),
        "foot": seg("EA", "MH"),
    }


def joint_angles(df, side="L"):
    """Joint angles (rad): thigh relative to pelvis, shank relative to thigh,
    foot relative to shank.  Positive direction is not normalised."""
    elev = segment_elevation_angles(df, side)
    return {
        "hip": elev["thigh"] - elev["pelvis"],
        "knee": elev["shank"] - elev["thigh"],
        "ankle": elev["foot"] - elev["shank"],
    }


def representative_rig_angles(side="L", speed="x1p50", max_trials=None):
    """Joint angles in the rig's hinge convention (loader mapping, unclipped).

    These are the angles the corresponding rigid chain would have as MuJoCo
    hinge angles, so they are directly comparable to the model's ``qpos``.
    """
    from loader.mocap import markers_to_angles

    out = {"hip": [], "knee": [], "ankle": []}
    for path in tied_trial_paths(speed=speed, max_trials=max_trials):
        df = pd.read_csv(path)
        angles = markers_to_angles(df, clip=False)
        for key in out:
            out[key].append(angles[f"{key}_{side}"])
    return {k: np.concatenate(v) for k, v in out.items()}


def tied_trial_paths(speed="x1p50", max_trials=None):
    """Paths of the tied-belt trials used as the rat reference."""
    pattern = os.path.join(ZENODO_DIR, "DatasetMotionCaputure", "*",
                           f"*_{speed}_*fast", f"*_{speed}_*fast_T*.csv")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no tied-belt trials matched {pattern}")
    return paths if max_trials is None else paths[:max_trials]


def representative_trial(side="L", speed="x1p50", fast_belt=None, max_trials=None):
    """Concatenated joint angles of tied-belt trials for one side.

    ``speed`` is the directory tag (``x1p50`` for the 12 m/min tied condition),
    and the trial tag ``T`` marks the tied-belt phase.  By default every tied
    trial of every rat is pooled.
    """
    paths = tied_trial_paths(speed=speed, max_trials=None)
    if fast_belt is not None:
        paths = [p for p in paths if f"_{fast_belt}fast" in os.path.basename(p)]
    if max_trials is not None:
        paths = paths[:max_trials]
    angles = {"hip": [], "knee": [], "ankle": []}
    foot_z = []
    for path in paths:
        df = _read_markers(path)
        ja = joint_angles(df, side)
        for key in angles:
            angles[key].append(ja[key])
        foot_z.append(df[f"MH_{side}_z"].to_numpy(dtype=float))
    return ({k: np.concatenate(v) for k, v in angles.items()},
            np.concatenate(foot_z))


def synergy_tables(side="LH", condition="tied"):
    """Mean temporal/spatial components and contribution rates from the
    published synergy tables (first two synergies)."""
    out = {}
    for k in (1, 2):
        tpath = os.path.join(ZENODO_DIR, "DatasetStatisticalAnalysis",
                             f"{side}TemporalSynergy{k}Table.csv")
        spath = os.path.join(ZENODO_DIR, "DatasetStatisticalAnalysis",
                             f"{side}SpatialSynergy{k}Table.csv")
        t = pd.read_csv(tpath)
        s = pd.read_csv(spath)
        t = t[t["condition"].astype(str).str.lower() == condition.lower()]
        s = s[s["condition"].astype(str).str.lower() == condition.lower()]
        tcols = [c for c in t.columns if "temporal" in c]
        scols = [c for c in s.columns if "spatial" in c]
        out[f"temporal_{k}"] = t[tcols].to_numpy(dtype=float).mean(axis=0)
        out[f"spatial_{k}"] = s[scols].to_numpy(dtype=float).mean(axis=0)
    stats = pd.read_csv(STATS_CSV)
    stats = stats[stats["condition"].astype(str).str.lower() == condition.lower()]
    out["contribution_1"] = float(stats[f"{side}_Synergy_1_contribution"].mean())
    out["contribution_2"] = float(stats[f"{side}_Synergy_2_contribution"].mean())
    out["n_cycles"] = int(len(stats))
    return out

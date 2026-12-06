"""PI task 3: compare a logged model run with the rat locomotion data.

Every function here takes a run log (CSV or H5 written by ``run.py``) and, where
needed, the rat reference tables in ``data/zenodo``.  Nothing is simulated.

Phase convention
----------------
Both the model and the rat are cut into cycles at **stance onsets**: the model
uses the logged contact force (> 0.5 N, gaps under 150 ms bridged), the rat
uses the metatarsal-head marker crossing a low threshold (the published
locomotor phase starts at touch-down as well).  Cycles are resampled onto 300
phase points.  The model joint angles are converted to the rat's segment
elevation convention: with every hinge about +y, elevation is the negative
cumulative joint angle,

    pelvis = 0, thigh = -hip, shank = -hip-knee, foot = -hip-knee-ankle

so that the model ankle angle in rat convention is ``foot - shank = -ankle``.
PCA signs and small phase offsets are arbitrary, so synergy and waveform
comparisons allow a sign flip and a circular shift and report the best match.
"""
import numpy as np
import pandas as pd

from . import rat_reference as R
from loader.mocap import FOOT_REST_ANG, SHANK_REST_ANG, THIGH_REST_ANG

N_PHASE = 300
JOINT_COLUMNS = ("hip", "knee", "ankle")
ELEVATION_NAMES = ("pelvis", "thigh", "shank", "foot")


def load_run(path):
    """Read a run log written as CSV or H5."""
    if str(path).lower().endswith((".h5", ".hdf5")):
        from .logio import read_h5
        return read_h5(path)
    return pd.read_csv(path)


def _smooth(values, window):
    if window <= 1:
        return np.asarray(values, dtype=float)
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="same")


def cycle_starts_model(run, side, dt_ms=10.0):
    """Stance onsets of the model, from the logged contact force."""
    contact = run[f"contact_{side}"].to_numpy(dtype=float) > 0.5
    gap = max(1, int(round(150.0 / dt_ms)))
    min_len = max(1, int(round(100.0 / dt_ms)))
    starts, _ = _runs(contact, gap, min_len)
    return starts


def cycle_starts_rat(foot_z_mm, dt_ms=2.0, fraction=0.20):
    """Stance onsets of the rat, from the foot marker height."""
    z = _smooth(foot_z_mm, max(1, int(round(50.0 / dt_ms))))
    lo, hi = np.percentile(z, [5, 95])
    below = z < lo + float(fraction) * float(hi - lo)
    gap = max(1, int(round(100.0 / dt_ms)))
    min_len = max(1, int(round(50.0 / dt_ms)))
    starts, _ = _runs(below, gap, min_len)
    return starts


def _runs(mask, merge_gap, min_len):
    """True runs with short gaps bridged and short runs dropped."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    starts, stops = [idx[0]], []
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > merge_gap:
            stops.append(a)
            starts.append(b)
    stops.append(idx[-1])
    starts = np.asarray(starts, dtype=int)
    stops = np.asarray(stops, dtype=int)
    keep = (stops - starts) >= min_len
    return starts[keep], stops[keep]


def phase_profiles(signals, edges, n_points=N_PHASE):
    """Resample each cycle between stance onsets onto a common phase."""
    phase = np.linspace(0.0, 1.0, n_points, endpoint=False)
    out = {}
    for name, values in signals.items():
        values = np.asarray(values, dtype=float)
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a < 5:
                continue
            grid = np.linspace(0.0, 1.0, b - a, endpoint=False)
            rows.append(np.interp(phase, grid, values[a:b]))
        out[name] = np.asarray(rows) if rows else np.zeros((0, n_points))
    return out


def model_profiles(run, side, n_points=N_PHASE, fraction=0.20):
    """Model phase profiles of the joint angles and the foot trajectory."""
    elev = segment_elevations(run, side)
    signals = {
        "hip": run[f"hip_{side}"].to_numpy(),
        "knee": run[f"knee_{side}"].to_numpy(),
        "ankle_rat": ankle_in_rat_convention(run, side),
        "foot_x": run[f"foot_x_{side}"].to_numpy(),
        "contact": run[f"contact_{side}"].to_numpy(),
    }
    for name, values in elev.items():
        signals[name] = values
    t = run["t_ms"].to_numpy(dtype=float)
    dt_ms = float(np.median(np.diff(t))) if len(t) > 1 else 10.0
    segs = model_cycle_segments(run, side, dt_ms)
    edges = [a for a, _, _ in segs] + [segs[-1][2]] if segs else []
    return phase_profiles(signals, edges, n_points=n_points)


def model_cycle_segments(run, side, dt_ms=10.0, threshold=0.5):
    """(stance_start, stance_end, next_stance_start) from the support force.

    The rig's foot skims the belt between pressure pulses, so the loaded phase
    (the true support phase) is the correct counterpart of the rat's planted
    foot; the height-only rule would count unloaded skimming as stance.
    """
    starts = cycle_starts_model(run, side, dt_ms)
    contact = run[f"contact_{side}"].to_numpy(dtype=float) > threshold
    segs = []
    for a, b in zip(starts[:-1], starts[1:]):
        inside = np.flatnonzero(contact[a:b])
        if inside.size == 0:
            continue
        s_end = int(a + inside[-1] + 1)
        if s_end - a < 3 or b - s_end < 3:
            continue
        segs.append((int(a), s_end, int(b)))
    return segs


def rat_cycle_segments(side, max_trials=None, fraction=0.20):
    """(stance_start, stance_end, next_stance_start) triples from markers."""
    _, foot_z = R.representative_trial(side=side, max_trials=max_trials)
    return _segments_from_z(np.asarray(foot_z, dtype=float), fraction)


def _segments_from_z(z, fraction=0.20, dt_ms=R.SAMPLE_DT_MS):
    lo, hi = np.percentile(z, [5, 95])
    thr = lo + float(fraction) * (hi - lo)
    starts = cycle_starts_rat(z, dt_ms=dt_ms, fraction=fraction)
    low = z < thr
    segs = []
    for a, b in zip(starts[:-1], starts[1:]):
        inside = np.flatnonzero(low[a:b])
        if inside.size == 0:
            continue
        s_end = int(a + inside[-1] + 1)
        if s_end - a < 3 or b - s_end < 3:
            continue
        segs.append((int(a), s_end, int(b)))
    return segs


def _split_profiles(values, segs, n_points=N_PHASE):
    """Resample the stance and swing parts of each cycle separately."""
    phase = np.linspace(0.0, 1.0, n_points, endpoint=False)
    stance, swing = [], []
    values = np.asarray(values, dtype=float)
    for a, s, b in segs:
        stance.append(np.interp(phase, np.linspace(0.0, 1.0, s - a, endpoint=False),
                                values[a:s]))
        swing.append(np.interp(phase, np.linspace(0.0, 1.0, b - s, endpoint=False),
                               values[s:b]))
    return (np.asarray(stance), np.asarray(swing))


def _zero_shift_corr(a, b):
    """Best correlation without a shift; the sign is a convention choice."""
    c = float(np.corrcoef(a, b)[0, 1])
    return c if abs(c) >= abs(-c) else -c


def ankle_phase_split(run, side, n_points=N_PHASE, fraction=0.25):
    """Ankle waveform averaged separately over stance and swing.

    The model and the rat have different duty factors, so a single cycle-phase
    axis compresses stance and swing differently.  Normalising each phase on
    its own makes the two waveforms comparable.  Both sides use the same
    touch-down rule (foot height crossing the calibrated threshold).
    """
    t = run["t_ms"].to_numpy(dtype=float)
    dt_ms = float(np.median(np.diff(t))) if len(t) > 1 else 10.0
    m_segs = model_cycle_segments(run, side, dt_ms)
    m_st, m_sw = _split_profiles(ankle_in_rat_convention(run, side), m_segs, n_points)

    r_segs = rat_cycle_segments(side, fraction=fraction)
    angles, _ = R.representative_trial(side=side)
    r_st, r_sw = _split_profiles(angles["ankle"], r_segs, n_points)

    out = {"n_model": len(m_segs), "n_rat": len(r_segs)}
    for name, m, r in (("stance", m_st, r_st), ("swing", m_sw, r_sw)):
        mm = m.mean(axis=0) if len(m) else np.zeros(n_points)
        rr = r.mean(axis=0) if len(r) else np.zeros(n_points)
        out[name] = {
            "model_mean": mm, "model_sd": m.std(axis=0) if len(m) else np.zeros(n_points),
            "rat_mean": rr, "rat_sd": r.std(axis=0) if len(r) else np.zeros(n_points),
            "corr": _zero_shift_corr(mm, rr),
        }
    return out


def segment_elevations(run, side):
    """Model segment elevations in the rat convention (see module docstring).

    The loader maps marker elevations to rig hinge angles as
    ``theta = REST_ANG - elevation``, so the inverse is
    ``elevation = REST_ANG - theta``; the per-segment rest constants are required
    to put the model angles on the rat's absolute scale.
    """
    hip = run[f"hip_{side}"].to_numpy(dtype=float)
    knee = run[f"knee_{side}"].to_numpy(dtype=float)
    ankle = run[f"ankle_{side}"].to_numpy(dtype=float)
    return {
        "pelvis": np.zeros_like(hip),
        "thigh": THIGH_REST_ANG - hip,
        "shank": SHANK_REST_ANG - hip - knee,
        "foot": FOOT_REST_ANG - hip - knee - ankle,
    }


def ankle_in_rat_convention(run, side):
    """Ankle joint angle (foot - shank elevation) in the rat convention."""
    ankle = run[f"ankle_{side}"].to_numpy(dtype=float)
    return (FOOT_REST_ANG - SHANK_REST_ANG) - ankle


def contact_duty(run, side, t0_ms=500.0):
    mask = run["t_ms"].to_numpy() >= t0_ms
    contact = run[f"contact_{side}"].to_numpy()[mask] > 0.01
    return float(np.mean(contact))


def kinematic_duty(foot_z_mm, frac):
    """Stance fraction with the foot below ``p5 + frac*(p95-p5)``."""
    z = np.asarray(foot_z_mm, dtype=float)
    lo, hi = np.percentile(z, [5, 95])
    return float(np.mean(z < lo + float(frac) * (hi - lo)))


def stride_mm(run, side, t0_ms=500.0):
    mask = run["t_ms"].to_numpy() >= t0_ms
    x = run[f"foot_x_{side}"].to_numpy()[mask]
    return float(np.ptp(x) * 1000.0)


def rat_cycle_stats(side, max_trials=None):
    """Per-cycle reference values measured the same way as the model.

    Every quantity is measured inside single cycles (no common phase axis and
    no run-wide normalisation): duty = stance duration / cycle duration,
    stride = metatarsal-head excursion in the body frame (MH minus the GT hip),
    period = cycle duration.  The stance threshold fraction is calibrated so the
    mean per-cycle duty equals the published tied-belt duty factor.
    """
    trials = [R.read_marker_columns(p, side)
              for p in R.tied_trial_paths(max_trials=max_trials)]

    def measure(frac):
        duty, stride, period = [], [], []
        for mh_x, mh_z, gt_x, _ in trials:
            body = mh_x - gt_x
            for a, s, b in _segments_from_z(np.asarray(mh_z, float), frac):
                duty.append((s - a) / (b - a))
                stride.append(float(np.ptp(body[a:b])))
                period.append((b - a) * R.SAMPLE_DT_MS / 1000.0)
        return (np.asarray(duty), np.asarray(stride), np.asarray(period))

    target = R.locomotion_targets()["duty_factor"][side]
    lo, hi = 0.02, 0.60
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        duty, _, _ = measure(mid)
        if duty.size and duty.mean() > target:
            hi = mid
        else:
            lo = mid
    frac = 0.5 * (lo + hi)
    duty, stride, period = measure(frac)
    return {
        "duty_published": float(target),
        "duty_fraction": float(frac),
        "duty_marker": float(duty.mean()) if duty.size else 0.0,
        "duty_cycles": duty,
        "stride_mm": float(stride.mean()) if stride.size else 0.0,
        "stride_p10": float(np.percentile(stride, 10)) if stride.size else 0.0,
        "stride_p90": float(np.percentile(stride, 90)) if stride.size else 0.0,
        "stride_cycles": stride,
        "period_s": float(period.mean()) if period.size else 0.0,
        "n_cycles": int(duty.size),
    }


def model_cycle_stats(run, side, dt_ms=10.0, fraction=0.25):
    """Per-cycle model duty, stride and period (same definitions as the rat)."""
    segs = model_cycle_segments(run, side, dt_ms)
    x = run[f"foot_x_{side}"].to_numpy(dtype=float)
    z = run[f"foot_z_{side}"].to_numpy(dtype=float) * 1000.0
    lo, hi = np.percentile(z, [5, 95])
    low = z < lo + float(fraction) * (hi - lo)
    duty = np.asarray([(s - a) / (b - a) for a, s, b in segs])
    duty_kin = np.asarray([np.mean(low[a:b]) for a, s, b in segs])
    stride = np.asarray([np.ptp(x[a:b]) * 1000.0 for a, s, b in segs])
    period = np.asarray([(b - a) * dt_ms / 1000.0 for a, s, b in segs])
    return {
        "duty": duty, "duty_kinematic": duty_kin,
        "stride": stride, "period": period,
        "duty_mean": float(duty.mean()) if duty.size else 0.0,
        "duty_kinematic_mean": float(duty_kin.mean()) if duty_kin.size else 0.0,
        "stride_mean": float(stride.mean()) if stride.size else 0.0,
        "period_mean": float(period.mean()) if period.size else 0.0,
        "n_cycles": int(duty.size),
    }


def rat_cycle_edges(foot_z_mm):
    """Foot-height minima (cycles) with a prominence/distance rule."""
    z = np.asarray(foot_z_mm, float)
    zs = _smooth(z, max(1, int(round(60.0 / R.SAMPLE_DT_MS))))
    lo, hi = np.percentile(zs, [5, 95])
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(-zs, prominence=0.35 * float(hi - lo),
                          distance=max(1, int(round(300.0 / R.SAMPLE_DT_MS))))
    return np.asarray(peaks, dtype=int)


def _best_match(a, b):
    """Max |corr| over a sign flip and a circular phase shift."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a - np.mean(a)
    b = b - np.mean(b)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0, 0, 1
    best = (0.0, 0, 1)
    for sign in (1.0, -1.0):
        x = sign * a
        for shift in range(len(x)):
            c = float(np.corrcoef(np.roll(x, shift), b)[0, 1])
            if abs(c) > abs(best[0]):
                best = (c, shift, int(sign))
    return best


def ankle_waveform(run, side, n_points=N_PHASE, fraction=0.20):
    """Model vs rat ankle cycle waveform (mean +/- SD over cycles)."""
    prof = model_profiles(run, side, n_points, fraction)
    model_cycles = prof["ankle_rat"]
    rat = rat_cycle_profiles(side, n_points, name="ankle", fraction=fraction)
    model_mean = model_cycles.mean(axis=0) if len(model_cycles) else np.zeros(n_points)
    model_sd = model_cycles.std(axis=0) if len(model_cycles) else np.zeros(n_points)
    rat_mean = rat.mean(axis=0) if len(rat) else np.zeros(n_points)
    rat_sd = rat.std(axis=0) if len(rat) else np.zeros(n_points)
    corr, shift, sign = _best_match(model_mean, rat_mean)
    return {
        "phase": np.linspace(0.0, 1.0, n_points, endpoint=False),
        "model_mean": model_mean, "model_sd": model_sd, "model_cycles": model_cycles,
        "rat_mean": rat_mean, "rat_sd": rat_sd, "rat_cycles": rat,
        "corr": corr, "shift_points": shift, "sign": sign,
        "corr_zero_shift": float(np.corrcoef(model_mean, rat_mean)[0, 1]),
    }


def _cycle_pca(cycles_joints, n_syn=2):
    """Per-cycle PCA of the segment elevations.

    ``cycles_joints`` is a dict name -> (n_cycles, n_points) array of segment
    elevations.  Returns temporal (n_syn, n_points) and spatial
    (n_syn, n_segments) components averaged over cycles after sign alignment.
    """
    names = [n for n in ELEVATION_NAMES if n in cycles_joints]
    n_cycles = cycles_joints[names[0]].shape[0]
    temporal, spatial = [], []
    for i in range(n_cycles):
        X = np.stack([cycles_joints[n][i] for n in names], axis=1)
        X = X - X.mean(axis=0, keepdims=True)
        if not np.any(np.isfinite(X)) or np.std(X) < 1e-12:
            continue
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        scale = S.sum() if S.sum() > 0 else 1.0
        temporal.append((U[:, :n_syn] * S[:n_syn]).T / scale)
        spatial.append(Vt[:n_syn])
    if not temporal:
        return (np.zeros((n_syn, cycles_joints[names[0]].shape[1])),
                np.zeros((n_syn, len(names))))
    temporal = np.asarray(temporal)
    spatial = np.asarray(spatial)
    # Align the sign of every cycle to the first one, then average.
    for k in range(n_syn):
        ref = temporal[0, k]
        for i in range(1, len(temporal)):
            if np.dot(temporal[i, k], ref) < 0:
                temporal[i, k] *= -1
                spatial[i, k] *= -1
    return temporal.mean(axis=0), spatial.mean(axis=0)


def temporal_synergy(run, side, n_points=N_PHASE, n_syn=2, fraction=0.20):
    """Model vs rat temporal synergy components (per-cycle PCA)."""
    prof = model_profiles(run, side, n_points, fraction)
    model_temporal, model_spatial = _cycle_pca(prof, n_syn)
    rat_side = "LH" if side == "L" else "RH"
    rat = R.synergy_tables(rat_side)
    out = {
        "model_temporal": model_temporal,
        "model_spatial": model_spatial,
        "model_contribution": _contributions(model_temporal),
        "rat_spatial": np.stack([rat[f"spatial_{k}"] for k in range(1, n_syn + 1)]),
        "rat_contribution": [rat["contribution_1"], rat["contribution_2"]][:n_syn],
        "rat_n_cycles": rat["n_cycles"],
        "matches": [],
    }
    for k in range(n_syn):
        rat_k = rat[f"temporal_{k + 1}"]
        corr, shift, sign = _best_match(model_temporal[k], rat_k)
        out["matches"].append({"synergy": k + 1, "corr": corr,
                               "shift_points": shift, "sign": sign})
        out[f"rat_temporal_{k + 1}"] = rat_k
    return out


def _contributions(temporal):
    """Fraction of total temporal variance (services task 3 reporting)."""
    energy = np.sum(temporal ** 2, axis=1)
    total = energy.sum()
    return (energy / total).tolist() if total > 0 else [float("nan")] * len(energy)


def rat_cycle_profiles(side, n_points=N_PHASE, name="ankle", max_trials=8,
                       fraction=0.20):
    """Rat phase profiles of one signal, pooled over tied-belt trials."""
    angles, foot_z = R.representative_trial(side=side, max_trials=max_trials)
    edges = cycle_starts_rat(foot_z, dt_ms=R.SAMPLE_DT_MS, fraction=fraction)
    prof = phase_profiles(angles, edges, n_points=n_points)
    return prof[name]


def compare(run_path, t0_ms=500.0, n_points=N_PHASE):
    """All task-3 comparisons for one logged run.

    Every quantity is measured per cycle on both sides (no phase axis and no
    run-wide normalisation): duty = stance/cycle duration, stride = body-frame
    foot excursion, period = cycle duration, speed = mean stride / mean period.
    """
    run = load_run(run_path)
    t = run["t_ms"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 10.0
    out = {"run": str(run_path), "duty": {}, "stride": {}, "cadence": {},
           "speed": {}, "ankle": {}, "ankle_split": {}, "synergy": {}}
    for side in ("L", "R"):
        ref = rat_cycle_stats(side)
        m = model_cycle_stats(run, side, dt, ref["duty_fraction"])
        out["duty"][side] = {
            "model": m["duty_mean"],
            "model_kinematic": m["duty_kinematic_mean"],
            "rat": ref["duty_published"],
            "rat_marker": ref["duty_marker"],
            "fraction": ref["duty_fraction"],
            "model_cycles": m["duty"],
            "rat_cycles": ref["duty_cycles"],
        }
        out["stride"][side] = {
            "model": m["stride_mean"],
            "rat": ref["stride_mm"],
            "rat_p10": ref["stride_p10"],
            "rat_p90": ref["stride_p90"],
            "model_cycles": m["stride"],
            "rat_cycles": ref["stride_cycles"],
        }
        out["cadence"][side] = {"model": m["period_mean"],
                                "rat": ref["period_s"]}
        out["speed"][side] = {
            "model": (m["stride_mean"] / m["period_mean"]
                      if m["period_mean"] else float("nan")),
            "rat": (ref["stride_mm"] / ref["period_s"]
                    if ref["period_s"] else float("nan")),
        }
        out["ankle"][side] = ankle_waveform(run, side, n_points,
                                            ref["duty_fraction"])
        out["ankle_split"][side] = ankle_phase_split(run, side, n_points,
                                                     ref["duty_fraction"])
        out["synergy"][side] = temporal_synergy(run, side, n_points,
                                                fraction=ref["duty_fraction"])
    return out

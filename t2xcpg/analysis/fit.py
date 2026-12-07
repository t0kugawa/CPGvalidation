import numpy as np
import pandas as pd
from t2xcpg.analysis import reference as R
from t2xcpg.analysis.mocap import FOOT_REST_ANG, SHANK_REST_ANG, THIGH_REST_ANG

N_PHASE = 300
JOINT_COLUMNS = ("hip", "knee", "ankle")
ELEVATION_NAMES = ("pelvis", "thigh", "shank", "foot")


def load_run(path):
    if str(path).lower().endswith((".h5", ".hdf5")):
        from t2xcpg.analysis.logs import read_h5

        return read_h5(path)
    return pd.read_csv(path)


def _smooth(values, window):
    if window <= 1:
        return np.asarray(values, dtype=float)
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="same")


def cycle_starts_model(run, side, dt_ms=10.0):
    contact = run[f"contact_{side}"].to_numpy(dtype=float) > 0.5
    gap = max(1, int(round(150.0 / dt_ms)))
    min_len = max(1, int(round(100.0 / dt_ms)))
    starts, _ = _runs(contact, gap, min_len)
    return starts


def cycle_starts_rat(foot_z_mm, dt_ms=2.0, fraction=0.2):
    z = _smooth(foot_z_mm, max(1, int(round(50.0 / dt_ms))))
    lo, hi = np.percentile(z, [5, 95])
    below = z < lo + float(fraction) * float(hi - lo)
    gap = max(1, int(round(100.0 / dt_ms)))
    min_len = max(1, int(round(50.0 / dt_ms)))
    starts, _ = _runs(below, gap, min_len)
    return starts


def _runs(mask, merge_gap, min_len):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return (np.array([], dtype=int), np.array([], dtype=int))
    starts, stops = ([idx[0]], [])
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > merge_gap:
            stops.append(a)
            starts.append(b)
    stops.append(idx[-1])
    starts = np.asarray(starts, dtype=int)
    stops = np.asarray(stops, dtype=int)
    keep = stops - starts >= min_len
    return (starts[keep], stops[keep])


def phase_profiles(signals, edges, n_points=N_PHASE):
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


def model_profiles(run, side, n_points=N_PHASE, fraction=0.2):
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


def rat_cycle_segments(side, max_trials=None, fraction=0.2):
    _, foot_z = R.representative_trial(side=side, max_trials=max_trials)
    return _segments_from_z(np.asarray(foot_z, dtype=float), fraction)


def _segments_from_z(z, fraction=0.2, dt_ms=R.SAMPLE_DT_MS):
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
    phase = np.linspace(0.0, 1.0, n_points, endpoint=False)
    stance, swing = ([], [])
    values = np.asarray(values, dtype=float)
    for a, s, b in segs:
        stance.append(np.interp(phase, np.linspace(0.0, 1.0, s - a, endpoint=False), values[a:s]))
        swing.append(np.interp(phase, np.linspace(0.0, 1.0, b - s, endpoint=False), values[s:b]))
    return (np.asarray(stance), np.asarray(swing))


def _zero_shift_corr(a, b):
    c = float(np.corrcoef(a, b)[0, 1])
    return c if abs(c) >= abs(-c) else -c


def ankle_phase_split(run, side, n_points=N_PHASE, fraction=0.25):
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
            "model_mean": mm,
            "model_sd": m.std(axis=0) if len(m) else np.zeros(n_points),
            "rat_mean": rr,
            "rat_sd": r.std(axis=0) if len(r) else np.zeros(n_points),
            "corr": _zero_shift_corr(mm, rr),
        }
    return out


def segment_elevations(run, side):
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
    ankle = run[f"ankle_{side}"].to_numpy(dtype=float)
    return FOOT_REST_ANG - SHANK_REST_ANG - ankle


def contact_duty(run, side, t0_ms=500.0):
    mask = run["t_ms"].to_numpy() >= t0_ms
    contact = run[f"contact_{side}"].to_numpy()[mask] > 0.01
    return float(np.mean(contact))


def kinematic_duty(foot_z_mm, frac):
    z = np.asarray(foot_z_mm, dtype=float)
    lo, hi = np.percentile(z, [5, 95])
    return float(np.mean(z < lo + float(frac) * (hi - lo)))


def stride_mm(run, side, t0_ms=500.0):
    mask = run["t_ms"].to_numpy() >= t0_ms
    x = run[f"foot_x_{side}"].to_numpy()[mask]
    return float(np.ptp(x) * 1000.0)


def rat_cycle_stats(side, max_trials=None):
    trials = [R.read_marker_columns(p, side) for p in R.tied_trial_paths(max_trials=max_trials)]

    def measure(frac):
        duty, stride, period = ([], [], [])
        for mh_x, mh_z, gt_x, _ in trials:
            body = mh_x - gt_x
            for a, s, b in _segments_from_z(np.asarray(mh_z, float), frac):
                duty.append((s - a) / (b - a))
                stride.append(float(np.ptp(body[a:b])))
                period.append((b - a) * R.SAMPLE_DT_MS / 1000.0)
        return (np.asarray(duty), np.asarray(stride), np.asarray(period))

    target = R.locomotion_targets()["duty_factor"][side]
    lo, hi = (0.02, 0.6)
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
        "duty": duty,
        "duty_kinematic": duty_kin,
        "stride": stride,
        "period": period,
        "duty_mean": float(duty.mean()) if duty.size else 0.0,
        "duty_kinematic_mean": float(duty_kin.mean()) if duty_kin.size else 0.0,
        "stride_mean": float(stride.mean()) if stride.size else 0.0,
        "period_mean": float(period.mean()) if period.size else 0.0,
        "n_cycles": int(duty.size),
    }


def rat_cycle_edges(foot_z_mm):
    z = np.asarray(foot_z_mm, float)
    zs = _smooth(z, max(1, int(round(60.0 / R.SAMPLE_DT_MS))))
    lo, hi = np.percentile(zs, [5, 95])
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(
        -zs, prominence=0.35 * float(hi - lo), distance=max(1, int(round(300.0 / R.SAMPLE_DT_MS)))
    )
    return np.asarray(peaks, dtype=int)


def _best_match(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a - np.mean(a)
    b = b - np.mean(b)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return (0.0, 0, 1)
    best = (0.0, 0, 1)
    for sign in (1.0, -1.0):
        x = sign * a
        for shift in range(len(x)):
            c = float(np.corrcoef(np.roll(x, shift), b)[0, 1])
            if abs(c) > abs(best[0]):
                best = (c, shift, int(sign))
    return best


def ankle_waveform(run, side, n_points=N_PHASE, fraction=0.2):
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
        "model_mean": model_mean,
        "model_sd": model_sd,
        "model_cycles": model_cycles,
        "rat_mean": rat_mean,
        "rat_sd": rat_sd,
        "rat_cycles": rat,
        "corr": corr,
        "shift_points": shift,
        "sign": sign,
        "corr_zero_shift": float(np.corrcoef(model_mean, rat_mean)[0, 1]),
    }


def _cycle_pca(cycles_joints, n_syn=2):
    names = [n for n in ELEVATION_NAMES if n in cycles_joints]
    n_cycles = cycles_joints[names[0]].shape[0]
    temporal, spatial = ([], [])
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
        return (np.zeros((n_syn, cycles_joints[names[0]].shape[1])), np.zeros((n_syn, len(names))))
    temporal = np.asarray(temporal)
    spatial = np.asarray(spatial)
    for k in range(n_syn):
        ref = temporal[0, k]
        for i in range(1, len(temporal)):
            if np.dot(temporal[i, k], ref) < 0:
                temporal[i, k] *= -1
                spatial[i, k] *= -1
    return (temporal.mean(axis=0), spatial.mean(axis=0))


def temporal_synergy(run, side, n_points=N_PHASE, n_syn=2, fraction=0.2):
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
        out["matches"].append(
            {"synergy": k + 1, "corr": corr, "shift_points": shift, "sign": sign}
        )
        out[f"rat_temporal_{k + 1}"] = rat_k
    return out


def _contributions(temporal):
    energy = np.sum(temporal**2, axis=1)
    total = energy.sum()
    return (energy / total).tolist() if total > 0 else [float("nan")] * len(energy)


def rat_cycle_profiles(side, n_points=N_PHASE, name="ankle", max_trials=8, fraction=0.2):
    angles, foot_z = R.representative_trial(side=side, max_trials=max_trials)
    edges = cycle_starts_rat(foot_z, dt_ms=R.SAMPLE_DT_MS, fraction=fraction)
    prof = phase_profiles(angles, edges, n_points=n_points)
    return prof[name]


def _phantom_columns(run):
    out = run.copy()
    for side in ("L", "R"):
        for name in ("contact", "foot_x", "foot_z", "ankle", "hip", "knee"):
            src = f"{name}_ref_{side}"
            if src not in out.columns:
                raise KeyError(f"missing phantom column {src}")
            out[f"{name}_{side}"] = out[src]
    return out


def compare(run_path, t0_ms=500.0, t1_ms=None, n_points=N_PHASE, source="model"):
    run = load_run(run_path)
    if source == "phantom":
        run = _phantom_columns(run)
    elif source != "model":
        raise ValueError(f"unknown source {source!r}")
    if t1_ms is not None:
        if t1_ms <= t0_ms:
            raise ValueError(f"empty window {t0_ms}-{t1_ms} ms")
        run = run[(run["t_ms"] >= t0_ms) & (run["t_ms"] < t1_ms)].reset_index(drop=True)
    t = run["t_ms"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 10.0
    out = {
        "run": str(run_path),
        "duty": {},
        "stride": {},
        "cadence": {},
        "speed": {},
        "ankle": {},
        "ankle_split": {},
        "synergy": {},
    }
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
        out["cadence"][side] = {"model": m["period_mean"], "rat": ref["period_s"]}
        out["speed"][side] = {
            "model": m["stride_mean"] / m["period_mean"] if m["period_mean"] else float("nan"),
            "rat": ref["stride_mm"] / ref["period_s"] if ref["period_s"] else float("nan"),
        }
        out["ankle"][side] = ankle_waveform(run, side, n_points, ref["duty_fraction"])
        out["ankle_split"][side] = ankle_phase_split(run, side, n_points, ref["duty_fraction"])
        out["synergy"][side] = temporal_synergy(run, side, n_points, fraction=ref["duty_fraction"])
    return out

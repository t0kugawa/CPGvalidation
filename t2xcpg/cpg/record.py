import csv
import nest
import numpy as np
from t2xcpg.params import *


def record(nodes):
    srs = {}
    for s in SIDES:
        for name, n in (
            ("rg_e", 100),
            ("rg_f", 100),
            ("in_e", 50),
            ("in_f", 50),
            ("m_e", 100),
            ("m_f", 100),
            ("v2a", N_V),
            ("v0v", N_V),
            ("v0d", N_V),
            ("in1", N_V),
            ("r_e", N_R),
            ("r_f", N_R),
            ("ia_in_e", N_IA_IN),
            ("ia_in_f", N_IA_IN),
            ("ib_in_e", N_IB_IN),
            ("ib_in_f", N_IB_IN),
        ):
            sr = nest.Create("spike_recorder")
            nest.Connect(nodes[f"{name}_{s}"], sr)
            srs[f"{name}_{s}"] = (sr, n)
    return srs


def rates_from_spikes(srs, t0_ms, t1_ms):
    out = {}
    span = (t1_ms - t0_ms) / 1000.0
    for name, (sr, n) in srs.items():
        ts = np.asarray(sr.get("events")["times"])
        counts = np.count_nonzero((ts >= t0_ms) & (ts < t1_ms))
        out[name] = counts / (n * span)
    return out


def decode(rate, prev, alpha):
    return prev + alpha * (rate - prev)


def smooth(x, k=20):
    return np.convolve(x, np.ones(k) / k, mode="same")


def ac_period(x, bin_ms=DT):
    x = np.asarray(x, float) - np.mean(x)
    if np.std(x) < 1e-09:
        return (float("nan"), 0.0)
    ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
    ac /= ac[0]
    neg = np.where(ac < 0)[0]
    if neg.size == 0:
        return (float("nan"), 0.0)
    peaks = [i for i in range(neg[0] + 1, len(ac) - 1) if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1]]
    if not peaks:
        return (float("nan"), 0.0)
    strong = [p for p in peaks if ac[p] >= 0.3]
    p = strong[0] if strong else peaks[0]
    return (p * bin_ms / 1000.0, float(ac[p]))


def count_cycles(x):
    x = np.asarray(x, float)
    lo = float(np.percentile(x, 10))
    hi = float(np.percentile(x, 90))
    mid = 0.5 * (lo + hi)
    above = x > mid
    return int(np.sum(~above[:-1] & above[1:]))


def _set_bs_rate(nodes, side, kind, rate):
    nest.SetStatus(nodes[f"bs_{kind}_{side}"], {"rate": float(rate)})


def _apply_injury(nodes, side, fraction, stdp_bs, relay_bs=False):
    sides = SIDES if side == "both" else (side,)
    for s in sides:
        for kind in ("e", "f"):
            target = nodes[f"rg_{kind}_{s}"]
            if stdp_bs or relay_bs:
                source = nodes[f"bs_{kind}_relay_{s}"]
            else:
                source = nodes[f"bs_{kind}_{s}"]
            conns = nest.GetConnections(source=source, target=target)
            if len(conns) == 0:
                continue
            weights = np.asarray(conns.get("weight", output="array"), dtype=float)
            conns.set({"weight": weights * float(fraction)})


def _snapshot_weights(nodes, stdp_bs):
    rows = []
    for side in SIDES:
        for kind in ("e", "f"):
            if stdp_bs:
                source = nodes[f"bs_{kind}_relay_{side}"]
            else:
                source = nodes[f"bs_{kind}_{side}"]
            conns = nest.GetConnections(source=source, target=nodes[f"rg_{kind}_{side}"])
            w = np.asarray(conns.get("weight", output="array"), dtype=float)
            if w.size == 0:
                continue
            rows.append(
                dict(
                    projection=f"bs_{kind}_{side}",
                    n=int(w.size),
                    mean_weight=float(np.mean(w)),
                    total_weight=float(np.sum(w)),
                    median_weight=float(np.median(w)),
                    min_weight=float(np.min(w)),
                    max_weight=float(np.max(w)),
                )
            )
    return rows


def _write_weights(path, nodes, bin_ms=100.0):
    if "_wrec" not in nodes:
        return
    rows = []
    for name, wr in nodes["_wrec"].items():
        ev = wr.get("events")
        times = np.asarray(ev.get("times", []), dtype=float)
        weights = np.asarray(ev.get("weights", []), dtype=float)
        if times.size == 0:
            rows.append(dict(time_ms=0.0, projection=name, mean_weight=float("nan"), n=0))
            continue
        edges = np.arange(0.0, times.max() + bin_ms, bin_ms)
        idx = np.digitize(times, edges) - 1
        for b in range(len(edges) - 1):
            mask = idx == b
            if not np.any(mask):
                continue
            rows.append(
                dict(
                    time_ms=float(edges[b]),
                    projection=name,
                    mean_weight=float(np.mean(weights[mask])),
                    n=int(np.sum(mask)),
                )
            )
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["time_ms", "projection", "mean_weight", "n"])
        w.writeheader()
        w.writerows(rows)


def summarize(bins):

    def arr(key):
        return np.array([b[key] for b in bins], dtype=float)

    t = arr("t_ms")
    mask = t >= T0
    out = dict(n=len(bins))
    for s in SIDES:
        e, f = (arr(f"drive_E_{s}")[mask], arr(f"drive_F_{s}")[mask])
        ank = arr(f"ankle_{s}")[mask]
        cut = arr(f"cut_{s}")[mask]
        contact = arr(f"contact_{s}")[mask] > 0.01
        out[f"corr_{s}"] = (
            float(np.corrcoef(e, f)[0, 1]) if np.std(e) > 0 and np.std(f) > 0 else 0.0
        )
        out[f"cycles_{s}"] = count_cycles(smooth(ank))
        out[f"ankle_range_{s}"] = float(np.ptp(ank))
        out[f"contact_duty_{s}"] = float(np.mean(contact))
        out[f"cut_mean_{s}"] = float(np.mean(cut))
        out[f"sat_{s}"] = float(np.mean((e > 0.99) | (f > 0.99)))
        out[f"silent_{s}"] = float(
            np.mean((arr(f"m_e_{s}")[mask] < 0.5) & (arr(f"m_f_{s}")[mask] < 0.5))
        )
        out[f"stride_{s}"] = float(np.ptp(arr(f"foot_x_{s}")[mask]))
    eL, eR = (arr("drive_E_L")[mask], arr("drive_E_R")[mask])
    out["corr_LR"] = float(np.corrcoef(eL, eR)[0, 1]) if np.std(eL) > 0 and np.std(eR) > 0 else 0.0
    ankL, ankR = (arr("ankle_L")[mask], arr("ankle_R")[mask])
    out["corr_ankle_LR"] = (
        float(np.corrcoef(ankL, ankR)[0, 1]) if np.std(ankL) > 0 and np.std(ankR) > 0 else 0.0
    )
    period, ac = ac_period(ankL)
    out["period_L_s"] = period
    out["ac_L"] = ac
    return out

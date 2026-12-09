import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from t2xcpg.analysis import fit as F
from t2xcpg.analysis import reference as R
from t2xcpg.params import BS_W, N_BS, N_RG

SIDES = ("L", "R")
COLORS = {"L": "C0", "R": "C3"}


def _savefig(fig, path, dpi):
    import time
    import os

    for attempt in range(6):
        try:
            fig.savefig(path, dpi=dpi)
            break
        except OSError:
            if attempt == 5:
                raise
            time.sleep(0.5)
    plt.close(fig)
    print("saved", path)


def _phase_spans(contact, threshold=0.5):
    above = np.asarray(contact, dtype=float) > threshold
    edges = np.flatnonzero(np.diff(np.r_[False, above, False].astype(int)))
    return list(zip(edges[0::2], edges[1::2]))


def _shade_phases(ax, t, contact, min_force=0.5, color="0.85", label="stance"):
    spans = _phase_spans(contact, min_force)
    for i, (a, b) in enumerate(spans):
        b = min(max(b, a + 1), len(t) - 1)
        a = min(a, b)
        ax.axvspan(t[a], t[b], color=color, alpha=0.5, label=label if i == 0 else None)


def _line(ax, t, y, label, color=None, ls="-", alpha=1.0):
    ax.plot(t, y, ls=ls, color=color, alpha=alpha, label=label)


def _rate(x, k=5):
    x = np.asarray(x, dtype=float)
    if k <= 1 or len(x) < k:
        return x
    return pd.Series(x).rolling(k, center=True, min_periods=1).mean().to_numpy()


def plot_activity(run, path, threshold=0.5):
    t = run["t_ms"].to_numpy(dtype=float) / 1000.0
    fig, axes = plt.subplots(12, 2, figsize=(13, 26), sharex=True)
    for col, s in enumerate(SIDES):
        ax = axes[:, col]
        contact = run[f"contact_{s}"].to_numpy(dtype=float)
        ax[0].set_title(f"{s} leg - joint angles")
        for name in ("hip", "knee", "ankle"):
            _line(ax[0], t, run[f"{name}_{s}"], name)
        ax[0].set_ylabel("rad")
        ax[1].set_title("Angular velocity")
        for name in ("hip", "knee", "ankle"):
            _line(ax[1], t, run[f"{name}_vel_{s}"], name)
        ax[1].set_ylabel("rad/s")
        ax[2].set_title("Muscle (tendon) length")
        _line(ax[2], t, run[f"muscle_sol_{s}"], "SOL")
        _line(ax[2], t, run[f"muscle_ta_{s}"], "TA")
        ax[2].set_ylabel("m")
        ax[3].set_title("Ground force / weight transition")
        _line(ax[3], t, contact, "force")
        ax[3].set_ylabel("N")
        ax[4].set_title("EMG")
        _line(ax[4], t, run[f"emg_E_{s}"], "SOL")
        _line(ax[4], t, run[f"emg_F_{s}"], "TA")
        ax[5].set_title("Motor neurons (electrical activity)")
        _line(ax[5], t, _rate(run[f"m_e_{s}"]), "SOL")
        _line(ax[5], t, _rate(run[f"m_f_{s}"]), "TA")
        ax[6].set_title("Rhythm generators / half-centres")
        _line(ax[6], t, _rate(run[f"rg_e_{s}"]), "RG-E")
        _line(ax[6], t, _rate(run[f"rg_f_{s}"]), "RG-F")
        _line(ax[6], t, _rate(run[f"in_e_{s}"]), "In-E", alpha=0.6)
        _line(ax[6], t, _rate(run[f"in_f_{s}"]), "In-F", alpha=0.6)
        ax[7].set_title("Brainstem (BS) drive")
        _line(ax[7], t, _rate(run[f"bs_{s}"], 15), "BS rate")
        ax[7].set_ylabel("Hz")
        ax[8].set_title("Cutaneous afferents (CUT) with stance phases")
        _line(ax[8], t, _rate(run[f"cut_{s}"], 3), "CUT")
        _shade_phases(ax[8], t, contact, min_force=threshold)
        ax[8].set_ylabel("Hz")
        ax[9].set_title("Ia / Ib afferents")
        for name in (f"ia_e_{s}", f"ia_f_{s}", f"ib_e_{s}", f"ib_f_{s}"):
            _line(ax[9], t, _rate(run[name]), name)
        ax[9].set_ylabel("Hz")
        ax[10].set_title("Commissural relay (V2a / V0v / V0d / In1)")
        for name in (f"v2a_{s}", f"v0v_{s}", f"v0d_{s}", f"in1_{s}"):
            _line(ax[10], t, _rate(run[name]), name)
        ax[10].set_ylabel("Hz")
        ax[11].set_title("Renshaw + afferent interneurons")
        for name in (
            f"r_e_{s}",
            f"r_f_{s}",
            f"ia_in_e_{s}",
            f"ia_in_f_{s}",
            f"ib_in_e_{s}",
            f"ib_in_f_{s}",
        ):
            _line(ax[11], t, _rate(run[name]), name, alpha=0.8)
        ax[11].set_ylabel("Hz")
        for a in ax:
            a.grid(alpha=0.25)
            a.legend(fontsize=7, ncol=2, loc="upper right")
        ax[-1].set_xlabel("time (s)")
    fig.suptitle("Full circuit activity - both legs", fontsize=14)
    fig.tight_layout()
    _savefig(fig, path, 120)


def plot_rat_summary(result, path, label="model", title=None, extra=()):
    sources = [(result, label)] + list(extra)
    n_bars = len(sources) + 1
    width = 0.8 / n_bars
    rat_off = -0.4 + 0.5 * width
    src_off = [rat_off + width * (i + 1) for i in range(len(sources))]
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(2)
    ax.bar(x + rat_off, [result["duty"][s]["rat"] for s in SIDES], width, label="rat")
    for off, (res, lab) in zip(src_off, sources):
        ax.bar(x + off, [res["duty"][s]["model"] for s in SIDES], width, label=lab)
    for i, s in enumerate(SIDES):
        cyc = np.asarray(result["duty"][s]["rat_cycles"], dtype=float)
        if cyc.size:
            ax.vlines(i + rat_off, np.percentile(cyc, 10), np.percentile(cyc, 90), color="k", lw=1)
    ax.set_xticks(x, list(SIDES))
    ax.set_title("Duty factor (per cycle)")
    ax.set_ylim(0, 1)
    ax = fig.add_subplot(gs[0, 1])
    ax.bar(x + rat_off, [result["stride"][s]["rat"] for s in SIDES], width, label="rat")
    for off, (res, lab) in zip(src_off, sources):
        ax.bar(x + off, [res["stride"][s]["model"] for s in SIDES], width, label=lab)
    for i, s in enumerate(SIDES):
        ax.vlines(
            i + rat_off,
            result["stride"][s]["rat_p10"],
            result["stride"][s]["rat_p90"],
            color="k",
            lw=1,
        )
    ax.set_xticks(x, list(SIDES))
    ax.set_title("Stride (body frame, mm)")
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(x + rat_off, [result["speed"][s]["rat"] for s in SIDES], width, label="rat")
    for off, (res, lab) in zip(src_off, sources):
        ax.bar(x + off, [res["speed"][s]["model"] for s in SIDES], width, label=lab)
    ax.set_xticks(x, list(SIDES))
    ax.set_title("Implied speed (mm/s)")
    phase = np.linspace(0.0, 1.0, 300, endpoint=False)
    for k, s in enumerate(SIDES):
        ax = fig.add_subplot(gs[1, k])
        a = result["ankle"][s]
        ax.plot(phase, a["rat_mean"], label="rat")
        ax.fill_between(phase, a["rat_mean"] - a["rat_sd"], a["rat_mean"] + a["rat_sd"], alpha=0.2)
        r_text = []
        for res, lab in sources:
            a = res["ankle"][s]
            ax.plot(phase, a["model_mean"], label=lab)
            ax.fill_between(
                phase, a["model_mean"] - a["model_sd"], a["model_mean"] + a["model_sd"], alpha=0.2
            )
            r_text.append(f"{lab} r={a['corr_zero_shift']:.2f}")
        ax.set_title(f"Ankle {s} ({', '.join(r_text)})")
        ax.set_xlabel("phase")
        ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    for k, s in enumerate(SIDES):
        syn = result["synergy"][s]
        for j, m in enumerate(syn["matches"], start=1):
            rat = syn[f"rat_temporal_{j}"]
            ax.plot(phase, _z(rat), color=f"C{2 * k + j - 1}", alpha=0.5, label=f"rat {s}{j}")
            for res, lab in sources:
                syn_src = res["synergy"][s]
                match = syn_src["matches"][j - 1]
                flip = match["sign"] * (1.0 if match["corr"] >= 0 else -1.0)
                model = np.roll(syn_src["model_temporal"][j - 1] * flip, match["shift_points"])
                ax.plot(
                    phase,
                    _z(model),
                    "--" if lab == sources[0][1] else ":",
                    color=f"C{2 * k + j - 1}",
                    label=f"{lab} {s}{j} (|r|={abs(match['corr']):.2f})",
                )
    ax.set_title("Temporal synergy")
    ax.set_xlabel("phase")
    ax.legend(fontsize=6, ncol=2)
    for a in fig.axes:
        a.grid(alpha=0.25)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
    fig.suptitle(title or f"{label.capitalize()} vs rat - all compared parameters", fontsize=14)
    fig.tight_layout()
    _savefig(fig, path, 140)


def plot_window_summary(result, path, label="model", title=None, extra=()):
    sources = [(result, label)] + list(extra)
    n_bars = len(sources) + 1
    width = 0.8 / n_bars
    rat_off = -0.4 + 0.5 * width
    src_off = [rat_off + width * (i + 1) for i in range(len(sources))]
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 6, height_ratios=(1.0, 1.0, 1.0))
    x = np.arange(2)
    panels = (
        (gs[0, 0:2], "duty", "Duty factor (per cycle)"),
        (gs[0, 2:4], "stride", "Stride (body frame, mm)"),
        (gs[0, 4:6], "speed", "Implied speed (mm/s)"),
    )
    for spec, key, name in panels:
        ax = fig.add_subplot(spec)
        ax.bar(x + rat_off, [result[key][s]["rat"] for s in SIDES], width, label="rat")
        for off, (res, lab) in zip(src_off, sources):
            ax.bar(x + off, [res[key][s]["model"] for s in SIDES], width, label=lab)
        if key == "duty":
            for i, s in enumerate(SIDES):
                cyc = np.asarray(result["duty"][s]["rat_cycles"], dtype=float)
                if cyc.size:
                    ax.vlines(
                        i + rat_off, np.percentile(cyc, 10), np.percentile(cyc, 90), color="k", lw=1
                    )
        if key == "stride":
            for i, s in enumerate(SIDES):
                ax.vlines(
                    i + rat_off,
                    result["stride"][s]["rat_p10"],
                    result["stride"][s]["rat_p90"],
                    color="k",
                    lw=1,
                )
        ax.set_xticks(x, list(SIDES))
        ax.set_title(name)
    phase = np.linspace(0.0, 1.0, 300, endpoint=False)
    for k, s in enumerate(SIDES):
        ax = fig.add_subplot(gs[1, 0:3] if k == 0 else gs[1, 3:6])
        a = result["ankle"][s]
        ax.plot(phase, a["rat_mean"], "k", lw=2, label="rat")
        ax.fill_between(
            phase, a["rat_mean"] - a["rat_sd"], a["rat_mean"] + a["rat_sd"], color="k", alpha=0.15
        )
        r_text = []
        for idx, (res, lab) in enumerate(sources):
            a = res["ankle"][s]
            ax.plot(phase, a["model_mean"], f"C{idx}", label=lab)
            ax.fill_between(
                phase,
                a["model_mean"] - a["model_sd"],
                a["model_mean"] + a["model_sd"],
                color=f"C{idx}",
                alpha=0.15,
            )
            r_text.append(f"{lab} r={a['corr_zero_shift']:.2f}")
        ax.set_title(f"Ankle {s} ({', '.join(r_text)})")
        ax.set_xlabel("phase")
        ax.set_ylabel("ankle angle (rad)")
        ax.legend(fontsize=8)
    for k, s in enumerate(SIDES):
        ax = fig.add_subplot(gs[2, 0:3] if k == 0 else gs[2, 3:6])
        syn = result["synergy"][s]
        for j in (1, 2):
            rat = syn[f"rat_temporal_{j}"]
            ax.plot(phase, _z(rat), color=f"C{j - 1}", lw=2, label=f"rat syn {j}")
        for idx, (res, lab) in enumerate(sources):
            syn_src = res["synergy"][s]
            for j in (1, 2):
                match = syn_src["matches"][j - 1]
                flip = match["sign"] * (1.0 if match["corr"] >= 0 else -1.0)
                curve = np.roll(syn_src["model_temporal"][j - 1] * flip, match["shift_points"])
                ax.plot(
                    phase,
                    _z(curve),
                    "--" if idx == 0 else ":",
                    color=f"C{j - 1}",
                    label=f"{lab} syn {j} (|r|={abs(match['corr']):.2f})",
                )
        ax.set_title(f"{s} side temporal synergy")
        ax.set_xlabel("phase")
        ax.legend(fontsize=7, ncol=2)
    for a in fig.axes:
        a.grid(alpha=0.25)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
    fig.suptitle(title or "Windowed comparison - all compared parameters", fontsize=14)
    fig.tight_layout()
    _savefig(fig, path, 140)


def _z(x):
    x = np.asarray(x, dtype=float)
    sd = np.std(x)
    return (x - np.mean(x)) / sd if sd > 0 else x - np.mean(x)


def plot_recovery(run_dir, path, window_ms=5000.0):
    import glob
    import os

    snaps = sorted(glob.glob(os.path.join(run_dir, "*weights_snap.csv")))
    run_csv = os.path.join(run_dir, "run.csv")
    if not snaps or not os.path.exists(run_csv):
        return
    df = pd.read_csv(snaps[0])
    piv = df.pivot_table(index="time_ms", columns="projection", values="mean_weight").sort_index()
    run = pd.read_csv(run_csv)
    t = run["t_ms"].to_numpy(float)
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, 0])
    for kind in ("e", "f"):
        for s in SIDES:
            ax.plot(
                piv.index / 1000.0,
                piv[f"bs_{kind}_{s}"],
                color=COLORS[s],
                ls="-" if kind == "e" else "--",
                label=f"BS->RG-{('E' if kind == 'e' else 'F')} {s}",
            )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean weight (pA)")
    ax.set_title("Plastic BS->RG weights")
    ax = fig.add_subplot(gs[0, 1])

    n_intact = float(N_BS * N_RG)
    count = df.pivot_table(index="time_ms", columns="projection", values="n").sort_index()
    pruned = float(count.to_numpy().min()) < 0.5 * n_intact

    def dropped(side):
        return min(float(piv[f"bs_{kind}_{side}"].min()) for kind in ("e", "f")) < 0.5 * float(BS_W)

    if pruned:
        tot = df.copy()
        if "total_weight" not in tot.columns:
            tot["total_weight"] = tot["n"] * tot["mean_weight"]
        tpow = tot.pivot_table(
            index="time_ms", columns="projection", values="total_weight"
        ).sort_index()
        for kind, label in (("e", "E"), ("f", "F")):
            drive = tpow[[f"bs_{kind}_{s}" for s in SIDES]].mean(axis=1)
            ax.plot(piv.index / 1000.0, drive / (n_intact * float(BS_W)), label=f"BS->RG-{label}")
        ax.axhline(0.9, ls=":", color="k", label="90 % of intact drive")
        ax.set_ylabel("synaptic drive / intact")
        n_now = int(round(float(count.iloc[-1].mean())))
        ax.set_title(f"Restoration of the pruned loops (n={n_now}/{int(n_intact)})")
    elif dropped("L") and dropped("R"):
        for kind, label in (("e", "E"), ("f", "F")):
            weight = piv[[f"bs_{kind}_{s}" for s in SIDES]].mean(axis=1)
            ax.plot(piv.index / 1000.0, weight / float(BS_W), label=f"BS->RG-{label} (mean L/R)")
        ax.axhline(0.9, ls=":", color="k", label="90 % of intact")
        ax.set_ylabel("restored / intact")
        ax.set_title("Restoration of all BS->RG loops")
    else:
        base = piv.iloc[0]
        for kind in ("e", "f"):
            ratio = (
                piv[f"bs_{kind}_L"]
                / piv[f"bs_{kind}_R"]
                / (base[f"bs_{kind}_L"] / base[f"bs_{kind}_R"])
            )
            ax.plot(piv.index / 1000.0, ratio, label=f"{kind} L/R")
        ax.axhline(0.9, ls=":", color="k", label="90 % of intact")
        ax.set_ylabel("injured / intact")
        ax.set_title("Restoration of the injured side")
    ax.set_xlabel("time (s)")
    ax = fig.add_subplot(gs[1, 0])
    bins = np.arange(0.0, t.max() + window_ms, window_ms)
    corr = {s: [] for s in SIDES}
    duty = {s: [] for s in SIDES}
    for a, b in zip(bins[:-1], bins[1:]):
        m = (t >= a) & (t < b)
        if not np.any(m):
            continue
        for s in SIDES:
            e = run[f"drive_E_{s}"].to_numpy()[m]
            f = run[f"drive_F_{s}"].to_numpy()[m]
            corr[s].append(
                float(np.corrcoef(e, f)[0, 1]) if np.std(e) > 0 and np.std(f) > 0 else 0.0
            )
            duty[s].append(float(np.mean(run[f"contact_{s}"].to_numpy()[m] > 0.01)))
    centres = 0.5 * (bins[:-1] + bins[1:])
    for s in SIDES:
        ax.plot(centres / 1000.0, corr[s], color=COLORS[s], label=f"corr E/F {s}")
    ax.axhline(0.0, ls=":", color="k")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("SOL/TA correlation")
    ax.set_title("Gait pattern over time")
    ax = fig.add_subplot(gs[1, 1])
    for s in SIDES:
        ax.plot(centres / 1000.0, duty[s], color=COLORS[s], label=f"duty {s}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("contact fraction")
    ax.set_title("Stance contact over time")
    for a in fig.axes:
        a.grid(alpha=0.25)
        a.legend(fontsize=8)
    fig.suptitle("Recovery after partial BS->RG injury", fontsize=14)
    fig.tight_layout()
    _savefig(fig, path, 140)


def _prune_series(run_dir, intact_w=BS_W):
    import glob
    import json
    import os

    snaps = sorted(glob.glob(os.path.join(run_dir, "*weights_snap.csv")))
    run = pd.read_csv(os.path.join(run_dir, "run.csv"))
    drive = {}
    weight = {}
    n_spared = float("nan")
    if snaps:
        df = pd.read_csv(snaps[0])
        if "total_weight" not in df.columns:
            df["total_weight"] = df["n"] * df["mean_weight"]
        tot = df.pivot_table(index="time_ms", columns="projection", values="total_weight")
        mean = df.pivot_table(index="time_ms", columns="projection", values="mean_weight")
        count = df.pivot_table(index="time_ms", columns="projection", values="n")
        intact = float(N_BS * N_RG) * float(intact_w)
        for kind in ("e", "f"):
            cols = [f"bs_{kind}_{s}" for s in SIDES]
            drive[kind] = tot[cols].mean(axis=1) / intact
            weight[kind] = mean[cols].mean(axis=1)
        n_spared = float(count.iloc[-1].mean())
    else:
        summary_path = os.path.join(run_dir, "summary.json")
        if os.path.exists(summary_path):
            with open(summary_path) as fh:
                summary = json.load(fh)
            p = float(summary.get("bs_p_effective", 1.0))
            n_spared = p * float(N_BS * N_RG)
            t = run["t_ms"].to_numpy(float)
            span = pd.Index([t[0], t[-1]])
            for kind in ("e", "f"):
                drive[kind] = pd.Series(p, index=span)
                weight[kind] = pd.Series(float(intact_w), index=span)
    return drive, weight, n_spared, run


def _rolling_corr(a, b, k):
    sa = pd.Series(np.asarray(a, dtype=float))
    sb = pd.Series(np.asarray(b, dtype=float))
    return sa.rolling(k, min_periods=k).corr(sb).to_numpy()


def plot_prune_recovery(runs, path, controls=(), intact_w=BS_W):
    """Cross-condition view: total drive, spared-synapse weight and gait, per lesion size."""
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2)
    ax_drive = fig.add_subplot(gs[0, 0])
    ax_weight = fig.add_subplot(gs[0, 1])
    ax_corr = fig.add_subplot(gs[1, 0])
    ax_duty = fig.add_subplot(gs[1, 1])
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {}
    for i, (label, run_dir) in enumerate(runs):
        color = palette[i % len(palette)]
        colors[label] = color
        drive, weight, n_spared, run = _prune_series(run_dir, intact_w)
        t = run["t_ms"].to_numpy(float) / 1000.0
        if drive:
            td = drive["e"].index.to_numpy(float) / 1000.0
            ax_drive.plot(td, drive["e"], color=color, label=f"{label} (n={int(n_spared)})")
            ax_drive.plot(td, drive["f"], color=color, ls="--")
            ax_weight.plot(td, weight["e"], color=color, label=label)
            ax_weight.plot(td, weight["f"], color=color, ls="--")
        k = max(2, int(round(3.0 / max(float(np.median(np.diff(t))), 1e-3))))
        for s in SIDES:
            corr = _rolling_corr(run[f"drive_E_{s}"], run[f"drive_F_{s}"], k)
            ax_corr.plot(t, corr, color=color, ls="-" if s == "L" else "--")
            duty = pd.Series((run[f"contact_{s}"].to_numpy(float) > 0.01).astype(float))
            ax_duty.plot(t, duty.rolling(k, min_periods=1).mean().to_numpy(), color=color,
                         ls="-" if s == "L" else "--")
    for label, run_dir in controls:
        color = colors.get(label, "0.4")
        drive, weight, n_spared, run = _prune_series(run_dir, intact_w)
        if drive:
            td = drive["e"].index.to_numpy(float) / 1000.0
            span = f"{td[-1]:.0f} s"
            ax_drive.plot(td, drive["e"], color=color, ls=":", lw=2,
                          label=f"{label}, no STDP ({span})")
            ax_drive.plot(td, drive["f"], color=color, ls=(0, (1, 2)), lw=2)
            ax_weight.plot(td, weight["e"], color=color, ls=":", lw=2)
            ax_weight.plot(td, weight["f"], color=color, ls=(0, (1, 2)), lw=2)
    ax_drive.axhline(1.0, ls=":", color="k")
    ax_drive.axhline(0.9, ls=":", color="0.5", label="90 % of intact drive")
    ax_drive.set_ylabel("total BS->RG drive / intact")
    ax_drive.set_title("Total synaptic drive (solid E, dashed F)")
    ax_weight.set_ylabel("mean weight per spared synapse (pA)")
    ax_weight.set_title("STDP growth of the surviving synapses")
    ax_corr.axhline(0.0, ls=":", color="k")
    ax_corr.set_ylabel("SOL/TA correlation")
    ax_corr.set_title("Gait pattern (solid L, dashed R)")
    ax_duty.set_ylabel("contact fraction")
    ax_duty.set_title("Stance duty (solid L, dashed R)")
    from matplotlib.lines import Line2D

    side_handles = [
        Line2D([], [], color="0.2", ls="-", label="left"),
        Line2D([], [], color="0.2", ls="--", label="right"),
    ]
    for a in (ax_corr, ax_duty):
        a.legend(handles=side_handles, fontsize=7)
    for a in (ax_drive, ax_weight):
        a.legend(fontsize=7)
    for a in fig.axes:
        a.grid(alpha=0.25)
        a.set_xlabel("time (s)")
    fig.suptitle("Structural BS->RG lesion: 10/20/30 % of synapses spared, STDP recovery", fontsize=13)
    fig.tight_layout()
    _savefig(fig, path, 140)

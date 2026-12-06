#!/usr/bin/env python3
"""Single plotting entry point: read a run log and write the report figures.

The script never re-simulates; it only reads ``run.csv``/``run.h5`` (plus the
optional ``weights.csv`` and ``weights_snap.csv``) and the rat reference tables.

Usage:
    python generate_plots.py runs/pi/stdp
"""
import argparse
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from model import rat_fit as F  # noqa: E402
from model import rat_reference as R  # noqa: E402
from model import reports  # noqa: E402

SIDES = ("L", "R")


def _save(fig, path):
    fig.tight_layout()
    # Windows/WSL can briefly hold a just-written PNG (indexer/preview); remove
    # the destination first and retry, otherwise PIL reports EINVAL on open().
    import time
    for attempt in range(6):
        try:
            if os.path.exists(path):
                os.remove(path)
            fig.savefig(path, dpi=140)
            break
        except OSError:
            if attempt == 5:
                raise
            time.sleep(0.5)
    plt.close(fig)
    print("saved", path)


def plot_diagnostics(run, path):
    t = run["t_ms"].to_numpy() / 1000.0
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for s in SIDES:
        axes[0].plot(t, run[f"drive_E_{s}"], label=f"E_{s} (SOL)")
        axes[0].plot(t, run[f"drive_F_{s}"], "--", label=f"F_{s} (TA)")
        axes[1].plot(t, run[f"ankle_{s}"], label=f"ankle {s}")
        axes[2].plot(t, run[f"contact_{s}"], label=f"contact {s}")
    axes[0].set_ylabel("MN drive")
    axes[1].set_ylabel("ankle angle (rad)")
    axes[2].set_ylabel("contact force (N)")
    axes[2].set_xlabel("time (s)")
    for ax in axes:
        ax.legend(loc="upper right", fontsize=8, ncol=4)
        ax.grid(alpha=0.3)
    fig.suptitle("CPG output and contact")
    _save(fig, path)


def plot_duty_factor(result, path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    x = np.arange(len(SIDES))
    rat = [result["duty"][s]["rat"] for s in SIDES]
    rat_marker = [result["duty"][s]["rat_marker"] for s in SIDES]
    model = [result["duty"][s]["model"] for s in SIDES]
    ax.bar(x - 0.2, rat, 0.4, label="rat (published, footprints)")
    ax.bar(x + 0.2, model, 0.4, label="model (kinematic)")
    ax.scatter(x - 0.2, rat_marker, marker="_", s=400, color="k",
               label="rat markers at the same threshold")
    ax.set_xticks(x, [f"{s} side" for s in SIDES])
    ax.set_ylabel("duty factor")
    ax.set_title("Duty factor, same kinematic definition")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def plot_duty_stride(result, path):
    """Per-cycle duty vs stride clusters: rat cycles and model cycles."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for side, color in (("L", "C0"), ("R", "C2")):
        rd = np.asarray(result["duty"][side]["rat_cycles"], dtype=float)
        rs = np.asarray(result["stride"][side]["rat_cycles"], dtype=float)
        md = np.asarray(result["duty"][side]["model_cycles"], dtype=float)
        ms = np.asarray(result["stride"][side]["model_cycles"], dtype=float)
        ax.scatter(rd, rs, s=8, alpha=0.25, color=color, label=f"rat {side} cycles")
        ax.scatter(md, ms, s=36, color=color, marker="o", edgecolor="k",
                   label=f"model {side} cycles")
        ax.scatter(result["duty"][side]["model"], result["stride"][side]["model"],
                   marker="*", s=260, color=color, edgecolor="k",
                   label=f"model {side} mean")
        ax.scatter(result["duty"][side]["rat"], result["stride"][side]["rat"],
                   marker="X", s=90, color=color, edgecolor="k",
                   label=f"rat {side} mean")
    ax.set_xlabel("duty factor (per cycle, kinematic)")
    ax.set_ylabel("stride length (mm per cycle, body frame)")
    ax.set_title("Duty factor vs stride length - per-cycle clusters")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_speed(result, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    x = np.arange(len(SIDES))
    period_model = [result["cadence"][s]["model"] for s in SIDES]
    period_rat = [result["cadence"][s]["rat"] for s in SIDES]
    axes[0].bar(x - 0.2, period_rat, 0.4, label="rat")
    axes[0].bar(x + 0.2, period_model, 0.4, label="model")
    axes[0].set_xticks(x, [f"{s}" for s in SIDES])
    axes[0].set_ylabel("cycle period (s)")
    axes[0].set_title("Cadence")
    speed_model = [result["speed"][s]["model"] for s in SIDES]
    speed_rat = [result["speed"][s]["rat"] for s in SIDES]
    axes[1].bar(x - 0.2, speed_rat, 0.4, label="rat")
    axes[1].bar(x + 0.2, speed_model, 0.4, label="model")
    axes[1].set_xticks(x, [f"{s}" for s in SIDES])
    axes[1].set_ylabel("stride / period (mm/s)")
    axes[1].set_title("Implied speed")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def plot_ankle(result, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, s in zip(axes, SIDES):
        a = result["ankle"][s]
        phase = a["phase"]
        ax.plot(phase, a["rat_mean"], label="rat mean")
        ax.fill_between(phase, a["rat_mean"] - a["rat_sd"],
                        a["rat_mean"] + a["rat_sd"], alpha=0.2)
        ax.plot(phase, a["model_mean"], label="model mean")
        ax.fill_between(phase, a["model_mean"] - a["model_sd"],
                        a["model_mean"] + a["model_sd"], alpha=0.2)
        ax.set_title(f"ankle {s}: stance-aligned r = "
                     f"{a['corr_zero_shift']:.2f} (best-shift |r| {abs(a['corr']):.2f})")
        ax.set_xlabel("phase (cycle from stance onset)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("ankle angle (rat convention, rad)")
    _save(fig, path)


def plot_ankle_phases(result, path):
    """Ankle waveform split into stance and swing phases (duty-independent)."""
    phase = np.linspace(0.0, 1.0, 300, endpoint=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for col, s in enumerate(SIDES):
        split = result["ankle_split"][s]
        for row, name in enumerate(("stance", "swing")):
            ax = axes[row, col]
            d = split[name]
            ax.plot(phase, d["rat_mean"], label="rat")
            ax.fill_between(phase, d["rat_mean"] - d["rat_sd"],
                            d["rat_mean"] + d["rat_sd"], alpha=0.2)
            ax.plot(phase, d["model_mean"], label="model")
            ax.fill_between(phase, d["model_mean"] - d["model_sd"],
                            d["model_mean"] + d["model_sd"], alpha=0.2)
            ax.set_title(f"{s} ankle - {name} (r={d['corr']:.2f})")
            ax.set_ylabel("ankle angle")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axes[1, col].set_xlabel("normalised phase within the phase")
    fig.suptitle("Ankle waveform by actual stance / swing phase", fontsize=13)
    _save(fig, path)


def plot_joint_summary(result, path):
    """Mean +/- SD of hip, knee and ankle (rig convention), model vs rat."""
    joints = ("hip", "knee", "ankle")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, s in zip(axes, SIDES):
        d = result["joints"][s]
        x = np.arange(len(joints))
        rat = [d[j]["rat_mean"] for j in joints]
        rat_sd = [d[j]["rat_sd"] for j in joints]
        mod = [d[j]["model_mean"] for j in joints]
        mod_sd = [d[j]["model_sd"] for j in joints]
        ax.bar(x - 0.2, rat, 0.4, yerr=rat_sd, capsize=4, label="rat")
        ax.bar(x + 0.2, mod, 0.4, yerr=mod_sd, capsize=4, label="model")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(x, joints)
        ax.set_title(f"{s} side joint angles (rig convention)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("angle (rad)")
    _save(fig, path)


def plot_synergy(result, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    phase = np.linspace(0.0, 1.0, 300, endpoint=False)
    for ax, s in zip(axes, SIDES):
        syn = result["synergy"][s]
        for k, match in enumerate(syn["matches"], start=1):
            model = syn["model_temporal"][k - 1] * match["sign"]
            rat = syn[f"rat_temporal_{k}"]
            shift = match["shift_points"]
            ax.plot(phase, _z(rat), color=f"C{k - 1}", label=f"rat syn {k}")
            ax.plot(phase, _z(np.roll(model, shift)), "--",
                    color=f"C{k - 1}", alpha=0.8,
                    label=f"model syn {k} (|r|={abs(match['corr']):.2f})")
        ax.set_title(f"{s} side temporal synergy")
        ax.set_xlabel("phase")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("normalised component")
    _save(fig, path)


def _z(x):
    x = np.asarray(x, dtype=float)
    sd = np.std(x)
    return (x - np.mean(x)) / sd if sd > 0 else x - np.mean(x)


def _log_candidates(log, name):
    """Possible paths of a side log: ``<dir>/<name>`` or ``<stem>_<name>``."""
    run_dir = os.path.dirname(os.path.abspath(log))
    stem, _ = os.path.splitext(os.path.basename(log))
    return [os.path.join(run_dir, name),
            os.path.join(run_dir, f"{stem}_{name}")]


def _find_log(log, name):
    for path in _log_candidates(log, name):
        if os.path.exists(path):
            return path
    return None


def plot_weights(log, path):
    wpath = _find_log(log, "weights.csv")
    if wpath is None:
        return
    df = pd.read_csv(wpath)
    fig, ax = plt.subplots(figsize=(7, 4))
    for proj, g in df.groupby("projection"):
        g = g.sort_values("time_ms")
        ax.plot(g["time_ms"] / 1000.0, g["mean_weight"], label=proj)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean weight (pA)")
    ax.set_title("Plastic weights (changed synapses)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_injury(log, path):
    spath = _find_log(log, "weights_snap.csv")
    if spath is None:
        return
    df = pd.read_csv(spath)
    pivot = df.pivot_table(index="time_ms", columns="projection",
                           values="mean_weight", aggfunc="mean").sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for kind in ("e", "f"):
        for s in SIDES:
            axes[0].plot(pivot.index / 1000.0, pivot[f"bs_{kind}_{s}"],
                         label=f"{kind} {s}")
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel("mean weight (pA)")
    axes[0].set_title("BS->RG weights")
    axes[0].legend(fontsize=7)
    base = pivot.iloc[0]
    for kind in ("e", "f"):
        ratio = (pivot[f"bs_{kind}_L"] / pivot[f"bs_{kind}_R"]) / \
                (base[f"bs_{kind}_L"] / base[f"bs_{kind}_R"])
        axes[1].plot(pivot.index / 1000.0, ratio, label=f"{kind} L/R")
    axes[1].axhline(0.9, ls=":", color="k", label="90% of intact")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("injured / intact (normalised)")
    axes[1].set_title("Recovery of the injured side")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.3)
    _save(fig, path)


def summarise(result):
    lines = []
    for s in SIDES:
        d = result["duty"][s]
        st = result["stride"][s]
        cad = result["cadence"][s]
        sp = result["speed"][s]
        a = result["ankle"][s]
        spl = result["ankle_split"][s]
        syn = result["synergy"][s]
        lines.append(
            f"{s}: duty {d['model']:.3f} (rat {d['rat']:.3f}, mark.thr "
            f"{d['rat_marker']:.3f}, frac {d['fraction']:.2f})  "
            f"stride {st['model']:.1f} mm (rat {st['rat']:.1f} "
            f"[{st['rat_p10']:.1f}-{st['rat_p90']:.1f}])  "
            f"period {cad['model']:.2f} s (rat {cad['rat']:.2f})  "
            f"speed {sp['model']:.0f} mm/s (rat {sp['rat']:.0f})  "
            f"ankle r(stance) {a['corr_zero_shift']:.2f} |r|best {abs(a['corr']):.2f}  "
            f"ankle split r stance/swing {spl['stance']['corr']:.2f}/"
            f"{spl['swing']['corr']:.2f}  "
            f"syn1 |r| {abs(syn['matches'][0]['corr']):.2f} syn2 |r| "
            f"{abs(syn['matches'][1]['corr']):.2f}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run", help="run directory, or the CSV/H5 log itself")
    p.add_argument("--out", default=None, help="plot directory")
    args = p.parse_args(argv)

    log = args.run
    run_dir = log if os.path.isdir(log) else os.path.dirname(os.path.abspath(log))
    if os.path.isdir(log):
        for name in ("run.h5", "run.csv"):
            if os.path.exists(os.path.join(log, name)):
                log = os.path.join(log, name)
                break
        else:
            raise SystemExit(f"no run.h5/run.csv in {log}")
    out = args.out or os.path.join(run_dir, "plots")
    os.makedirs(out, exist_ok=True)

    run = F.load_run(log)
    result = F.compare(log)
    plot_diagnostics(run, os.path.join(out, "diagnostics.png"))
    plot_duty_factor(result, os.path.join(out, "task3_duty_factor.png"))
    plot_duty_stride(result, os.path.join(out, "task3_duty_stride.png"))
    plot_speed(result, os.path.join(out, "task3_cadence_speed.png"))
    plot_ankle(result, os.path.join(out, "task3_ankle_waveform.png"))
    plot_ankle_phases(result, os.path.join(out, "task3_ankle_stance_swing.png"))
    plot_joint_summary(result, os.path.join(out, "task3_joint_angles.png"))
    plot_synergy(result, os.path.join(out, "task3_synergy.png"))
    plot_weights(log, os.path.join(out, "stdp_weights.png"))
    plot_injury(log, os.path.join(out, "injury_recovery.png"))
    reports.plot_activity(run, os.path.join(out, "report1_activity.png"))
    reports.plot_rat_summary(result, os.path.join(out, "report2_rat_comparison.png"))
    reports.plot_recovery(run_dir, os.path.join(out, "report3_recovery.png"))

    summary = summarise(result)
    print(summary)
    with open(os.path.join(out, "task3_summary.txt"), "w") as fh:
        fh.write(summary + "\n")


if __name__ == "__main__":
    main()

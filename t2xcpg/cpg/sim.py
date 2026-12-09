import csv
import math
import os
import nest
import numpy as np
from t2xcpg.io import CPGOutput
from t2xcpg.params import *
from t2xcpg.rig.leg import Leg
from t2xcpg.cpg.build import build
from t2xcpg.cpg.wiring import add_cut, add_ia, add_ib, connect_commissural, connect_core
from t2xcpg.cpg.record import (
    _apply_injury,
    _set_bs_rate,
    _snapshot_weights,
    _write_weights,
    decode,
    rates_from_spikes,
    record,
    summarize,
)


def run(
    seed=3,
    duration_ms=DURATION_MS,
    out_csv=None,
    r=1.0,
    video=None,
    render_fps=50,
    camera="oblique_view",
    start_mode="dc",
    bs_kick_rate=200.0,
    bs_kick_ms=60.0,
    stdp=False,
    stdp_cut=None,
    stdp_bs=None,
    relay=False,
    relay_bs=None,
    relay_cut=None,
    wmax_cut=WMAX_CUT,
    wmax_bs=WMAX_BS,
    bs_rate=BS_RATE_HZ,
    bs_w=BS_W,
    lambda_bs=None,
    alpha_bs=None,
    decoder_bias=0.0,
    bs_delay=0.1,
    resolution=0.1,
    relay_delay=0.1,
    cut_delay=1.0,
    bs_p=1.0,
    bs_per_target=False,
    injury_side=None,
    injury_fraction=0.1,
    injury_t_ms=0.0,
    injury_mode="weight",
    weights_csv=None,
    weights_snap_csv=None,
    weights_snap_ms=2000.0,
    phantom_trial=None,
    phantom_ground_z=None,
):
    stdp_cut = stdp if stdp_cut is None else stdp_cut
    stdp_bs = stdp if stdp_bs is None else stdp_bs
    if injury_mode not in ("weight", "prune"):
        raise ValueError(f"unknown injury_mode {injury_mode!r}")
    if injury_mode == "prune" and injury_side not in (None, "both"):
        raise ValueError("prune injury removes synapses on both sides only")
    if injury_mode == "prune" and injury_side is None:
        raise ValueError("prune injury needs injury_side='both'")
    if injury_mode == "prune":
        prune_fraction = float(injury_fraction)
        runtime_injury = None
        build_injury = None
    else:
        prune_fraction = 1.0
        runtime_injury = injury_side
        build_injury = injury_side if injury_t_ms <= 0 else None
    nodes = build(
        seed,
        stdp_cut=stdp_cut,
        stdp_bs=stdp_bs,
        relay=relay,
        relay_bs=relay_bs,
        relay_cut=relay_cut,
        wmax_cut=wmax_cut,
        wmax_bs=wmax_bs,
        bs_rate=bs_rate,
        resolution=resolution,
        bs_per_target=bs_per_target,
        lambda_bs=lambda_bs,
        alpha_bs=alpha_bs,
        stdp_recorder=weights_csv is not None,
    )
    connect_core(
        nodes,
        stdp_bs=stdp_bs,
        relay=relay,
        relay_bs=relay_bs,
        injury_side=build_injury,
        injury_fraction=injury_fraction,
        bs_w=bs_w,
        bs_delay=bs_delay,
        relay_delay=relay_delay,
        bs_p=float(bs_p) * prune_fraction,
        bs_per_target=bs_per_target,
    )
    connect_commissural(nodes, r)
    pools = add_cut(
        nodes,
        stdp_cut=stdp_cut,
        relay=relay,
        relay_cut=relay_cut,
        relay_delay=relay_delay,
        cut_delay=cut_delay,
    )
    add_ia(nodes)
    add_ib(nodes)
    srs = record(nodes)
    if start_mode == "dc":
        kick_l = nest.Create(
            "dc_generator", 1, {"amplitude": 500.0, "start": 0.0, "stop": bs_kick_ms}
        )
        nest.Connect(kick_l, nodes["rg_f_L"])
        kick_r = nest.Create(
            "dc_generator", 1, {"amplitude": 500.0, "start": 0.0, "stop": bs_kick_ms}
        )
        nest.Connect(kick_r, nodes["rg_e_R"])
    elif start_mode == "bs":
        _set_bs_rate(nodes, "L", "f", bs_kick_rate)
    else:
        raise ValueError(f"unknown start_mode {start_mode!r}")
    leg = Leg(dt_ms=DT)
    leg.reset()
    phantom = None
    if phantom_trial:
        from t2xcpg.rig.phantom import Phantom

        phantom = Phantom(phantom_trial, dt_ms=DT, ground_z=phantom_ground_z)
        phantom.reset()
    renderer = None
    writer = None
    render_every = max(1, int(round(1000.0 / (render_fps * DT))))
    cam_obj = camera
    if video:
        import mujoco
        import imageio

        renderer = mujoco.Renderer(leg.model, height=480, width=640)
        if camera == "free":
            cam_obj = mujoco.MjvCamera()
            cam_obj.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam_obj.lookat[:] = [0.0, -0.05, 0.05]
            cam_obj.distance = 0.3
            cam_obj.azimuth = 130.0
            cam_obj.elevation = -12.0
        writer = imageio.get_writer(video, fps=render_fps, macro_block_size=None)
    alpha = 1.0 - math.exp(-DT / TAU_MS)
    de = {s: 0.0 for s in SIDES}
    df = {s: 0.0 for s in SIDES}
    rates = {k: 0.0 for k in srs}
    bins = []
    snap_rows = []
    next_snap = 0.0
    t = 0.0
    step_i = 0
    kick_done = start_mode != "bs"
    injury_done = runtime_injury is None or injury_t_ms <= 0
    while t < duration_ms - 1e-09:
        if weights_snap_csv and (stdp_bs or injury_mode == "prune") and (t >= next_snap):
            for row in _snapshot_weights(nodes, stdp_bs or relay_bs):
                snap_rows.append(dict(time_ms=t, **row))
            next_snap = t + weights_snap_ms
        if start_mode == "bs" and (not kick_done) and (t >= bs_kick_ms):
            _set_bs_rate(nodes, "L", "f", bs_rate)
            kick_done = True
        if runtime_injury is not None and (not injury_done) and (t >= injury_t_ms):
            _apply_injury(nodes, runtime_injury, injury_fraction, stdp_bs, relay_bs)
            injury_done = True
        if t >= DT:
            rates = rates_from_spikes(srs, t - DT, t)
            for s in SIDES:
                de[s] = decode(rates[f"m_e_{s}"], de[s], alpha)
                df[s] = decode(rates[f"m_f_{s}"], df[s], alpha)
        drive = {}
        for s in SIDES:
            drive[f"e_{s}"] = float(np.clip(de[s] / F_REF_HZ + decoder_bias, 0.0, 1.0))
            drive[f"f_{s}"] = float(np.clip(df[s] / F_REF_HZ, 0.0, 1.0))
        inp = leg.step(
            CPGOutput(
                mus_E_L=drive["e_L"],
                mus_F_L=drive["f_L"],
                mus_E_R=drive["e_R"],
                mus_F_R=drive["f_R"],
                t_ms=t,
            )
        )
        if phantom is not None:
            phantom.step()
        for s in SIDES:
            set_cut(pools[s], getattr(inp, f"cut_sites_{s}"))
            nest.SetStatus(
                nodes[f"ia_e_pg_{s}"], {"rate": float(max(0.0, getattr(inp, f"ia_rate_E_{s}")))}
            )
            nest.SetStatus(
                nodes[f"ia_f_pg_{s}"], {"rate": float(max(0.0, getattr(inp, f"ia_rate_F_{s}")))}
            )
            nest.SetStatus(
                nodes[f"ib_e_pg_{s}"], {"rate": float(max(0.0, getattr(inp, f"ib_rate_E_{s}")))}
            )
            nest.SetStatus(
                nodes[f"ib_f_pg_{s}"], {"rate": float(max(0.0, getattr(inp, f"ib_rate_F_{s}")))}
            )
        nest.Simulate(DT)
        if writer is not None and step_i % render_every == 0:
            renderer.update_scene(leg.data, camera=cam_obj)
            writer.append_data(renderer.render())
        row = dict(t_ms=t)
        for s in SIDES:
            row[f"drive_E_{s}"] = drive[f"e_{s}"]
            row[f"drive_F_{s}"] = drive[f"f_{s}"]
            row[f"bs_{s}"] = (
                bs_kick_rate if start_mode == "bs" and s == "L" and (t < bs_kick_ms) else bs_rate
            )
            row[f"cut_{s}"] = getattr(inp, f"cut_{s}")
            row[f"contact_{s}"] = getattr(inp, f"contact_m_{s}")
            row[f"ankle_{s}"] = getattr(inp, f"ankle_angle_m_{s}")
            row[f"knee_{s}"] = getattr(inp, f"knee_angle_m_{s}")
            row[f"hip_{s}"] = getattr(inp, f"hip_angle_m_{s}")
            row[f"ankle_vel_{s}"] = getattr(inp, f"ankle_vel_m_{s}")
            row[f"knee_vel_{s}"] = getattr(inp, f"knee_vel_m_{s}")
            row[f"hip_vel_{s}"] = getattr(inp, f"hip_vel_m_{s}")
            row[f"foot_x_{s}"] = getattr(inp, f"foot_x_m_{s}")
            row[f"foot_z_{s}"] = getattr(inp, f"foot_z_m_{s}")
            row[f"muscle_sol_{s}"] = getattr(inp, f"ia_len_E_{s}")
            row[f"muscle_ta_{s}"] = getattr(inp, f"ia_len_F_{s}")
            row[f"emg_E_{s}"] = getattr(inp, f"emg_E_{s}")
            row[f"emg_F_{s}"] = getattr(inp, f"emg_F_{s}")
            row[f"ia_e_{s}"] = getattr(inp, f"ia_rate_E_{s}")
            row[f"ia_f_{s}"] = getattr(inp, f"ia_rate_F_{s}")
            row[f"ib_e_{s}"] = getattr(inp, f"ib_rate_E_{s}")
            row[f"ib_f_{s}"] = getattr(inp, f"ib_rate_F_{s}")
            if phantom is not None:
                po = phantom.out[s]
                row[f"contact_ref_{s}"] = po["contact"]
                row[f"foot_x_ref_{s}"] = po["foot_x"]
                row[f"foot_z_ref_{s}"] = po["foot_z"]
                row[f"toe_x_ref_{s}"] = po["toe_x"]
                row[f"ankle_ref_{s}"] = po["ankle"]
                row[f"ankle_cmd_ref_{s}"] = po["ankle_cmd"]
                row[f"hip_ref_{s}"] = po["hip"]
                row[f"knee_ref_{s}"] = po["knee"]
            for name in (
                "rg_e",
                "rg_f",
                "in_e",
                "in_f",
                "m_e",
                "m_f",
                "v2a",
                "v0v",
                "v0d",
                "in1",
                "r_e",
                "r_f",
                "ia_in_e",
                "ia_in_f",
                "ib_in_e",
                "ib_in_f",
            ):
                row[f"{name}_{s}"] = rates.get(f"{name}_{s}", 0.0) if t >= DT else 0.0
        bins.append(row)
        t += DT
        step_i += 1
    if writer is not None:
        writer.close()
        renderer.close()
        print("saved", video)
    if out_csv:
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(bins[0].keys()))
            w.writeheader()
            w.writerows(bins)
        print("saved", out_csv)
    if weights_csv:
        _write_weights(weights_csv, nodes)
        print("saved", weights_csv)
    if weights_snap_csv and snap_rows:
        with open(weights_snap_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(snap_rows[0].keys()))
            w.writeheader()
            w.writerows(snap_rows)
        print("saved", weights_snap_csv)
    summary = summarize(bins)
    summary["injury_mode"] = injury_mode
    summary["injury_fraction"] = float(injury_fraction)
    summary["bs_p_effective"] = float(bs_p) * prune_fraction
    summary["wmax_bs"] = float(wmax_bs)
    summary["injury_t_ms"] = float(injury_t_ms) if injury_mode == "weight" else 0.0
    return summary


def set_cut(pools, rates):
    for pg, rate in zip(pools, rates):
        nest.SetStatus(pg, {"rate": float(max(0.0, rate))})

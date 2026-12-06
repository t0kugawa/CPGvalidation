"""Bilateral closed-loop CPG network.

This is the validated calibration harness ported into the package.  It keeps the
approved architecture (D1-D23) and adds the switches needed for the PI tasks:

* ``start_mode="dc"``  - the original one-time DC kick (D22);
* ``start_mode="bs"``  - the biological start: a transient increase of the BS
  drive to the leading-leg flexor, then back to the baseline 60 Hz;
* ``stdp=True``        - STDP on CUT->RG-E and BS->RG-E/F, ported from
  ``cpg_2legs_fast``;
* ``injury_*``         - partial BS->RG injury for the restoration experiment.

Everything else is the validated network.  The module is deliberately a thin
driver: the physics and afferents live in ``model.leg``, the constants in
``model.params``.
"""
import csv
import math
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import nest
import numpy as np

from model.adapter import CPGOutput
from model.leg import Leg

nest.set_verbosity("M_ERROR")

# Izhikevich presets (approved, design doc section 5).
RG = dict(a=0.002, b=0.2, c=-65.0, d=100.0, V_min=-90.0)
EXC = dict(a=0.02, b=0.2, c=-65.0, d=8.0, V_min=-90.0)
FS = dict(a=0.1, b=0.2, c=-65.0, d=2.0, V_min=-90.0)
MN = dict(a=0.02, b=0.2, c=-65.0, d=8.0, V_min=-90.0)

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

# Commissural V-cell relay, gain 8 on the old memcpg reference (D19, D21).
V_GAIN = 8.0
W_RGF_V2A = 0.75 * V_GAIN
W_RGF_V0D = 0.75 * V_GAIN
W_V2A_V0V = 1.2 * V_GAIN
W_V0V_IN1 = 1.3 * V_GAIN
W_IN1_RGF = -1.0 * V_GAIN
W_V0D_RGF = -1.3 * V_GAIN

# Renshaw (multiplied by --r), D20/D23.
W_MN_R = 3.0
W_R_MN = -4.0

CUT_W = 30.0
BS_W = 8.0
BS_RATE_HZ = 60.0
IA_WEIGHTS = dict(w_hom=1.0, w_in=3.0, w_ant=-2.0)
IB_WEIGHTS = dict(w_in=2.0, w_mn=-2.0, w_rg=-2.0)

# STDP ported from tinycpg/cpg_2legs_fast.py (tau_plus, lambda, alpha, mu).
STDP_PARAMS = {
    "tau_plus": 20.0,
    "lambda": 0.001,
    "alpha": 0.95,
    "mu_plus": 0.4,
    "mu_minus": 0.4,
}
WMAX_CUT = 120.0
WMAX_BS = 30.0
# Injury-recovery demonstration: STDP is an abstract plasticity rule here (the
# PI accepts non-biological rates), so BS plasticity uses a faster rate and a
# ceiling just above the intact weight.  The reference values stay above.
LAMBDA_BS_DEMO = 0.01
WMAX_BS_DEMO = 9.0

SIDES = ("L", "R")


def _make_stdp_models(nodes, wmax_cut, wmax_bs, stdp_cut=True, stdp_bs=True,
                      lambda_bs=None, alpha_bs=None, recorder=True):
    """Create per-projection/per-side STDP models with weight recorders."""
    nodes["_wrec"] = {}
    bs_params = dict(STDP_PARAMS)
    if lambda_bs is not None:
        bs_params["lambda"] = float(lambda_bs)
    if alpha_bs is not None:
        bs_params["alpha"] = float(alpha_bs)
    for side in SIDES:
        specs = {}
        if stdp_cut:
            specs[f"stdp_cut_rge_{side}"] = wmax_cut
        if stdp_bs:
            specs[f"stdp_bs_rge_{side}"] = wmax_bs
            specs[f"stdp_bs_rgf_{side}"] = wmax_bs
        for name, wmax in specs.items():
            params = bs_params if name.startswith("stdp_bs") else STDP_PARAMS
            model = {**params, "Wmax": float(wmax)}
            if recorder:
                wr = nest.Create("weight_recorder")
                model["weight_recorder"] = wr
                nodes["_wrec"][name] = wr
            nest.CopyModel("stdp_synapse", name, model)


def build(seed, stdp=False, stdp_cut=None, stdp_bs=None, relay=False,
          relay_bs=None, relay_cut=None, wmax_cut=WMAX_CUT, wmax_bs=WMAX_BS,
          bs_rate=BS_RATE_HZ, resolution=0.1, bs_per_target=False,
          lambda_bs=None, alpha_bs=None, stdp_recorder=True):
    stdp_cut = stdp if stdp_cut is None else stdp_cut
    stdp_bs = stdp if stdp_bs is None else stdp_bs
    relay_bs = relay if relay_bs is None else relay_bs
    relay_cut = relay if relay_cut is None else relay_cut
    use_bs_relay = stdp_bs or relay_bs
    use_cut_relay = stdp_cut or relay_cut
    nest.ResetKernel()
    nest.SetKernelStatus({"resolution": float(resolution), "print_time": False,
                          "rng_seed": seed})
    nodes = {}
    for s in SIDES:
        nodes[f"rg_e_{s}"] = nest.Create("izhikevich", 100, RG)
        nodes[f"rg_f_{s}"] = nest.Create("izhikevich", 100, RG)
        nodes[f"in_e_{s}"] = nest.Create("izhikevich", 50, FS)
        nodes[f"in_f_{s}"] = nest.Create("izhikevich", 50, FS)
        nodes[f"m_e_{s}"] = nest.Create("izhikevich", 100, MN)
        nodes[f"m_f_{s}"] = nest.Create("izhikevich", 100, MN)
        nodes[f"v2a_{s}"] = nest.Create("izhikevich", N_V, EXC)
        nodes[f"v0v_{s}"] = nest.Create("izhikevich", N_V, EXC)
        nodes[f"v0d_{s}"] = nest.Create("izhikevich", N_V, FS)
        nodes[f"in1_{s}"] = nest.Create("izhikevich", N_V, FS)
        nodes[f"r_e_{s}"] = nest.Create("izhikevich", N_R, FS)
        nodes[f"r_f_{s}"] = nest.Create("izhikevich", N_R, FS)
        nodes[f"bs_e_{s}"] = nest.Create("poisson_generator", N_BS, {"rate": bs_rate})
        nodes[f"bs_f_{s}"] = nest.Create("poisson_generator", N_BS, {"rate": bs_rate})
        nodes[f"ia_e_pg_{s}"] = nest.Create("poisson_generator", N_IA, {"rate": 0.0})
        nodes[f"ia_f_pg_{s}"] = nest.Create("poisson_generator", N_IA, {"rate": 0.0})
        nodes[f"ia_in_e_{s}"] = nest.Create("izhikevich", N_IA_IN, FS)
        nodes[f"ia_in_f_{s}"] = nest.Create("izhikevich", N_IA_IN, FS)
        nodes[f"ib_e_pg_{s}"] = nest.Create("poisson_generator", N_IB, {"rate": 0.0})
        nodes[f"ib_f_pg_{s}"] = nest.Create("poisson_generator", N_IB, {"rate": 0.0})
        nodes[f"ib_in_e_{s}"] = nest.Create("izhikevich", N_IB_IN, FS)
        nodes[f"ib_in_f_{s}"] = nest.Create("izhikevich", N_IB_IN, FS)
        if use_bs_relay:
            # STDP needs a neuron source; NEST refuses poisson_generator as the
            # presynaptic node of stdp_synapse.  Parrot relays preserve the
            # Poisson spike trains one-to-one.
            #
            # ``poisson_generator`` draws an independent train per outgoing
            # connection, so a shared parrot per BS unit changes the input
            # statistics (one train per unit instead of one per unit-target
            # pair).  ``bs_per_target`` reproduces the direct connectivity
            # exactly by using one parrot per unit-target pair.
            n_relay = N_BS * N_RG if bs_per_target else N_BS
            nodes[f"bs_e_relay_{s}"] = nest.Create("parrot_neuron", n_relay)
            nodes[f"bs_f_relay_{s}"] = nest.Create("parrot_neuron", n_relay)
        if use_cut_relay:
            for site in range(N_SITES):
                nodes[f"cut_relay_{s}_{site}"] = nest.Create("parrot_neuron", N_CUT_SITE)
    if stdp_cut or stdp_bs:
        _make_stdp_models(nodes, wmax_cut, wmax_bs, stdp_cut, stdp_bs,
                          lambda_bs=lambda_bs, alpha_bs=alpha_bs,
                          recorder=stdp_recorder)
    return nodes


def _bs_synapse(nodes, stdp, side, kind):
    if stdp:
        return f"stdp_bs_{kind}_{side}"
    return "static_synapse"


def connect_core(nodes, stdp=False, stdp_bs=None, relay=False, relay_bs=None,
                 injury_side=None, injury_fraction=0.1, bs_w=BS_W,
                 bs_delay=0.1, relay_delay=0.1, bs_p=1.0,
                 bs_per_target=False):
    stdp_bs = stdp if stdp_bs is None else stdp_bs
    relay_bs = relay if relay_bs is None else relay_bs
    use_bs_relay = stdp_bs or relay_bs
    if bs_p >= 1.0:
        bs_conn = "all_to_all"
    else:
        bs_conn = {"rule": "pairwise_bernoulli", "p": float(bs_p)}
    for s in SIDES:
        bs_scale = injury_fraction if (injury_side == s) else 1.0
        if use_bs_relay and bs_per_target:
            for kind, rg in (("e", "rg_e"), ("f", "rg_f")):
                pgs = nodes[f"bs_{kind}_{s}"]
                rel = nodes[f"bs_{kind}_relay_{s}"]
                syn = _bs_synapse(nodes, stdp_bs, s, rg.replace("_", ""))
                for i in range(N_BS):
                    block = rel[i * N_RG:(i + 1) * N_RG]
                    nest.Connect(pgs[i], block, bs_conn, {"delay": relay_delay})
                    nest.Connect(block, nodes[f"{rg}_{s}"], "one_to_one",
                                 {"synapse_model": syn,
                                  "weight": bs_w * bs_scale, "delay": bs_delay})
        elif use_bs_relay:
            nest.Connect(nodes[f"bs_e_{s}"], nodes[f"bs_e_relay_{s}"], "one_to_one",
                         {"delay": relay_delay})
            nest.Connect(nodes[f"bs_f_{s}"], nodes[f"bs_f_relay_{s}"], "one_to_one",
                         {"delay": relay_delay})
            nest.Connect(
                nodes[f"bs_e_relay_{s}"],
                nodes[f"rg_e_{s}"],
                bs_conn,
                {"synapse_model": _bs_synapse(nodes, stdp_bs, s, "rge"),
                 "weight": bs_w * bs_scale, "delay": bs_delay},
            )
            nest.Connect(
                nodes[f"bs_f_relay_{s}"],
                nodes[f"rg_f_{s}"],
                bs_conn,
                {"synapse_model": _bs_synapse(nodes, stdp_bs, s, "rgf"),
                 "weight": bs_w * bs_scale, "delay": bs_delay},
            )
        else:
            nest.Connect(
                nodes[f"bs_e_{s}"],
                nodes[f"rg_e_{s}"],
                bs_conn,
                {"synapse_model": _bs_synapse(nodes, stdp_bs, s, "rge"),
                 "weight": bs_w * bs_scale, "delay": bs_delay},
            )
            nest.Connect(
                nodes[f"bs_f_{s}"],
                nodes[f"rg_f_{s}"],
                bs_conn,
                {"synapse_model": _bs_synapse(nodes, stdp_bs, s, "rgf"),
                 "weight": bs_w * bs_scale, "delay": bs_delay},
            )
        nest.Connect(nodes[f"rg_e_{s}"], nodes[f"rg_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.12},
                     {"weight": 4.0, "delay": 0.8})
        nest.Connect(nodes[f"rg_f_{s}"], nodes[f"rg_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.12},
                     {"weight": 5.5, "delay": 0.8})
        nest.Connect(nodes[f"rg_e_{s}"], nodes[f"in_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": 20.0, "delay": 1.0})
        nest.Connect(nodes[f"in_e_{s}"], nodes[f"rg_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": -20.0, "delay": 1.0})
        nest.Connect(nodes[f"rg_f_{s}"], nodes[f"in_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": 20.0, "delay": 1.0})
        nest.Connect(nodes[f"in_f_{s}"], nodes[f"rg_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": -20.0, "delay": 1.0})
        nest.Connect(nodes[f"rg_e_{s}"], nodes[f"m_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": 40.0, "delay": 1.0})
        nest.Connect(nodes[f"rg_f_{s}"], nodes[f"m_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": 40.0, "delay": 1.0})


def connect_commissural(nodes, r):
    for s in SIDES:
        nest.Connect(nodes[f"rg_f_{s}"], nodes[f"v2a_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": W_RGF_V2A, "delay": 3.0})
        nest.Connect(nodes[f"rg_f_{s}"], nodes[f"v0d_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": W_RGF_V0D, "delay": 3.0})
        nest.Connect(nodes[f"v2a_{s}"], nodes[f"v0v_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": W_V2A_V0V, "delay": 3.0})
        nest.Connect(nodes[f"in1_{s}"], nodes[f"rg_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": P},
                     {"weight": W_IN1_RGF, "delay": 1.0})
        if r > 0.0:
            nest.Connect(nodes[f"m_e_{s}"], nodes[f"r_e_{s}"],
                         {"rule": "pairwise_bernoulli", "p": P},
                         {"weight": W_MN_R * r, "delay": 1.0})
            nest.Connect(nodes[f"r_e_{s}"], nodes[f"m_e_{s}"],
                         {"rule": "pairwise_bernoulli", "p": P},
                         {"weight": W_R_MN * r, "delay": 1.0})
            nest.Connect(nodes[f"m_f_{s}"], nodes[f"r_f_{s}"],
                         {"rule": "pairwise_bernoulli", "p": P},
                         {"weight": W_MN_R * r, "delay": 1.0})
            nest.Connect(nodes[f"r_f_{s}"], nodes[f"m_f_{s}"],
                         {"rule": "pairwise_bernoulli", "p": P},
                         {"weight": W_R_MN * r, "delay": 1.0})
    nest.Connect(nodes["v0v_L"], nodes["in1_R"],
                 {"rule": "pairwise_bernoulli", "p": 0.4},
                 {"weight": W_V0V_IN1, "delay": 3.0})
    nest.Connect(nodes["v0v_R"], nodes["in1_L"],
                 {"rule": "pairwise_bernoulli", "p": 0.4},
                 {"weight": W_V0V_IN1, "delay": 3.0})
    nest.Connect(nodes["v0d_L"], nodes["rg_f_R"],
                 {"rule": "pairwise_bernoulli", "p": 0.4},
                 {"weight": W_V0D_RGF, "delay": 3.0})
    nest.Connect(nodes["v0d_R"], nodes["rg_f_L"],
                 {"rule": "pairwise_bernoulli", "p": 0.4},
                 {"weight": W_V0D_RGF, "delay": 3.0})


def add_cut(nodes, stdp=False, stdp_cut=None, relay=False, relay_cut=None,
            relay_delay=0.1, cut_delay=1.0):
    stdp_cut = stdp if stdp_cut is None else stdp_cut
    relay_cut = relay if relay_cut is None else relay_cut
    use_cut_relay = stdp_cut or relay_cut
    pools = {s: [] for s in SIDES}
    for s in SIDES:
        model = f"stdp_cut_rge_{s}" if stdp_cut else "static_synapse"
        for site in range(N_SITES):
            pg = nest.Create("poisson_generator", N_CUT_SITE, {"rate": 0.0})
            if use_cut_relay:
                relay = nodes[f"cut_relay_{s}_{site}"]
                nest.Connect(pg, relay, "one_to_one", {"delay": relay_delay})
                target = relay
                delay = cut_delay - relay_delay
            else:
                target = pg
                delay = cut_delay
            nest.Connect(target, nodes[f"rg_e_{s}"],
                         {"rule": "pairwise_bernoulli", "p": 0.35},
                         {"synapse_model": model, "weight": CUT_W, "delay": delay})
            pools[s].append(pg)
    return pools


def add_ia(nodes):
    for s in SIDES:
        nest.Connect(nodes[f"ia_e_pg_{s}"], nodes[f"rg_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IA_WEIGHTS["w_hom"], "delay": 1.0})
        nest.Connect(nodes[f"ia_f_pg_{s}"], nodes[f"rg_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IA_WEIGHTS["w_hom"], "delay": 1.0})
        nest.Connect(nodes[f"ia_e_pg_{s}"], nodes[f"m_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IA_WEIGHTS["w_hom"], "delay": 1.0})
        nest.Connect(nodes[f"ia_f_pg_{s}"], nodes[f"m_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IA_WEIGHTS["w_hom"], "delay": 1.0})
        nest.Connect(nodes[f"ia_e_pg_{s}"], nodes[f"ia_in_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IA_WEIGHTS["w_in"], "delay": 1.0})
        nest.Connect(nodes[f"ia_f_pg_{s}"], nodes[f"ia_in_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IA_WEIGHTS["w_in"], "delay": 1.0})
        nest.Connect(nodes[f"ia_in_e_{s}"], nodes[f"m_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IA_WEIGHTS["w_ant"], "delay": 1.0})
        nest.Connect(nodes[f"ia_in_f_{s}"], nodes[f"m_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IA_WEIGHTS["w_ant"], "delay": 1.0})


def add_ib(nodes):
    for s in SIDES:
        nest.Connect(nodes[f"ib_e_pg_{s}"], nodes[f"ib_in_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IB_WEIGHTS["w_in"], "delay": 1.0})
        nest.Connect(nodes[f"ib_f_pg_{s}"], nodes[f"ib_in_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IB_WEIGHTS["w_in"], "delay": 1.0})
        nest.Connect(nodes[f"ib_in_e_{s}"], nodes[f"m_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IB_WEIGHTS["w_mn"], "delay": 1.0})
        nest.Connect(nodes[f"ib_in_f_{s}"], nodes[f"m_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IB_WEIGHTS["w_mn"], "delay": 1.0})
        nest.Connect(nodes[f"ib_in_e_{s}"], nodes[f"rg_f_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IB_WEIGHTS["w_rg"], "delay": 1.0})
        nest.Connect(nodes[f"ib_in_f_{s}"], nodes[f"rg_e_{s}"],
                     {"rule": "pairwise_bernoulli", "p": 0.40},
                     {"weight": IB_WEIGHTS["w_rg"], "delay": 1.0})


def record(nodes):
    srs = {}
    for s in SIDES:
        for name, n in (("rg_e", 100), ("rg_f", 100), ("in_e", 50), ("in_f", 50),
                        ("m_e", 100), ("m_f", 100), ("v2a", N_V), ("v0v", N_V),
                        ("v0d", N_V), ("in1", N_V), ("r_e", N_R), ("r_f", N_R),
                        ("ia_in_e", N_IA_IN), ("ia_in_f", N_IA_IN),
                        ("ib_in_e", N_IB_IN), ("ib_in_f", N_IB_IN)):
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
    if np.std(x) < 1e-9:
        return float("nan"), 0.0
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac /= ac[0]
    neg = np.where(ac < 0)[0]
    if neg.size == 0:
        return float("nan"), 0.0
    peaks = [i for i in range(neg[0] + 1, len(ac) - 1)
             if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1]]
    if not peaks:
        return float("nan"), 0.0
    strong = [p for p in peaks if ac[p] >= 0.3]
    p = strong[0] if strong else peaks[0]
    return p * bin_ms / 1000.0, float(ac[p])


def count_cycles(x):
    x = np.asarray(x, float)
    lo = float(np.percentile(x, 10))
    hi = float(np.percentile(x, 90))
    mid = 0.5 * (lo + hi)
    above = x > mid
    return int(np.sum((~above[:-1]) & above[1:]))


def _set_bs_rate(nodes, side, kind, rate):
    nest.SetStatus(nodes[f"bs_{kind}_{side}"], {"rate": float(rate)})


def _apply_injury(nodes, side, fraction, stdp_bs, relay_bs=False):
    """Scale existing BS->RG weights on one side (post-hoc injury)."""
    for kind in ("e", "f"):
        target = nodes[f"rg_{kind}_{side}"]
        if stdp_bs or relay_bs:
            source = nodes[f"bs_{kind}_relay_{side}"]
        else:
            source = nodes[f"bs_{kind}_{side}"]
        conns = nest.GetConnections(source=source, target=target)
        if len(conns) == 0:
            continue
        weights = np.asarray(conns.get("weight", output="array"), dtype=float)
        conns.set({"weight": weights * float(fraction)})


def _snapshot_weights(nodes, stdp_bs):
    """Exact per-synapse weight statistics of the plastic BS projections."""
    rows = []
    for side in SIDES:
        for kind in ("e", "f"):
            if stdp_bs:
                source = nodes[f"bs_{kind}_relay_{side}"]
            else:
                source = nodes[f"bs_{kind}_{side}"]
            conns = nest.GetConnections(source=source,
                                        target=nodes[f"rg_{kind}_{side}"])
            w = np.asarray(conns.get("weight", output="array"), dtype=float)
            if w.size == 0:
                continue
            rows.append(dict(projection=f"bs_{kind}_{side}", n=int(w.size),
                             mean_weight=float(np.mean(w)),
                             median_weight=float(np.median(w)),
                             min_weight=float(np.min(w)),
                             max_weight=float(np.max(w))))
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
            rows.append(dict(time_ms=0.0, projection=name, mean_weight=float("nan"),
                             n=0))
            continue
        edges = np.arange(0.0, times.max() + bin_ms, bin_ms)
        idx = np.digitize(times, edges) - 1
        for b in range(len(edges) - 1):
            mask = idx == b
            if not np.any(mask):
                continue
            rows.append(dict(time_ms=float(edges[b]),
                             projection=name,
                             mean_weight=float(np.mean(weights[mask])),
                             n=int(np.sum(mask))))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["time_ms", "projection",
                                           "mean_weight", "n"])
        w.writeheader()
        w.writerows(rows)


def run(seed=3, duration_ms=DURATION_MS, out_csv=None, r=1.0,
        video=None, render_fps=50, camera="oblique_view",
        start_mode="dc", bs_kick_rate=200.0, bs_kick_ms=60.0,
        stdp=False, stdp_cut=None, stdp_bs=None,
        relay=False, relay_bs=None, relay_cut=None,
        wmax_cut=WMAX_CUT, wmax_bs=WMAX_BS, bs_rate=BS_RATE_HZ, bs_w=BS_W,
        lambda_bs=None, alpha_bs=None, decoder_bias=0.0,
        bs_delay=0.1, resolution=0.1, relay_delay=0.1, cut_delay=1.0,
        bs_p=1.0, bs_per_target=False,
        injury_side=None, injury_fraction=0.1, injury_t_ms=0.0,
        weights_csv=None, weights_snap_csv=None, weights_snap_ms=2000.0):
    stdp_cut = stdp if stdp_cut is None else stdp_cut
    stdp_bs = stdp if stdp_bs is None else stdp_bs
    nodes = build(seed, stdp_cut=stdp_cut, stdp_bs=stdp_bs, relay=relay,
                  relay_bs=relay_bs, relay_cut=relay_cut,
                  wmax_cut=wmax_cut, wmax_bs=wmax_bs,
                  bs_rate=bs_rate, resolution=resolution,
                  bs_per_target=bs_per_target, lambda_bs=lambda_bs,
                  alpha_bs=alpha_bs,
                  stdp_recorder=weights_csv is not None)
    connect_core(nodes, stdp_bs=stdp_bs, relay=relay, relay_bs=relay_bs,
                 injury_side=injury_side if injury_t_ms <= 0 else None,
                 injury_fraction=injury_fraction, bs_w=bs_w,
                 bs_delay=bs_delay, relay_delay=relay_delay, bs_p=bs_p,
                 bs_per_target=bs_per_target)
    connect_commissural(nodes, r)
    pools = add_cut(nodes, stdp_cut=stdp_cut, relay=relay, relay_cut=relay_cut,
                    relay_delay=relay_delay, cut_delay=cut_delay)
    add_ia(nodes)
    add_ib(nodes)
    srs = record(nodes)

    if start_mode == "dc":
        # Original one-time anti-phase start: L flexor +, R extensor +.
        kick_l = nest.Create("dc_generator", 1,
                             {"amplitude": 500.0, "start": 0.0, "stop": bs_kick_ms})
        nest.Connect(kick_l, nodes["rg_f_L"])
        kick_r = nest.Create("dc_generator", 1,
                             {"amplitude": 500.0, "start": 0.0, "stop": bs_kick_ms})
        nest.Connect(kick_r, nodes["rg_e_R"])
    elif start_mode == "bs":
        # Biological start: transient BS drive to the leading flexor only.
        _set_bs_rate(nodes, "L", "f", bs_kick_rate)
    else:
        raise ValueError(f"unknown start_mode {start_mode!r}")

    leg = Leg(dt_ms=DT)
    leg.reset()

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
            cam_obj.distance = 0.30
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
    injury_done = injury_side is None or injury_t_ms <= 0
    while t < duration_ms - 1e-9:
        if weights_snap_csv and stdp_bs and t >= next_snap:
            for row in _snapshot_weights(nodes, True):
                snap_rows.append(dict(time_ms=t, **row))
            next_snap = t + weights_snap_ms
        if start_mode == "bs" and not kick_done and t >= bs_kick_ms:
            _set_bs_rate(nodes, "L", "f", bs_rate)
            kick_done = True
        if (injury_side is not None and not injury_done
                and t >= injury_t_ms):
            _apply_injury(nodes, injury_side, injury_fraction, stdp_bs, relay_bs)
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
        inp = leg.step(CPGOutput(mus_E_L=drive["e_L"], mus_F_L=drive["f_L"],
                                 mus_E_R=drive["e_R"], mus_F_R=drive["f_R"], t_ms=t))
        for s in SIDES:
            set_cut(pools[s], getattr(inp, f"cut_sites_{s}"))
            nest.SetStatus(nodes[f"ia_e_pg_{s}"],
                           {"rate": float(max(0.0, getattr(inp, f"ia_rate_E_{s}"))) })
            nest.SetStatus(nodes[f"ia_f_pg_{s}"],
                           {"rate": float(max(0.0, getattr(inp, f"ia_rate_F_{s}"))) })
            nest.SetStatus(nodes[f"ib_e_pg_{s}"],
                           {"rate": float(max(0.0, getattr(inp, f"ib_rate_E_{s}"))) })
            nest.SetStatus(nodes[f"ib_f_pg_{s}"],
                           {"rate": float(max(0.0, getattr(inp, f"ib_rate_F_{s}"))) })
        nest.Simulate(DT)

        if writer is not None and step_i % render_every == 0:
            renderer.update_scene(leg.data, camera=cam_obj)
            writer.append_data(renderer.render())

        row = dict(t_ms=t)
        for s in SIDES:
            row[f"drive_E_{s}"] = drive[f"e_{s}"]
            row[f"drive_F_{s}"] = drive[f"f_{s}"]
            row[f"bs_{s}"] = (bs_kick_rate
                             if (start_mode == "bs" and s == "L" and t < bs_kick_ms)
                             else bs_rate)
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
            for name in ("rg_e", "rg_f", "in_e", "in_f", "m_e", "m_f",
                         "v2a", "v0v", "v0d", "in1", "r_e", "r_f",
                         "ia_in_e", "ia_in_f", "ib_in_e", "ib_in_f"):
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

    return summarize(bins)


def set_cut(pools, rates):
    for pg, rate in zip(pools, rates):
        nest.SetStatus(pg, {"rate": float(max(0.0, rate))})


def summarize(bins):
    def arr(key):
        return np.array([b[key] for b in bins], dtype=float)
    t = arr("t_ms")
    mask = t >= T0
    out = dict(n=len(bins))
    for s in SIDES:
        e, f = arr(f"drive_E_{s}")[mask], arr(f"drive_F_{s}")[mask]
        ank = arr(f"ankle_{s}")[mask]
        cut = arr(f"cut_{s}")[mask]
        contact = arr(f"contact_{s}")[mask] > 0.01
        out[f"corr_{s}"] = float(np.corrcoef(e, f)[0, 1]) if np.std(e) > 0 and np.std(f) > 0 else 0.0
        out[f"cycles_{s}"] = count_cycles(smooth(ank))
        out[f"ankle_range_{s}"] = float(np.ptp(ank))
        out[f"contact_duty_{s}"] = float(np.mean(contact))
        out[f"cut_mean_{s}"] = float(np.mean(cut))
        out[f"sat_{s}"] = float(np.mean((e > 0.99) | (f > 0.99)))
        out[f"silent_{s}"] = float(np.mean((arr(f'm_e_{s}')[mask] < 0.5) & (arr(f'm_f_{s}')[mask] < 0.5)))
        out[f"stride_{s}"] = float(np.ptp(arr(f"foot_x_{s}")[mask]))
    eL, eR = arr("drive_E_L")[mask], arr("drive_E_R")[mask]
    out["corr_LR"] = float(np.corrcoef(eL, eR)[0, 1]) if np.std(eL) > 0 and np.std(eR) > 0 else 0.0
    ankL, ankR = arr("ankle_L")[mask], arr("ankle_R")[mask]
    out["corr_ankle_LR"] = float(np.corrcoef(ankL, ankR)[0, 1]) if np.std(ankL) > 0 and np.std(ankR) > 0 else 0.0
    period, ac = ac_period(ankL)
    out["period_L_s"] = period
    out["ac_L"] = ac
    return out

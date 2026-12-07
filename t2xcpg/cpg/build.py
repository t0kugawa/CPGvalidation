import nest

nest.set_verbosity("M_ERROR")
import numpy as np
from t2xcpg.params import *
from t2xcpg.cpg.cells import RG, EXC, FS, MN


def _make_stdp_models(
    nodes,
    wmax_cut,
    wmax_bs,
    stdp_cut=True,
    stdp_bs=True,
    lambda_bs=None,
    alpha_bs=None,
    recorder=True,
):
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


def build(
    seed,
    stdp=False,
    stdp_cut=None,
    stdp_bs=None,
    relay=False,
    relay_bs=None,
    relay_cut=None,
    wmax_cut=WMAX_CUT,
    wmax_bs=WMAX_BS,
    bs_rate=BS_RATE_HZ,
    resolution=0.1,
    bs_per_target=False,
    lambda_bs=None,
    alpha_bs=None,
    stdp_recorder=True,
):
    stdp_cut = stdp if stdp_cut is None else stdp_cut
    stdp_bs = stdp if stdp_bs is None else stdp_bs
    relay_bs = relay if relay_bs is None else relay_bs
    relay_cut = relay if relay_cut is None else relay_cut
    use_bs_relay = stdp_bs or relay_bs
    use_cut_relay = stdp_cut or relay_cut
    nest.ResetKernel()
    nest.SetKernelStatus({"resolution": float(resolution), "print_time": False, "rng_seed": seed})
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
            n_relay = N_BS * N_RG if bs_per_target else N_BS
            nodes[f"bs_e_relay_{s}"] = nest.Create("parrot_neuron", n_relay)
            nodes[f"bs_f_relay_{s}"] = nest.Create("parrot_neuron", n_relay)
        if use_cut_relay:
            for site in range(N_SITES):
                nodes[f"cut_relay_{s}_{site}"] = nest.Create("parrot_neuron", N_CUT_SITE)
    if stdp_cut or stdp_bs:
        _make_stdp_models(
            nodes,
            wmax_cut,
            wmax_bs,
            stdp_cut,
            stdp_bs,
            lambda_bs=lambda_bs,
            alpha_bs=alpha_bs,
            recorder=stdp_recorder,
        )
    return nodes


def _bs_synapse(nodes, stdp, side, kind):
    if stdp:
        return f"stdp_bs_{kind}_{side}"
    return "static_synapse"

import nest
import numpy as np
from t2xcpg.params import *
from t2xcpg.cpg.build import _bs_synapse


def connect_core(
    nodes,
    stdp=False,
    stdp_bs=None,
    relay=False,
    relay_bs=None,
    injury_side=None,
    injury_fraction=0.1,
    bs_w=BS_W,
    bs_delay=0.1,
    relay_delay=0.1,
    bs_p=1.0,
    bs_per_target=False,
    bs_seed=0,
):
    stdp_bs = stdp if stdp_bs is None else stdp_bs
    relay_bs = relay if relay_bs is None else relay_bs
    use_bs_relay = stdp_bs or relay_bs
    if bs_p >= 1.0:
        bs_conn = "all_to_all"
    else:
        bs_conn = {"rule": "pairwise_bernoulli", "p": float(bs_p)}
    keep_rng = np.random.default_rng(int(bs_seed))
    for s in SIDES:
        bs_scale = injury_fraction if injury_side in (s, "both") else 1.0
        if use_bs_relay and bs_per_target:
            n_keep = N_RG if bs_p >= 1.0 else max(1, int(round(N_RG * float(bs_p))))
            for kind, rg in (("e", "rg_e"), ("f", "rg_f")):
                pgs = nodes[f"bs_{kind}_{s}"]
                rel = nodes[f"bs_{kind}_relay_{s}"]
                syn = _bs_synapse(nodes, stdp_bs, s, rg.replace("_", ""))
                targets = nodes[f"{rg}_{s}"]
                for i in range(N_BS):
                    block = rel[i * N_RG : (i + 1) * N_RG]
                    nest.Connect(pgs[i], block, "all_to_all", {"delay": relay_delay})
                    if bs_p >= 1.0:
                        src, dst = block, targets
                    else:
                        idx = np.sort(keep_rng.choice(N_RG, size=n_keep, replace=False))
                        src, dst = block[idx], targets[idx]
                    nest.Connect(
                        src,
                        dst,
                        "one_to_one",
                        {"synapse_model": syn, "weight": bs_w * bs_scale, "delay": bs_delay},
                    )
        elif use_bs_relay:
            nest.Connect(
                nodes[f"bs_e_{s}"], nodes[f"bs_e_relay_{s}"], "one_to_one", {"delay": relay_delay}
            )
            nest.Connect(
                nodes[f"bs_f_{s}"], nodes[f"bs_f_relay_{s}"], "one_to_one", {"delay": relay_delay}
            )
            nest.Connect(
                nodes[f"bs_e_relay_{s}"],
                nodes[f"rg_e_{s}"],
                bs_conn,
                {
                    "synapse_model": _bs_synapse(nodes, stdp_bs, s, "rge"),
                    "weight": bs_w * bs_scale,
                    "delay": bs_delay,
                },
            )
            nest.Connect(
                nodes[f"bs_f_relay_{s}"],
                nodes[f"rg_f_{s}"],
                bs_conn,
                {
                    "synapse_model": _bs_synapse(nodes, stdp_bs, s, "rgf"),
                    "weight": bs_w * bs_scale,
                    "delay": bs_delay,
                },
            )
        else:
            nest.Connect(
                nodes[f"bs_e_{s}"],
                nodes[f"rg_e_{s}"],
                bs_conn,
                {
                    "synapse_model": _bs_synapse(nodes, stdp_bs, s, "rge"),
                    "weight": bs_w * bs_scale,
                    "delay": bs_delay,
                },
            )
            nest.Connect(
                nodes[f"bs_f_{s}"],
                nodes[f"rg_f_{s}"],
                bs_conn,
                {
                    "synapse_model": _bs_synapse(nodes, stdp_bs, s, "rgf"),
                    "weight": bs_w * bs_scale,
                    "delay": bs_delay,
                },
            )
        nest.Connect(
            nodes[f"rg_e_{s}"],
            nodes[f"rg_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.12},
            {"weight": 4.0, "delay": 0.8},
        )
        nest.Connect(
            nodes[f"rg_f_{s}"],
            nodes[f"rg_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.12},
            {"weight": 5.5, "delay": 0.8},
        )
        nest.Connect(
            nodes[f"rg_e_{s}"],
            nodes[f"in_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": 20.0, "delay": 1.0},
        )
        nest.Connect(
            nodes[f"in_e_{s}"],
            nodes[f"rg_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": -20.0, "delay": 1.0},
        )
        nest.Connect(
            nodes[f"rg_f_{s}"],
            nodes[f"in_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": 20.0, "delay": 1.0},
        )
        nest.Connect(
            nodes[f"in_f_{s}"],
            nodes[f"rg_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": -20.0, "delay": 1.0},
        )
        nest.Connect(
            nodes[f"rg_e_{s}"],
            nodes[f"m_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": 40.0, "delay": 1.0},
        )
        nest.Connect(
            nodes[f"rg_f_{s}"],
            nodes[f"m_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": 40.0, "delay": 1.0},
        )


def connect_commissural(nodes, r):
    for s in SIDES:
        nest.Connect(
            nodes[f"rg_f_{s}"],
            nodes[f"v2a_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": W_RGF_V2A, "delay": 3.0},
        )
        nest.Connect(
            nodes[f"rg_f_{s}"],
            nodes[f"v0d_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": W_RGF_V0D, "delay": 3.0},
        )
        nest.Connect(
            nodes[f"v2a_{s}"],
            nodes[f"v0v_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": W_V2A_V0V, "delay": 3.0},
        )
        nest.Connect(
            nodes[f"in1_{s}"],
            nodes[f"rg_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": P},
            {"weight": W_IN1_RGF, "delay": 1.0},
        )
        if r > 0.0:
            nest.Connect(
                nodes[f"m_e_{s}"],
                nodes[f"r_e_{s}"],
                {"rule": "pairwise_bernoulli", "p": P},
                {"weight": W_MN_R * r, "delay": 1.0},
            )
            nest.Connect(
                nodes[f"r_e_{s}"],
                nodes[f"m_e_{s}"],
                {"rule": "pairwise_bernoulli", "p": P},
                {"weight": W_R_MN * r, "delay": 1.0},
            )
            nest.Connect(
                nodes[f"m_f_{s}"],
                nodes[f"r_f_{s}"],
                {"rule": "pairwise_bernoulli", "p": P},
                {"weight": W_MN_R * r, "delay": 1.0},
            )
            nest.Connect(
                nodes[f"r_f_{s}"],
                nodes[f"m_f_{s}"],
                {"rule": "pairwise_bernoulli", "p": P},
                {"weight": W_R_MN * r, "delay": 1.0},
            )
    nest.Connect(
        nodes["v0v_L"],
        nodes["in1_R"],
        {"rule": "pairwise_bernoulli", "p": 0.4},
        {"weight": W_V0V_IN1, "delay": 3.0},
    )
    nest.Connect(
        nodes["v0v_R"],
        nodes["in1_L"],
        {"rule": "pairwise_bernoulli", "p": 0.4},
        {"weight": W_V0V_IN1, "delay": 3.0},
    )
    nest.Connect(
        nodes["v0d_L"],
        nodes["rg_f_R"],
        {"rule": "pairwise_bernoulli", "p": 0.4},
        {"weight": W_V0D_RGF, "delay": 3.0},
    )
    nest.Connect(
        nodes["v0d_R"],
        nodes["rg_f_L"],
        {"rule": "pairwise_bernoulli", "p": 0.4},
        {"weight": W_V0D_RGF, "delay": 3.0},
    )


def add_cut(
    nodes, stdp=False, stdp_cut=None, relay=False, relay_cut=None, relay_delay=0.1, cut_delay=1.0
):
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
            nest.Connect(
                target,
                nodes[f"rg_e_{s}"],
                {"rule": "pairwise_bernoulli", "p": 0.35},
                {"synapse_model": model, "weight": CUT_W, "delay": delay},
            )
            pools[s].append(pg)
    return pools


def add_ia(nodes):
    for s in SIDES:
        nest.Connect(
            nodes[f"ia_e_pg_{s}"],
            nodes[f"rg_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IA_WEIGHTS["w_hom"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ia_f_pg_{s}"],
            nodes[f"rg_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IA_WEIGHTS["w_hom"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ia_e_pg_{s}"],
            nodes[f"m_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IA_WEIGHTS["w_hom"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ia_f_pg_{s}"],
            nodes[f"m_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IA_WEIGHTS["w_hom"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ia_e_pg_{s}"],
            nodes[f"ia_in_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IA_WEIGHTS["w_in"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ia_f_pg_{s}"],
            nodes[f"ia_in_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IA_WEIGHTS["w_in"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ia_in_e_{s}"],
            nodes[f"m_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IA_WEIGHTS["w_ant"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ia_in_f_{s}"],
            nodes[f"m_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IA_WEIGHTS["w_ant"], "delay": 1.0},
        )


def add_ib(nodes):
    for s in SIDES:
        nest.Connect(
            nodes[f"ib_e_pg_{s}"],
            nodes[f"ib_in_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IB_WEIGHTS["w_in"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ib_f_pg_{s}"],
            nodes[f"ib_in_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IB_WEIGHTS["w_in"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ib_in_e_{s}"],
            nodes[f"m_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IB_WEIGHTS["w_mn"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ib_in_f_{s}"],
            nodes[f"m_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IB_WEIGHTS["w_mn"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ib_in_e_{s}"],
            nodes[f"rg_f_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IB_WEIGHTS["w_rg"], "delay": 1.0},
        )
        nest.Connect(
            nodes[f"ib_in_f_{s}"],
            nodes[f"rg_e_{s}"],
            {"rule": "pairwise_bernoulli", "p": 0.4},
            {"weight": IB_WEIGHTS["w_rg"], "delay": 1.0},
        )

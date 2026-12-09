import argparse
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "osmesa")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
import pandas as pd
from t2xcpg.cpg.sim import run
from t2xcpg.analysis.logs import write_h5


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Bilateral ankle CPG + MuJoCo rat hindlimb")
    p.add_argument(
        "--sim-time", type=float, default=5.0, help="simulated time in seconds (default 5)"
    )
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out", default="runs/latest", help="output directory for logs and video")
    p.add_argument("--render", action="store_true", help="also render the run to <out>/render.mp4")
    p.add_argument(
        "--camera",
        default="oblique_view",
        help="MuJoCo camera name, or 'free' for the free camera",
    )
    p.add_argument(
        "--start",
        choices=("bs", "dc"),
        default="bs",
        help="one-time start: biological BS kick (default) or the original DC kick",
    )
    p.add_argument(
        "--bs-kick-rate",
        type=float,
        default=200.0,
        help="BS rate on the leading flexor during the BS kick (Hz)",
    )
    p.add_argument("--bs-kick-ms", type=float, default=60.0, help="kick duration (ms)")
    p.add_argument("--stdp", action="store_true", help="enable STDP on CUT->RG-E and BS->RG-E/F")
    p.add_argument(
        "--lambda-bs",
        type=float,
        default=0.001,
        help="BS-STDP learning rate (reference 0.001). The injury protocol needs 0.02 to restore the injured side; see the design doc",
    )
    p.add_argument(
        "--wmax-bs",
        type=float,
        default=9.0,
        help="BS-STDP ceiling in pA; the reference value is 30, the demonstration caps just above the intact 8 pA weight",
    )
    p.add_argument(
        "--alpha-bs",
        type=float,
        default=0.95,
        help="BS-STDP depression/potentiation balance (reference 0.95). The injury protocol uses 0.2: at 0.95 the intact side depresses and restoration is impossible",
    )
    p.add_argument(
        "--decoder-bias",
        type=float,
        default=0.0,
        help="constant added to the ankle extensor (SOL) drive before clipping; shifts the ankle posture without touching the passive joint dynamics",
    )
    p.add_argument(
        "--no-bs-per-target",
        dest="bs_per_target",
        action="store_false",
        help="use one shared parrot relay per BS unit instead of one per BS-unit/target pair (changes the BS input statistics)",
    )
    p.add_argument("--resolution", type=float, default=0.1, help="NEST resolution (ms)")
    p.add_argument("--bs-delay", type=float, default=0.1)
    p.add_argument("--relay-delay", type=float, default=0.1)
    p.add_argument("--cut-delay", type=float, default=1.0)
    p.add_argument(
        "--injury-side",
        choices=("L", "R", "both", "none"),
        default="none",
        help="BS->RG projections to weaken; 'both' injures all BS loops",
    )
    p.add_argument(
        "--injury-fraction",
        type=float,
        default=0.1,
        help="remaining BS->RG weight after injury (default 0.1)",
    )
    p.add_argument(
        "--injury-time",
        type=float,
        default=0.0,
        help="time of the weight drop in seconds; 0 applies the injury at build time "
        "(ignored by --injury-mode prune, which always builds the pruned circuit)",
    )
    p.add_argument(
        "--injury-mode",
        choices=("weight", "prune"),
        default="weight",
        help="'weight' scales every BS->RG weight, 'prune' keeps only --injury-fraction of the BS->RG synapses",
    )
    p.add_argument(
        "--weights-snap-ms",
        type=float,
        default=1000.0,
        help="weight snapshot period for injury runs (ms)",
    )
    p.add_argument(
        "--phantom-trial",
        default=None,
        help="mocap trial CSV that drives the target-limb phantom (separate MuJoCo model)",
    )
    p.add_argument(
        "--phantom-ground-z",
        type=float,
        default=None,
        help="phantom belt height in the mocap lab frame (m); default from params",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    run_csv = os.path.join(args.out, "run.csv")
    run_h5 = os.path.join(args.out, "run.h5")
    # Long injury runs keep only the per-second weight snapshots.
    weights_csv = (
        os.path.join(args.out, "weights.csv") if args.stdp and args.sim_time <= 30.0 else None
    )
    snap_csv = (
        os.path.join(args.out, "weights_snap.csv")
        if (args.stdp or args.injury_mode == "prune") and args.injury_side != "none"
        else None
    )
    video = os.path.join(args.out, "render.mp4") if args.render else None
    summary = run(
        seed=args.seed,
        duration_ms=args.sim_time * 1000.0,
        out_csv=run_csv,
        start_mode=args.start,
        bs_kick_rate=args.bs_kick_rate,
        bs_kick_ms=args.bs_kick_ms,
        stdp=args.stdp,
        relay_bs=args.stdp,
        relay_cut=args.stdp,
        bs_per_target=args.bs_per_target and args.stdp,
        lambda_bs=args.lambda_bs,
        alpha_bs=args.alpha_bs,
        decoder_bias=args.decoder_bias,
        wmax_bs=args.wmax_bs,
        resolution=args.resolution,
        bs_delay=args.bs_delay,
        relay_delay=args.relay_delay,
        cut_delay=args.cut_delay,
        injury_side=None if args.injury_side == "none" else args.injury_side,
        injury_fraction=args.injury_fraction,
        injury_t_ms=args.injury_time * 1000.0,
        injury_mode=args.injury_mode,
        weights_csv=weights_csv,
        weights_snap_csv=snap_csv,
        weights_snap_ms=args.weights_snap_ms,
        video=video,
        camera=args.camera,
        phantom_trial=args.phantom_trial,
        phantom_ground_z=args.phantom_ground_z,
    )
    table = pd.read_csv(run_csv)
    write_h5(table, run_h5)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"logs: {run_csv} {run_h5}")
    return summary


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Single entry point: bilateral ankle SOL/TA CPG + MuJoCo rat hindlimb rig.

The CPG drives both ankles (SOL/TA); the rig supplies CUT, Ia and Ib feedback
from the model's own movement.  Every run writes the per-step log to CSV and
H5 (``run.csv`` / ``run.h5``), the plastic weights to ``weights.csv`` and, for
injury protocols, per-second weight snapshots to ``weights_snap.csv``.

Examples:
    python run.py --sim-time 5 --out runs/pi/baseline --render
    python run.py --sim-time 5 --stdp --out runs/pi/stdp
    python run.py --sim-time 120 --stdp --injury-side L --injury-time 3 \\
        --out runs/pi/injury
"""
import argparse
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "osmesa")
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import pandas as pd  # noqa: E402

from model.bilateral import run  # noqa: E402
from model.logio import write_h5  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sim-time", type=float, default=5.0,
                   help="simulated time in seconds (default 5)")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out", default="runs/latest",
                   help="output directory for logs and video")
    p.add_argument("--render", action="store_true",
                   help="also render the run to <out>/render.mp4")
    p.add_argument("--camera", default="oblique_view",
                   help="MuJoCo camera name, or 'free' for the free camera")
    p.add_argument("--start", choices=("bs", "dc"), default="bs",
                   help="one-time start: biological BS kick (default) or the "
                        "original DC kick")
    p.add_argument("--bs-kick-rate", type=float, default=200.0,
                   help="BS rate on the leading flexor during the BS kick (Hz)")
    p.add_argument("--bs-kick-ms", type=float, default=60.0,
                   help="kick duration (ms)")
    p.add_argument("--stdp", action="store_true",
                   help="enable STDP on CUT->RG-E and BS->RG-E/F")
    p.add_argument("--lambda-bs", type=float, default=0.001,
                   help="BS-STDP learning rate (reference 0.001). The injury "
                        "protocol needs 0.02 to restore the injured side; see "
                        "the design doc")
    p.add_argument("--wmax-bs", type=float, default=9.0,
                   help="BS-STDP ceiling in pA; the reference value is 30, the "
                        "demonstration caps just above the intact 8 pA weight")
    p.add_argument("--alpha-bs", type=float, default=0.95,
                   help="BS-STDP depression/potentiation balance (reference "
                        "0.95). The injury protocol uses 0.2: at 0.95 the intact "
                        "side depresses and restoration is impossible")
    p.add_argument("--decoder-bias", type=float, default=0.0,
                   help="constant added to the ankle extensor (SOL) drive before "
                        "clipping; shifts the ankle posture without touching the "
                        "passive joint dynamics")
    p.add_argument("--no-bs-per-target", dest="bs_per_target",
                   action="store_false",
                   help="use one shared parrot relay per BS unit instead of one "
                        "per BS-unit/target pair (changes the BS input statistics)")
    p.add_argument("--resolution", type=float, default=0.1,
                   help="NEST resolution (ms)")
    p.add_argument("--bs-delay", type=float, default=0.1)
    p.add_argument("--relay-delay", type=float, default=0.1)
    p.add_argument("--cut-delay", type=float, default=1.0)
    p.add_argument("--injury-side", choices=("L", "R", "none"), default="none",
                   help="side whose BS->RG projection is weakened")
    p.add_argument("--injury-fraction", type=float, default=0.1,
                   help="remaining BS->RG weight after injury (default 0.1)")
    p.add_argument("--injury-time", type=float, default=0.0,
                   help="injury time in seconds; 0 applies it at build time")
    p.add_argument("--weights-snap-ms", type=float, default=1000.0,
                   help="weight snapshot period for injury runs (ms)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    run_csv = os.path.join(args.out, "run.csv")
    run_h5 = os.path.join(args.out, "run.h5")
    # The weight recorder stores every weight-change event; on long injury runs
    # that dominates memory, so only short runs keep the event log and the rest
    # rely on the exact per-second snapshots.
    weights_csv = (os.path.join(args.out, "weights.csv")
                   if args.stdp and args.sim_time <= 30.0 else None)
    snap_csv = (os.path.join(args.out, "weights_snap.csv")
                if args.stdp and args.injury_side != "none" else None)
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
        weights_csv=weights_csv,
        weights_snap_csv=snap_csv,
        weights_snap_ms=args.weights_snap_ms,
        video=video,
        camera=args.camera,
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

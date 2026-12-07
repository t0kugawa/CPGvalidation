# PI Backlog — Post-Bilateral Requests

- **Date:** 2026-12-06
- **Status:** open; four tasks requested by the PI after the bilateral model was validated.
- **Related:** `2026-12-05-ankle-sol-ta-cpg-design.md` (approved design, D1–D23).

This file records the four new PI tasks and the known open issues. Design detail for the
tasks lives in the separate document `2026-12-06-pi-tasks-design.md`.

## 1. Motor Cortex rework (biological start)

**PI intent (verbatim):** the biological brain has no separate circuit to the leading leg;
the initial cortical push should pass through temporary increased activity on the
leading-leg flexor via a BS synapse, then stabilise into synchronous activity.

**Current implementation:** a one-time `+500 pA` step on `RG-F_L` plus `RG-E_R` for 60 ms
(D22). This is a direct current injection into the rhythm generator, not a cortical drive
through the brainstem.

**Proposed rework:** deliver the one-time kick as a temporary increase of the BS drive onto
the leading-leg flexor pathway (BS → flexor side), so the rhythm starts through the normal
brainstem route, then relaxes to the baseline synchronous BS activity.

**Acceptance / fallback:** the rework must match or beat the current bilateral results
(6 cycles per 5 s, SOL/TA correlation ≈ −0.55, contact ≈ 40%, no saturation blow-up). If it
stalls or is worse, keep the current implementation and record why.

## 2. Port STDP synapses from `cpg_2legs_fast`

**PI intent:** reimplement the STDP synapses that are present in `cpg_2legs_fast` in our
model.

**Reference:** `tinycpg/cpg_2legs_fast.py` at git HEAD (`t2xcpg` lineage) contains the STDP
definitions. The current model deliberately uses static synapses only (design constraint 5);
this task lifts that restriction for the specific projections that use STDP in the reference.

**Open:** which projections carry STDP in the reference, and whether the PI wants the same
pairing windows / rates or a simplified port. To be resolved in the task design doc.

## 3. Fit the rat distribution in `data/`

**PI intent:** build a plot showing that the model "fits" the rat distribution in the
`data` folder.

**What is actually in `data/`:**

- `data/rat-sci-locomotion-main/` — Danner et al. 2023, *Spinal control of locomotion
  before and after spinal cord injury* (Experimental Neurology 368:114496).
  - `data/*/*.xlsx` — raw footprint data per session.
  - `data/df_raw.h5` — raw table with metadata (currently a Git-LFS pointer, payload not
    fetched).
  - `data/df_phases.h5` — processed table with phase differences, locomotion parameters and
    gait classification (also an LFS pointer).
  - Analysis code: `calc_phases.py`, `classify_gait.py`, `Analysis.ipynb`.
- `data/zenodo/` — Fujiki et al. 2026, *Spatial and temporal modulation of intra-limb
  coordination in kinematic synergies during hindlimb split-belt treadmill walking in rats*
  (Scientific Reports).
  - `DatasetMotionCaputure/Rat{A..E}/Rat*_x{1.50,1.75,2.00}_{L,R}fast/*.csv` — 3D marker
    trajectories at 500 Hz for IC, GT, KN, EA, MH (left/right), corrected knee positions.
  - `DatasetStatisticalAnalysis/StatisticalDataTable.csv` — duty factor, double support
    time, stride length, step length, and synergy contribution rates per cycle.
  - `*TemporalSynergy{1,2}Table.csv` — 300-point temporal synergy components over phase
    [0, 2π).
  - `*SpatialSynergy{1,2}Table.csv` — four spatial components (pelvis, thigh, shank, foot).

**Blocked:** the PI must say which parameters to compare and in what format. Candidate
comparisons: duty factor, double support time, stride/step length, ankle angle range, or the
temporal synergy shape. The model currently records joint angles and contacts, so duty
factor and ankle kinematics are directly comparable; synergy comparison needs the model's
pelvis/thigh/shank/foot angles.

## 4. STDP restores the circuit after injury

**PI intent:** show that STDP restores the circuit after injury. The main injury is
disruption of the BS↔half-centre connection (reduce `P` or `W` depending on the NEST
implementation). Find realistic literature values for this connection and run a restoration
experiment.

**Current implementation:** BS is a Poisson drive (45 generators × 60 Hz × 8 pA) onto RG.
"Disrupting the BS↔half-centre connection" therefore means reducing the connection
probability or weight of the BS→RG projection.

**Open:** literature values for the intact and injured BS→CPG connection strength, the
injury protocol (partial vs complete), the recovery criterion, and whether STDP alone is
allowed to restore the rhythm or whether residual BS drive is required.

## Known open issues (from bilateral validation)

1. **Ankle saturation.** Resolved by widening the joint range to `[-0.25, 2.00]` rad
   (D24): the model ankle now moves 2.26 rad (rat 2.2) instead of clipping. The remaining
   issue is the *timing* of the ankle within the cycle (stance-aligned r 0.16-0.38).
2. **L/R MN asymmetry.** Open-loop MN rates differ (~33 vs 26 Hz). The closed loop hides it,
   but the asymmetry should be removed or explained.
3. **Low RG rate.** RG fires at ~1.5 Hz, which forced the V-cell relay gain to 8. A higher
   intrinsic RG rate would make the relay less extreme.
4. ~~**Temporary vs repo code.**~~ Resolved: the harness is now `t2xcpg/cpg/sim.py`, and
   `run.py` / `generate_plots.py` are the single entry points with CSV+H5 logs.
5. **Stale skeleton.** `t2xcpg/` is an incomplete skeleton and `t2xcpg/ia.py`, `t2xcpg/ib.py`
   are empty placeholders; consolidate or remove later.

## Status (2026-12-06, end of day)

| Task | Status | Outcome |
|---|---|---|
| 1. Motor Cortex through BS | done | BS-200 kick (200 Hz, 60 ms on the leading flexor) matches or beats the DC start: corr -0.625/-0.621, 6/6 cycles, duty 0.353/0.376. |
| 2. STDP port | done | CUT→RG-E and BS→RG-E/F plastic, per-target parrot relay keeps the BS Poisson statistics; 5 s gait unchanged, weights bounded (BS 8.0→8.1, CUT 30.0→30.6). |
| 3. Rat comparisons | done | Four comparisons implemented and plotted with one consistent definition: duty 0.60/0.56 vs rat 0.66/0.68, speed 91/87 vs 102/99 mm/s, synergy 1 |r| ≈ 0.96. Cadence (0.68 vs 0.99 s) and ankle timing remain the gaps. |
| 4. Injury restoration | done | `recovery60`: injured BS→RG restores from 10% to 0.99 (E) / 0.92 (F) of intact in 60 s; the injured side stops being silent and `corr_LR` returns to -0.47 (static control: 10%, silent 57%, -0.18). |

Entry points: `python run.py ...` and `python generate_plots.py <run dir>`. See
`2026-12-06-pi-tasks-design.md` §4.4–4.6, §5.4–5.5, §6.4–6.5 for the evidence.

Legacy PERSONA files (`personalize.py`, `make_clear_figures.py`, `run_12h.sh`) still exist
but belong to the previous project phase; they import the absent `persona` package and no
longer match `run.py`. They are not entry points for this model.

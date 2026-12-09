# PI Tasks — Design (Motor Cortex, STDP, Rat Fit, Injury Recovery)

- **Status:** draft, awaiting PI answers to the open questions in §7.
- **Date:** 2026-12-06
- **Related:** `2026-12-05-ankle-sol-ta-cpg-design.md` (approved model, D1–D23),
  `2026-12-06-pi-backlog.md` (task list and known issues).

## 1. Objective

Implement the four tasks the PI requested after the bilateral model was validated, without
changing the approved single-leg/bilateral architecture beyond what each task requires:

1. Replace the direct-current "Motor Cortex" kick with a biological start through the
   brainstem (BS) drive to the leading-leg flexor.
2. Port the STDP synapses used in `cpg_2legs_fast` into this model.
3. Show that the model reproduces the rat parameter distribution in `data/`.
4. Show that STDP restores the rhythm after a BS↔half-centre injury.

Task 3 is blocked on the PI's choice of parameters and plot format (§5). Tasks 1, 2 and 4
can proceed in that order, because task 4 depends on the STDP port from task 2.

## 2. Current model facts that constrain the design

- BS is already side-specific: `bs_e_{L,R}` and `bs_f_{L,R}`, each 45 Poisson generators at
  60 Hz, connected all-to-all to the same-side RG with `w = 8 pA`, `delay = 0.1 ms`
  (`closed_loop_bilateral.py`, `connect_core`).
- The current start is a one-time DC step: `+500 pA` on `RG-F_L` and `RG-E_R`, 0–60 ms
  (D22). This is the "separate circuit to the leading leg" the PI wants removed.
- Synapses are static (`static_synapse`). No STDP anywhere in the current model.
- Bilateral coupling is a V-cell relay (D19, D21) plus Renshaw cells (D20, D23).
- The model is validated on 5 s runs: 6 cycles per leg, SOL/TA correlation ≈ −0.55,
  contact ≈ 40%, no saturation blow-up.

## 3. Task 1 — Motor Cortex through the BS

### 3.1 PI intent

The biological brain has no separate circuit to the leading leg. The initial cortical push
should appear as temporary increased activity on the leading-leg flexor, delivered through a
BS synapse, and then the system should stabilise into synchronous (bilateral, balanced) BS
activity.

### 3.2 Proposed implementation

1. Remove the DC kick (`kick_l`, `kick_r`) and the separate motor-cortex drive.
2. Keep the existing BS→RG-F_L synapse and transiently increase its drive for 60 ms:
   - preferred: raise the `bs_f_L` Poisson rate from 60 Hz to `KICK_RATE_HZ` for
     `0 ≤ t < 60 ms`, then return to 60 Hz. NEST `poisson_generator` supports a time-varying
     `rate_times`/`rate_values` schedule, so no extra circuit is introduced;
   - fallback: a second, short-lived BS pool with the same BS→RG weight, active only during
     the kick.
3. Do not touch the right side. The commissural V-cell relay converts the left flexor start
   into the bilateral pattern.
4. Tune `KICK_RATE_HZ` (start at 200 Hz, 60 ms) so the first cycle matches the current DC
   kick. This is a one-time start, not a timer.

### 3.3 Acceptance and fallback

- Same or better than the current bilateral run: 6 cycles per 5 s, SOL/TA correlation
  ≤ −0.5, contact 35–45%, no ankle saturation blow-up, left/right alternation preserved.
- If the BS-only kick stalls or is worse, keep the current DC implementation and record the
  comparison in the design doc. This is the PI's explicit fallback.

### 3.4 Open question

"Stabilise into synchronous activity" is ambiguous. Two readings:

- **BS reading (proposed):** after the kick the two BS pools return to the same 60 Hz and the
  network settles into its normal stable pattern.
- **Gait reading:** the two legs should settle into in-phase (synchronous) stepping. This
  would contradict the validated anti-phase bilateral pattern and needs a separate decision.

### 3.5 Result

`start_mode="bs"`, `bs_kick_rate=200`, `bs_kick_ms=60`, 5000 ms, seed 3:

| Metric | DC baseline | BS-200 kick |
|---|---|---|
| SOL/TA corr L | -0.52 | -0.625 |
| SOL/TA corr R | -0.61 | -0.621 |
| cycles L / R | 6 / 6 | 6 / 6 |
| contact duty L / R | 0.43 / 0.38 | 0.353 / 0.376 |
| corr_LR (leg drives) | -0.37 | -0.525 |
| ankle corr L/R | -0.13 | -0.231 |

The biological BS start matches or beats the DC kick, so it is adopted. Kick rates 400 Hz
and 800 Hz were worse (see `runs/pi/bs_kick_*.csv`).

## 4. Task 2 — STDP port

### 4.1 Reference implementation (`tinycpg/cpg_2legs_fast.py`)

NEST `stdp_synapse` with:

| Parameter | Value |
|---|---|
| `tau_plus` | 20.0 ms |
| `lambda` | 0.001 |
| `alpha` | 0.95 |
| `mu_plus` | 0.4 |
| `mu_minus` | 0.4 |
| `Wmax` | 120 pA (CUT), 30 pA (BS), 10 pA (Ia) |

Plastic projections in the reference:

| Projection | p | Initial weight | Wmax | Notes |
|---|---|---|---|---|
| CUT → RG-E | 0.5 | lognormal, mean 22 pA | 120 | main plastic cutaneous drive |
| BS → RG-E | 0.5 | lognormal, mean 22 pA | 30 | capped so tonic BS stays subthreshold |
| BS → RG-F | 0.5 | lognormal, mean 22 pA | 30 | same cap |
| Ia → RG-E/F | 0.5 | lognormal, mean 22 pA | 10 | optional (`--stdp-ia-rg`), not in our model |

### 4.2 Proposed port

- Use the same NEST `stdp_synapse` parameters (`tau_plus`, `lambda`, `alpha`, `mu`).
- Port CUT → RG-E, BS → RG-E and BS → RG-F. These are the projections that exist in our
  model and are plastic in the reference.
- Keep the current connection probability and weight scale as the initial condition
  (`CUT: p=0.35, w=30`; `BS: all-to-all, w=8`) and set `Wmax` in pA. This avoids a full
  re-calibration of the approved core; the STDP port is then a drop-in change of synapse
  model plus weight recorders.
- Do **not** add Ia → RG in this task: our Ia pathway deliberately has no Ia→RG projection
  (approved), and the reference makes it optional. Ask the PI before adding it.
- Log every plastic weight to CSV/H5 through NEST `weight_recorder` (one recorder per
  projection and side), so task 4 can plot the recovery trajectory.

### 4.3 Risks

- Tonic Poisson BS is not temporally correlated with RG spikes; STDP may drift weights
  without a clear pairing signal. The reference caps BS `Wmax` at 30 pA for this reason.
- CUT → RG-E STDP can potentiate during stance and distort the approved CUT gain. A
  validation run must compare the static and plastic models side by side.

### 4.4 Implementation finding: `poisson_generator` is per-target

NEST's `poisson_generator` emits an **independent** Poisson train on **each outgoing
connection**. Two spike recorders attached to the same generator see different trains
(213 vs 223 spikes in 2 s at 100 Hz). Consequences for this model:

- The approved "45 BS generators at 60 Hz, all-to-all to 100 RG" is therefore 4500
  independent trains, not 45 shared ones. The BS population has no common-mode
  component.
- `stdp_synapse` cannot take a device as its presynaptic node, so BS STDP requires a
  `parrot_neuron` relay.
- A **shared** relay (one parrot per BS unit, broadcasting to all RG) changes the input
  statistics to 45 correlated trains per pool. That degrades the gait consistently
  across seeds: `corr_L/R` about -0.1 to -0.2 instead of -0.6, contact duty about 0.5
  instead of 0.36, `corr_LR` about -0.28 instead of -0.52. Re-scaling the weight
  (`bs_w` 4-8 pA) and the probability (`p=0.35`, `w=22.9`) does not restore the direct
  values, so the difference is the input correlation structure, not the gain.
- A **per-target** relay (one parrot per BS-unit/target pair, `bs_per_target=True`)
  reproduces the direct model exactly, because each parrot still receives its own
  independent Poisson train. Seed 3, 5 s, BS-200 kick: `corr_L/R -0.644/-0.633`, 6/6
  cycles, duty 0.364/0.378, `corr_LR -0.505`, ankle corr -0.220, stride 0.061/0.060 m
  (direct baseline: -0.625/-0.621, 6/6, 0.353/0.376, -0.525, -0.231, 0.062/0.060).
  This is the adopted BS-STDP wiring: Poisson sources, no timer, gait unchanged.
- Parrot latency is exact (measured: output = input + connection delay), so the relay
  contributes only the configured delay.

Resolution scaling is not needed once the per-target relay is used.

### 4.5 Earlier measurement bug (corrected)

The first relay experiments used `relay_cut=False`, and `add_cut` then connected the
CUT projection from `rg_e` to itself (`w=30, p=0.35`, 1180 synapses) instead of from the
CUT Poisson pool. That self-excitation latched RG-E at about 4 kHz and invalidated the
early relay comparisons. After the fix the direct model reproduces the validated
baseline at every seed (1, 2, 3, 4) and the relay conclusions above hold.

### 4.6 Result (5 s, seed 3, BS-200 kick, per-target relay)

| Metric | Static baseline | STDP |
|---|---|---|
| SOL/TA corr L / R | -0.625 / -0.621 | -0.595 / -0.620 |
| cycles L / R | 6 / 6 | 6 / 6 |
| contact duty L / R | 0.353 / 0.376 | 0.353 / 0.371 |
| corr_LR | -0.525 | -0.509 |
| ankle corr L/R | -0.231 | -0.221 |
| stride L / R | 0.062 / 0.059 m | 0.062 / 0.059 m |

Plastic weights stay bounded over 5 s: BS 7.99 → 8.11 pA (E, L side), CUT 29.96 → 30.47 pA;
no runaway and no change of the gait. The per-target relay costs one extra parrot per
BS-unit/target pair (18 000 parrots in total) and a 5 s run takes about 127 s wall time.

## 5. Task 3 — Rat distribution fit (blocked)

### 5.1 What is in `data/`

- `data/rat-sci-locomotion-main/` — Danner et al. 2023, rat SCI locomotion.
  - `data/*/*.xlsx` — raw footprint sessions.
  - `data/df_raw.h5`, `data/df_phases.h5` — processed tables (currently Git-LFS pointers,
    payload not fetched). `df_phases.h5` contains phase differences, locomotion parameters
    and gait classification.
- `data/zenodo/` — Fujiki et al. 2026, split-belt treadmill, 5 rats.
  - 3D marker trajectories (IC, GT, KN, EA, MH) at 500 Hz.
  - `StatisticalDataTable.csv`: duty factor, double support, step length, stride length,
    synergy contributions (1525 cycles across all conditions; 490 tied-belt cycles are
    used as the reference).
  - Temporal (300-point) and spatial (4-component) synergy tables.

Measured tied-belt rat values from `rat_reference.locomotion_targets()` (n = 490):

| Parameter | Mean (L/R) | SD (L/R) |
|---|---|---|
| duty factor | 0.661 / 0.678 | 0.074 / 0.062 |
| double support (ms) | 169.4 / 168.3 | 73.2 / 69.5 |
| step length (mm) | 92.4 / 89.7 | 13.0 / 14.8 |
| stride length (mm) | 110.1 / 108.0 | 9.4 / 11.1 |

### 5.2 What the model records

`run.py` writes per control step (`DT = 10 ms`) to `run.csv` and the same table to
`run.h5`: `drive_E/F`, `ankle`, `knee`, `hip`, `foot_x/z`, `contact`, `cut`, `ia_e/f`,
`ib_e/f`, and the rates of `rg_e/f`, `m_e/f`, `v0d`, `v0v`, `in1`, `r_e` for both sides.
Duty factor, stride length, ankle waveform, phase relations and the segment-elevation
synergy are derived from this table by `t2xcpg/analysis/fit.py` — the plots never re-simulate.

### 5.3 Comparisons (PI chose all four)

1. **Duty factor distribution** — model `contact` vs rat `LH/RH_duty_factor`.
2. **Duty factor + stride length** — joint scatter of the two.
3. **Ankle waveform** — model ankle vs the ankle reconstructed from the zenodo markers.
4. **Temporal synergy** — model segment elevations vs `*TemporalSynergy*Table.csv`.

### 5.4 Implementation (`t2xcpg/analysis/fit.py`, `t2xcpg/analysis/reference.py`)

`t2xcpg/analysis/reference.py` reads the zenodo data only: tied-belt locomotion targets, the
per-cycle joint angles reconstructed from the IC/GT/KN/EA/MH markers of the 12 m/min tied
trials, and the published temporal/spatial synergy components.

`t2xcpg/analysis/fit.py` reads a run log (CSV or H5) and compares **the same quantities
measured the same way on both sides**:

- **Duty factor.** The published value (0.661 / 0.678, from footprints) is the ground
  truth. On the marker side the stance threshold is calibrated once so that the marker
  stance fraction equals the published duty (the calibrated threshold sits at
  `p5 + 0.22–0.23 * (p95-p5)` of the metatarsal-head height). The *same* threshold
  fraction is then applied to the model's `foot_z`. The raw contact-force fraction is
  **not** used: the rig's foot skims the belt between pressure pulses, so force
  underestimates stance (0.34 vs 0.56 kinematic).
- **Stride.** Body-frame foot excursion per cycle: for the rat, `MH_x - GT_x` (metatarsal
  head relative to the hip marker); for the model, `foot_x` (the pelvis is fixed). This
  reproduces the published rat stride (101 mm measured vs 110 mm published) and is the
  correct counterpart of the model's foot excursion. The published table value is not
  used directly because it is a footprint definition on a moving belt.
- **Cadence and speed.** Cycle period from the same cycle segmentation; implied speed =
  stride / period. The model has no moving belt, so the foot excursion per cycle is its
  "virtual" speed and this normalisation is the only fair comparison.
- **Phase.** Both sides are cut into cycles at stance onset: the model uses the logged
  contact force (> 0.5 N, gaps under 150 ms bridged), the rat uses the metatarsal-head
  marker crossing the calibrated low threshold.  Because the two duty factors differ
  (0.56-0.60 vs 0.66-0.68), a single normalised cycle compresses stance and swing
  differently; the ankle waveform is therefore also averaged **separately over the actual
  stance and swing phases** of every cycle (each normalised to 0-1).
- **Segment elevations.** With every hinge about +y, the model elevations are the
  negative cumulative joint angles (`pelvis = 0, thigh = -hip, shank = -hip-knee,
  foot = -hip-knee-ankle`); the model ankle in rat convention is `-ankle`.
- **Synergy.** Per-cycle PCA over the four elevation signals, temporal components averaged
  after sign alignment; compared to the rat tables with a sign flip and a circular shift
  allowed (both are arbitrary in PCA), reporting the best |r|.

### 5.5 Results (15 s showcase, seed 3, BS-200 kick, ankle range -0.25..2.00 rad,
rig limb rescaled to the rat means: 30.49 / 35.50 / 21.54 mm)

| Metric | Model L / R | Rat L / R |
|---|---|---|
| duty factor (kinematic, calibrated) | 0.583 / 0.576 | 0.661 / 0.678 |
| stride, body frame | 60.4 / 59.1 mm | 101.1 / 98.6 mm (p10-p90 92-110) |
| cycle period | 0.67 s | 0.99 s |
| implied speed | 90 / 88 mm/s | 102 / 99 mm/s |
| ankle r on one cycle axis (stance-aligned) | 0.29 / 0.15 | — |
| ankle r, actual stance phase | 0.90 / 0.96 | — |
| ankle r, actual swing phase | 0.95 / 0.80 | — |
| temporal synergy 1 \|r\| | 0.95 / 0.96 | — |
| temporal synergy 2 \|r\| | 0.77 / 0.77 | — |
| bilateral corr_LR | -0.52 | — |

Findings:

- **The "half-cycle shift" was a phase-normalisation artefact.** The two gait patterns have
  different duty factors (0.58 vs 0.67), so a single normalised cycle stretches stance and
  swing differently. Averaging the ankle separately over the actual stance and swing phases
  raises the correlation from 0.15-0.29 to **0.90-0.96 (stance) and 0.80-0.95 (swing)**.
  The ankle waveform is therefore not the weak point it looked like on the single axis.
- **The earlier "nothing matches" was mostly a comparison artefact.** Two definitions were
  wrong: duty was compared as contact force (model) against footprints (rat), and stride
  was compared as peak-to-peak foot travel (model) against the published footprint stride.
  With one calibrated kinematic duty rule and a body-frame stride, the model sits at ~87 %
  of the rat duty and ~88 % of its speed.
- **Limb size now matches the rat** (D26): the rig segments were 4-11 % longer than the
  reference mean. After rescaling, the bilateral correlation improves (-0.45 → -0.52),
  synergy 2 rises (0.56 → 0.77) and the stride shrinks slightly (64 → 60 mm).
- **Cadence is the remaining difference:** the model takes shorter, faster steps
  (0.67 s vs 0.99 s), so its stride is ~60 % of the rat's at nearly the same speed.
- **Duty/stride are rig-reference properties, not CPG outputs:** in this rig the hip and
  knee are servoed to a fixed procedural trajectory and only the ankle is CPG-driven, so
  the step length and duty are set by that reference. Closing the loop on the hip/knee is
  a conceptual change for the PI.

Plots: `runs/final15_scaled/plots/task3_*.png`; numbers:
`runs/final15_scaled/plots/task3_summary.txt`.

### 5.6 Parameter tuning (approved 2026-12-06)

5 s runs, one change at a time; "ankle mean" is the stance mean in the rat marker
convention (rat 0.97/1.24):

| configuration | corr L / R | corr_LR | ankle mean L / R | stance r L / R | stride |
|---|---|---|---|---|---|
| baseline, spring 0.65 | -0.57 / -0.58 | -0.52 | 1.92 / 1.93 | 0.94 / 0.94 | 54 mm |
| spring 1.15, 5 s | -0.57 / -0.61 | -0.49 | 1.64 / 1.57 | 0.93 / 0.80 | 59 mm |
| **spring 1.15, 15 s** | -0.49 / -0.50 | -0.39 | 1.6 / 1.5 | 0.38 / 0.46 | 45 mm |
| spring 1.20 | -0.44 / -0.44 | -0.22 | 0.94 / 1.46 | 0.24 / 0.69 | 50 mm |
| spring 1.25 | -0.30 / -0.43 | -0.34 | 0.88 / 1.39 | 0.35 / 0.79 | 48 mm |
| reference 1.0 Hz, hip 0.45, knee 0.40, spring 1.0 | -0.28 / -0.26 | -0.31 | 0.40 / 1.42 | -0.34 / -0.21 | 37 mm |

Findings (all changes reverted; the validated spring is 0.65):

- The absolute ankle offset is set by the **ankle spring reference**, not by the
  comparison method. Raising it to 1.20-1.25 puts the model inside the rat SD, but the
  bilateral anti-phase collapses (`corr_LR` -0.52 → -0.22). Spring 1.15 looks acceptable
  at 5 s but degrades at 15 s (`corr_LR` -0.39, stride 45 mm, synergy 2 ~0.5), so the
  apparent gain does not hold over a longer horizon.
- The **hip/knee reference** (frequency, amplitude) is tightly coupled to the CPG: the
  1.0 Hz / 0.45 / 0.40 attempt shrinks the stride to 37 mm and drops `corr` to -0.28.
- The **right side remains asymmetric** (stance r 0.80 and swing r -0.16 at 1.15 versus
  0.93/0.43 on the left); the R ankle excursion is also smaller (1.65 vs 1.97 rad).
  This is the known L/R MN asymmetry of the bilateral model (backlog issue 2).
- Remaining options if the absolute pose is required: (a) a constant offset in the ankle
  decoder (drive → angle) instead of the passive spring, so the pose moves without
  changing the joint dynamics; (b) a small multi-parameter search over the reference
  trajectory with a 15 s gait constraint rather than single guesses; (c) fix the L/R MN
  asymmetry first, since it distorts the right ankle comparison.

### 5.7 Decoder bias (option A, 2026-12-07)

A constant added to the SOL drive before clipping (`--decoder-bias`), so the ankle
posture moves without touching the passive joint dynamics.

| bias | corr L / R | corr_LR | ankle stance mean L / R | stance r L / R | stride |
|---|---|---|---|---|---|
| 0.00 (baseline) | -0.57 / -0.58 | -0.52 | 1.92 / 1.93 | 0.94 / 0.94 | 54 mm |
| 0.10 | -0.62 / -0.60 | -0.53 | 1.71 / 1.86 | 0.80 / 0.85 | 56 mm |
| 0.20 | -0.59 / -0.56 | -0.50 | 1.69 / 1.60 | 0.81 / 0.77 | 58 mm |
| 0.30 | -0.29 / -0.40 | -0.44 | 0.47 / 0.78 | -0.09 / 0.29 | 24 / 40 mm |
| 0.10, 15 s | -0.54 / -0.55 | -0.53 | **1.85 / 1.92** | 0.93 / 0.94 | 56 mm |

The 0.10–0.20 bias moves the pose at 5 s and even improves the short-window correlation,
but at 15 s the posture returns to 1.85/1.92, i.e. the effect washes out; 0.30 reaches the
rat band only by destroying the rhythm (stride 24 mm). The bias is therefore **not
adopted**; the option stays in the code (`decoder_bias`, default 0) and is documented as a
negative result.

Conclusion after range, spring, reference and decoder tests: with the hip/knee fixed by
design and a digitigrade foot loaded on the belt, the ankle's stance posture is set by the
foot/contact mechanics rather than by the CPG drive; the CPG-side knobs cannot move it
into the rat band without breaking the gait. The next levers would be the foot/contact
geometry or the SOL actuator strength, which are outside the ankle CPG and need the PI's
explicit approval.



## 6. Task 4 — STDP restores the circuit after injury

### 6.1 Literature basis

Shevtsova, Lockhart, Rybak, Magnuson & Danner (2025/2026), *Reorganization of spinal neural
connectivity following recovery after thoracic spinal cord injury*, bioRxiv
2025.05.17.654682 / eLife (PMC12139758):

- Acute hemisection is modelled by **eliminating brainstem drive to the ipsilesional lumbar
  compartment** (0% of intact).
- Recovery is modelled by restoring drive to the ipsilesional hind RG to **90% of its
  pre-injury strength** (together with 40% recovery of the injured long propriospinal
  connections).
- After contusion, brainstem drive is severely reduced and compensated by afferent input /
  intrinsic excitability; long propriospinal connections fall to 5%.
- The intact model sweeps brainstem drive α ≈ 0.1–1.1, giving 1–7 Hz.

Danner et al. 2023 (the `data/rat-sci-locomotion-main` dataset) is the experimental
counterpart of the same injury model.

### 6.2 Proposed injury/restoration protocol

1. **Intact baseline.** Run the plastic model (task 2) and log the stable BS→RG weight
   distribution and gait metrics.
2. **Injury.** Reduce every BS→RG projection on both sides (BS→RG-E and BS→RG-F, L and R):
   - primary mode (2026-12-08): delete synapses structurally — build only 10/20/30 % of each
     projection (`--injury-mode prune --injury-fraction p`, `pairwise_bernoulli`), i.e. a
     loss of terminals; STDP then has to strengthen the spared ones;
   - earlier variant: scale every BS→RG weight to 10 % of intact
     (`--injury-mode weight`), which keeps the number of synapses and only weakens them.
   Do **not** set the weight or the spared fraction to zero: with no BS input, STDP cannot
   potentiate and "restoration" would be impossible by construction.
3. **Recovery.** Continue the simulation with STDP enabled (no external change). Measure
   whether the BS→RG weights and the gait metrics return toward the intact values.
4. **Controls.**
   - injury with STDP disabled (no recovery expected);
   - intact with STDP enabled (no drift expected).
5. **Restoration criterion.** Recovered BS→RG weight ≥ 90% of intact on every injured
   projection (the literature value from Shevtsova et al.) and recovery of the gait metrics
   (cycle frequency, SOL/TA correlation, contact fraction) to within 10% of intact.

### 6.3 Risks

- STDP is unsupervised and may potentiate the wrong (flexor vs extensor) BS pathway.
- If the injured side is silent, the commissural coupling may mask the deficit; the
  experiment must report per-side metrics, not only the bilateral average.
- A 5 s run may be too short for measurable STDP; the recovery run needs a longer horizon
  (e.g. 60–120 s) while keeping the 5 s gait validation separate.

### 6.4 PI decision on the protocol horizon (2026-12-06, follow-up)

The reference learning rate (`lambda=0.001`) recovers the injured BS→RG weight to only
~22% (E) and ~13% (F) of intact after 21 s, and the growth decelerates; extrapolating
gives ~130 s to 90% for E and ~400 s for F. The PI's instruction: **extend the simulated
time** and **treat STDP as an abstract plasticity rule** — "recovery in reality takes
weeks; we may play with the STDP parameters just to show that plasticity at these CPG
sites restores activity after injury, without claiming biological realism." Static and
STDP runs stay separate modes.

Implementation: `lambda_bs=0.02`, `alpha_bs=0.2` and `Wmax_BS=9 pA` (a ceiling just above
the intact 8 pA weight, so the restored projection cannot run away to the reference 30 pA
and destroy the gait). CUT STDP keeps the reference `lambda=0.001`. Protocol: 60 s, injury
at 3 s, per-second exact weight snapshots (`weights_snap.csv`).

Bilateral injury (2026-12-07): the task is damage to every BS loop, not one side, so the
injury now scales BS→RG-E and BS→RG-F on both sides to the same remaining fraction. The
`p` variant stays available as a structural control only, because STDP cannot recreate
deleted synapses. `--injury-time` is the moment of the weight drop: `0` applies it at build
time (the run starts injured), a positive value leaves that many seconds of intact walking
for a before/after baseline. The delivered 60 s artifact uses `--injury-time 3`, so the
first 3 s are the intact baseline and the drop is visible; the 60 s result in §6.5 is the
earlier unilateral protocol.

Parameter search (8 s runs, injury at 2 s, per-target relay, Wmax 9):

| lambda | alpha | injured weight at 8 s | intact weight at 8 s | recovery slope |
|---|---|---|---|---|
| 0.003 | 0.95 | 0.87 | 7.82 | 0.05 pA/s |
| 0.010 | 0.50 | 1.15 | 7.91 | 0.07 pA/s |
| 0.010 | 0.20 | 1.28 | 8.22 | 0.07 pA/s |
| 0.020 | 0.20 | 2.27 | 8.54 | 0.29 pA/s → 90% in ~17-25 s |

The decisive parameter is `alpha`: at the reference 0.95 the **intact** side depresses
during the protocol (8.0 → 5.6 pA in 60 s), so the injured/intact ratio stays near 0.1 and
no restoration is possible. At `alpha=0.2` potentiation dominates, the intact side stays at
8.2-8.5 pA, and the injured side restores at ~0.29 pA/s.

Structural protocol (2026-12-08, `--injury-mode prune`): the lesion is applied when the
network is built, so the run starts injured and STDP acts from t=0 (no intact baseline inside
the run). Only `p·4500` synapses exist per projection (`p` = 0.1/0.2/0.3), each starting at
`w=8 pA`. The ceiling scales with the lesion, `Wmax_bs = 1.1·8/p` (30/45/90 pA), so that
`Σw` can physically reach the intact `4500·8 pA`; `lambda=0.02` and `alpha=0.2` are shared by
all conditions. `--injury-time` is ignored in this mode. The acceptance metric is
`Σw / (4500·8)`, not the per-synapse weight. The structural experiment is reported on its own
and is not validated against the rat dataset.

### 6.5 Results

- `runs/pi/injury24` (reference rate, 24 s, old narrow ankle range): the injured side
  recovers only to 22% (E) / 13% (F) of intact; the gait does not recover (injured side
  silent ~60%, contralateral anti-phase correlation decays to -0.02).
- `runs/pi/injury60` (lambda 0.01, alpha 0.95, 60 s): the **intact** side depresses from
  8.0 to 5.6 pA because the reference depression/potentiation balance is unfavourable for
  tonic Poisson BS; the injured/intact ratio stays at 0.10 and no restoration is possible.
- **Delivered protocol** `runs/pi/recovery60` (lambda_bs 0.02, alpha_bs 0.2, Wmax_BS 9 pA,
  injury at 3 s, 60 s):

  | quantity | before injury | 60 s after injury |
  |---|---|---|
  | BS->RG-E injured (L) | 8.00 pA | 8.78 pA |
  | BS->RG-F injured (L) | 8.00 pA | 8.17 pA |
  | intact side (R, E/F) | 8.00 / 8.00 | 8.84 / 8.85 |
  | injured / intact ratio (E, F) | 1.00 | **0.99 / 0.92** |
  | silent fraction, injured side | 0.15 | 0.15 (static control 0.57) |
  | bilateral correlation corr_LR (40-60 s) | -0.46 | -0.47 (static control -0.18) |

  Both plastic projections cross the 90 % restoration line (E at ~45 s, F at ~55 s), the
  injured side's motoneurons stop being silent, and the anti-phase bilateral correlation
  returns. `runs/pi/injury60_static` is the no-STDP control: the weight stays at 10 %, the
  injured side is silent 57 % of the time and `corr_LR` stays at -0.18.

  The gait is not identical to the intact model: the per-side SOL/TA correlation reaches
  -0.43 instead of -0.60 and the cycle is slower while the weights asymptote at 9 pA, i.e.
  the restoration is functional, not perfect.

- 15 s showcase (`runs/final15`, reference STDP, no injury): stable rhythm, 21/22 cycles,
  `corr_L/R -0.51/-0.51`, `corr_LR -0.45`, ankle range 2.25 rad (L) / 1.30 rad (R). With
  the wide ankle range the reference-rate STDP slightly depresses the BS weight
  (8.0 → 7.84 pA in 15 s) and the per-side correlation decays from -0.61 to -0.42; the
  static model remains the gait-quality reference.

- Bilateral showcase `runs/final60_full` (all four BS→RG projections at 10 %, injury at 3 s,
  `lambda_bs=0.02`, `alpha_bs=0.2`, `Wmax_BS=9 pA`, 60 s, phantom replay in the same run):
  BS→RG-E goes 8.26 → 1.12 → 8.79 pA and BS→RG-F 8.13 → 0.82 → 8.21 pA, so both projections
  cross the 90 % line (E at ~32 s, F at ~50 s) and end just above the intact 8 pA. The gait
  collapses with the weight drop and returns: SOL/TA correlation −0.56/−0.62 (0.5-3 s) →
  −0.14/−0.15 (3-20 s) → −0.49/−0.39 (40-60 s), contact duty 0.31/0.38 → 0.19 → 0.32/0.34.
  In the 45-60 s window the model is back to its own healthy phenotype (stride 51.6/52.7 mm,
  speed 78/80 mm/s, ankle best |r| 0.74/0.68, synergy 1/2 0.95/0.96 and 0.74/0.87), not to
  the rat's. Because `report2`/`report4` compare the whole trial, their numbers include the
  3-25 s transient and do not describe the recovered state; `plots.py --window 45:60` writes
  `report5_window_comparison.png` (rat, phantom and model side by side) and
  `report6_window_activity.png` for the presentation set in `runs/presentation/`.
- The 15 s variant of the same protocol (`runs/final15_full`, injury at build time) reaches
  only 56 % / 34 % of intact and the gait keeps degrading, so 15 s is too short for the
  restoration claim; it is kept only as the short-format illustration.

The recovery figure is produced by `plots.py` (`report3_recovery.png`) from
`weights_snap.csv` and `run.csv` alone.  The 60 s protocol was run before the limb rescale
(D26), so its absolute gait numbers are from the previous rig; the weight restoration
itself is independent of the limb size. For a bilateral run the recovery panel plots
`mean(L,R)/intact` per BS→RG-E/F projection; the L/R ratio panel is kept for unilateral
runs, where it remains the meaningful quantity.

### 6.6 Structural lesion: pruning to 10/20/30 % of the BS→RG synapses (2026-12-08)

The PI redefined the injury: first physically remove synapses, then restore the connection
by weight growth on the survivors. The network is built with only a fraction `p` of every
BS→RG-E/F projection (`--injury-mode prune --injury-fraction p`, `pairwise_bernoulli` on all
four loops), so the lesion is a loss of terminals applied at t=0; STDP acts from the first
spike. The ceiling scales with the lesion, `Wmax_bs = 1.1·8/p` pA (30/45/90 pA for
p=0.3/0.2/0.1), because the surviving synapses must be able to carry the intact total
conductance `4500·8 = 36000 pA`; `lambda_bs=0.02` and `alpha_bs=0.2` are shared by all
conditions. Runs are 120 s with per-second weight snapshots; the no-STDP controls are 20 s
runs with the same pruning. The acceptance metric is the total drive `Σw / 36000 pA`, not
the per-synapse weight. This experiment is reported on its own and is **not** validated
against the rat dataset.

| spared | n | w start → end | drive end | 90 % at | corr E/F (60-120 s) | duty |
|---|---|---|---|---|---|---|
| 30 % | 1350 | 8.0 → 29.5 pA | 1.11 | 19 / 22 s | −0.21 / −0.23 | 0.33 / 0.34 |
| 20 % | 900 | 8.0 → 44.4 pA | 1.11 | 19 / 21 s | −0.24 / −0.25 | 0.31 / 0.33 |
| 10 % | 450 | 8.0 → 89.0 pA | 1.11 | 14 / 15 s | −0.22 / −0.25 | **0.05 / 0.08** |

Controls without STDP keep `w = 8 pA` and therefore `Σw = p·36000 pA`; their SOL/TA
correlation is −0.36/−0.40 (p=0.1), −0.37/−0.38 (p=0.2) and −0.38/−0.40 (p=0.3), duty
0.33/0.30, 0.22/0.24 and 0.24/0.24, silent-bin fraction 36 %, 32 % and 26-28 % (against 1-3 %
after recovery).

Interpretation. STDP returns the total conductance of every lesioned projection to 100 % of
intact within 14-22 s, and the ceiling stops it at 111 %; this is the restoration the task
asks for. At 30 % and 20 % the gait survives the recovery (duty 0.31-0.34, SOL/TA
−0.21…−0.25). At 10 % the conductance is restored but the pattern fails: all four MN drives
lock at ~0.55, the left ankle is held near plantarflexion (mean 0.07 rad, range 0.55 rad over
60-90 s) and stance duty falls to 0.05/0.08, while the bilateral correlation turns positive
(+0.22, i.e. co-activation). The same lesion **without** STDP still walks (duty 0.33/0.30,
SOL/TA −0.36/−0.40, `corr_LR` −0.23), so the failure is caused by the restoration itself: 450
synapses must carry 11× the intact weight (89 pA per synapse), so every BS spike delivers a
large synchronous EPSP and the RG cells fire tonically instead of alternating.

The lesion therefore has a working range: down to 20 % of the terminals the CPG can be
restored by weight growth; at 10 % the survivors cannot carry the same total conductance
without destroying the pattern. The no-STDP controls also show that the lesion alone does not
silence the CPG (silent bins 26-36 % against 1-3 % after recovery), so the gait is not the
readout of recovery here — the readout is `Σw`.

Figures: `plots.py --prune-compare runs/prune_p10_120 runs/prune_p20_120 runs/prune_p30_120
--prune-controls runs/prune_ctrl_p10 runs/prune_ctrl_p20 runs/prune_ctrl_p30` writes
`runs/prune_experiment/prune_recovery.png` (drive, spared-synapse weight, SOL/TA
correlation, duty) and each run's `report3_recovery.png`.

## 7. Decisions (PI answers, 2026-12-06)

1. **Task 1 — synchronous activity:** balanced bilateral BS. After the kick both BS pools
   return to 60 Hz and the network keeps the approved anti-phase leg pattern. No change to
   D22's anti-phase target.
2. **Task 2 — STDP scope:** port CUT→RG-E and BS→RG-E/F only. Do not add Ia→RG in this
   task; the approved Ia pathway has no Ia→RG projection.
3. **Task 2 — initial weights:** keep the current weights (CUT `p=0.35, w=30`; BS
   all-to-all, `w=8`) as the STDP initial condition, with `Wmax` in pA. No full
   re-calibration.
4. **Task 3 — comparisons:** do all four: duty factor, duty factor + stride length, ankle
   waveform, and temporal synergy. The synergy panel requires logging pelvis/thigh/shank/
   foot angles from the rig.
5. **Task 4 — injury:** partial injury, BS→RG weight reduced to 10% of intact on one side.
   STDP must potentiate it back to ≥ 90% of intact.
6. **Task 4 — horizon and STDP parameters:** extend the simulated time; STDP is an
   abstract plasticity rule (real recovery takes weeks), so the parameters may be tuned to
   demonstrate restoration. Static and STDP remain separate modes. Adopted for the
   protocol: `lambda_bs=0.02`, `alpha_bs=0.2`, `Wmax_BS=9 pA`, 60 s (see §6.4).

### 7.1 Deliverables

- `run.py` — the single entry point (static or `--stdp`, BS or DC start, optional injury,
  optional render). Writes `run.csv`, `run.h5`, `summary.json`, and for plastic runs
  `weights.csv` (short runs) / `weights_snap.csv` (injury runs).
- `generate_plots.py` — the single plotting entry point; reads only the logs and writes
  the Task 3 figures, STDP weight traces and the injury recovery figure. `--window START:END`
  adds a windowed comparison (`report5`, `report6`), used for the recovered 45-60 s window.
  `--prune-compare RUN... [--prune-controls RUN...]` draws the structural-lesion experiment
  (`prune_recovery.png`: total drive, spared-synapse weight, SOL/TA correlation, duty).
- Acceptance artifact: `runs/validation/` (5 s run + `render.mp4` + plots). Presentation
  set: `runs/presentation/` (recovered window, healthy validation, full recovery).

## 8. References

- Danner SM, Shepard CT, Hainline C, Shevtsova NA, Rybak IA, Magnuson DSK. Spinal control
  of locomotion before and after spinal cord injury. *Experimental Neurology* 368:114496
  (2023). doi:10.1016/j.expneurol.2023.114496.
- Shevtsova NA, Lockhart AB, Rybak IA, Magnuson DSK, Danner SM. Reorganization of spinal
  neural connectivity following recovery after thoracic spinal cord injury: insights from
  computational modelling. bioRxiv 2025.05.17.654682; eLife (2026).
- Fujiki S, Sakai R, Funato T, Yanagihara D. Spatial and temporal modulation of intra-limb
  coordination in kinematic synergies during hindlimb split-belt treadmill walking in rats.
  *Scientific Reports* (2026). doi:10.1038/s41598-026-49056-3.
- Ausborn J, Shevtsova NA, Caggiano V, Danner SM, Rybak IA. Computational modeling of
  brainstem circuits controlling locomotor frequency and gait. *eLife* 8:e43587 (2019).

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
    synergy contributions (1525 cycles).
  - Temporal (300-point) and spatial (4-component) synergy tables.

Measured rat ranges from `StatisticalDataTable.csv`:

| Parameter | Mean (L/R) | SD (L/R) |
|---|---|---|
| duty factor | 0.663 / 0.682 | 0.101 / 0.089 |
| double support (ms) | 157 / 157 | 75 / 84 |
| step length (mm) | 92.4 / 91.1 | 16.0 / 16.6 |
| stride length (mm) | 109.3 / 106.8 | 11.3 / 12.7 |

### 5.2 What the model already records

`runs/bilateral/bilateral_run.csv` has per-step: `contact_L/R`, `ankle_L/R`,
`drive_E/F`, `cut`, `ia`, `ib`, `rg`, `m`, V-cell and Renshaw rates. From these we can
compute duty factor (`mean(contact)`), cycle frequency (from `drive`/`ankle` peaks), ankle
angle range and waveform, and left/right phase.

### 5.3 Candidate comparisons (PI to choose)

1. **Duty factor distribution** — model `contact` vs rat `LH/RH_duty_factor`
   (histogram/violin + KS test). The model is currently ≈ 0.40 vs rat ≈ 0.67, so this is
   the most informative mismatch.
2. **Cycle frequency / stride length** — model step period and foot excursion vs rat
   `stride_length` at the matching treadmill speed.
3. **Ankle angle waveform** — model `ankle` vs ankle angle reconstructed from the zenodo
   markers (EA–KN–GT), normalized to phase.
4. **Temporal synergy shape** — model pelvis/thigh/shank/foot angles vs
   `*TemporalSynergy*Table.csv` (needs the model to log all four segment angles).

The plot format also needs a decision: overlay of distributions, a fit/error sweep over one
model parameter, or a single summary figure with KS/earth-mover distances.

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
2. **Injury.** Reduce the BS→RG connection on one side:
   - preferred: set the BS→RG weight to 10% of intact (spared-fibre partial injury), leaving
     enough BS spikes for STDP to have a pre-synaptic signal;
   - alternative: reduce the connection probability to 0.1 with `pairwise_bernoulli`.
   Do **not** set it to zero: with no BS spikes, STDP cannot potentiate and "restoration"
   would be impossible by construction.
3. **Recovery.** Continue the simulation with STDP enabled (no external change). Measure
   whether the BS→RG weight and the gait metrics return toward the intact values.
4. **Controls.**
   - injury with STDP disabled (no recovery expected);
   - intact with STDP enabled (no drift expected).
5. **Restoration criterion.** Recovered BS→RG weight ≥ 90% of intact (the literature value
   from Shevtsova et al.) and recovery of the gait metrics (cycle frequency, SOL/TA
   correlation, contact fraction) to within 10% of intact.

### 6.3 Risks

- STDP is unsupervised and may potentiate the wrong (flexor vs extensor) BS pathway.
- If the injured side is silent, the commissural coupling may mask the deficit; the
  experiment must report per-side metrics, not only the bilateral average.
- A 5 s run may be too short for measurable STDP; the recovery run needs a longer horizon
  (e.g. 60–120 s) while keeping the 5 s gait validation separate.

## 7. Open questions for the PI

1. **Task 1:** does "stabilise into synchronous activity" mean balanced bilateral BS
   (proposed) or in-phase leg stepping (would change the approved anti-phase pattern)?
2. **Task 2:** port only CUT→RG-E and BS→RG-E/F (proposed), or also add the optional
   Ia→RG-E/F projection from the reference?
3. **Task 2:** keep our current weights as the STDP initial condition, or adopt the
   reference lognormal initialisation (mean 22 pA, CV ≈ 0.5) and re-calibrate?
4. **Task 3:** which comparison and plot format (duty factor, cycle/stride, ankle waveform,
   synergy), and should "fit" mean an overlay or a parameter sweep that minimises the
   distance to the rat distribution?
5. **Task 4:** is a partial injury (10% spared BS→RG) acceptable, or does the PI want the
   acute complete lesion (0%) with restoration driven by afferents/intrinsic plasticity
   instead of STDP?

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

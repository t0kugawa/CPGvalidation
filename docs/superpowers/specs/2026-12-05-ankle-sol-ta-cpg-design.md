# Ankle SOL/TA CPG — Design

- **Status:** Part 1 (core oscillator), 9.1 CUT, 9.2 Ia and 9.3 Ib approved. Bilateral coupling pending.
- **Date:** 2026-12-05
- **Scope of this document:** the minimal CPG for the ankle SOL/TA joint, coupled to the
  existing MuJoCo rat hindlimb rig. Part 2 sections are placeholders to be filled while the
  afferent circuits are calibrated.

## 1. Objective

Build a minimal NEST implementation of a central pattern generator (CPG) in which ankle
locomotion **emerges from CPG dynamics**, not from scheduled inputs or timers. The CPG is
closed-loop with the MuJoCo rig: it drives the ankle muscles, and the model's own movement
feeds back through CUT, Ia and Ib afferents.

The deliverable is a single `run.py` entry point and a single plotting entry point. Every
circuit is logged to CSV and H5; plots read only from those logs.

## 2. Scope and non-goals

In scope:

- Ankle SOL (extensor, E) and TA (flexor, F) motor pools for both legs.
- Core half-centre oscillator: brainstem drive (BS), rhythm generators (RG), reciprocal
  inhibitory interneurons (In), motor neurons (MN), and the muscle decoder.
- CUT, Ia and Ib afferents whose signals are produced by the model's own walking.
- Static synapses are the default. STDP on CUT→RG-E and BS→RG-E/F is an approved
  extension under the PI tasks; see `2026-12-06-pi-tasks-design.md` (it is off unless
  `run.py --stdp` is passed).
- A one-time "Motor Cortex" kick to start the rhythm.

Out of scope for now:

- Hip and knee CPG control. Under Plan A the controlled-limb hip/knee are servoed to the
  target-limb trajectory; only the two controlled ankles are CPG-driven.
- STDP and learning.
- CUT site identity beyond the calibrated 8-site plantar pools.

## 3. Hard constraints

1. **No timers anywhere.** No wall-clock, no step-counted phase clocks, no scheduled
   stance/swing windows. Locomotion must emerge from CPG dynamics only.
2. **One-time start only.** A short Motor Cortex kick to the left flexor starts the rhythm;
   nothing else is scheduled.
3. **Izhikevich for every non-Poisson neuron.** Poisson generators are allowed for the
   tonic brainstem drive; every other population is `izhikevich`.
4. **Afferents come from the model's own walking.** CUT, Ia and Ib are computed from MuJoCo
   contact force, muscle length/velocity, and muscle tension — never from a schedule.
5. **Static synapses by default.** No STDP or short-term plasticity in the validated core;
   the PI-task extension enables STDP on CUT→RG-E and BS→RG-E/F only (see
   `2026-12-06-pi-tasks-design.md`).
6. **English** in code, comments and this document. Documentation lives in design docs and
   implementation plans, not in code.
7. **Logging contract.** Each circuit is written to CSV and H5; plots are generated from
   the logs.

## 4. System context (Plan A)

- The **controlled limb** has hip and knee servoed to a procedural reference trajectory.
- **Both controlled ankles** are driven by the CPG (SOL/TA only).
- CUT, Ia and Ib are taken from **both controlled legs**.
- Left/right alternation is a network property (commissural coupling is a later circuit);
  the initial core is validated per side and then coupled.
- The physical **target limb was removed from the scene**: it did not feed any signal
  back into the CPG, stood on the same belt with different segment lengths, and its feet
  collided with the treadmill. The rat comparison now uses the marker data directly
  (`t2xcpg/analysis/reference.py`). If a dataset-driven phantom is ever needed, it must live in
  a separate space with its own ground (design decision, PI 2026-12-06).

## 5. Neuron model and presets

All non-Poisson neurons use NEST `izhikevich`. `V_min` is set explicitly to `-90.0` for every
population.

| Population | Role | a | b | c | d | V_min |
|---|---|---:|---:|---:|---:|---:|
| RG-E / RG-F | rhythm generators | 0.002 | 0.2 | -65 | 100 | -90 |
| In-E / In-F | reciprocal inhibitory interneurons | 0.1 | 0.2 | -65 | 2 | -90 |
| MN-E / MN-F | motor neurons | 0.02 | 0.2 | -65 | 8 | -90 |

Population sizes per side: **RG 100, In 50, MN 100**.

**Why `d=100` for RG.** The default regular-spiking preset (`a=0.02, d=8`) produces only a
fast (~8 Hz), shallow anti-phase modulation (modulation depth ≈ 0.15). The 1.5 Hz rhythm is
produced by slow spike-frequency adaptation in RG: `a=0.002` gives a ~500 ms recovery time
constant and `d=100` is large enough for the active pool to fatigue and hand over to the
antagonist. With this preset the network is a genuine adaptation-driven half-centre.

**Why `V_min=-90`.** NEST's default `V_min` lets negative synaptic weights drive anomalous
spikes (a strongly inhibitory connection can still fire the cell). `V_min=-90` bounds the
membrane and makes inhibition behave monotonically.

**Reference note.** `tinycpg/cpg_2legs_fast.py` is timer-driven and is **not** reused as a
model. Its Izhikevich cell presets and its RG self-excitation topology were used only as a
starting reference, then re-validated in a timer-free network. The `c=-55, d=4` "bursting"
RG-F preset was measured to be a plain regular spiker (one spike per burst), so it is not
used as a pacemaker.

## 6. Core oscillator

### 6.1 Populations (one side)

- `RG-E`, `RG-F`: excitatory rhythm generators, 100 cells each.
- `In-E`, `In-F`: inhibitory interneurons, 50 cells each.
- `MN-E`, `MN-F`: motor neurons, 100 cells each.
- BS: 45 independent Poisson generators per RG pool (equivalently 100 BS cells with
  `p=0.45`), 60 Hz, weight 8 pA.

### 6.2 Connectivity and parameters

| Projection | Rule | p | Weight (pA) | Delay (ms) |
|---|---|---:|---:|---:|
| BS → RG-E | all-to-all (45 inputs) | — | +8.0 | 0.1 |
| BS → RG-F | all-to-all (45 inputs) | — | +8.0 | 0.1 |
| RG-E → RG-E | pairwise Bernoulli | 0.12 | +4.0 | 0.8 |
| RG-F → RG-F | pairwise Bernoulli | 0.12 | +5.5 | 0.8 |
| RG-E → In-E | pairwise Bernoulli | 0.50 | +20.0 | 1.0 |
| RG-F → In-F | pairwise Bernoulli | 0.50 | +20.0 | 1.0 |
| In-E → RG-F | pairwise Bernoulli | 0.50 | -20.0 | 1.0 |
| In-F → RG-E | pairwise Bernoulli | 0.50 | -20.0 | 1.0 |
| RG-E → MN-E | pairwise Bernoulli | 0.50 | +40.0 | 1.0 |
| RG-F → MN-F | pairwise Bernoulli | 0.50 | +40.0 | 1.0 |

The reciprocal inhibition is **symmetric** (`±20`). This is the validated base. The
asymmetric wiring from `cpg_2legs_fast` (`InE→RG-F=-8`, `InF→RG-E=-48`, `p=0.15/0.30`) is
reserved for a later flexor-leading variant and must be re-validated before use.

### 6.3 Startup

A single DC kick is applied to the **left flexor RG pool** (`RG-F_L`) only:

- amplitude 500 pA,
- duration 60 ms,
- start 100 ms.

After the kick the CPG runs on symmetric tonic BS. No further scheduled input exists.

### 6.4 Mechanism

1. BS provides a tonic stochastic "go" command to both RG pools.
2. RG self-excitation makes each pool locally bistable.
3. The active pool drives its ipsilateral In pool, which inhibits the contralateral RG pool.
4. Slow adaptation (`a=0.002, d=100`) fatigues the active pool until it stops.
5. The previously suppressed pool escapes as inhibition decays, and the cycle repeats.
6. This yields deterministic anti-phase alternation with a period set by adaptation, not by
   any timer.

## 7. Motor decoding (MN → muscle)

The NEST circuit produces spikes; MuJoCo needs a bounded muscle drive in `[0, 1]`.

Per control step `dt` (10 ms):

```
rate_hz   = spike_count / (n_MN * dt)
smoothed  = first_order_lowpass(rate_hz, tau=20 ms)
drive     = clip(smoothed / f_ref, 0, 1)
```

- `f_ref = 120 Hz` is a **normalization constant of the decoder**, not a neuron or synapse
  parameter. It maps the MN rate range onto the actuator range.
- `tau = 20 ms`.
- `clip` to `[PARAMS["muscle_drive_min"], PARAMS["muscle_drive_max"]]` (0.0–1.0).

`f_ref` is a decoder choice and may be re-tuned if the MN rate range changes; it does not
alter the neural circuit.

## 8. Validation (Part 1)

Setup: NEST resolution 0.1 ms, 20 s simulation, analysis window 2–20 s, 3 seeds. The network
includes RG self-excitation.

| Metric | Result (mean ± sd) | Criterion |
|---|---:|---:|
| Period | 0.670 ± 0.000 s (1.49 Hz) | — |
| RG E/F correlation | -0.878 ± 0.007 | anti-phase |
| MN E/F correlation | -0.726 ± 0.014 | — |
| Muscle-drive correlation | -0.557 ± 0.003 | < -0.5 ✔ |
| MN mean rate | 34.7 ± 0.2 Hz | not silent |
| Both MN pools < 0.5 Hz simultaneously | 2.0 ± 0.2 % | not silent ✔ |
| Drive saturated > 0.99 | 0 % | not saturated ✔ |
| Peak drive | 0.947 ± 0.037 | — |

Observed behaviour: RG populations alternate in anti-phase; the active phase drives its MN
pool while the antagonist MN pool is suppressed; the decoded drives are anti-phase and stay
inside the actuator range.

## 9. Part 2 - afferents (CUT/Ia/Ib approved)

The following semantic decisions are already agreed; numerical parameters and exact wiring
will be added to this section while each circuit is calibrated.

### 9.1 CUT (cutaneous, plantar contact)

- Source: MuJoCo plantar contact force through `t2xcpg/rig/afferents.py` (`PlantarCut`, `CUTAfferent`).
  The XML defines 8 `rct_*` sites per controlled foot (heel 3, mid 2, fore 2, toe 1).
- Rate: sigmoid of local pressure, low-passed; hard saturation at
  `cut_rate_max_hz = 120 Hz` per site. The cap is intentional: a site cannot fire faster
  when the whole body weight is concentrated on it, which is what distinguishes toe-stance
  from full-foot stance.
- Representation: **per-site Poisson pools**, 12 generators per site (96 per leg, matching
  the old 100-neuron aggregate density). A site pool is driven at its own site rate; an
  inactive site is 0 Hz. Rates come from `CPGInput.cut_sites_L/R`, updated from MuJoCo, not
  from a schedule.
- **CUT drive is the sum over per-site pools, not the area-weighted mean aggregate.**
  Full-foot contact recruits more pools and therefore produces more total CUT input than
  toe-only contact; toe-only concentrates the load on one site which then saturates.
  `cut_L/R` (the weighted mean) is kept only as a logging/diagnostic value, never as the
  synaptic drive.
- Wiring: ipsilateral `CUT→RG-E` only (excitatory, `p=0.35`, delay 1.0 ms) for the first
  validated version. `CUT→In-E` is deferred: the phasic test shows the stance reflex works
  without it, and adding it would only strengthen the extensor bias. It can be re-opened if
  the closed loop shows insufficient flexor suppression.
- Weight: per-site `w_cut = 30 pA`, `p=0.35`, delay 1.0 ms. The weight is shared by all
  8 site pools; total CUT input therefore scales with the number of recruited sites.
- Pressure-to-rate curve: `P = min(cut_pressure_cap, F_site * cut_pressure_gain)` with
  `cut_pressure_gain=20`, `cut_pressure_cap=100`, and
  `rate = 120 / (1 + exp(-cut_beta * (P - cut_p_theta)))` with `cut_beta=0.1`,
  `cut_p_theta=25`. Representative values:

  | Site force (N) | 0.25 | 0.5 | 0.75 | 1.0 | 2.0 | ≥5.0 |
  |---|---:|---:|---:|---:|---:|---:|
  | Rate (Hz) | 14 | 22 | 32 | 46 | 98 | 120 |

  This replaces the earlier steep curve (`gain=50, theta=10, beta=0.3`), which saturated
  every site above ~0.5 N and made a flat foot deliver 8× toe at 120 Hz. The new curve keeps
  the per-site cap (concentrated load still saturates) while a distributed full-foot load
  stays sub-saturating, matching the FootSim finding that sustained mid-stance is the
  smallest per-fiber response. Total CUT still grows with contact area because more sites
  are recruited: toe-only ≈120 Hz total, flat foot ≈8×32 ≈256 Hz total.

### 9.1.1 CUT validation

Closed loop: left ankle driven by the CPG, right ankle on the 1.5 Hz reference, real toe
CUT from the rig, 5 s, seed 3, analysis window 0.5–5 s.

| Case | corr SOL/TA | Drive saturated | MN silent | Ankle range (rad) |
|---|---:|---:|---:|---:|
| no CUT (`w=0`) | -0.44 | 0% | 15% | 0.94 |
| `w=30`, old curve | -0.60 | 5% | 14% | 0.94 |
| `w=30`, new curve | **-0.58** | **6%** | **14%** | **0.95** |
| `w=40`, new curve | -0.54 | 6% | 23% | 0.92 |

The mechanical loop alone already degrades anti-phase below the -0.5 criterion; CUT
partially restores it. `w=30` is the best balance; `w=40` increases MN silence.

Phasic full-foot stress test: same recorded 39% contact mask, all 8 sites active at a
constant rate during contact (upper bound; a real flat foot would distribute force in time).

| Per-site rate × 8 | `w=20` corr / sat | `w=30` corr / sat |
|---|---:|---:|
| 22 Hz | -0.75 / 5% | -0.70 / 8% |
| 35 Hz | -0.73 / 6% | -0.73 / 7% |
| 50 Hz | -0.70 / 7% | -0.69 / 9% |
| 120 Hz | -0.70 / 9% | -0.72 / 13% |

With the new curve a flat foot lands in the 22–35 Hz row, so `w=30` passes with 7–8%
saturation. An all-sites-saturated 8×120 case is not reachable with the model's total
plantar force and would be 13% — the per-site weight would have to be reduced if the rig is
later changed to allow >5 N on every site simultaneously. The 8-site architecture is
retained; the fallback single-aggregate site is not needed.

- Evidence and caveat (FootSim, Katic et al. 2022, iScience 26:105874):
  - The foot sole is modeled as 13 regions with different innervation densities; toes have
    a higher receptor density than the rest of the sole.
  - Population responses are largest at heel strike, smaller at toe push-off, and smallest
    during mid-stance (per-fiber average). Transients dominate; sustained full-foot
    mid-stance is **not** the largest average response.
  - Afferent firing saturates with large skin deflections, supporting the per-site cap.
  - The total spike count still grows with the number of recruited afferents, so the
    sum-over-pools architecture is the right way to encode "more contact area = more total
    CUT input" while preserving the per-fiber saturation.
  - This rig is digitigrade: within the ankle range only `rct_toe_0` reaches the treadmill,
    so full-foot contact cannot be produced without changing the rig geometry. The
    architecture is kept per-site and sum-based; the phasic multi-site test above checked
    the network's tolerance for a flatter foot pose.

### 9.2 Ia (muscle spindle)

- Rate: `base + k_l * max(0, l - l0) + k_v * max(0, v)^0.6`, with `base=10 Hz` and `l0`
  taken at ankle angle 0. **No force term.** No extra dead zone: SOL sits near base in
  swing while TA stretches, which is physiological (approved).
- Pools per leg: `Ia-E`, `Ia-F` Poisson relays (100 generators each, `p=0.40`), and
  `IaIN-E`, `IaIN-F` Izhikevich FS interneurons (50 cells each, `a=0.1, d=2, V_min=-90`).
- Wiring (approved):
  - Homonymous: `Ia-E → RG-E` and `Ia-E → MN-E`; `Ia-F → RG-F` and `Ia-F → MN-F`,
    `w_hom=1.0`, `p=0.40`, delay 1.0 ms.
  - Antagonist: `Ia-E → IaIN-E` (`w_in=3.0`), `IaIN-E ⊣ MN-F` (`w_ant=-2.0`);
    `Ia-F → IaIN-F`, `IaIN-F ⊣ MN-E`. Same `p=0.40`, delay 1.0 ms.
  - No `Ia → RG` through the inhibitory interneuron, and no direct excitation of the
    antagonist MN.
- The recorded Ia range during open-loop 1.5 Hz walking (stretch-only) is Ia-E 10–32 Hz
  (p50 10 Hz, mostly at base) and Ia-F 14–60 Hz (p50 20 Hz).

### 9.2.1 Ia validation

Closed loop: left ankle CPG-driven, right ankle on the 1.5 Hz reference, real toe CUT at
`w=30`, Ia computed with `k_force=0`, 5 s, seeds 3 and 4 (chosen row also seed 5),
window 0.5–5 s.

| Ia `w_hom / w_in / w_ant` | corr SOL/TA (s3 / s4) | Drive saturated | MN silent | corr(CUT, ankle) |
|---|---:|---:|---:|---:|
| none (CUT only) | -0.58 / -0.57 | 5–6% | 14–16% | 0.00 / +0.11 |
| 2.0 / 3.0 / -2.0 | -0.41 / -0.45 | 5–6% | 8–10% | +0.23 / +0.16 |
| 1.5 / 2.0 / -2.0 | -0.49 / -0.52 | 6% | 10% | +0.23 / +0.12 |
| **1.0 / 3.0 / -2.0** | **-0.54 / -0.56** (s5: -0.55) | **6%** | **13–16%** | **+0.17 / +0.05** |
| 1.0 / 3.0 / -1.0 | -0.58 / -0.54 | 4–5% | 10–12% | +0.06 / +0.13 |
| 1.0 / 2.0 / -2.0 | -0.54 / -0.56 | 5–6% | 13–15% | +0.20 / +0.09 |

`w_hom=1.0` is the largest homonymous weight that leaves the CUT-driven anti-phase intact;
at 1.5–2.0 the homonymous excitation pulls SOL/TA toward co-activation and `corrDrive`
falls below the -0.5 criterion. The chosen row keeps the CUT-only anti-phase and adds a
modest phase-dependent Ia contribution (`corr(CUT, ankle)` becomes positive). The IaIN
pools fire at ~7 Hz with `w_in=3.0`, so the antagonist inhibition is a bias, not a switch.

Caveat: the validation loop contains one CPG (left leg); the right leg is reference-driven.
The final bilateral model will feed Ia from both controlled ankles into their own side.

### 9.3 Ib (Golgi tendon organ)

- Rate: `base + k_f * max(0, F)`, with `base=2 Hz`, `k_f=15 Hz/N`, saturation at
  `200 Hz`. **No activation term** (`k_act=0`). Recorded during open-loop 1.5 Hz walking,
  Ib-E is 2–97 Hz (stance mean 73 Hz, swing mean 7 Hz) and Ib-F is 2–68 Hz (stance 2 Hz,
  swing 35 Hz), so the extensor signal is a clean stance/load code.
- Pools per leg: `Ib-E`, `Ib-F` Poisson relays (100 generators each, `p=0.40`), and
  `InIb-E`, `InIb-F` Izhikevich FS interneurons (50 cells each, `a=0.1, d=2, V_min=-90`).
- Wiring (approved P1):
  - `Ib-E → InIb-E` (`w_in=2.0`, `p=0.40`, delay 1.0 ms); `InIb-E → MN-E` (`w_mn=-2.0`)
    and `InIb-E → RG-F` (`w_rg=-2.0`).
  - `Ib-F → InIb-F`; `InIb-F → MN-F` and `InIb-F → RG-E`, same weights and probability.
  - No excitatory Ib interneuron and no excitation of the antagonist MN.
- With `w_in=2.0` the InIb pools fire at ~18 Hz (E) and ~5 Hz (F) in the recorded replay;
  the flexor pool is weaker because TA force is smaller than SOL force.

### 9.3.1 Ib validation

Open-loop replay of the recorded Ib rates into the core CPG (no CUT/Ia), 10 s, window 2–10 s:

| `w_in / w_mn / w_rg` | T (s) | corr RG | corr MN | MN-E (Hz) | InIb-E (Hz) | silent |
|---|---:|---:|---:|---:|---:|---:|
| no Ib | 0.670 | -0.86 | -0.77 | 34.4 | 0 | 4% |
| 2.0 / -2.0 / -2.0 | 0.670 | -0.84 | -0.86 | 32.0 | 18.0 | 4% |
| 2.0 / -4.0 / -2.0 | 0.670 | -0.84 | -0.85 | 30.9 | 18.0 | 4% |
| 3.0 / -4.0 / -2.0 | 0.670 | -0.84 | -0.82 | 27.0 | 35.5 | 6% |

Stronger weights suppress MN-E further without improving the rhythm, so the mild
`2.0 / -2.0 / -2.0` is used as a load safeguard rather than a switch.

Closed loop with CUT `w=30` and Ia `1.0/3.0/-2.0`, three seeds (3/4/5), 5 s, window
0.5–5 s:

| Case | corr SOL/TA | sat | MN silent | cycles/leg |
|---|---|---:|---:|---:|
| Ia, no Ib | -0.54 / -0.56 / -0.55 | 5–6% | 13–16% | 6 / 5 / 6 |
| **Ib 2.0 / -2.0 / -2.0** | **-0.56 / -0.56 / -0.55** | **4–6%** | **14–15%** | **5 / 6 / 6** |
| Ib 2.0 / -4.0 / -2.0 | -0.55 / -0.54 / -0.50 | 4–5% | 14–15% | 5 / 5 / 5 |
| Ib 2.0 / -4.0 / -4.0 | -0.58 / -0.56 / -0.52 | 4–5% | 12–16% | 3 / 6 / 6 |

`2.0/-2.0/-2.0` is the only setting that keeps `corrDrive <= -0.55` on every seed and does
not reduce ankle cycle regularity; `-4/-4` loses a cycle on seed 3.

Caveat: the validation loop contains one CPG (left leg); the right leg is reference-driven.
The bilateral model will feed each side's Ib into its own InIb pools.

### 9.4 Bilateral coupling (V-cell relay + Renshaw)

The two validated half-centres are joined by the commissural V-cell relay of `t2xcpg`
(decision D19), with the old cell-type split:

- Excitatory relays `V2a`, `V0v`, `V3F`: Izhikevich RS (`a=0.02, b=0.2, c=-65, d=8`),
  50 cells each per leg.
- Inhibitory relays `V0d`, `In1`, and Renshaw `R-E`/`R-F`: Izhikevich FS
  (`a=0.1, b=0.2, c=-65, d=2`), 50 cells each per leg.
- Ipsilateral half: `RG-F → V2a`, `RG-F → V0d`, `RG-F → V3F`, `V2a → V0v`,
  `In1 ⊣ RG-F` (ipsilateral), all `p=0.50`, delay 3.0 ms (In1→RG-F 1.0 ms).
- Commissural half: `V0v_L → In1_R`, `V0v_R → In1_L` (`p=0.40`, delay 3.0 ms);
  `V0d_L ⊣ RG-F_R`, `V0d_R ⊣ RG-F_L`; `V3F_L → RG-F_R`, `V3F_R → RG-F_L`.
- `V3F` cross-excitation is off in the walk regime (old `WALK` mode), matching the
  reference.
- Renshaw (D20): `MN-E → R-E`, `R-E ⊣ MN-E`, `MN-F → R-F`, `R-F ⊣ MN-F`, `p=0.50`.

Reference weights (old `memcpg`, pA): `RG-F→V2a 0.75`, `RG-F→V0d 0.75`, `RG-F→V3F 1.5`,
`V2a→V0v 1.2`, `V0v→In1 1.3`, `In1⊣RG-F -1.0`, `V0d⊣RG-F -1.3`, `V3F→RG-F 0.5`.
These are calibrated against a higher RG rate than the current 1.5 Hz core, so the
bilateral section keeps an explicit gain factor to be fixed here.

**Calibration status:** approved operating point.

**Bistability.** The two half-centres have two stable relative phases: in-phase and
anti-phase. Both are reached from the corresponding initial condition and neither is
destabilised by the relay at the tested gains, so the network must be **initialised in
anti-phase**: the one-time start is `RG-F_L +500 pA` and `RG-E_R +500 pA` (60 ms). This
replaces the single-sided kick for the bilateral model. The coupling then maintains the
offset; without it the two sides drift apart over longer runs.

**Relay gain.** The old `memcpg` weights are calibrated for a higher RG rate. At the
current 1.5 Hz core the V-cells need `gain=8` on the reference weights; `gain=16`
overdrives the chain (`In1` reaches 112–130 Hz) and weakens anti-phase.

Effective per-synapse weights at `gain=8` (pA): `RG-F→V2a 6.0`, `RG-F→V0d 6.0`,
`V2a→V0v 9.6`, `V0v→In1 10.4`, `In1⊣RG-F -8.0`, `V0d⊣RG-F -10.4`; `V3F` off.

Open loop (BS only, 6 s, window 1.5–6 s, seed 3):

| Config | corr RG-E L/R | corr MN L/R | phase | V0d | V0v | In1 |
|---|---:|---:|---:|---:|---:|---:|
| no commissural | -0.58 | -0.58 | -0.36 | – | – | – |
| V0d, gain 8 | -0.70 | -0.60 | -0.40 | 2.1 | – | – |
| chain, gain 8 | -0.50 | -0.49 | -0.34 | – | 4.1 | 13.9 |
| chain, gain 16 | -0.44 | -0.46 | -0.32 | – | 23.5 | 111.6 |
| **V0d+chain, gain 8** | **-0.69** | **-0.66** | **-0.40** | 1.3 | 4.2 | 10.4 |
| V0d+chain, gain 16 | -0.69 | -0.69 | -0.39 | 13.3 | 25.3 | 130.0 |

`V0d+chain gain 8` is chosen: the best anti-phase correlation with all relay pools in a
graded, non-saturated range.

**Renshaw.** On `V0d+chain gain 8`, `MN→R`/`R⊣MN` with the old reference weights scaled
by `r` (6 s, window 1.5–6 s):

| `r` | corr RG-E L/R | corr MN L/R | MN-E L/R (Hz) | R-E (Hz) |
|---:|---:|---:|---:|---:|
| 0 | -0.69 | -0.66 | 33.4 / 25.9 | 0 |
| **0.5** | **-0.73** | **-0.70** | **32.5 / 25.8** | **48.9** |
| 1.0 | -0.73 | -0.69 | 30.7 / 24.4 | 78.7 |
| 2.0 | -0.73 | -0.66 | 29.2 / 23.2 | 121.0 |
| 4.0 | -0.73 | -0.65 | 28.4 / 22.4 | 182.4 |

`r=0.5` improves the anti-phase correlation and lowers MN mildly without pushing it
toward silence (which is already at 12–16%). Effective weights: `MN→R 1.5 pA`,
`R⊣MN -2.0 pA`, `p=0.50`.

**Bilateral closed loop** (both ankles CPG-driven, CUT+Ia+Ib+V-cell+Renshaw, 5 s,
window 0.5–5 s, seed 3, `r=0.5`):

| Leg | corr SOL/TA | cycles | ankle range | contact | sat | silent | CUT |
|---|---:|---:|---:|---:|---:|---:|---:|
| L | -0.55 | 6 | 0.94 rad | 43% | 5% | 13% | 44.7 Hz |
| R | -0.58 | 6 | 0.85 rad | 38% | 6% | 12% | 41.4 Hz |

Left/right: `corr(SOL) = -0.44`, `corr(ankle) = -0.11`. The SOL drive is anti-phase
between the legs; the ankle angle correlation is weak because the ankle saturates at its
mechanical limits (the separate drive/decoder issue already noted).

## 10. Logging and plotting contract

- Every population and decoded signal is logged per control step to CSV and H5.
- Minimum logged series: RG-E/F rates, In-E/F rates, MN-E/F rates, decoded drives, CUT/Ia/Ib
  rates, ankle angles, contact force. When the phantom runs, its `*_ref_*` columns are logged
  in the same long table.
- `generate_plots.py` reads the CSV/H5 logs only; it must not re-simulate.
- The 5-second validation run plus render is the acceptance artifact.

## 11. Dataset-driven target phantom

The rat gap that could not be closed by tuning is the absolute ankle posture under contact
(1.92/1.93 rad in the rig vs 0.97/1.24 rad in the rat; D27, D28). The reference value
therefore comes from a physical replay of the dataset, not from a number.

- The phantom is a **separate `MjModel`** (`t2xcpg/rig/phantom.xml`, class
  `t2xcpg/rig/phantom.py`) with its own plane (`treadmill_ref`), its own pelvis mocap bodies
  and its own limb copies (`*_ref_L/R`). It is stepped once per control tick alongside the
  main model, with the same `dt` and the same tied-belt surface velocity. It is never part
  of `rig/model.xml`: adding phantom bodies to the main scene caused the main feet to lose
  contact (`ncon` 2 -> 0).
- Segment lengths are scaled to the dataset means (thigh 30.49 / shank 35.50 / foot
  21.54 mm) and the ground sits at lab-frame `z = 0` (`phantom_ground_z_m`).
- Hip, knee and ankle are position servos (`kp=20`, `kv=0.20`; toe `kp=1`, `kv=0.02`,
  `armature=0.005`) driven by one `RatA_x1p50_Lfast` trial, resampled to the control rate
  and zero-phase smoothed (50 ms). A velocity feedforward (`phantom_ff_gain`) and a
  per-frame pelvis-height offset keep the replay kinematically consistent: the offset is
  computed from the planted part of each cycle, so the foot penetrates its own ground by
  `phantom_plant_pen_m` (3.5 mm). Without this planting the replayed foot floats and the
  contact duty is ~0.46 instead of ~0.66.
- Contact of the phantom is soft on purpose (`solref` `0.05 1` on the default geoms,
  `0.1 1` on the plane) so the explicit integrator stays stable under the stiff stance
  load.
- Each tick logs `contact_ref_*`, `foot_x_ref_*`, `foot_z_ref_*`, `toe_x_ref_*`,
  `ankle_ref_*`, `ankle_cmd_ref_*`, `hip_ref_*`, `knee_ref_*` to CSV and H5.
  `fit.compare(..., source="phantom")` aliases these columns and runs the exact same
  per-cycle pipeline as the model; `plots.py` writes `report4_phantom_comparison.png` and
  `phantom_summary.txt` whenever the log contains phantom columns.
- Validation (5 s, `--phantom-trial` on the RatA x1.50 trial): duty 0.664/0.681 (rat
  0.661/0.678), stride 96.3/101.8 mm (rat 99.7/99.6), period 0.94/1.04 s (rat
  1.01/1.00), implied speed 102/98 mm/s (rat 99/99), ankle waveform `r` 0.94/0.92,
  synergy 1 `|r|` 1.00/0.99, synergy 2 `|r|` 0.92/0.98. Ankle tracking RMSE is 0.05 rad.
  The phantom stance ankle sits at 0.85/0.94 rad vs the rat 0.97/1.24 rad: the replay
  phase split and the servo lag account for the remaining offset, and the phantom is used
  as a distribution target, not as an exact waveform copy.
- Isolation check: a 5 s run with and without the phantom produces bit-identical main
  columns (max abs difference 0.0).
- The 15 s intact run (`runs/phantom15`) reproduces the 5 s picture: model contact duty
  0.361/0.359, stride 54.0/54.5 mm, period 0.67 s, speed 80/81 mm/s, ankle waveform `r`
  0.26/0.12 (best-shift `|r|` 0.72/0.73), synergy 1/2 `|r|` 0.95/0.96 and 0.77/0.77;
  phantom whole-trial contact duty 0.672/0.674, stride 97.1/101.6 mm, period
  1.01/1.04 s, speed 97/98 mm/s, waveform `r` 0.93/0.98, synergy 1/2 1.00/0.99 and
  0.97/0.97. The remaining model gap is the procedural hip/knee reference, not the CPG.
- The phantom-vs-rat temporal-synergy panel initially looked like an L2 mismatch. The metric
  itself was correct (`|r|` 0.97 on both sides); the plotting helper multiplied the model
  component by the trial sign but not by the sign of the signed correlation returned by
  `_best_match`, so L1 and L2 were drawn inverted. `plots.plot_synergy` and
  `reports.plot_rat_summary` now fold `sign(corr)` into the plotted component, and the
  regenerated figure aligns L1/L2/R1/R2.
- Five-second renders of both limbs (`runs/render5_phantom/render.mp4`,
  `runs/render5_model/render.mp4`, side-by-side sheet in `runs/render5_compare/`) make the
  remaining gap visible and match the joint ranges logged in `runs/phantom15`: the phantom
  swings hip 1.25 rad and knee 1.6-1.9 rad around ~0, the model swings hip 0.79 rad and knee
  only 0.52 rad **always flexed** (0.42-0.94 rad), and the model ankle sits at mean 0.25 rad
  versus the phantom's 1.0-1.2 rad (it reaches the range limits only ~2 % of the time, so
  the offset is postural, not clamping). The synergy
  *shape* is therefore right while the ankle waveform phase is not: the limiting factor is
  the procedural hip/knee reference (D30), not the temporal synergy metric.
- The delivered injury artifact is `runs/final60_full`: the same phantom replay plus STDP,
  with every BS→RG projection dropped to 10 % at 3 s and restored above the intact weight
  by 60 s (see the PI-tasks design, §6.5). It is the only run that has both the phantom
  target and the bilateral recovery in one log. `plots.py --window 45:60` adds
  `report5_window_comparison.png` (rat, phantom and model in the recovered window) and
  `report6_window_activity.png`; the presentation set is copied to `runs/presentation/`.

## 12. Decisions log

| # | Decision | Rationale |
|---|---|---|
| D1 | Plan A: controlled-limb hip/knee servoed to a procedural reference; both ankles CPG-driven. | Keeps the task minimal and the afferents meaningful. The physical target limb was later removed (it was unused and collided with the belt). |
| D2 | All non-Poisson neurons are Izhikevich. | PI requirement. |
| D3 | BS is Poisson, not a regular clock. | "No timers"; tonic stochastic command. |
| D4 | RG `a=0.002, d=100`. | Only this produces the 1.5 Hz adaptation-driven rhythm. |
| D5 | RG self-excitation present: `p=0.12, w_E=4.0, w_F=5.5`. | Architectural requirement; validated to preserve period and anti-phase. |
| D6 | Reciprocal inhibition symmetric `±20`. | Validated base; asymmetric variant deferred. |
| D7 | One-time kick to `RG-F_L` only: 500 pA, 60 ms. | Conscious push-off start without bypassing the CPG. |
| D8 | `V_min=-90` everywhere. | Prevents anomalous spikes under negative weights. |
| D9 | Static synapses only. | Phase 1 constraint. |
| D10 | `tinycpg` not reused as a model. | It is timer-driven; only cell presets and topology were used as reference. |
| D11 | MN decode normalizes by `f_ref=120 Hz`, `tau=20 ms`. | Maps MN rate to a bounded muscle drive. |
| D12 | CUT is 8 per-site Poisson pools per leg (12 generators each); the synaptic drive is their sum, not the aggregate mean. | Encodes "more contact area = more total CUT" while each site saturates locally. |
| D13 | CUT→RG-E only: `w=30`, `p=0.35`, delay 1.0 ms; curve `gain=20, theta=25, beta=0.1`, cap 120 Hz. | Closed-loop toe reflex passes (-0.58, 6% sat) and phasic full-foot stays at 7–8% sat. |
| D14 | `CUT→In-E` deferred. | The closed loop does not show insufficient flexor suppression; adding it would require a new calibration. |
| D15 | Ia homonymous `Ia-E→RG-E, MN-E` and `Ia-F→RG-F, MN-F`, `w=1.0`, `p=0.40`, delay 1.0 ms. | Largest weight that keeps the CUT-driven anti-phase; higher values co-activate SOL/TA. |
| D16 | Ia antagonist path only through `IaIN-E ⊣ MN-F` / `IaIN-F ⊣ MN-E`, `w_in=3.0`, `w_ant=-2.0`; no Ia-IN→RG. | Approved wiring; keeps the RG rhythm driven by the core + CUT. |
| D17 | Ib rate `base + k_f*F`, `base=2 Hz`, `k_f=15 Hz/N`, cap 200 Hz, no activation term. | Extensor force gives a clean stance/load signal; matches the approved semantics. |
| D18 | Ib P1: `Ib-E→InIb-E` (`w_in=2.0`) → `MN-E` (`-2.0`) and `RG-F` (`-2.0`); mirrored for F. | Multi-seed closed loop keeps anti-phase and does not lose ankle cycles. |
| D19 | Commissural coupling is the V-cell relay (`RG_F → V2a → V0v → In1 ⊣ RG_F`, `RG_F → V0d ⊣ RG_F`, `RG_F → V3F → RG_F`), as in `t2xcpg`. | User chose the biologically explicit relay over direct RG-RG inhibition. |
| D20 | Renshaw recurrent inhibition is included in the bilateral version (`MN → R → MN`, `R ⊣ Ia-IN`). | User chose to add it now rather than defer. |
| D21 | V-cell relay uses `gain=8` on the old `memcpg` reference weights. | At the 1.5 Hz RG rate the old scale is silent; gain 16 saturates `In1` and weakens anti-phase. |
| D22 | Bilateral start is anti-phase: `RG-F_L +500 pA` and `RG-E_R +500 pA`, 60 ms. | In-phase and anti-phase are both stable; the network must be initialised in the desired one. |
| D23 | Renshaw strength `r=0.5` (`MN→R 1.5 pA`, `R⊣MN -2.0 pA`, `p=0.50`). | Best anti-phase correlation with mild MN suppression and `R` at ~49 Hz. |
| D24 | Ankle joint range widened from `[0.19, 1.10]` to `[-0.25, 2.00]` rad. | The old stop clipped 53-79 % of the rat marker-derived ankle trajectory (raw -0.20..1.99 rad). The 5 s validation keeps the gait (corr -0.63/-0.65, 6/6 cycles, `corr_LR` -0.54) and the ankle excursion grows to 2.26 rad. |
| D25 | The physical target limb is removed from the scene; the rat reference comes from marker data (`t2xcpg/analysis/reference.py`). | The target fed no signal back to the CPG, used different segment lengths on the same belt, and its feet collided with the treadmill. A phantom, if needed later, must live in a separate space with its own ground. |
| D26 | Rig limb rescaled to the rat reference: thigh 30.49 mm, shank 35.50 mm, foot 21.54 mm (mean of 70 tied-belt trials, both sides). | The original rig segments (34.2/36.9/22.4 mm) were 4-11 % longer than the rat. Applied at Leg construction; geoms, muscle attachment sites, CUT sites and spindle references scale with the bones. |
| D27 | Ankle spring reference tuning (0.65 -> 1.15/1.20/1.25) was tested and rejected; reverted to 0.65. | 1.15 looked acceptable at 5 s (corr -0.57/-0.61, corr_LR -0.49) but degraded at 15 s (corr_LR -0.39, stride 45 mm, synergy 2 ~0.5); 1.20-1.25 put the absolute ankle inside the rat SD but collapsed the bilateral anti-phase (corr_LR -0.22). The 1.0 Hz / 0.45 / 0.40 reference was also rejected (stride 37 mm). The validated spring stays at 0.65 and the absolute ankle offset is reported as a rig property. |
| D28 | Ankle decoder bias (SOL drive offset) tested 0.10-0.30 and not adopted (default 0). | 0.10-0.20 shifts the stance ankle from 1.92 to 1.60-1.86 rad at 5 s but the effect washes out by 15 s (1.85/1.92); 0.30 reaches the rat band only by destroying the rhythm (stride 24 mm). The stance posture is set by the digitigrade foot/contact mechanics, not by the CPG drive. The option stays in the code (`--decoder-bias`). |
| D29 | The rat target is a dataset-driven phantom: a separate `MjModel` on its own ground, driven by one `RatA_x1p50_Lfast` trial at the same `dt` and belt speed, run in parallel with the main model. | Absolute ankle posture cannot be tuned into the rat band through the main rig (D27, D28). A separate model avoids the contact regression of earlier in-scene target limbs, leaves the main simulation bit-identical, and reproduces the rat distribution (duty, stride, period, speed, synergy) without a hand-tuned reference. |
| D30 | Driving the main rig's hip, knee and toe from the phantom trajectory is deferred pending PI approval; the main rig keeps the procedural hip/knee reference (D1). | The hip/knee/toe trajectory sets the contact geometry and therefore feeds back into the CPG-driven ankle; changing it is a conceptual control change, not a tuning fix. The phantom remains the target and the comparison reference until the PI decides. |
| D31 | Injury damages all BS→RG-E/F projections on both sides by scaling their weights to 10% of intact (superseded by D32). | A rat with the lesion cannot walk on either leg, so the injury is bilateral. `--injury-time` is the moment of the drop (0 = build time). |
| D32 | Injury design (2026-12-08): the lesion is *structural* — build only 10/20/30 % of the BS→RG synapses (`--injury-mode prune --injury-fraction p`) — and recovery is STDP upregulating the surviving synapses. The acceptance metric is the total synaptic drive Σw relative to the intact Σw = 4500·8 pA, not the per-synapse weight. `Wmax` is set to 1.1·8/p so that the ceiling just allows the spared synapses to restore the drive. | This is the experiment the PI asked for: a loss of terminals followed by strengthening of the spared ones. Pruning is permanent by construction (STDP cannot recreate a deleted synapse), which is what makes the STDP result non-trivial. The structural experiment is not validated against the rat dataset; it is a separate mechanistic experiment. |

## 13. Open questions

1. Whether the low RG firing rate (~1.5 Hz mean, ~11 Hz peak) needs a boost via stronger
   self-excitation or higher BS drive; any such change must preserve the 1.5 Hz period.
2. Calibration of the V-cell relay weights at this RG rate (old reference is ~1 pA; the
   low RG burst may need a higher gain or a small tonic bias on the V-cell pools).
3. Renshaw weight and whether `R ⊣ Ia-IN` is needed for the minimal model or only `R ⊣ MN`.
4. Whether the main rig's hip, knee and toe should be driven from the phantom/dataset
   instead of the procedural hip/knee reference. They define the contact geometry that the
   CPG ankle works against, so this is the only remaining lever that closes stride, period,
   speed and absolute ankle posture; it needs PI approval because it changes D1 (D30).

## 14. References

- `tinycpg/cpg_2legs_fast.py` (git HEAD): Izhikevich presets and RG self-excitation
  topology; timer-driven, not reused as a model.
- `t2xcpg/leg.py` (git HEAD): Ib and commissural V-cell wiring reference.
- `t2xcpg/params.py`: biomechanics and afferent constants.
- `t2xcpg/rig/afferents.py`: `CUTAfferent`, `PlantarCut`, `ContactPhase`, `IaAfferent`, `IbAfferent`.
- `t2xcpg/io.py`: `CPGInput`, `CPGOutput`, `CPGAdapter`.

# PoseZero: Delay-Compensated Planar GNSS+IMU Navigation & Map-Matching Prototype

### TL;DR — What This Project Is

When driving onto a highway exit, smartphone navigation often lags behind the turn or clings to the main highway before snapping abruptly onto the ramp. That happens because `1 Hz` GNSS arrives late (`fix_age`), and naive map matchers rely on heavy corridor hysteresis to avoid jumping onto parallel service roads.

**`PoseZero`** is a zero-dependency TypeScript prototype exploring how far a lightweight, planar smartphone sensor-fusion core (`GNSS` + uncalibrated `IMU` + `OpenStreetMap` topology) can push this trade-off—tested on both a multi-seed synthetic stress suite and a real `99.6 s` highway-exit drive.

**Quick orientation:**
- **The Engine ([`src/engine/`](./src/engine/)):** Online 3D cradle alignment, delayed-measurement buffered replay, a 6-state planar EKF, and a curvature-aware HMM map matcher.
- **Interactive Replay (`npm run dev`):** 60 FPS visual harness replaying synthetic edge cases, the real highway drive over `206` OSM edges, or your own `Google GNSS Logger` / `Sensor Logger` logs.
- **Where to read next:**
  - Want the **visual result & honest benchmarks** (including where simpler baselines win and where the filter is overconfident)? Stay on this page ([§1](#1-engineering-problem--trade-off) & [§3](#3-evaluation-honest-comparators-hysteresis-sweep-ablations--consistency)).
  - Want the **exact equations**? Read [`ARCHITECTURE.md`](./ARCHITECTURE.md).
  - Want the **4 real-world bugs** that synthetic tests missed? Read [`CASE_STUDY.md`](./CASE_STUDY.md).

Build/runtime: TypeScript 5.7 (`strict`) · Node.js >= 22.6 · zero external runtime dependencies in [`src/engine/`](./src/engine/).

---

> [!IMPORTANT]
> **Scope, Evidence & Non-Claims**
> 1. **Field data is `n = 1` training-set drive (not held-out validation):** Real-world telemetry comes from a single `99.6 s` open-sky highway/arterial drive ([`data/haramain_drive.txt`](./data/haramain_drive.txt), flat road, rigid dashboard mount, 1 phone, 1 exit fork, `206` directed OpenStreetMap edges). All four field bugs documented in [`CASE_STUDY.md`](./CASE_STUDY.md) were discovered and fixed on this same recording; it serves as a field regression fixture, not generalization proof. Held-out multi-drive validation (`n >= 20` diverse drives) has not been performed.
> 2. **Field longitudinal metrics do NOT measure absolute accuracy:** No cm-level RTK/INS reference was recorded. Field along-track residuals compare causal estimates against **non-causal piecewise-linear interpolation of the filter's own GNSS input fixes** placed at $t_{\text{fix}} = t_{\text{arr}} - \Delta t_{\text{age}}$. This measures causal latency and tracking consistency only: an oracle interpolator scores `0.00 m`, and a simple `fix_age` linear extrapolator scores lower than the EKF on smooth straight segments (`1.46 m` vs `2.32 m` P95).
> 3. **Route-free vs. route-aware map matching:** `PoseZero` runs **route-free** map matching without a planned turn-by-turn route prior. Production navigation stacks hold an active route prior that materially alters exit-fork disambiguation when following or departing from a planned route.
> 4. **Filter consistency (NEES/NIS) disclosure:** Because the EKF models GNSS position noise as temporally white while synthetic (`AR(1)`) and real OS fixes are temporally correlated, state covariance $P$ is **overconfident** against synthetic ground truth (`NEES = 9.11` for 2-DOF position vs. expected `2.0`), while innovation variances $S$ are **conservative** (`NIS = 0.39` synthetic along-track, `0.15` on Android `FLP`).

---

## 1. Engineering Problem & Trade-Off

Mobile map matchers consuming 1–5 Hz OS location fixes face two separate bottlenecks that are often conflated:

1. **Measurement-Age & Update-Cadence Latency:** A location fix delivered at $t_{\text{arr}}$ reflects a solution valid at $t_{\text{fix}} = t_{\text{arr}} - \Delta t_{\text{age}}$ ($\Delta t_{\text{age}} \in [115, 302]\,\text{ms}$ on the logged Android chipset). If a consumer ignores `fix_age` and interpolates between arrivals with a `500 ms` bearing slerp, the displayed pose trails by `0.8–1.2 s` (`15–23 m` at highway speed). Crucially, **constant-velocity extrapolation compensating `fix_age`** (`AgeCompCVBaseline`) already removes most straight-cruise latency without an IMU—an IMU EKF is only justified by acceleration/braking lag, continuous curve heading tracking, curved-tunnel dead reckoning, and inertial corroboration against multipath.
2. **Corridor Hysteresis vs. Exit-Ramp Commit Delay:** To reject `8–15 m` lateral multipath steps toward parallel frontage/service roads, simple map matchers enforce a lateral corridor debounce of distance $d$ over $N_{\text{fix}}$ consecutive fixes. On a shallow ramp of angle $\theta$, commit delay grows predictably as $\approx d / (v \sin\theta) + (N_{\text{fix}} - 1)\Delta t_{\text{fix}}$. Lowering $d$ eliminates commit lag on clean open-sky roads, but immediately exposes the matcher to parallel-road multipath snaps (quantified in the hysteresis sweep below).

<p align="center">
  <img src="./docs/figures/fig1_exit_fork_map.svg" alt="Figure 1: Haramain OSM Exit Fork Replay Comparing PoseZero, AgeCompCVBaseline, and NaiveBaseline" width="100%" />
</p>

> **Figure 1:** *Plan-view ENU replay (`t ∈ [63.0, 99.6] s`) on [`data/haramain_drive.txt`](./data/haramain_drive.txt) (`FLP` 1 Hz + `106.3 Hz` boxcar-decimated `UncalIMU`) over `206` junction-split OSM edges ([`data/real_osm_roads.json`](./data/real_osm_roads.json)). Commit is defined explicitly as sustained `matchedSegmentId` on `motorway_link` with posterior $p \ge 0.70$ for $\ge 3\,\text{s}$, measured relative to the objective OSM fork node (`t_ref = 67.17 s`). `AgeCompCVBaseline` (purple) commits early (`+0.98 s`) on this multipath-free drive because it has no multipath gate (failing synthetic S4 with `4,816` false snaps). `PoseZero` (blue) commits at `70.20 s` (`+3.03 s` post-fork) once yaw rate and heading diverge while maintaining `0` S4/cruise false snaps, and leads the 1 Hz reference in curve heading (`-0.54 s`) via continuous gyroscope integration. `NaiveBaseline` (`25 m / 3-fix`, red) snaps at `76.22 s` (`+9.05 s` post-fork).*

---

## 2. Architecture Summary

Full equations matching the implementation line-for-line are specified in **[`ARCHITECTURE.md`](./ARCHITECTURE.md)**.

<p align="center">
  <img src="./docs/figures/fig2_architecture.svg" alt="Figure 2: PoseZero System Architecture" width="100%" />
</p>

1. **Online 3D Cradle Alignment ([`frameAligner.ts`](./src/engine/frameAligner.ts)):** Initializes sensor-frame gravity $\hat{\mathbf{u}}_{z,S}$ and a one-shot 3D gyroscope bias seed $\hat{\mathbf{b}}_{g,0}$ from the initial IMU batch, refines $\hat{\mathbf{u}}_{z,S}$ via a bounded-weight EMA during GNSS-confirmed straight quasi-steady windows ($a_{\text{kin}} < 0.22\,\text{m/s}^2$, $|\dot\psi| < 0.018\,\text{rad/s}$), and estimates horizontal cradle yaw $\hat{\alpha}_m$ via dual-scale exponentially-forgetting 2D unit-vector Procrustes (`0.65–1.2 s` fast maneuver window + `2.5–4.1 s` calm straight-merge window) mapping leveled IMU specific force into vehicle-frame forward/left axes with alignment gain $g_A \in [0, 1]$.
2. **6-State Planar EKF ([`ekf.ts`](./src/engine/ekf.ts)):** Propagates $\mathbf{x} = [p_x, p_y, v, \psi, b_a, b_\omega]^T$ (4 planar kinematic DOF + 2 sensor biases) using midpoint RK2 kinematics with exact analytical Jacobian $F(g_A)$ (tested to `< 1e-6` against central finite differences) and continuous-time Power Spectral Density (PSD) discretization $Q_d(\Delta t)$ (retaining positive semi-definite covariance via Joseph-form scalar updates). Unaligned longitudinal acceleration process noise adds a dimensionally consistent PSD term $S_{a,\text{unaligned}}(1 - g_A)^2$ ($S_{a,\text{unaligned}} = 1.45\,\text{m}^2/\text{s}^3$).
   - **Along-track update:** Isolated outliers ($|z_\parallel| > \gamma_\parallel$) apply **true linear Huber IRLS variance inflation** $\tilde{R}_\parallel = R_\parallel (|z_\parallel| / \gamma_\parallel)$ (yielding bounded constant L1 influence, fixing an earlier quadratic redescending bug), while two consecutive same-sign residuals inflate directional $P_\parallel$ to self-heal genuine offset excursions.
   - **Cross-track RAIM:** Combines Mahalanobis gating, rate-invariant signed Page CUSUM ($\tau_{\text{cusum}} = 0.896\,\text{s}$, threshold `5.4`), midpoint-chord lateral drift checks, and post-outage covariance recovery for GNSS gaps $\ge 1.45\,\text{s}$.
   - **Stationary ZUPT/ZARU & cold-start heading lock:** Stationary stops clamp $v \to 0$ and observe $b_\omega$ / $b_a$; parked cold starts hold $P_{\psi\psi} = \pi^2$ with isotropic $(p_x, p_y)$ updates until moving Doppler course ($v \ge 1.4\,\text{m/s}$) arrives.
3. **Delayed-Measurement Buffered Replay ([`ringBuffer.ts`](./src/engine/ringBuffer.ts), [`poseZeroEngine.ts`](./src/engine/poseZeroEngine.ts)):** Retains `4.5 s` of rolling IMU samples and EKF state/covariance snapshots. When an in-order delayed fix arrives with `fixAgeMs`, the buffer binary-searches $t_k \le t_{\text{fix}} < t_{k+1}$, propagates fractionally to $t_{\text{fix}}$, executes the EKF update in the past, and replays all buffered IMU ticks forward to $t_{\text{lastImu}}$ (plus a `75 ms` box-filtered readout extrapolation to $t_{\text{now}}$). Instantaneous replay corrections are absorbed via a rate-bounded $C^0$ exponential visual residual ($\tau = 220\,\text{ms}$, max glide `4.0 m/s`).
4. **AABB-Culled First-Order Rate-Invariant Curvature HMM ([`mapMatcher.ts`](./src/engine/mapMatcher.ts)):** Pre-filters road segments via bounding boxes, estimates local polyline curvature $\kappa_s$ via centered 3-chord angular differences, scales emissions by $\Delta t / \tau_{\text{obs}}$ ($\tau_{\text{obs}} = 25\,\text{ms}$), and builds **explicitly row-normalized** ($\sum_j T_{ij} = 1.0$) first-order transition probabilities from hazard rates $1 - \exp(-\lambda_{ij}\Delta t)$ (a first-order $O(\lambda\Delta t)$ approximation to $\exp(\mathbf{Q}\Delta t)$). Soft lateral road aid is smoothed as a rate-bounded 2D ENU vector ($\tau = 180\,\text{ms}$, max `5.5 m/s`).

---

## 3. Evaluation: Honest Comparators, Hysteresis Sweep, Ablations & Consistency

All numbers below are generated deterministically by `npm test` and `npm run bench` ([`scripts/runBenchmarks.ts`](./scripts/runBenchmarks.ts)).

### 3.1 Honest Comparators (No Strawman)

To avoid benchmarking solely against an artificially lagging baseline, we evaluate:
- **`AgeCompCVBaseline`** ([`src/baseline/ageCompCvBaseline.ts`](./src/baseline/ageCompCvBaseline.ts)): Constant-velocity extrapolator compensating $t_{\text{fix}} = t_{\text{arr}} - \text{fix\_age}$, smooth velocity coasting through tunnels (no dead freeze), unlagged Doppler heading, and a standard Newson & Krumm (2009) distance/heading HMM ($\sigma_z = 4.07\,\text{m}, \sigma_\psi = 0.30\,\text{rad}, \beta = 6.0\,\text{m}$) with zero `25 m / 3-fix` debounce.
- **`RawOS_FLP` / `RawOS_GPS`**: Raw Android OS location fixes in [`data/haramain_drive.txt`](./data/haramain_drive.txt) evaluated both as raw arrival hold and with simple linear `fix_age` extrapolation.
- **`NaiveBaseline (25m/3fix)`**: Legacy arrival-time interpolation + `500 ms` bearing slerp + `25 m / 3-fix` corridor debounce.

**Synthetic Benchmark (Mean Across 10 Development Seeds):**

| Engine / Baseline | S1 Cruise Along / Cross P95 | S2 Braking Over / Lag | S3 `12°` Exit Commit / Align | S4 `12 m` Step MP False Snaps | S5 `5 s` Curved Tunnel End Along / Cross |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NaiveBaseline (25m/3fix)` | `21.36 / 0.00 m` | `0.00 / 22.50 m` | `7,765 / 8,015 ms` | `0` | `142.78 / 14.70 m` |
| `AgeCompCVBaseline (CV+NK-HMM)` | `2.48 / 2.48 m` | `2.41 / 2.36 m` | `1,235 / 580 ms` | **`4,816`** | `1.42 / 14.52 m` |
| **`PoseZero` (Full Engine)** | **`1.27 / 0.15 m`** | **`0.61 / 1.14 m`** | **`100 / 5 ms`** | **`0`** | **`1.02 / 0.07 m`** |

*Key takeaway:* Against a competent constant-velocity baseline (`AgeCompCVBaseline`), `PoseZero`'s steady-cruise gain is **2× along-track** (not 17×); the decisive IMU+HMM wins occur during **hard braking (`2–4×`)**, **curved tunnels (`0.07 m` vs `14.52 m` cross-track)**, and **breaking the ramp-commit vs. multipath trade-off** (`100 ms` commit with `0` S4 false snaps vs. `1,235 ms` with `4,816` false snaps).

**Haramain Field Log (`n = 1` Development Drive, `99.6 s`, `206` OSM Edges, OSM Fork Node at `t_ref = 67.17 s` FLP / `66.98 s` GPS):**

| Provider & Method | P95 \|Along\| vs. Non-Causal `tFix` Interp\* | Med Signed Along\* | OSM Ramp Commit (`Δt` Post-Fork, $p \ge 0.70$) | Cruise (`30–65 s`) False Snaps | Curve Heading Lag vs. Non-Causal `tFix` Ref (`76–90 s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `[FLP] RawOS_FLP (arrival hold)` | `18.34 m` | `-6.86 m` | N/A (map-free) | N/A | `+0.26 s` |
| `[FLP] RawOS_FLP (fix_age extrap)` | **`1.46 m`** | `+0.01 m` | N/A (map-free) | N/A | `+0.26 s` |
| `[FLP] NaiveBaseline (25m/3fix)` | `22.77 m` | `-15.78 m` | `76.22 s (+9.05 s)` | `0` | `+0.72 s` |
| `[FLP] AgeCompCVBaseline (CV+NK-HMM)` | **`1.46 m`** | `+0.01 m` | `68.15 s (+0.98 s)` | `0` | `+0.26 s` |
| **`[FLP] PoseZero` (Full Engine)** | `2.32 m` | `+0.14 m` | `70.20 s (+3.03 s)` | `0` | **`-0.54 s`** (leads 1 Hz ref) |
| `[GPS] RawOS_GPS (arrival hold)` | `17.74 m` | `-6.52 m` | N/A (map-free) | N/A | `+0.31 s` |
| `[GPS] RawOS_GPS (fix_age extrap)` | **`1.37 m`** | `+0.01 m` | N/A (map-free) | N/A | `+0.31 s` |
| `[GPS] NaiveBaseline (25m/3fix)` | `22.08 m` | `-15.67 m` | `75.93 s (+8.95 s)` | `0` | `+0.89 s` |
| `[GPS] AgeCompCVBaseline (CV+NK-HMM)` | **`1.37 m`** | `+0.01 m` | `67.93 s (+0.95 s)` | `0` | `+0.31 s` |
| **`[GPS] PoseZero` (Full Engine)** | `2.12 m` | `+0.03 m` | `70.10 s (+3.12 s)` | `0` | **`-0.53 s`** (leads 1 Hz ref) |

*\*Reminder: The non-causal `tFix` reference linearly interpolates the raw GNSS fixes themselves, so `RawOS (fix_age extrap)` and `AgeCompCVBaseline` naturally achieve lower residual (`1.37–1.46 m`) on smooth open-sky cruise than an IMU EKF (`2.12–2.32 m`). Conversely, during the `-14°/s` exit curve (`76–90 s`), `PoseZero`'s `106.3 Hz` gyroscope leads the 1 Hz GNSS-interpolated heading by `~0.53 s` (`~0.80 s` ahead of `AgeCompCV`, `~1.26–1.42 s` ahead of `NaiveBaseline`).*

<p align="center">
  <img src="./docs/figures/fig3_haramain_telemetry.svg" alt="Figure 3: Haramain 99.6 s Field Telemetry" width="100%" />
</p>

### 3.2 Corridor Hysteresis Sweep

Parameterizing `NaiveBaseline` across debounce settings demonstrates that the `+6.02 s` Haramain commit gap vs. `25 m / 3-fix` is not a fixed physical constant—it scales linearly with lateral debounce distance $d / (v\sin\theta)$:

| `NaiveBaseline` Debounce | Theoretical $d / (v\sin 12^\circ)$ (S3) | S3 `12°` Ramp Commit | S4 `12 m` MP False Snaps | Haramain `FLP` Commit (`Δt` Post-Fork) | Delay vs. `PoseZero` | Haramain Cruise Snaps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `5 m / 1 fix` | `1.27 s` | `2,003 ms` | **`4,860`** | `68.15 s (+0.98 s)` | `-2.05 s` | `0` |
| `10 m / 2 fix` | `2.55 s` | `3,592 ms` | **`4,920`** | `69.15 s (+1.98 s)` | `-1.05 s` | `0` |
| `15 m / 2 fix` | `3.82 s` | `5,395 ms` | **`492`** | `73.17 s (+6.00 s)` | `+2.97 s` | `0` |
| `25 m / 3 fix` | `6.37 s` | `7,765 ms` | `0` | `76.22 s (+9.05 s)` | `+6.02 s` | `0` |

On clean open-sky roads (`Haramain`, zero multipath), `5 m / 1 fix` commits `2.05 s` earlier than `PoseZero`; under `12 m` service-road multipath (S4), every threshold below `25 m / 3 fix` fails.

### 3.3 Additive Module Ablation

Isolating each subsystem cumulatively across synthetic scenarios (10 dev seeds) and Haramain (`FLP` / `GPS`):

| Cumulative Configuration | S1 P95 Along | S2 Brake Over / Lag | S3 Signed Commit | S5 Tunnel End Along | Haramain `FLP` P95 (`Δt_fork`) | Haramain `GPS` P95 (`Δt_fork`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. Age-Compensated CV + NK-HMM` | `2.48 m` | `2.41 / 2.36 m` | `1,235 ms` | `1.42 m` (`14.5 m` cr) | `1.46 m (+0.98 s)` | `1.37 m (+0.95 s)` |
| `2. + IMU EKF (no buffered replay, no κ_s)` | `11.46 m` | `0.00 / 11.69 m` | `630 ms` | `9.18 m` | `3.31 m (+3.25 s)` | `2.77 m (+3.47 s)` |
| `3. + Delayed-Measurement Buffered Replay (no κ_s)` | `1.27 m` | `0.61 / 1.14 m` | `357 ms` | `1.02 m` | `2.32 m (+3.27 s)` | `2.12 m (+3.33 s)` |
| `4. + Curvature-Yaw HMM (κ_s) [Full PoseZero]` | `1.27 m` | `0.61 / 1.14 m` | **`100 ms`** | `1.02 m` | `2.32 m (+3.03 s)` | `2.12 m (+3.12 s)` |

*Key findings:*
1. Adding an IMU EKF **without** delayed-measurement replay degrades longitudinal accuracy catastrophically (`2.48 m → 11.46 m` in S1) because applying `250–550 ms` stale fixes directly onto the current propagated state drags the filter backward by $v \cdot \text{fix\_age}$.
2. Adding buffered replay restores full kinematic accuracy (`11.46 m → 1.27 m` in S1, `11.69 m → 1.14 m` lag in S2).
3. Adding the curvature-yaw term $\kappa_s$ cuts synthetic constant-radius S3 exit commit by `3.6×` (`357 ms → 100 ms`), whereas on the real Haramain clothoid-like ramp it advances commit more modestly (`-0.24 s` FLP, `-0.21 s` GPS) because real ramp curvature builds gradually from $\kappa \approx 0$.

### 3.4 Filter Consistency (`NEES` & `NIS`)

We evaluate average **NEES** against synthetic ground truth (1 Hz post-warmup samples at the exact EKF snapshot epoch) and **NIS** on pre-update GNSS innovations across synthetic and field drives, compared against exact two-sided 95% $\chi^2$ acceptance bounds (Bar-Shalom et al., 2001):

| Consistency Metric | DOF | $N$ | Observed Mean | 95% $\chi^2$ Mean Bounds | Single-Epoch $\le \chi^2_{0.95}$ | Candid Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `S1 Highway NEES (2-DOF pos)` | `2` | `170` | **`9.11`** | `[1.71, 2.31]` | `47.6%` | Overconfident ($P$ too small) |
| `S1 Highway NEES (4-DOF kin)` | `4` | `170` | **`13.00`** | `[3.59, 4.44]` | `53.5%` | Overconfident ($P$ too small) |
| `S2 Braking NEES (2-DOF pos)` | `2` | `110` | **`12.50`** | `[1.64, 2.39]` | `40.9%` | Overconfident ($P$ too small) |
| `S2 Braking NEES (4-DOF kin)` | `4` | `110` | **`16.20`** | `[3.49, 4.55]` | `36.4%` | Overconfident ($P$ too small) |
| `S1 Highway NIS (Along / Cross / 4-ch)` | `1 / 1 / 4` | `784` | `0.39 / 0.43 / 1.27` | `[0.90, 1.10]` / `[3.80, 4.20]` | `99.9 / 100 / 100%` | Conservative $R$ / correlated tracking |
| `S2 Braking NIS (Along / 4-ch)` | `1 / 4` | `488` | `0.42 / 2.26` | `[0.88, 1.13]` / `[3.75, 4.25]` | `100 / 99.6%` | Conservative $R$ |
| `Haramain FLP NIS (Along / Cross / 4-ch)` | `1 / 1 / 4` | `80 / 80 / 75` | `0.15 / 0.08 / 0.46` | `[0.71, 1.33]` / `[3.39, 4.66]` | `100%` | Conservative $R$ + OS FLP smoothing |
| `Haramain GPS NIS (Along / Cross / 4-ch)` | `1 / 1 / 4` | `79 / 79 / 74` | `0.12 / 0.06 / 0.33` | `[0.71, 1.34]` / `[3.38, 4.67]` | `100%` | Conservative $R$ + chipset smoothing |

**Root cause of the high-NEES / low-NIS split:** Both synthetic `AR(1)` GNSS errors ($\tau_{\text{corr}} = 2.5\,\text{s}$ at `5 Hz`, lag-1 correlation $0.923$) and real OS-smoothed fixes are strongly time-correlated, whereas the 6-state EKF assumes white measurement noise. Because consecutive fixes share nearly the same bias, the EKF tracks the bias closely—producing small fix-to-fix innovations (`NIS < 1`)—while repeatedly fusing correlated fixes collapses $P_{pp}$ below the true unobservable bias variance (`NEES > DOF`). Mitigating this properly requires either augmenting the state with a Gauss-Markov GNSS bias state (Groves, 2013) or inflating $R$ by the effective correlation time $\approx 2\tau_{\text{corr}}/\Delta t$ (at the cost of slower maneuver convergence).

<p align="center">
  <img src="./docs/figures/fig4_ablation_and_consistency.svg" alt="Figure 4: Module Ablation, Hysteresis Sweep, NEES/NIS Consistency & Blind Calibration Sanity Check" width="100%" />
</p>

> **Figure 4:** *(A1–A2) Unbroken linear-axis ablation and corridor-hysteresis sweep showing why buffered replay is mandatory and how debounce distance trades ramp delay against S4 multipath safety. (B1) Normalized $\text{Mean}/\text{DOF}$ consistency ratio on a continuous $\log_{10}$ axis with exact 95% $\chi^2$ bands. (B2) End-of-drive blind self-calibration sanity check on Haramain against withheld Android OS `UncalAccel`/`UncalGyro` bias fields (explicitly noted as OS estimates, not factory hardware truth).*

### 3.5 Synthetic Accuracy Gates (Dev vs. Held-Out Disjoint Seeds) & Systems Checks

Non-accuracy checks (compute latency, determinism) are reported separately from accuracy gates. Exit commit is defined explicitly as sustained `matchedSegmentId === 'exit_ramp' && matchConfidence >= 0.70`, measured **signed** relative to the physical gore/divider without clamping negative values to `0 ms`.

<details>
<summary><strong>13 Development-Seed Accuracy Gates (10 Dev Seeds) + 20 Held-Out Disjoint Seeds (1001..1020)</strong></summary>

| Scenario | Pass Criterion | Dev Seeds (`10` seeds) | Held-Out Seeds (`1001..1020`, `20` seeds) |
| :--- | :--- | :--- | :--- |
| **S1** Steady Highway (`100 km/h`, `AR(1)`) | Mean `< 1.5 m`, Max `< 2.75 m`, Cr `< 0.5 m` | `10/10` (Mean `1.27 m`, Max `2.62 m`, Cr `0.21 m`) | **`20/20` (`100%`)** · Mean `1.26 m`, Max `2.66 m` |
| **S2** Hard Braking (`-4 m/s²`, `2°` Pitch Dive) | Mean `<= 1.0/1.5 m`, Max `<= 2.35/2.95 m` | `10/10` (Mean `0.61/1.14 m`, Max `1.75/2.71 m`) | **`19/20` (`95%`)** · Mean `0.42/1.11 m`, Max `1.55/3.04 m`\* |
| **S3** `12°` Narrow Exit Turn (Signed Post-Gore) | `0 <= Commit, Align < 250 ms` ($p \ge 0.70$) | `10/10` (Commit `[+100, +100] ms`, Align `100 ms`) | **`20/20` (`100%`)** · Commit `[+100, +100] ms` |
| **S4** Parallel Service Road + `12 m` Step MP | `0` false `service_road` snaps | `10/10` (`0` snaps) | **`20/20` (`100%`)** · `0` snaps |
| **S5** Curved Tunnel Outage (`5.0 s`) | Along `< 3.5 m` at tunnel exit | `10/10` (Worst `2.13 m`) | **`20/20` (`100%`)** · Mean `1.47 m`, Max `3.19 m` |
| **S6** Mainline Lane Change `30 m` Pre-Fork | `0` false `exit_ramp` commits | `10/10` (`0` commits) | **`20/20` (`100%`)** · `0` commits |
| **S7** Gradual `0 → 12 m` MP Ramp + `4°` Course | `0` false `service_road` snaps | `10/10` (`0` snaps) | **`20/20` (`100%`)** · `0` snaps |
| **S8** Post-Tunnel Re-Acquisition Continuity | Max 1-frame (`16.7 ms`) step `< 0.55 m` | `10/10` (`0.527 m/frame`) | **`20/20` (`100%`)** · Max `0.530 m/frame` |
| **S9** Short Curved Tunnel (`2.5 s`, `3.95 m` Offset) | No CUSUM deadlock; Cross `< 1.0 m` @ `+3 s` | `10/10` (`3.95 m → 0.20 m`) | **`20/20` (`100%`)** · Post-3s Max `0.19 m` |
| **S10** `6.0 s` Stop (`ZUPT/ZARU`) + `90°` Turn | Pos `< 0.4 m`, $\psi < 2^\circ$, Turn `< 300 ms` | `10/10` (`0.27 m`, `0.80°`, `83 ms`) | **`20/20` (`100%`)** · `0.30 m`, `1.02°`, `117 ms` |
| **S11** Late Exit Swerve (`+15 m` Past Gore) | Post-swerve (`>= +100 ms`), `\|SignedVsDiv\| < 450 ms` | `10/10` (`[-400, -150] ms` `PRE-DIV`†) | **`20/20` (`100%`)** · `[-383, -133] ms` (`PRE-DIV`†) |
| **S12** Multi-Rate (`30/60/120 Hz` × `50/100 Hz`) | S2/S3/S6 pass; S3 commit spread `< 100 ms` | `10/10` (All pass, discrete 100 ms IMU batch) | Verified on dev rate matrix |
| **S13** Mid-Drive Cradle Bump (`+15°` @ `5 s`) | Yaw `< 6°`, Over `<= 1.2 m`, Lag `<= 2.8 m` | `10/10` (`4.7°`, Over `0.19 m`, Max Lag `1.72 m`) | **`19/20` (`95%`)** · Yaw `2.9°`, Max Over `1.70 m`\* |

*\*Held-out overall pass rate: **`238 / 240` (`99.2%`)** with `0` false snaps, `0` false exit commits, and `0` NaNs. The 2 held-out threshold misses (`S2` lag `3.04 m` vs `2.95 m`; `S13` overshoot `1.70 m` vs `1.20 m`) reflect finite-sample `AR(1)` noise realizations exceeding thresholds originally selected on the 10 dev seeds.*
*†In **S11**, `YawMapMatcher` commits `133–400 ms` **before** the vehicle center crosses the geometric midline `|n|=|y|` (`+317 to +567 ms` after swerve onset) due to tight `6°` heading weighting during the `-39.5°/s` swerve and `AR(1)` lateral wander; this is reported explicitly as negative signed `PRE-DIVIDER` timing rather than clamped to `0 ms`.*

</details>

**Systems Checks (Reported Separately from Accuracy):**
- **Bitwise Determinism:** Identical `Object.is` outputs across repeated runs and across interleaved concurrent `PoseZeroEngine` instances (instance-scoped `EkfScratchWorkspace`).
- **Worst-Case Runtime Profile (`206`-Edge Real OSM Graph, 5 Warmed Full Passes = `29,940` `step()` calls, solo run):**
  - **Hardware:** `13th Gen Intel(R) Core(TM) i7-1355U` (12 logical cores, `win32-x64`) · Node `v26.11.1` (V8 `14.6.202.34-node.37`).
  - **Cold First-Pass Max** (includes JIT + `WeakMap` OSM graph compilation): `~0.97 ms` (up to `~2.1 ms` under load).

| Frame Category (`206` OSM Edges) | Sample Count | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| All `step()` frames | `29,940` | `0.011` | `0.040` | `0.092` | `1.00` |
| Render-only (readout + HMM) | `24,495` | `0.009` | `0.023` | `0.038` | `0.75` |
| Regular IMU batch (no GNSS) | `4,935` | `0.031` | `0.080` | `0.132` | `0.80` |
| **Buffered Replay (GNSS rewind + IMU replay)** | `450` | `0.032` | `0.084` | `0.137` | `0.22` |
| **Alignment Repropagation (multi-second replay)** | `60` | **`0.393`** | **`0.739`** | **`0.998`** | **`1.00`** |

*Note on memory & tail latency:* EKF matrix operations use instance-scoped pre-allocated `Float64Array` scratch workspaces (zero GC inside `ekf.ts`, reentrant across instances). However, the delayed-measurement replay ring buffer ([`src/engine/ringBuffer.ts`](./src/engine/ringBuffer.ts)) allocates `EkfState` / `Float64Array(36)` snapshots on IMU append and multi-second alignment repropagations (`0.39–1.00 ms` solo on i7-1355U, rising to `1.2–2.6 ms` with V8 GC spikes up to `~3.4 ms` under background CPU load / frequency scaling). A native mobile SDK port should replace the dynamic array with a fixed circular pool.

---

## 4. Tunable Parameters Table

Key constants across `src/engine/` and how each was chosen:

| Parameter | Value | Module | Selection Basis |
| :--- | :---: | :--- | :--- |
| `psdAccelM2ps3` ($S_a$) | `0.016 m²/s³` | `ekf.ts` | MEMS accelerometer noise floor + road vibration margin |
| `psdGyroRad2ps` ($S_\omega$) | `1.2e-6 rad²/s` | `ekf.ts` | Smartphone MEMS gyro white noise (~`0.008 rad/s` @ 100 Hz) |
| `psdLatSlipM2ps` ($S_{\text{lat}}$) | `6.0e-4 m²/s` | `ekf.ts` | Non-holonomic tire slip allowance (tuned on synthetic dev seeds) |
| `psdAccelBiasRw` / `psdGyroBiasRw` | `6e-5 m²/s⁵` / `1e-7 rad²/s³` | `ekf.ts` | Slow bias random walk (tuned on synthetic dev seeds) |
| `S_{a,unaligned}` | `1.45 m²/s³` | `ekf.ts` | Unaligned longitudinal PSD boost (added from Haramain Bug 3) |
| `gateAlongSigma` / `gateCrossSigma` | `3.6` / `2.9` | `ekf.ts` | Huber hinge (along) & Mahalanobis gate (cross) (dev seeds) |
| `cusumDecay` / `cusumThreshold` | `0.80` (@ 5 Hz) / `5.4` | `ekf.ts` | Ramp multipath rejection vs. post-tunnel recovery (dev seeds) |
| `outageGapSec` | `1.45 s` | `ekf.ts` | Outage recovery trigger for `>= 2.0 s` tunnels (dev seeds) |
| `maxHorizonMs` | `4,500 ms` | `ringBuffer.ts` | Covers calm-merge alignment window (`2.5–4.1 s`) + `fix_age` |
| `residualTauMs` / `maxResidualGlideSpeedMps` | `220 ms` / `4.0 m/s` | `poseZeroEngine.ts` | Visual jump smoothing under `< 0.55 m/frame` continuity gate |
| `aidTauMs` / `maxAidSpeedMps` | `180 ms` / `5.5 m/s` | `poseZeroEngine.ts` | 2D vector road aid (tuned from Haramain Bug 4 vertex seams) |
| `sigmaPosM` / `sigmaHeadingRad` / `sigmaYawRateRadps` | `3.5 m` / `0.105 rad` / `0.072 rad/s` | `mapMatcher.ts` | HMM emission std devs (dev seeds S3/S4/S6/S7/S11) |
| `tauObsSec` | `0.025 s` | `mapMatcher.ts` | Emission rate-normalization horizon (dev seeds S12) |
| `fastAlignThresh` / `calmAlignThresh` | `1.85 m/s²` / `0.48 m/s²` | `frameAligner.ts` | Fast window (dev seeds); calm window added from Haramain Bug 2 |

---

## 5. Honest Production Gaps & Known Failure Modes

Moving from this research prototype to a production mobile navigation engine requires solving the following known architectural and physical limitations:

1. **Android `FLP` Double-Counting:** Android's Fused Location Provider (`FLP`) already fuses smartphone IMU internally. Feeding `FLP` + raw IMU into a second EKF double-counts correlated inertial information—the root cause of `FLP`'s overconfident `~1.2 m` reported accuracy (Bug 3) and low field `NIS` (`0.08–0.15`). Production fusion should prefer raw chipset GNSS (`GPS` / `GnssMeasurement`) or explicitly model correlated provider errors.
2. **Thermal Gyroscope Bias Walk (`x/y` Axes):** `FrameAligner` freezes the 3D gyroscope bias seed $\hat{\mathbf{b}}_{g,0}$ once at startup so the EKF owns vertical $b_\omega$. Over `30–60 min` drives with cabin heating/sunload, unmodeled thermal drift on the horizontal gyro axes causes gravity-vector tilt drift—completely unexposed in a `99.6 s` cold-soak recording.
3. **Road Grade vs. Longitudinal Accelerometer Bias ($b_a$) Unobservability:** In a 2D planar model without pitch estimation, a sustained `3%` highway grade projects $g\sin(\arctan 0.03) \approx 0.29\,\text{m/s}^2$ onto $f_{x,V}$, which is mathematically indistinguishable from $b_a$. Entering or leaving a long hill/ramp biases $b_a$ until re-converged on flat road—unexposed on flat Jeddah terrain.
4. **Clothoid Transitions vs. Step Curvature:** Real highway off-ramps use Euler-spiral clothoid entry transitions where curvature grows linearly from $\kappa(0) = 0$. Early $(\hat{\omega}_z - \hat{v}\kappa_s)$ separation is weaker than on synthetic constant-radius forks (confirmed in §3.3: $\kappa_s$ cut S3 commit by `-257 ms`, but Haramain commit by only `-210 to -240 ms`).
5. **Lever Arm, Lane Offset & OSM Centerline Error:** The phone cradle sits offset from the vehicle rear-axle center of rotation (lever arm induces $\boldsymbol{\omega} \times (\boldsymbol{\omega} \times \mathbf{r})$ and $\dot{\boldsymbol{\omega}} \times \mathbf{r}$ on tight turns), and real multilane carriageways offset drivers `3–7 m` laterally from OSM centerlines—compounded by stale or misaligned OSM road geometry.
6. **Boxcar Decimation Aliasing:** [`logAdapter.ts`](./src/io/logAdapter.ts) downsamples `> 150 Hz` IMU streams (`212.6 Hz → 106.3 Hz`) via a 2-tap boxcar average. While zero-phase, a 2-tap boxcar has poor stopband attenuation (`-13 dB` first sidelobe), allowing high-frequency engine/suspension harmonics near Nyquist to alias into the passband; production ingestion should use a proper anti-aliasing FIR/IIR lowpass filter.
7. **Unmounted / Handheld Motion:** `FrameAligner` assumes a rigid cabin cradle (tolerating discrete bumps) and will degrade if a passenger picks up or pockets the phone; requires a mount-stability classifier with automatic fallback to isotropic course/speed fusion.
8. **3D Stacked Roads, Urban Canyon NLOS & Reverse Gear:** Planar 2D ENU cannot separate stacked viaducts/overpasses from frontage roads without barometric altitude (`TYPE_PRESSURE`) + OSM `layer`/`bridge` tags; sustained `30–80 m` urban-canyon NLOS requires raw `GnssMeasurement` pseudorange/ADR tight coupling; reverse gear (`v < 0`) is clamped out (`v >= 0`).
9. **Held-Out Multi-Drive Field Validation (`n >= 20`) & Native Mobile Profiling:** True generalization requires at least 20 held-out real drives across distinct phones, hilly terrain, urban canyons, tunnels, and cloverleaf ramps against an RTK/INS reference, plus porting `src/engine/` to Rust/C++ (`NDK`/`Swift`) with fixed-pool memory and profiling thermal/latency budgets on budget mobile SoCs.

---

## 6. Reproducing Results & Interactive Visualizer

```bash
# 1. Install dependencies (Node.js >= 22.6)
npm install

# 2. Run unit tests, math checks, 13 dev-seed gates, 20 held-out seeds, and field regressions
npm test

# 3. Run honest comparator, hysteresis sweep, ablation, NEES/NIS, and worst-case latency profiler
npm run bench

# 4. Deterministically regenerate all 4 SVG figures from live engine runs
npm run figures

# 5. Typecheck and build production bundle
npm run build

# 6. Launch the 60 FPS interactive replay visualizer (synthetic + Haramain + custom log drag-and-drop)
npm run dev
```

Detailed mathematical equations are in **[`ARCHITECTURE.md`](./ARCHITECTURE.md)**; the field post-mortem and bug history are in **[`CASE_STUDY.md`](./CASE_STUDY.md)**.

---

## 7. References

- Bar-Shalom, Y., Li, X. R., & Kirubarajan, T. (2001). *Estimation with Applications to Tracking and Navigation*. Wiley-Interscience. (NEES/NIS filter consistency tests; delayed measurement updating.)
- Bar-Shalom, Y. (2002). Update with Out-of-Sequence Measurements in Tracking: Exact Solution. *IEEE Transactions on Aerospace and Electronic Systems*, 38(3), 769–777.
- Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems* (2nd ed.). Artech House.
- Huber, P. J. (1964). Robust Estimation of a Location Parameter. *Annals of Mathematical Statistics*, 35(1), 73–101.
- Newson, P., & Krumm, J. (2009). Hidden Markov Map Matching Through Noise and Sparseness. *Proceedings of the 17th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems (GIS '09)*, 336–343.
- Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1/2), 100–115.

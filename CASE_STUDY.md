# Engineering Case Study & Field Post-Mortem: PoseZero

This document records the design trade-offs, honest comparator and ablation findings, filter-consistency audit, four real-world field bugs caught on asphalt, and production gaps for `PoseZero`.

---

## 1. Evidence Boundaries & What This Case Study Does (and Does Not) Claim

Before reviewing metrics, four methodological boundaries apply throughout:

1. **Single-Drive Field Regression (`n = 1` Training Log):** Real-world data comes from one `99.6 s` open-sky smartphone recording on Al Harameen Road, Jeddah ([`data/haramain_drive.txt`](./data/haramain_drive.txt), `Xiaomi 22071212AG`, `~31.5°` rigid dashboard cradle, flat terrain, 1 highway exit fork) paired with `206` directed OpenStreetMap edges ([`data/real_osm_roads.json`](./data/real_osm_roads.json)). All four field bugs in §3 were discovered and fixed on this same drive, so it is a **development/regression log, not held-out field validation**.
2. **Non-Causal `tFix` Field Reference (Not RTK Truth):** Without a cm-level RTK/INS reference, field along-track residuals are measured against non-causal piecewise-linear interpolation of the filter's own GNSS input fixes placed at $t_{\text{fix}} = t_{\text{arr}} - \Delta t_{\text{age}}$. That metric isolates causal latency and tracking continuity—not absolute positioning accuracy (a non-causal interpolator scores `0.00 m`, and simple `fix_age` constant-velocity extrapolation achieves `1.46 m` vs. `PoseZero`'s `2.32 m` on straight cruise).
3. **Route-Free Map Matching:** `PoseZero` operates without an active turn-by-turn route prior. Commercial navigation stacks have route priors that simplify planned-exit disambiguation (though route-free accuracy still matters for unplanned turns and rerouting).
4. **Honest Comparator Framing:** The legacy `NaiveBaseline` (`25 m / 3-fix` corridor debounce, `500 ms` bearing slerp, ignores `fix_age`, freezes in tunnels) illustrates a defensive uncompensated stack, not a modern baseline. We therefore evaluate against `AgeCompCVBaseline` (age-compensated constant velocity + smooth tunnel coasting + Newson & Krumm 2009 HMM) and raw OS `FLP`/`GPS` fixes (`RawOS_FLP` / `RawOS_GPS`) alongside a parameterized hysteresis sweep.

---

## 2. Core Trade-Off: Parallel Service-Road Immunity vs. Exit-Ramp Commit Latency

A `25 m / 3-fix` corridor debounce suppresses `12 m` parallel-road multipath steps (S4: `0` false snaps), but on a `12°` exit ramp at `68 km/h` ($v\sin 12^\circ = 3.93\,\text{m/s}$) it forces a theoretical delay of $d / (v\sin 12^\circ) \approx 6.37\,\text{s}$ (`7,765 ms` empirical in S3, `76.22 s` / `+9.05 s` post-fork on Haramain).

Sweeping `NaiveBaseline` across debounce settings (`npm run bench`) makes this trade-off explicit:
- `5 m / 1 fix`: S3 commit drops to `2,003 ms` and Haramain commits at `68.15 s` (`2.05 s` *earlier* than `PoseZero` on this open-sky drive), **but S4 suffers `4,860` false service-road snaps**.
- `10 m / 2 fix`: S3 `3,592 ms`, **S4 `4,920` false snaps**, Haramain `69.15 s`.
- `15 m / 2 fix`: S3 `5,395 ms`, **S4 `492` false snaps**, Haramain `73.17 s`.
- `25 m / 3 fix`: S3 `7,765 ms`, S4 `0` false snaps, Haramain `76.22 s` (`+6.02 s` after `PoseZero`).

Similarly, `AgeCompCVBaseline` (age-compensated CV + Newson-Krumm HMM, no artificial debounce) achieves strong straight-cruise tracking (`2.48 m` S1, `1.46 m` Haramain `FLP`) and early open-sky ramp commit (`68.15 s`, `+0.98 s` post-fork), **but fails S4 with `4,816` false snaps, drifts `14.52 m` cross-track in the `5 s` curved tunnel (S5), overshoots/lags `2.41 / 2.36 m` under `-4 m/s²` braking (S2), and lags `-14°/s` real curve heading by `+0.26 s` (`0.80 s` behind `PoseZero`)**.

### What Each `PoseZero` Subsystem Actually Contributes (Ablation Summary)

Running the 4-stage additive ablation (`npm run bench`):
1. **`AgeCompCVBaseline` (baseline):** S1 `2.48 m`, S2 `2.41 / 2.36 m`, S3 `1,235 ms`, S5 `1.42 m` along (`14.52 m` cross), Haramain `FLP` `1.46 m` (`+0.98 s` post-fork).
2. **`+ 6-State IMU EKF` (without buffered replay, without $\kappa_s$):** S1 degrades to **`11.46 m`**, S2 lag jumps to **`11.69 m`**, Haramain `FLP` worsens to `3.31 m`. Applying delayed GNSS fixes (`fix_age = 115–550 ms`) directly to the current IMU-propagated state pulls the EKF backward by $v \cdot \text{fix\_age}$ on every fix.
3. **`+ Delayed-Measurement Buffered Replay` (without $\kappa_s$):** Rewinding to `tFixMs` and replaying IMU forward cuts S1 from `11.46 m → 1.27 m`, S2 lag from `11.69 m → 1.14 m`, S5 from `9.18 m → 1.02 m` (`0.07 m` cross), and Haramain `FLP` from `3.31 m → 2.32 m`.
4. **`+ Curvature-Yaw HMM` ($\kappa_s$, Full `PoseZero`):** Cuts synthetic circular-arc S3 exit commit from `357 ms → 100 ms` (`3.6×`), while advancing Haramain's clothoid-like ramp commit more modestly from `+3.27 s → +3.03 s` (`FLP`, `-240 ms`) and `+3.33 s → +3.12 s` (`GPS`, `-210 ms`).

---

## 3. Four Field Bugs Caught Only on Asphalt (`n = 1` Development Drive)

Running unmodified lab code (which passed all synthetic dev seeds) on `data/haramain_drive.txt` + `data/real_osm_roads.json` exposed four failure modes missed by the synthetic suite:

### Bug 1: Stationary Cold-Start Unobservable Heading Lockout (`1,383.8 m` Divergence)
- **What broke:** Every synthetic scenario started moving ($v_0 \ge 8\,\text{m/s}$) with valid initial Doppler course. The real drive started **parked for `11.8 s`** (`SpeedMps = 0.0`, empty `BearingDegrees`). `PoseZero` defaulted $\psi_0 = 0^\circ$ (East) with a tight prior $P_{\psi\psi} = 0.02\,\text{rad}^2$ ($\sigma_\psi \approx 8.1^\circ$). When the car pulled out Northwest (`328°` compass = `+122°` ENU), valid course updates were `> 14σ` away—gating `80 / 102` fixes, saturating cross-track CUSUM, and diverging `1,383.8 m` (`FLP`) / `213.0 m` (`GPS`).
- **Fix:** Added explicit `headingLocked` observability tracking in [`ekf.ts`](./src/engine/ekf.ts). Stationary cold starts initialize $P_{\psi\psi} = \pi^2$ and update $(p_x, p_y)$ isotropically without directional CUSUM until the first moving Doppler fix ($v \ge 1.4\,\text{m/s}$) locks $\psi$.

### Bug 2: Calm Real-World Highway Merge (`0.55 m/s²`) Missing the `1.85 m/s²` Yaw Alignment Gate
- **What broke:** Synthetic scenarios began with crisp `2.5–4.0 m/s²` ramps. The real driver merged smoothly from `0` to `70.6 km/h` over `46 s` at `0.45–0.63 m/s²`, never crossing `FrameAligner`'s `0.65–1.2 s` fast gate (`1.85 m/s²`). Mount yaw stayed unaligned ($g_A = 0$) for `67.1 s` until exit braking.
- **Fix:** Added the `2.5–4.1 s` straight-merge 2D unit-Procrustes scale (`aKinMag > 0.48 m/s²`, `|Δψ| < 0.16 rad`, fixed $\lambda = 0.72$) inside the `4.5 s` replay horizon, locking mount yaw during pull-out (`t = 19.15 s` FLP / `18.93 s` GPS).

### Bug 3: Overconfident `FLP` Accuracy Causing a 30-Second Along-Track Lockout
- **What broke:** During the `t = 13–19 s` pull-out ($g_A < 1$), chipset speed lagged actual displacement and the EKF trailed by `~7.5 m`. Because Android `FLP` internally fuses IMU and reported overconfident `horizontalAccuracyM ≈ 1.2–1.6 m` (correlated double-counting!), binary Mahalanobis gating rejected `30` consecutive along-track fixes for `35 s`, letting `PoseZero` drop to `-22.28 m` before snapping `+20 m` at `t = 52 s`. An unsigned Euclidean lead UI metric masked the sign inversion as `+14.21 m`.
- **Fix (and subsequent mathematical hardening):** Replaced binary along-track rejection with **true linear Huber IRLS variance inflation** $\tilde{R}_\parallel = R_\parallel (|z_\parallel|/\gamma_\parallel)$ on isolated outliers (fixing an earlier quadratic $(|z_\parallel|/\gamma_\parallel)^2$ redescending implementation that mislabeled itself as Huber) plus directional $P_\parallel$ recovery on two consecutive same-sign outliers, quadratic unaligned PSD $S_{a,\text{unaligned}}(1 - g_A)^2$ ($1.45\,\text{m}^2/\text{s}^3$), low-speed chord speed blending, and signed longitudinal telemetry.

### Bug 4: OSM Polyline Vertex Normal Flips (`0.777 m` Jump) & `30 km/h` Predecessor Bounce
- **What broke:** On `206` real OSM edges, smoothing lateral road aid as a 1D scalar multiplied by segment normal $\hat{\mathbf{n}}$ caused a `0.777 m` single-frame jump across angled polyline vertices where $\hat{\mathbf{n}}$ rotated instantaneously, and a predecessor-jitter hazard fired at `8.3 m/s` (`30 km/h`), bouncing backward from `secondary` onto `motorway_link` in `GPS` mode.
- **Fix:** Switched road aid smoothing to a rate-bounded 2D ENU vector ($\tau = 180\,\text{ms}$, slew cap `5.5 m/s`, reducing max single-frame step to `0.349 m`) and restricted backward predecessor transitions strictly to low-speed creep (`speedMps < 2.0 m/s`).

---

## 4. Hardening Audit Findings (Math, Consistency, Held-Out Seeds & Tail Latency)

A scientific hardening pass caught and exposed five subtler issues:

1. **Huber vs. Redescending M-Estimator (`ekf.ts`):** The original `huberScale = (absZ / gamma)^2` scaled $R$ quadratically, yielding redescending influence $\propto 1/|\nu| \to 0$. Switching to true linear Huber (`absZ / gamma`) restores bounded constant L1 influence with zero synthetic or field regressions.
2. **Pitch-Dive Gravity Sign in Documentation:** Under FLU specific force $\mathbf{f} = \mathbf{a} - \mathbf{g}$, `physicsGenerator.ts` correctly computed $f_{x,V} = a_{\text{lon}}\cos\theta - g\sin\theta$ (`-0.342 m/s²` during `-4.0 m/s²` braking, amplifying measured deceleration to `-4.34 m/s²`), whereas earlier docs inverted the sign to `+0.34 m/s²` "opposing braking." Docs and unit tests now enforce the exact physics.
3. **S11 Pre-Divider Anticipation Hidden as `0 ms`:** Clamping `Math.max(0, tCommit - dividerCrossMs)` had masked `-400 to -150 ms` pre-divider commits during S11's `-39.5°/s` swerve as `0 ms`. Removing clamping and requiring explicit posterior $p \ge 0.70$ exposes exact signed timing (`[-400, -150] ms` dev / `[-383, -133] ms` held-out, all `>= +317 ms` post-swerve-onset), driven by tight `6°` heading weighting and `AR(1)` lateral GPS wander (`±2.5 m` shifts estimated divider crossing by `±250–330 ms`).
4. **Filter Consistency (`NEES` vs. `NIS`):** Auditing `NEES` and `NIS` against exact 95% $\chi^2$ bounds exposed classic correlated-measurement covariance collapse:
   - Synthetic **NEES is overconfident** (`S1` 2-DOF pos = `9.11` vs `[1.71, 2.31]`; 4-DOF kin = `13.00` vs `[3.59, 4.44]`; `S2` 4-DOF kin = `16.20`) because the EKF treats 5 Hz `AR(1)` fixes ($\tau_{\text{corr}} = 2.5\,\text{s}$) as white noise, shrinking $P_{pp}$ below the unobservable bias variance.
   - **NIS is conservative** (`S1` along = `0.39`, `Haramain FLP` along = `0.15`, `GPS` along = `0.12`) because consecutive correlated/smoothed fixes produce small innovations relative to $R$.
5. **Held-Out Generalization & Alignment Repropagation Tail:**
   - Across `20` untouched disjoint synthetic seeds (`1001..1020`), `PoseZero` passed **`238 / 240` (`99.2%`)** with `0` safety/false-snap/NaN failures, and had `2` honest single-seed threshold misses (`S2` braking lag `3.04 m` vs `2.95 m` dev gate; `S13` post-bump overshoot `1.70 m` vs `1.20 m` dev gate).
   - Profiling `29,940` warmed `step()` calls on `206` OSM edges (`13th Gen Intel Core i7-1355U`, Node `v26.11.1`, solo run) shows overall P95 = `0.040 ms` and normal buffered replay P95 = `0.084 ms`, **but multi-second alignment repropagation frames (`60` calls) dominate the tail at P50 = `0.39 ms`, P95 = `0.74 ms`, Max = `1.00 ms`** (rising to `~1.2–2.6 ms` with V8 GC pauses up to `~3.4 ms` under load / CPU frequency scaling).

---

## 5. Honest Production Gaps & Known Failure Modes

1. **Android `FLP` Double-Counting:** Fusing OS-fused `FLP` (which already integrates IMU) with raw MEMS IMU violates independence assumptions, causing overconfident accuracy reports and low `NIS`. Production fusion should ingest raw chipset GNSS (`GPS` / `GnssMeasurement`).
2. **Thermal Gyro Bias Walk (`x/y` Axes):** Freezing 3D `gyroBiasS` at startup leaves unmodeled horizontal thermal drift on `30–60 min` drives, causing slow gravity-leveling tilt error unexposed in a `99.6 s` recording.
3. **Road Grade vs. $b_a$ Unobservability:** A `3%` road slope adds $\approx 0.29\,\text{m/s}^2$ to $f_{x,V}$, indistinguishable from $b_a$ in a 2D planar model without pitch estimation or DEM/altitude fusion.
4. **Clothoid Entry Transitions vs. Constant-Radius Synthetic Forks:** Real ramps enter with $\kappa(0) = 0$ clothoids, yielding smaller early curvature-yaw gains (`-0.24 s` on Haramain vs. `-257 ms` / `3.6×` on synthetic S3).
5. **Lever Arm & Lane Offset vs. OSM Centerline:** Mounting offset from the rear axle introduces centripetal/tangential acceleration biases in tight turns; wide multi-lane highways offset vehicles `3–7 m` from OSM centerlines, and real OSM geometries contain survey/topology errors.
6. **Boxcar Decimation Aliasing:** The `212.6 → 106.3 Hz` 2-tap boxcar average in `logAdapter.ts` has weak stopband rejection (`-13 dB` sidelobe), risking high-frequency vibration aliasing compared to a proper anti-aliasing FIR/IIR lowpass filter.
7. **Unmounted Handheld / Loose-Cradle Motion:** Requires a mount-stability classifier to degrade gracefully to isotropic speed/course fusion when a phone is picked up or pocketed.
8. **3D Stacked Overpasses, Deep Urban Canyon NLOS & Reverse Gear:** Requires barometric altitude (`TYPE_PRESSURE`) + OSM `layer`/`bridge` scoring for stacked viaducts, Android `GnssMeasurement` raw pseudorange/ADR tight coupling for sustained urban NLOS, and signed reverse-velocity (`v < 0`) kinematics for parking maneuvers.
9. **Held-Out Multi-Drive Validation (`n >= 20`) & Native Mobile SDK:** Requires `>= 20` diverse held-out drives (hills, garages, cloverleafs, downtown canyons, multiple phone models) scored against an RTK/INS reference, plus porting `src/engine/` to fixed-memory Rust/C++ and profiling on budget Cortex-A55 SoCs.

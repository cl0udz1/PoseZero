# PoseZero Architecture & Mathematical Specification

This document specifies the exact mathematical models, discrete update equations, and module boundaries implemented in [`src/engine/`](./src/engine/). Every equation and constant below matches the TypeScript implementation line-for-line.

---

## 1. Module Isolation, Memory Model & Reentrancy

Strict module boundaries prevent synthetic ground-truth leakage into the navigation core (enforced by static regex checks in [`tests/kpiSuite.test.ts`](./tests/kpiSuite.test.ts)):

```
src/types/      ──► Shared ENU metric types, sensor packets, road graph schema
src/world/      ──► Shared synthetic ENU RoadGraph + 60 Hz PhysicsGenerator + replay evaluators
src/corruptor/  ──► Seeded PRNG SyntheticCorruptor (5 Hz delayed GNSS + 50/100 Hz batched IMU)
src/baseline/   ──► NaiveBaseline (configurable debounce) + AgeCompCVBaseline (CV + Newson-Krumm HMM) + RawOsFixBaseline
src/engine/     ──► PoseZeroEngine (ZERO imports from world/, corruptor/, or baseline/)
src/io/         ──► Android GNSS Logger / Sensor Logger / Overpass OSM / GeoJSON parsers
src/ui/         ──► 60 FPS interactive replay visualizer and telemetry plots
scripts/        ──► Benchmark/ablation/NEES/NIS/profiling suite and SVG figure generator
tests/          ──► Math unit tests, 13 dev-seed gates, 20 held-out seeds, and field regression suite
```

`PoseZeroEngine.step()` consumes exclusively `{ gnssFix, imuBatch, roadGraph, tNow }`.

**Memory & Reentrancy:**
- `src/engine/ekf.ts` allocates an instance-scoped `EkfScratchWorkspace` (`Float64Array` buffers `F, FP, KH, I_KH, TMP, H_BUF, PHT_BUF, K_BUF`) per `PoseZeroEngine`. EKF propagation and update math perform **zero heap allocations** and are **reentrant across concurrent engine instances** (unit-tested via tick-by-tick interleaving).
- The delayed-measurement replay ring buffer ([`src/engine/ringBuffer.ts`](./src/engine/ringBuffer.ts)) maintains a rolling JS array trimmed to `4,500 ms` that allocates lightweight `EkfState` objects and `Float64Array(36)` covariance snapshots per appended IMU sample and alignment repropagation.

---

## 2. Coordinate Frames & Specific-Force Convention

1. **World Frame ($W$, ENU):** Right-handed local tangent plane in meters: $+X = \text{East}$, $+Y = \text{North}$, $+Z = \text{Up}$. Heading $\psi \in (-\pi, \pi]$ rad is measured counter-clockwise from $+X$ (East). Gravity acceleration is $\mathbf{g}_W = [0, 0, -g]^T$ ($g = 9.80665\,\text{m/s}^2$).
2. **Vehicle Body Frame ($V$, FLU):** Right-handed chassis frame: $+x_V = \text{Forward}$, $+y_V = \text{Left}$, $+z_V = \text{Up}$. Planar rotation to ENU:
   $$R_{WV}(\psi) = \begin{bmatrix} \cos\psi & -\sin\psi & 0 \\ \sin\psi & \cos\psi & 0 \\ 0 & 0 & 1 \end{bmatrix}$$
3. **Specific-Force & Braking Pitch-Dive Physics (`src/world/physicsGenerator.ts`):**
   An accelerometer measures specific force $\mathbf{f} = \mathbf{a} - \mathbf{g}$ (so at rest on level ground, $\mathbf{f}_H = [0, 0, +g]^T$). Under braking ($a_{\text{lon}} < 0$), chassis suspension pitches nose-down by $\theta = -c_{\text{pitch}} a_{\text{lon}} > 0$ ($c_{\text{pitch}} = 0.5^\circ / (\text{m/s}^2)$) about $+y_V$ (Left), tilting $+x_V$ downward below horizontal ($\hat{\mathbf{x}}_V = [\cos\theta, 0, -\sin\theta]^T$ in level heading frame $H$). Projecting $\mathbf{f}_H = [a_{\text{lon}}, a_{\text{lat}}, +g]^T$ onto $V$ yields:
   $$f_{x,V} = a_{\text{lon}}\cos\theta - g\sin\theta, \qquad f_{y,V} = v\omega_z, \qquad f_{z,V} = a_{\text{lon}}\sin\theta + g\cos\theta$$
   At $a_{\text{lon}} = -4.0\,\text{m/s}^2$ ($\theta = +2.0^\circ$), gravity projects **$-g\sin(2^\circ) \approx -0.342\,\text{m/s}^2$** onto $f_{x,V}$—the **same sign** as braking deceleration, amplifying measured deceleration to $-4.34\,\text{m/s}^2$.
4. **Phone Sensor Frame ($S$):** Arbitrary unknown rigid 3D cradle orientation $R_{VS} \in SO(3)$ mapping raw sensor readings $(\mathbf{a}_S, \boldsymbol{\omega}_S)$ into $V$.

---

## 3. Online 3D Cradle Alignment (`src/engine/frameAligner.ts`)

`FrameAligner` estimates $\hat{R}_{VS} = R_z(\hat{\alpha}_m)\,R_{LS}$ without prior mount knowledge:

1. **Initial Gravity Leveling & One-Shot 3D Gyroscope Seed (`ingestInitialBatchIfNeeded`):**
   - From the first non-empty IMU batch whose mean specific force magnitude satisfies $6.0 < \|\bar{\mathbf{a}}_S\| < 14.0\,\text{m/s}^2$, initializes $\hat{\mathbf{u}}_{z,S} = \bar{\mathbf{a}}_S / \|\bar{\mathbf{a}}_S\|$ with effective weight $w_{\text{eff}} = 2.5$ if $|\|\bar{\mathbf{a}}_S\| - g| < 0.7$ else $0.5$, and builds minimum-angle Rodrigues rotation $R_{LS} \in SO(3)$ mapping $\hat{\mathbf{u}}_{z,S} \mapsto [0, 0, 1]^T$.
   - Seeds 3D gyro bias $\hat{\mathbf{b}}_{g,0} = \bar{\boldsymbol{\omega}}_S$ **at most once** (`gyroBiasLocked = true`) if $\|\bar{\boldsymbol{\omega}}_S\| < 0.045\,\text{rad/s}$ so the EKF state $b_\omega$ owns all subsequent vertical gyro-bias tracking without double-counting.
   - Vertical vehicle yaw rate is invariant to horizontal cradle yaw $\alpha_m$:
     $$u_\omega = \omega_{z,\text{meas}}^V = \hat{\mathbf{u}}_{z,S}^T (\boldsymbol{\omega}_S - \hat{\mathbf{b}}_{g,0})$$

2. **Bounded-Weight Gravity Refinement (`updateFromGnssAndImuWindow`):**
   - On GNSS fix pairs spanning `[650, 1200] ms` (fallback `[450, 650] ms`) with average speed $\ge 1.8\,\text{m/s}$ and specific-force norm consistency $|\|\bar{\mathbf{a}}_S\| - \sqrt{a_{\text{kin}}^2 + g^2}| \le 2.5\,\text{m/s}^2$, if motion is straight and quasi-steady ($\|\bar{\mathbf{a}}_{\text{kin},V}\| < 0.22\,\text{m/s}^2$ and $|\dot\psi_{\text{gnss}}| < 0.018\,\text{rad/s}$), updates $\hat{\mathbf{u}}_{z,S}$ via bounded-weight EMA ($w = 2.0$, $w_{\text{eff}} \leftarrow \min(110.0, w_{\text{eff}} + w)$, $\alpha = w / (w_{\text{eff}} + w)$) and recomputes $R_{LS}$. (No high-rate gyro propagation of $\hat{\mathbf{u}}_{z,S}$ is performed.)

3. **Dual-Scale Exponentially-Forgetting 2D Unit-Vector Procrustes (`mountYawRad`):**
   - Given leveled window-mean horizontal acceleration $\bar{\mathbf{a}}_{L,xy} = (R_{LS}\bar{\mathbf{a}}_S)_{xy}$ and GNSS Doppler kinematic acceleration $\bar{\mathbf{a}}_{\text{kin},V} = R_{WV}(\bar\psi)^T (\mathbf{v}_{W,k} - \mathbf{v}_{W,ref}) / \Delta t$:
     $$\hat{\mathbf{u}}_V = \frac{\bar{\mathbf{a}}_{\text{kin},V}}{\|\bar{\mathbf{a}}_{\text{kin},V}\|}, \quad \hat{\mathbf{u}}_L = \frac{\bar{\mathbf{a}}_{L,xy}}{\|\bar{\mathbf{a}}_{L,xy}\|}, \quad c_{\text{obs}} = \hat{\mathbf{u}}_V \cdot \hat{\mathbf{u}}_L, \quad s_{\text{obs}} = u_{V,y} u_{L,x} - u_{V,x} u_{L,y}$$
   - **Fast maneuver scale (`650–1200 ms`):** triggers when $\|\bar{\mathbf{a}}_{\text{kin},V}\| > 1.85\,\text{m/s}^2$, $\|\bar{\mathbf{a}}_{L,xy}\| > 1.55\,\text{m/s}^2$, and $|\|\bar{\mathbf{a}}_{L,xy}\| - \|\bar{\mathbf{a}}_{\text{kin},V}\|| < \max(1.5, 0.35\|\bar{\mathbf{a}}_{\text{kin},V}\|)$. Updates $(S_{\cos}, S_{\sin})$ with forgetting factor $\lambda = \exp(-\min(0.28\|\bar{\mathbf{a}}_{\text{kin},V}\|, 1.4)/1.75)$ and increments cumulative excitation $E_{\text{cum}} \leftarrow \min(10, E_{\text{cum}} + 2\|\bar{\mathbf{a}}_{\text{kin},V}\|\Delta t)$. Exponential forgetting allows mid-drive cradle bumps (`+15°`) to re-converge on the next accel/brake cycle.
   - **Calm straight-merge scale (`2500–4100 ms`):** runs when fast scale did not fire, $\|\bar{\mathbf{a}}_{\text{kin},V}\| > 0.48\,\text{m/s}^2$ (`0.50` once locked), $|\Delta\psi| < 0.16\,\text{rad}$ (`0.08` once locked), $|a_{\text{kin},V,x}| > 0.92\|\bar{\mathbf{a}}_{\text{kin},V}\|$, and $\|\bar{\mathbf{a}}_{L,xy}\| > 0.40\,\text{m/s}^2$ within $\max(0.24, 0.35\|\bar{\mathbf{a}}_{\text{kin},V}\|)$ norm agreement. Uses fixed $\lambda = 0.72$ and $E_{\text{cum}} \leftarrow \min(10, E_{\text{cum}} + 0.55\|\bar{\mathbf{a}}_{\text{kin},V}\|)$.
   - **Mount yaw, confidence, and activation gain $g_A$:**
     $$\hat{\alpha}_m = \operatorname{atan2}(S_{\sin}, S_{\cos}), \qquad c_{\text{yaw}} = \operatorname{clamp}\!\left(\frac{E_{\text{cum}}}{1.4}\sqrt{S_{\cos}^2 + S_{\sin}^2},\,0,\,1\right)$$
     $$g_A = \begin{cases} 0, & c_{\text{yaw}} \le 0.15 \\ \operatorname{clamp}\!\left(\dfrac{c_{\text{yaw}} - 0.15}{0.35},\,0,\,1\right), & c_{\text{yaw}} > 0.15 \end{cases}, \qquad u_a = g_A \left(R_z(\hat{\alpha}_m)\mathbf{a}_{L,xy}\right)_x$$

---

## 4. 6-State Planar EKF (`src/engine/ekf.ts`)

### 4.1 State Vector & Midpoint RK2 Process Model

$$\mathbf{x} = \begin{bmatrix} p_x & p_y & v & \psi & b_a & b_\omega \end{bmatrix}^T \in \mathbb{R}^6$$

consisting of 4 planar kinematic degrees of freedom $(p_x, p_y, v, \psi)$ and 2 scalar inertial biases $(b_a, b_\omega)$. Given projected input $(u_a, u_\omega, g_A)$ over $\Delta t > 0$:

$$a = u_a - g_A b_a, \qquad \omega = u_\omega - b_\omega, \qquad \psi_m = \psi + \tfrac{1}{2}\omega\Delta t$$
$$v_{\text{raw},m} = v + \tfrac{1}{2}a\Delta t, \qquad v_m = \max(0, v_{\text{raw},m}), \qquad v_{\text{next}} = \max(0, v + a\Delta t)$$

$$\mathbf{f}(\mathbf{x}, \mathbf{u}, \Delta t) = \begin{bmatrix}
p_x + v_m \cos\psi_m\,\Delta t \\
p_y + v_m \sin\psi_m\,\Delta t \\
v_{\text{next}} \\
\operatorname{wrap}(\psi + \omega\,\Delta t) \\
b_a \\
b_\omega
\end{bmatrix}$$

### 4.2 Exact Analytical State Transition Jacobian $F = \partial \mathbf{f} / \partial \mathbf{x}$

With indicator functions $\mathbb{I}_m = \mathbb{I}(v_{\text{raw},m} > 0)$ and $\mathbb{I}_n = \mathbb{I}(v + a\Delta t > 0)$, matching `computeAnalyticalJacobianF` line-for-line:

$$F = \begin{bmatrix}
1 & 0 & \mathbb{I}_m \cos\psi_m\,\Delta t & -v_m\sin\psi_m\,\Delta t & -\tfrac{1}{2}\mathbb{I}_m g_A\cos\psi_m\,\Delta t^2 & +\tfrac{1}{2}v_m\sin\psi_m\,\Delta t^2 \\
0 & 1 & \mathbb{I}_m \sin\psi_m\,\Delta t & +v_m\cos\psi_m\,\Delta t & -\tfrac{1}{2}\mathbb{I}_m g_A\sin\psi_m\,\Delta t^2 & -\tfrac{1}{2}v_m\cos\psi_m\,\Delta t^2 \\
0 & 0 & 1 & 0 & -\mathbb{I}_n g_A\,\Delta t & 0 \\
0 & 0 & 0 & 1 & 0 & -\Delta t \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{bmatrix}$$

Verified in [`tests/kpiSuite.test.ts`](./tests/kpiSuite.test.ts) against central finite differences to $\|F_{\text{analytic}} - F_{\text{FD}}\|_\infty < 10^{-6}$ across 150 random states including arbitrary $g_A \in [0.2, 1.0]$.

### 4.3 Continuous-Time Power Spectral Density Process Noise $Q_d(\Delta t)$

Covariance propagates as $P \leftarrow F P F^T + Q_d(\Delta t)$ using continuous-time Power Spectral Densities:
- $S_a = 0.016\,\text{m}^2/\text{s}^3$ (`psdAccelM2ps3`), augmented when mount yaw is not yet aligned:
  $$S_{a,\text{eff}} = S_a + S_{a,\text{unaligned}}\,(1 - g_A)^2 \cdot \mathbb{I}(1 - g_A > 0.02), \qquad S_{a,\text{unaligned}} = 1.45\,\text{m}^2/\text{s}^3$$
- $S_\omega = 1.2\times 10^{-6}\,\text{rad}^2/\text{s}$ (`psdGyroRad2ps`)
- $S_{\text{lat}} = 6.0\times 10^{-4}\,\text{m}^2/\text{s}$ (`psdLatSlipM2ps`, non-holonomic lateral position slip PSD)
- $S_{ba} = 6.0\times 10^{-5}\,\text{m}^2/\text{s}^5$ (`psdAccelBiasRw`), $S_{b\omega} = 1.0\times 10^{-7}\,\text{rad}^2/\text{s}^3$ (`psdGyroBiasRw`)

The exact discrete blocks added to $P$ in `propagateEkfInPlace` (lines 311–342) are:
$$q_v = S_{a,\text{eff}}\Delta t, \qquad q_{pv} = \tfrac{1}{2} S_{a,\text{eff}}\Delta t^2, \qquad q_{p,\parallel} = \tfrac{1}{3} S_{a,\text{eff}}\Delta t^3$$
$$q_\psi = S_\omega \Delta t, \qquad q_{p\psi} = \tfrac{1}{2} v_m S_\omega \Delta t^2, \qquad q_{p,\perp} = S_{\text{lat}}\Delta t + \tfrac{1}{3} v_m^2 S_\omega \Delta t^3$$
projected into world ENU via $(c_m, s_m) = (\cos\psi_m, \sin\psi_m)$:
- Position block: $\Delta P_{xx} = c_m^2 q_{p,\parallel} + s_m^2 q_{p,\perp}$, $\Delta P_{xy} = \Delta P_{yx} = c_m s_m (q_{p,\parallel} - q_{p,\perp})$, $\Delta P_{yy} = s_m^2 q_{p,\parallel} + c_m^2 q_{p,\perp}$.
- Position–speed cross-covariance: $\Delta P_{xv} = c_m q_{pv}$, $\Delta P_{yv} = s_m q_{pv}$ (symmetric).
- Position–heading cross-covariance: $\Delta P_{x\psi} = -s_m q_{p\psi}$, $\Delta P_{y\psi} = +c_m q_{p\psi}$ (symmetric).
- Diagonal blocks: $\Delta P_{vv} = q_v$, $\Delta P_{\psi\psi} = q_\psi$, $\Delta P_{b_a b_a} = S_{ba}\Delta t$, $\Delta P_{b_\omega b_\omega} = S_{b\omega}\Delta t$.

*(Note: within-step bias-to-velocity cross-terms $\frac{1}{3}g_A^2 S_{ba}\Delta t^3$ are omitted from $Q_d$; inter-step bias coupling propagates through $F P F^T$.)*

During high longitudinal maneuvers ($|a| > 1.3\,\text{m/s}^2$), rows/columns `0..3` of cross-covariance with $b_a$ (`P[k,4], P[4,k]`) are zeroed so transient braking nose-dive/squat pitch gravity leakage does not wind up $b_a$.

### 4.4 Stationary ZUPT / ZARU & Factored GNSS Updates

- **Stationary detection (`isStationaryCondition`):** triggers when `lastGnssSpeedMps < 0.65`, `v < 0.55`, $|u_a - g_A b_a| < 0.85$, and $|u_\omega - b_\omega| < 0.045$. Clamps $v = 0$, increments $P_{b_a b_a}, P_{b_\omega b_\omega}$, applies ZARU scalar Joseph update on $b_\omega$ ($R_{\text{ZARU}} = \max(10^{-5}, S_\omega / \max(0.005, \Delta t))$), and if $g_A > 0.7$ applies ZUPT scalar update on $g_A b_a$ ($R_{\text{ZUPT}} = \max(0.02, S_a / \max(0.005, \Delta t))$).
- **Cold-start heading lock (`!headingLocked`):** Initializes $P_{\psi\psi} = \pi^2$ when starting stationary (`v < 1.4 m/s`) and applies isotropic $(p_x, p_y)$ Joseph updates until the first moving Doppler fix (`v >= 1.4 m/s`) initializes $\psi = \operatorname{atan2}(v_y, v_x)$ with $P_{\psi\psi} = \max(0.015, \sigma_v^2 / v^2)$.
- **Post-outage recovery (`gapSec >= 1.45 s`):** Resets CUSUM, opens a `1.6 s` recovery window (`outageBoost = 2.6`), decouples bias cross-covariances, and inflates along/cross/heading covariance (`+4.0 m²`, `+8.0 m²`, `+0.015 rad²`).
- **Sequential Joseph-form scalar updates** (preserving symmetric positive semi-definite $P = (I - KH)P(I - KH)^T + K R K^T$):
  1. **Along-track position** ($H_\parallel = [\cos\psi, \sin\psi, 0, 0, 0, 0]$, $\gamma_\parallel = 3.6 \cdot \text{outageBoost}$):
     - Nominal $|z_\parallel| = |\nu_\parallel| / \sqrt{S_\parallel} \le \gamma_\parallel$: standard Joseph update with $R_\parallel = \text{posVar}$.
     - First isolated outlier ($|z_\parallel| > \gamma_\parallel$): **true linear Huber IRLS variance inflation**:
       $$\tilde{R}_\parallel = R_\parallel \cdot \frac{|z_\parallel|}{\gamma_\parallel}$$
       producing bounded constant asymptotic state correction $|\Delta \mathbf{x}| \to \text{const}$ as $|\nu_\parallel| \to \infty$ (L1 tail).
     - Second consecutive same-sign outlier: inflates directional $P_\parallel$ by $0.55\,\nu_\parallel^2$ and $P_{vv}$ by `0.25` and assimilates at $1.25\,R_\parallel$ to prevent lockout.
  2. **Cross-track position & RAIM** ($H_\perp = [-\sin\psi, \cos\psi, 0, 0, 0, 0]$, $\gamma_\perp = 2.9 \cdot \text{outageBoost}$):
     - Rate-invariant signed Page CUSUM: $\tau_{\text{cusum}} = -0.20 / \ln(0.80) = 0.896\,\text{s}$, $\rho = \exp(-\Delta t_{\text{fix}} / \tau_{\text{cusum}})$, $C_k = \rho C_{k-1} + \operatorname{clamp}(z_\perp \cdot m_{\text{ramp}}, -4, 4)$, with ramp amplifier $m_{\text{ramp}} = 1.55$ when midpoint-chord lateral drift speed $> 1.6\,\text{m/s}$ and $|\Delta\psi_{\text{course}}| > 0.042\,\text{rad}$. Rejects when $|C_k| > 5.4$ with matching residual sign and $|z_\perp| > 0.85$. Self-heals real offsets when 5 consecutive fixes show $|\nu_\perp| < 6.5\,\text{m}$, $|\Delta\psi_{\text{course}}| < 0.038\,\text{rad}$, and lateral chord drift $< 1.1\,\text{m/s}$.
  3. **Doppler speed** ($H_v = [0, 0, 1, 0, 0, 0]$, $\gamma_v = 3.6 \cdot \text{outageBoost}$, with `0.55 / 0.45` position-chord blending during low-speed pull-away when chord speed exceeds chipset Doppler by `> 1.0 m/s`) and **Doppler course** ($H_\psi = [0, 0, 0, 1, 0, 0]$ for $v_{\text{gnss}} > 2.5\,\text{m/s}$, $\gamma_\psi = 3.0 \cdot \text{outageBoost}$, gated when `rampFaultDetected`).
  4. **Pre-update NIS instrumentation:** `GnssUpdateStats` records exact pre-update $\nu^2 / S$ for all four scalar channels before any inflation or gating.

---

## 5. Delayed-Measurement Buffered Replay & Visual Continuity (`ringBuffer.ts`, `poseZeroEngine.ts`)

1. **Rolling 4.5 s Buffer:** Stores `(tMs, imu, stateAfter, covAfter)` per IMU sample and historical GNSS fixes sorted by `tFixMs`. (GNSS fixes normally arrive in-order with `fixAgeMs` latency; the buffer also supports slightly disordered fixes within its `4.5 s` window.)
2. **Retrodiction on GNSS Arrival:** Binary-searches $t_k \le t_{\text{fix}} < t_{k+1}$, propagates fractionally $t_k \to t_{\text{fix}}$, executes `updateEkfWithGnssInPlace`, propagates $t_{\text{fix}} \to t_{k+1}$, and replays buffered IMU ticks $k+2 \dots N$ forward to $t_{\text{lastImu}}$. When `FrameAligner` shifts gravity or mount yaw past threshold (`1 - u_prev·u > 2.5e-4`, `|Δyaw| > 0.035 rad`, or `|Δconf| > 0.12`), `repropagateFrom` replays IMU + historical GNSS fixes from the alignment window origin.
3. **Sub-Batch Readout Extrapolation:** Extrapolates from `latest.tMs` to `tNow` ($\le 0.25\,\text{s}$) using a `75 ms` box-averaged IMU input (`getRecentFilteredInput`).
4. **Rate-Bounded $C^0$ Visual Residual Decay:** Absorbs instantaneous post-replay position/heading jumps $\Delta\mathbf{p}_{\text{jump}}$ into $(\delta_x, \delta_y, \delta_\psi)$ (clamped to `20 m` / `0.35 rad`) which decay exponentially with $\tau_{\text{res}} = 220\,\text{ms}$ and maximum glide speed `4.0 m/s`.

---

## 6. First-Order Rate-Invariant Curvature HMM (`src/engine/mapMatcher.ts`)

### 6.1 Polyline Curvature Estimation ($\kappa_s$)

For a directed road segment polyline with $M$ piecewise-linear chords of lengths $L_0, \dots, L_{M-1}$ and chord headings $\psi_i = \operatorname{atan2}(y_{i+1}-y_i, x_{i+1}-x_i)$, `compileRoadGraph` estimates local curvature on chord $i$ via centered 3-chord angular difference (`i0 = max(0, i-1)`, `i1 = min(M-1, i+1)`):

$$\kappa_i = \frac{\operatorname{wrap}(\psi_{i_1} - \psi_{i_0})}{\sum_{m=i_0}^{i_1-1} \tfrac{1}{2}(L_m + L_{m+1})}$$

(yielding $\kappa_0 = 0$ for single-chord segments), and interpolates local tangent at fractional position $t \in [0, 1]$ along chord $i$ as $\psi_{\text{road}}(i, t) = \operatorname{wrap}(\psi_i + (t - \frac{1}{2}) L_i \kappa_i)$.

**Geometric limitations:**
- On densely sampled constant-radius circular arcs, $\kappa_i \approx \pm 1/R$.
- At sharp OSM polyline vertices with short adjacent chords $L_i$, $\kappa_i$ spikes inversely with chord length ($\propto \Delta\psi / L$), and one-sided differences at junction-split endpoints do not look across segment boundaries.
- On real highway ramps built with Euler-spiral **clothoids** ($\kappa(s) = s/A^2$, $\kappa(0) = 0$), curvature near the fork nose is small, weakening early curvature-yaw discrimination compared to circular-arc synthetic forks.

### 6.2 First-Order Row-Normalized Markov Transitions & Emissions

Candidate edges passing AABB culling (`95 m` padding + active posterior topological closure) are scored in log-space with emission scaling $\Delta t / \tau_{\text{obs}}$ ($\tau_{\text{obs}} = 0.025\,\text{s}$, $\Delta t \in [0.002, 0.20]\,\text{s}$):

$$\ell_t(s) = -\frac{\Delta t}{2\tau_{\text{obs}}}\left[
  \left(\frac{\max(0, d_\perp(s) - w_{\text{legal}}(s))}{\sigma_{\text{pos}}}\right)^2 +
  \left(\frac{\operatorname{wrap}(\hat{\psi} - \psi_{\text{road}}(s, t))}{\sigma_\psi}\right)^2 +
  \left(\frac{m_v(\hat{\omega}_z - \hat{v}\kappa_s)}{\sigma_\omega}\right)^2
\right]$$

where $\sigma_{\text{pos}} = 3.5\,\text{m}$, $\sigma_\psi = 0.105\,\text{rad}$, $\sigma_\omega = 0.072\,\text{rad/s}$, $m_v = \min(1, \hat{v}/2.5)$, and $w_{\text{legal}}(s) = 0.5\max(0, \text{lanes}-1)w_{\text{lane}} + 0.35 w_{\text{lane}}$.

Off-diagonal transitions are formed from hazard rates $\lambda_{ij}$ via $p_{ij} = 1 - \exp(-\lambda_{ij}\Delta t)$ (a **first-order rate-invariant approximation** matching $\exp(\mathbf{Q}\Delta t) = I + \mathbf{Q}\Delta t + O(\Delta t^2)$, not a full matrix exponential):
- Downstream successor near segment end ($s \ge L - \max(12, 0.75\hat{v})$): $\lambda = 12.0 / |\text{successors}|$.
- Fork sibling within physical gore proximity ($d_{\perp,\text{src}} + d_{\perp,\text{dst}} < w_{\text{src}} + w_{\text{dst}} + 8.0\,\text{m}$): $\lambda = 18.0\,\text{s}^{-1}$ if **Mechanism A** (curvature yaw-rate match: $|\hat v\kappa_{\text{dst}} - \hat v\kappa_{\text{src}}| > 0.12\,\text{rad/s}$ and $|\hat\omega_z - \hat v\kappa_{\text{dst}}| < 0.55|\hat v\kappa_{\text{dst}} - \hat v\kappa_{\text{src}}|$) OR **Mechanism B** (post-divider angular bisector: $d_{\perp,\text{dst}} \le d_{\perp,\text{src}}$, $d_{\perp,\text{dst}} < w_{\text{dst}} + 2.5\,\text{m}$, $|\operatorname{wrap}(\psi_{\text{dst}} - \psi_{\text{src}})| > 0.12\,\text{rad}$, $|\operatorname{wrap}(\hat\psi - \psi_{\text{dst}})| + 0.015 < |\operatorname{wrap}(\hat\psi - \psi_{\text{src}})|$, and not counter-steering back); otherwise `0.01 s^-1` past divider or `1e-9 s^-1` before divider.
- Predecessor creep near segment start ($s < 4.0\,\text{m}$ and $\hat{v} < 2.0\,\text{m/s}$): $\lambda = 1.5\,\text{s}^{-1}$.
- Disconnected edges: $\lambda = 10^{-9}\,\text{s}^{-1}$.
- **Explicit row normalization:** If off-diagonal probability mass exceeds `0.92`, all off-diagonal entries (including disconnected edges) are scaled proportionally to `0.92` (`selfProb = 0.08`), followed by explicit normalization so $\sum_{j \in \mathcal{C}} T(i \to j) = 1.0$ to `< 1e-12` on every active row (verified by unit test).

### 6.3 Rate-Bounded 2D Vector Lateral Road Aid (`poseZeroEngine.ts`)

When `corridorConfidence > 0.92`, $\hat{v} > 0.5\,\text{m/s}$, $|d_\perp| < 0.5\cdot\text{lanes}\cdot w_{\text{lane}} + 1.8\,\text{m}$, and $|\operatorname{wrap}(\hat\psi - \psi_{\text{road}})| < 0.085\,\text{rad}$, soft road guidance computes a target lateral correction vector $\boldsymbol{\delta}_{\text{target}} = -0.90 \cdot \text{taper} \cdot d_\perp \hat{\mathbf{n}}_{\text{road}}$ and smooths $(\delta_x, \delta_y)$ directly in 2D ENU with $\tau = 180\,\text{ms}$ and slew cap `5.5 m/s` so angled OSM polyline vertices do not induce lateral normal-flip jumps.

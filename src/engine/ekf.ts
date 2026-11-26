import type { GnssFix } from '../types/index.ts';
import type { VehicleImuInput } from './frameAligner.ts';
import { clamp, wrapAngle } from './math.ts';

/**
 * 6-State Non-Holonomic Vehicle + Inertial Bias EKF State:
 *   x = [px, py, v, psi, ba, bw]^T
 */
export interface EkfState {
  px: number;
  py: number;
  v: number;
  psi: number;
  ba: number;
  bw: number;
}

export interface RecentFixAnchor {
  readonly tFixMs: number;
  readonly x: number;
  readonly y: number;
  readonly psi: number;
}

/**
 * Deadlock-free Cross-Track RAIM & Stationary State:
 * Combines Page's CUSUM with GNSS-inertial displacement consistency and post-outage self-healing
 * so real cross-track errors (short tunnels, wheel slip) never deadlock the filter.
 */
export interface CrossTrackRaimState {
  cusum: number;
  consistentFixStreak: number;
  alongOutlierStreak: number;
  lastAlongOutlierSign: number;
  acceptedCount: number;
  movingFixCount: number;
  headingLocked: boolean;
  lastGnssFixTMs: number | null;
  lastCrossAcceptedTMs: number | null;
  postOutageUntilFixMs: number;
  lastGnssSpeedMps: number;
  recentRawFixes: RecentFixAnchor[];
}

export function createInitialRaimState(headingLocked = true): CrossTrackRaimState {
  return {
    cusum: 0,
    consistentFixStreak: 0,
    alongOutlierStreak: 0,
    lastAlongOutlierSign: 0,
    acceptedCount: 0,
    movingFixCount: headingLocked ? 12 : 0,
    headingLocked,
    lastGnssFixTMs: null,
    lastCrossAcceptedTMs: null,
    postOutageUntilFixMs: -1,
    lastGnssSpeedMps: 0,
    recentRawFixes: [],
  };
}

/**
 * Continuous-time Power Spectral Density (PSD) EKF configuration.
 * Guarantees sample-rate invariance across 50 Hz, 100 Hz, or jittered IMU intervals.
 */
export interface EkfTuningConfig {
  /** Longitudinal specific-force white PSD S_a (m^2 / s^3) */
  readonly psdAccelM2ps3: number;
  /** Vertical gyro rate white PSD S_w (rad^2 / s) */
  readonly psdGyroRad2ps: number;
  /** Non-holonomic lateral position slip PSD S_lat (m^2 / s) */
  readonly psdLatSlipM2ps: number;
  /** Longitudinal accelerometer bias random-walk PSD S_ba (m^2 / s^5) */
  readonly psdAccelBiasRw: number;
  /** Vertical gyroscope bias random-walk PSD S_bw (rad^2 / s^3) */
  readonly psdGyroBiasRw: number;
  readonly gateAlongSigma: number;
  readonly gateCrossSigma: number;
  readonly gateSpeedSigma: number;
  readonly gateCourseSigma: number;
  readonly cusumDecay: number;
  readonly cusumThreshold: number;
}

export const GLOBAL_EKF_CONFIG: EkfTuningConfig = {
  psdAccelM2ps3: 0.016,
  psdGyroRad2ps: 1.2e-6,
  psdLatSlipM2ps: 0.0006,
  psdAccelBiasRw: 6.0e-5,
  psdGyroBiasRw: 1.0e-7,
  gateAlongSigma: 3.6,
  gateCrossSigma: 2.9,
  gateSpeedSigma: 3.6,
  gateCourseSigma: 3.0,
  cusumDecay: 0.80,
  cusumThreshold: 5.4,
};

export function cloneEkfState(s: EkfState): EkfState {
  return {
    px: s.px,
    py: s.py,
    v: s.v,
    psi: s.psi,
    ba: s.ba,
    bw: s.bw,
  };
}

export function createInitialCovariance(headingLocked = true): Float64Array {
  const P = new Float64Array(36);
  P[0 * 6 + 0] = 6.5;
  P[1 * 6 + 1] = 6.5;
  P[2 * 6 + 2] = 0.6;
  P[3 * 6 + 3] = headingLocked ? 0.02 : Math.PI * Math.PI;
  P[4 * 6 + 4] = 0.05;
  P[5 * 6 + 5] = 0.0005;
  return P;
}

/**
 * Instance-scoped pre-allocated scratch buffers so multiple `PoseZeroEngine`
 * instances are reentrant while maintaining zero heap allocations in EKF math.
 */
export interface EkfScratchWorkspace {
  readonly F: Float64Array;
  readonly FP: Float64Array;
  readonly KH: Float64Array;
  readonly I_KH: Float64Array;
  readonly TMP: Float64Array;
  readonly H_BUF: Float64Array;
  readonly PHT_BUF: Float64Array;
  readonly K_BUF: Float64Array;
}

export function createEkfWorkspace(): EkfScratchWorkspace {
  return {
    F: new Float64Array(36),
    FP: new Float64Array(36),
    KH: new Float64Array(36),
    I_KH: new Float64Array(36),
    TMP: new Float64Array(36),
    H_BUF: new Float64Array(6),
    PHT_BUF: new Float64Array(6),
    K_BUF: new Float64Array(6),
  };
}

// Fallback workspace used only when standalone EKF functions are invoked without an explicit workspace.
const DEFAULT_WORKSPACE: EkfScratchWorkspace = createEkfWorkspace();

export function isStationaryCondition(
  s: EkfState,
  u: VehicleImuInput,
  lastGnssSpeedMps: number
): boolean {
  const gA = u.accelAlignGain ?? 1.0;
  const netAccel = Math.abs(u.accelLonMps2 - gA * s.ba);
  const netYawRate = Math.abs(u.yawRateRadps - s.bw);
  return (
    lastGnssSpeedMps < 0.65 &&
    s.v < 0.55 &&
    netAccel < 0.85 &&
    netYawRate < 0.045
  );
}

/**
 * Pure discrete-time RK2 process transition f(x, u, dtSec) without covariance mutation.
 */
export function stepProcessState(
  s: EkfState,
  u: VehicleImuInput,
  dtSec: number
): EkfState {
  if (dtSec <= 0) return cloneEkfState(s);
  const gA = u.accelAlignGain ?? 1.0;
  const a = u.accelLonMps2 - gA * s.ba;
  const w = u.yawRateRadps - s.bw;
  const halfDt = 0.5 * dtSec;
  const psiMid = s.psi + w * halfDt;
  const vRawMid = s.v + a * halfDt;
  const vMid = vRawMid > 0 ? vRawMid : 0;
  const vNextRaw = s.v + a * dtSec;
  return {
    px: s.px + vMid * Math.cos(psiMid) * dtSec,
    py: s.py + vMid * Math.sin(psiMid) * dtSec,
    v: vNextRaw > 0 ? vNextRaw : 0,
    psi: wrapAngle(s.psi + w * dtSec),
    ba: s.ba,
    bw: s.bw,
  };
}

/**
 * Exact analytical Jacobian df/dx at (s, u, dtSec).
 */
export function computeAnalyticalJacobianF(
  s: EkfState,
  u: VehicleImuInput,
  dtSec: number,
  outF: Float64Array = new Float64Array(36)
): Float64Array {
  outF.fill(0);
  for (let i = 0; i < 6; i++) outF[i * 6 + i] = 1.0;
  if (dtSec <= 0) return outF;

  const gA = u.accelAlignGain ?? 1.0;
  const a = u.accelLonMps2 - gA * s.ba;
  const w = u.yawRateRadps - s.bw;
  const halfDt = 0.5 * dtSec;
  const psiMid = s.psi + w * halfDt;
  const vRawMid = s.v + a * halfDt;
  const vMid = vRawMid > 0 ? vRawMid : 0;
  const cMid = Math.cos(psiMid);
  const sMid = Math.sin(psiMid);
  const dt2Half = 0.5 * dtSec * dtSec;

  if (vRawMid > 0) {
    outF[0 * 6 + 2] = cMid * dtSec;
    outF[0 * 6 + 4] = -gA * cMid * dt2Half;
    outF[1 * 6 + 2] = sMid * dtSec;
    outF[1 * 6 + 4] = -gA * sMid * dt2Half;
  }

  outF[0 * 6 + 3] = -vMid * sMid * dtSec;
  outF[0 * 6 + 5] = +vMid * sMid * dt2Half;

  outF[1 * 6 + 3] = +vMid * cMid * dtSec;
  outF[1 * 6 + 5] = -vMid * cMid * dt2Half;

  if (s.v + a * dtSec > 0) {
    outF[2 * 6 + 4] = -gA * dtSec;
  }
  outF[3 * 6 + 5] = -dtSec;

  return outF;
}

/**
 * Propagates EKF state `s` and 6x6 covariance `P` in-place over `dtSec`
 * using continuous-time PSD discretization (invariant across 50 Hz, 100 Hz, and jittered steps),
 * plus Zero-Velocity / Zero-Angular-Rate Update (ZUPT + ZARU) when stationary.
 */
export function propagateEkfInPlace(
  s: EkfState,
  P: Float64Array,
  u: VehicleImuInput,
  dtSec: number,
  lastGnssSpeedMps = 10.0,
  cfg: EkfTuningConfig = GLOBAL_EKF_CONFIG,
  ws: EkfScratchWorkspace = DEFAULT_WORKSPACE
): void {
  if (dtSec <= 0) return;

  // Stationary ZUPT + ZARU handling (prevents Rayleigh v>0 creep & heading drift at traffic lights)
  if (isStationaryCondition(s, u, lastGnssSpeedMps)) {
    s.v = 0;
    // Heading is locked while physically stopped (non-holonomic car cannot spin in place at v = 0)
    P[28] = (P[28] ?? 0) + cfg.psdAccelBiasRw * dtSec;
    P[35] = (P[35] ?? 0) + cfg.psdGyroBiasRw * dtSec;

    // ZARU: observe vertical gyro bias directly from stationary yaw-rate reading (omega_true === 0)
    const nuZar = u.yawRateRadps - s.bw;
    const rZar = Math.max(1e-5, cfg.psdGyroRad2ps / Math.max(0.005, dtSec));
    scalarJosephUpdate(s, P, 0, 0, 0, 0, 0, 1, nuZar, rZar, 3.5, ws);

    // ZUPT: observe longitudinal accel bias if mount yaw is aligned
    const gA = u.accelAlignGain ?? 1.0;
    if (gA > 0.7) {
      const nuZupt = u.accelLonMps2 - gA * s.ba;
      const rZupt = Math.max(0.02, cfg.psdAccelM2ps3 / Math.max(0.005, dtSec));
      scalarJosephUpdate(s, P, 0, 0, 0, 0, gA, 0, nuZupt, rZupt, 3.5, ws);
    }
    s.v = 0;
    return;
  }

  const gA = u.accelAlignGain ?? 1.0;
  const a = u.accelLonMps2 - gA * s.ba;
  const w = u.yawRateRadps - s.bw;
  const halfDt = 0.5 * dtSec;
  const psiMid = s.psi + w * halfDt;
  const vMid = Math.max(0, s.v + a * halfDt);
  const cMid = Math.cos(psiMid);
  const sMid = Math.sin(psiMid);

  const { F, FP } = ws;
  computeAnalyticalJacobianF(s, u, dtSec, F);

  const next = stepProcessState(s, u, dtSec);
  s.px = next.px;
  s.py = next.py;
  s.v = next.v;
  s.psi = next.psi;

  // FP = F * P
  for (let i = 0; i < 6; i++) {
    const i6 = i * 6;
    for (let j = 0; j < 6; j++) {
      let sum = 0;
      for (let k = 0; k < 6; k++) {
        sum += F[i6 + k]! * P[k * 6 + j]!;
      }
      FP[i6 + j] = sum;
    }
  }

  // P = FP * F^T
  for (let i = 0; i < 6; i++) {
    const i6 = i * 6;
    for (let j = 0; j < 6; j++) {
      const j6 = j * 6;
      let sum = 0;
      for (let k = 0; k < 6; k++) {
        sum += FP[i6 + k]! * F[j6 + k]!;
      }
      P[i6 + j] = sum;
    }
  }

  // Continuous-time Power Spectral Density (PSD) discretization for (Sa, Sw, S_lat, S_ba, S_bw).
  // While horizontal mount yaw is still unaligned (gA < 1), add an unaligned acceleration PSD
  // term S_{a,unaligned} * (1 - gA)^2 (with S_{a,unaligned} = 1.45 m^2/s^3) so P_along never starves.
  const unalignedDeficit = 1.0 - clamp(gA, 0, 1);
  const unalignedExtraPsd =
    unalignedDeficit > 0.02 ? 1.45 * unalignedDeficit * unalignedDeficit : 0;
  const Sa = cfg.psdAccelM2ps3 + unalignedExtraPsd;
  const Sw = cfg.psdGyroRad2ps;

  const dt2 = dtSec * dtSec;
  const dt3 = dt2 * dtSec;

  const qVel = Sa * dtSec;
  const qPosVel = 0.5 * Sa * dt2;
  const qPosAlong = (1.0 / 3.0) * Sa * dt3;

  const qPsi = Sw * dtSec;
  const qPosPsiCross = 0.5 * vMid * Sw * dt2;
  const qPosCross = cfg.psdLatSlipM2ps * dtSec + (1.0 / 3.0) * vMid * vMid * Sw * dt3;

  const c2 = cMid * cMid;
  const s2 = sMid * sMid;
  const cs = cMid * sMid;

  P[0] = (P[0] ?? 0) + c2 * qPosAlong + s2 * qPosCross;
  P[1] = (P[1] ?? 0) + cs * (qPosAlong - qPosCross);
  P[6] = (P[6] ?? 0) + cs * (qPosAlong - qPosCross);
  P[7] = (P[7] ?? 0) + s2 * qPosAlong + c2 * qPosCross;

  // Cross-covariances (pos <-> v) and (pos <-> psi) for exact telescoping PSD invariance
  P[0 * 6 + 2] = (P[0 * 6 + 2] ?? 0) + cMid * qPosVel;
  P[2 * 6 + 0] = (P[2 * 6 + 0] ?? 0) + cMid * qPosVel;
  P[1 * 6 + 2] = (P[1 * 6 + 2] ?? 0) + sMid * qPosVel;
  P[2 * 6 + 1] = (P[2 * 6 + 1] ?? 0) + sMid * qPosVel;

  P[0 * 6 + 3] = (P[0 * 6 + 3] ?? 0) - sMid * qPosPsiCross;
  P[3 * 6 + 0] = (P[3 * 6 + 0] ?? 0) - sMid * qPosPsiCross;
  P[1 * 6 + 3] = (P[1 * 6 + 3] ?? 0) + cMid * qPosPsiCross;
  P[3 * 6 + 1] = (P[3 * 6 + 1] ?? 0) + cMid * qPosPsiCross;

  P[14] = (P[14] ?? 0) + qVel;
  P[21] = (P[21] ?? 0) + qPsi;
  P[28] = (P[28] ?? 0) + cfg.psdAccelBiasRw * dtSec;
  P[35] = (P[35] ?? 0) + cfg.psdGyroBiasRw * dtSec;

  // During high longitudinal maneuvers (|a| > 1.3 m/s^2), chassis suspension squat/nose-dive
  // introduces transient pitch gravity projection; decouple additive `ba` cross-covariance so
  // `ba` is learned strictly on level cruise/stationary segments rather than winding up on pitch.
  if (Math.abs(a) > 1.3) {
    for (let k = 0; k < 4; k++) {
      P[k * 6 + 4] = 0;
      P[4 * 6 + k] = 0;
    }
  }
}

export function extrapolateStateReadout(
  s: EkfState,
  u: VehicleImuInput,
  dtSec: number,
  lastGnssSpeedMps = 10.0
): EkfState {
  if (dtSec <= 0 || isStationaryCondition(s, u, lastGnssSpeedMps)) {
    const copy = cloneEkfState(s);
    if (isStationaryCondition(s, u, lastGnssSpeedMps)) copy.v = 0;
    return copy;
  }
  return stepProcessState(s, u, dtSec);
}

function computeInnovationVariance(
  P: Float64Array,
  h0: number,
  h1: number,
  h2: number,
  h3: number,
  h4: number,
  h5: number,
  measVar: number,
  ws: EkfScratchWorkspace = DEFAULT_WORKSPACE
): number {
  const { H_BUF } = ws;
  H_BUF[0] = h0;
  H_BUF[1] = h1;
  H_BUF[2] = h2;
  H_BUF[3] = h3;
  H_BUF[4] = h4;
  H_BUF[5] = h5;
  let HPHT = 0;
  for (let i = 0; i < 6; i++) {
    let sum = 0;
    for (let j = 0; j < 6; j++) {
      sum += P[i * 6 + j]! * H_BUF[j]!;
    }
    HPHT += H_BUF[i]! * sum;
  }
  return HPHT + measVar;
}

function scalarJosephUpdate(
  s: EkfState,
  P: Float64Array,
  h0: number,
  h1: number,
  h2: number,
  h3: number,
  h4: number,
  h5: number,
  innovation: number,
  measVar: number,
  maxSigma: number,
  ws: EkfScratchWorkspace = DEFAULT_WORKSPACE
): boolean {
  const { H_BUF, PHT_BUF, K_BUF, KH, I_KH, TMP } = ws;
  H_BUF[0] = h0;
  H_BUF[1] = h1;
  H_BUF[2] = h2;
  H_BUF[3] = h3;
  H_BUF[4] = h4;
  H_BUF[5] = h5;

  let HPHT = 0;
  for (let i = 0; i < 6; i++) {
    let sum = 0;
    for (let j = 0; j < 6; j++) {
      sum += P[i * 6 + j]! * H_BUF[j]!;
    }
    PHT_BUF[i] = sum;
    HPHT += H_BUF[i]! * sum;
  }

  const S = HPHT + measVar;
  if (S <= 1e-12) return false;

  const nis = (innovation * innovation) / S;
  if (nis > maxSigma * maxSigma) {
    return false;
  }

  const invS = 1.0 / S;
  for (let i = 0; i < 6; i++) {
    K_BUF[i] = PHT_BUF[i]! * invS;
  }

  s.px += K_BUF[0]! * innovation;
  s.py += K_BUF[1]! * innovation;
  s.v = Math.max(0, s.v + K_BUF[2]! * innovation);
  s.psi = wrapAngle(s.psi + K_BUF[3]! * innovation);
  s.ba = clamp(s.ba + K_BUF[4]! * innovation, -1.5, 1.5);
  s.bw = clamp(s.bw + K_BUF[5]! * innovation, -0.15, 0.15);

  for (let i = 0; i < 6; i++) {
    const ki = K_BUF[i]!;
    for (let j = 0; j < 6; j++) {
      const kh = ki * H_BUF[j]!;
      KH[i * 6 + j] = kh;
      I_KH[i * 6 + j] = (i === j ? 1.0 : 0.0) - kh;
    }
  }

  for (let i = 0; i < 6; i++) {
    const i6 = i * 6;
    for (let j = 0; j < 6; j++) {
      let sum = 0;
      for (let k = 0; k < 6; k++) {
        sum += I_KH[i6 + k]! * P[k * 6 + j]!;
      }
      TMP[i6 + j] = sum;
    }
  }

  for (let i = 0; i < 6; i++) {
    const i6 = i * 6;
    const ki = K_BUF[i]!;
    for (let j = 0; j < 6; j++) {
      const j6 = j * 6;
      let sum = 0;
      for (let k = 0; k < 6; k++) {
        sum += TMP[i6 + k]! * I_KH[j6 + k]!;
      }
      P[i6 + j] = sum + ki * measVar * K_BUF[j]!;
    }
  }

  for (let i = 0; i < 6; i++) {
    for (let j = i + 1; j < 6; j++) {
      const avg = 0.5 * (P[i * 6 + j]! + P[j * 6 + i]!);
      P[i * 6 + j] = avg;
      P[j * 6 + i] = avg;
    }
  }

  return true;
}

export interface GnssUpdateStats {
  readonly gatedComponents: number;
  readonly crossTrackAccepted: boolean;
  readonly alongAccepted: boolean;
  readonly speedAccepted: boolean;
  readonly courseAccepted: boolean;
  readonly rampFaultDetected: boolean;
  /** Pre-update scalar Normalized Innovation Squared (nu^2 / S) per channel, null if unobservable/skipped */
  readonly nisAlong: number | null;
  readonly nisCross: number | null;
  readonly nisSpeed: number | null;
  readonly nisCourse: number | null;
}

/**
 * Factored GNSS Measurement Update with Deadlock-Free Cross-Track RAIM & ZUPT Support:
 * 1. Detects >= 1.45 s GNSS gaps (e.g. short 2.5 s curved tunnels), resets CUSUM, and inflates
 *    cross-track/heading covariance so real ~4 m tunnel exit drift converges in < 2.0 s.
 * 2. Self-heals real lateral offsets (e.g. wheel slip) when 5 consecutive fixes show zero lateral
 *    drift velocity relative to vehicle heading AND Doppler course matches EKF heading.
 * 3. Rejects both 12 m step multipath and 0 -> 12 m gradual ramp + 4 deg course faults.
 */
export function updateEkfWithGnssInPlace(
  s: EkfState,
  P: Float64Array,
  fix: GnssFix,
  timeSinceLastAcceptedFixSec: number,
  raimState?: CrossTrackRaimState,
  cfg: EkfTuningConfig = GLOBAL_EKF_CONFIG,
  ws: EkfScratchWorkspace = DEFAULT_WORKSPACE
): GnssUpdateStats {
  let gated = 0;
  const speedGnss = Math.hypot(fix.vx, fix.vy);

  let gapSec = timeSinceLastAcceptedFixSec;
  let actualFixDtSec = clamp(timeSinceLastAcceptedFixSec > 0 ? timeSinceLastAcceptedFixSec : 0.2, 0.05, 2.0);
  if (raimState) {
    raimState.lastGnssSpeedMps = speedGnss;
    if (raimState.lastGnssFixTMs !== null) {
      const dtFix = (fix.tFixMs - raimState.lastGnssFixTMs) / 1000.0;
      if (dtFix > 0) {
        actualFixDtSec = clamp(dtFix, 0.05, 2.0);
        gapSec = Math.max(gapSec, dtFix);
      }
    }
    raimState.lastGnssFixTMs = Math.max(raimState.lastGnssFixTMs ?? fix.tFixMs, fix.tFixMs);

    // Cold-start heading lock: when initialized stationary (unobservable heading), snap `s.psi`
    // cleanly onto the first moving Doppler course (>= 1.4 m/s) and restore pull-away position covariance!
    if (!raimState.headingLocked && speedGnss >= 1.4) {
      s.psi = Math.atan2(fix.vy, fix.vx);
      for (let k = 0; k < 6; k++) {
        P[3 * 6 + k] = 0;
        P[k * 6 + 3] = 0;
      }
      P[0] = Math.max(P[0] ?? 0, 9.0);
      P[7] = Math.max(P[7] ?? 0, 9.0);
      P[14] = Math.max(P[14] ?? 0, 1.5);
      const initCourseVar = Math.max(
        0.015,
        (fix.speedAccuracyMps * fix.speedAccuracyMps) / (speedGnss * speedGnss)
      );
      P[21] = initCourseVar;
      raimState.headingLocked = true;
      raimState.movingFixCount = 0;
      raimState.cusum = 0;
      raimState.consistentFixStreak = 0;
      raimState.recentRawFixes = [];
    }
    if (raimState.headingLocked && speedGnss >= 1.4) {
      raimState.movingFixCount += 1;
    }

    // Any GNSS outage >= 1.45 s (including short 2.0–2.5 s curved tunnels!) opens a recovery window
    if (gapSec >= 1.45) {
      raimState.cusum = 0;
      raimState.consistentFixStreak = 0;
      raimState.recentRawFixes = [];
      raimState.postOutageUntilFixMs = fix.tFixMs + 1600;
      // Decouple bias cross-covariances so transient blackout drift snaps (px, py, psi) without corrupting (ba, bw)
      P[0 * 6 + 4] = 0; P[4 * 6 + 0] = 0;
      P[1 * 6 + 4] = 0; P[4 * 6 + 1] = 0;
      P[2 * 6 + 4] = 0; P[4 * 6 + 2] = 0;
      P[0 * 6 + 5] = 0; P[5 * 6 + 0] = 0;
      P[1 * 6 + 5] = 0; P[5 * 6 + 1] = 0;
      P[3 * 6 + 5] = 0; P[5 * 6 + 3] = 0;

      const c = Math.cos(s.psi);
      const sn = Math.sin(s.psi);
      const extraCrossVar = 8.0;
      const extraAlongVar = 4.0;
      P[0] = (P[0] ?? 0) + c * c * extraAlongVar + sn * sn * extraCrossVar;
      P[1] = (P[1] ?? 0) + sn * c * (extraAlongVar - extraCrossVar);
      P[6] = (P[6] ?? 0) + sn * c * (extraAlongVar - extraCrossVar);
      P[7] = (P[7] ?? 0) + sn * sn * extraAlongVar + c * c * extraCrossVar;
      P[21] = (P[21] ?? 0) + 0.015;
    }
  }

  const inPostOutageRecovery =
    gapSec >= 1.45 || (raimState !== undefined && fix.tFixMs <= raimState.postOutageUntilFixMs);

  const isStopped = speedGnss < 0.60 && s.v < 1.15;

  const dx = fix.x - s.px;
  const dy = fix.y - s.py;
  const rawDispM = Math.hypot(dx, dy);
  const isCreeping = rawDispM > Math.max(4.2, 2.8 * fix.horizontalAccuracyM);

  // Account for AR(1) correlation & overconfident reported accuracy; lock position strongly while truly stopped
  const rawAccSq = fix.horizontalAccuracyM * fix.horizontalAccuracyM;
  const settledCount = raimState?.acceptedCount ?? 10;
  const inPullAway = raimState !== undefined && raimState.movingFixCount > 0 && raimState.movingFixCount <= 10;
  const arDeweight = settledCount < 6 || inPullAway ? 0.9 : 1.25;
  const rawBasePosVar = Math.max(1.8, rawAccSq * arDeweight);
  const basePosVar = inPullAway ? Math.min(rawBasePosVar, 8.5) : rawBasePosVar;
  const posVar =
    isStopped && !isCreeping
      ? basePosVar * 80.0
      : inPostOutageRecovery
        ? Math.max(1.4, rawAccSq * 0.8)
        : basePosVar;
  const outageBoost = inPostOutageRecovery ? 2.6 : 1.0;

  // Before initial moving heading is observable (`!headingLocked`), update (px, py) isotropically without directional CUSUM
  if (raimState && !raimState.headingLocked) {
    const nuX = fix.x - s.px;
    const sX = computeInnovationVariance(P, 1, 0, 0, 0, 0, 0, posVar, ws);
    const nisX = sX > 1e-12 ? (nuX * nuX) / sX : null;
    const okX = scalarJosephUpdate(s, P, 1, 0, 0, 0, 0, 0, nuX, posVar, 6.0, ws);
    const nuY = fix.y - s.py;
    const sY = computeInnovationVariance(P, 0, 1, 0, 0, 0, 0, posVar, ws);
    const nisY = sY > 1e-12 ? (nuY * nuY) / sY : null;
    const okY = scalarJosephUpdate(s, P, 0, 1, 0, 0, 0, 0, nuY, posVar, 6.0, ws);
    s.v = isStopped ? 0 : speedGnss;
    if (okX || okY) raimState.acceptedCount += 1;
    return {
      gatedComponents: (okX ? 0 : 1) + (okY ? 0 : 1),
      crossTrackAccepted: okY,
      alongAccepted: okX,
      speedAccepted: true,
      courseAccepted: true,
      rampFaultDetected: false,
      nisAlong: nisX,
      nisCross: nisY,
      nisSpeed: null,
      nisCourse: null,
    };
  }

  const cPsi = Math.cos(s.psi);
  const sPsi = Math.sin(s.psi);
  const nuAlong = cPsi * dx + sPsi * dy;
  const nuCross = -sPsi * dx + cPsi * dy;

  // 1. Deadlock-Free Huber / Self-Healing Along-Track Position Update (zero consecutive lockout!)
  if (inPullAway || Math.abs(nuAlong) > 2.2) {
    // Prevent low-speed pull-away or large along-track catch-up residuals from winding up `ba`
    for (let k = 0; k < 4; k++) {
      P[k * 6 + 4] = 0;
      P[4 * 6 + k] = 0;
    }
  }
  if (inPullAway && Math.abs(nuAlong) > 2.0) {
    const pullBoost = 0.45 * nuAlong * nuAlong;
    P[0] = (P[0] ?? 0) + cPsi * cPsi * pullBoost;
    P[1] = (P[1] ?? 0) + cPsi * sPsi * pullBoost;
    P[6] = (P[6] ?? 0) + cPsi * sPsi * pullBoost;
    P[7] = (P[7] ?? 0) + sPsi * sPsi * pullBoost;
  }

  const maxAlongSigma = cfg.gateAlongSigma * outageBoost;
  const sAlongVar = computeInnovationVariance(P, cPsi, sPsi, 0, 0, 0, 0, posVar, ws);
  const nisAlong = sAlongVar > 1e-12 ? (nuAlong * nuAlong) / sAlongVar : null;
  const absZAlong = Math.abs(nuAlong) / Math.sqrt(Math.max(1e-9, sAlongVar));
  const alongSign = nuAlong >= 0 ? 1 : -1;

  let okAlong = false;
  if (absZAlong <= maxAlongSigma) {
    okAlong = scalarJosephUpdate(
      s,
      P,
      cPsi,
      sPsi,
      0,
      0,
      0,
      0,
      nuAlong,
      posVar,
      maxAlongSigma + 0.1,
      ws
    );
    if (raimState) {
      raimState.alongOutlierStreak = 0;
      raimState.lastAlongOutlierSign = 0;
    }
  } else {
    const confirmedRealOffset =
      raimState !== undefined &&
      raimState.alongOutlierStreak >= 1 &&
      raimState.lastAlongOutlierSign === alongSign;

    if (confirmedRealOffset) {
      // 2nd consecutive fix pulling in the same along-track direction -> inflate directional P_along & assimilate cleanly!
      const extraAlong = 0.55 * nuAlong * nuAlong;
      P[0] = (P[0] ?? 0) + cPsi * cPsi * extraAlong;
      P[1] = (P[1] ?? 0) + cPsi * sPsi * extraAlong;
      P[6] = (P[6] ?? 0) + cPsi * sPsi * extraAlong;
      P[7] = (P[7] ?? 0) + sPsi * sPsi * extraAlong;
      P[14] = (P[14] ?? 0) + 0.25;
      okAlong = scalarJosephUpdate(
        s,
        P,
        cPsi,
        sPsi,
        0,
        0,
        0,
        0,
        nuAlong,
        posVar * 1.25,
        Infinity,
        ws
      );
      if (raimState) {
        raimState.alongOutlierStreak = 0;
        raimState.lastAlongOutlierSign = 0;
      }
    } else {
      // 1st isolated residual -> true linear Huber IRLS R-inflation: R_tilde = R * (|z| / gamma)
      // Yields bounded constant asymptotic influence (L1 tail) rather than redescending 1/|nu| decay.
      const huberScale = absZAlong / maxAlongSigma;
      scalarJosephUpdate(
        s,
        P,
        cPsi,
        sPsi,
        0,
        0,
        0,
        0,
        nuAlong,
        posVar * huberScale,
        Infinity,
        ws
      );
      okAlong = false;
      if (raimState) {
        raimState.alongOutlierStreak = 1;
        raimState.lastAlongOutlierSign = alongSign;
      }
    }
  }
  if (!okAlong) gated++;

  // 2. Deadlock-Free Cross-Track RAIM (Rate-Invariant CUSUM + Midpoint-Chord Lateral Drift Consistency)
  const sCrossVar = computeInnovationVariance(P, -sPsi, cPsi, 0, 0, 0, 0, posVar, ws);
  const nisCross = sCrossVar > 1e-12 ? (nuCross * nuCross) / sCrossVar : null;
  const zCross = nuCross / Math.sqrt(Math.max(1e-9, sCrossVar));
  let rampFaultDetected = false;

  const courseGnss = speedGnss > 2.5 ? Math.atan2(fix.vy, fix.vx) : s.psi;
  const absCourseMismatchRad = speedGnss > 2.5 ? Math.abs(wrapAngle(courseGnss - s.psi)) : 0;
  let chordAlongSpeedMps: number | null = null;

  if (raimState) {
    // Project recent ~0.8–2.2 s raw fix chord onto midpoint EKF heading (eliminates fake drift on real curves!)
    let lateralDriftSpeedMps = 0;
    for (let i = raimState.recentRawFixes.length - 1; i >= 0; i--) {
      const prev = raimState.recentRawFixes[i]!;
      const dtF = (fix.tFixMs - prev.tFixMs) / 1000.0;
      if (dtF >= 0.85 && dtF <= 2.2) {
        const dFx = fix.x - prev.x;
        const dFy = fix.y - prev.y;
        const midPsi = wrapAngle(prev.psi + 0.5 * wrapAngle(s.psi - prev.psi));
        const latDisp = -Math.sin(midPsi) * dFx + Math.cos(midPsi) * dFy;
        const alongDisp = Math.cos(midPsi) * dFx + Math.sin(midPsi) * dFy;
        lateralDriftSpeedMps = Math.abs(latDisp / dtF);
        chordAlongSpeedMps = Math.max(0, alongDisp / dtF);
        break;
      }
    }
    raimState.recentRawFixes.push({ tFixMs: fix.tFixMs, x: fix.x, y: fix.y, psi: s.psi });
    if (raimState.recentRawFixes.length > 10) {
      raimState.recentRawFixes.shift();
    }

    // Self-healing check: if offset is moderate (< 6.5 m), Doppler course agrees with EKF (< 2.2 deg),
    // and raw GNSS fixes are moving parallel to midpoint EKF heading (< 1.1 m/s lateral drift), it's a real offset!
    if (
      !inPostOutageRecovery &&
      Math.abs(nuCross) < 6.5 &&
      absCourseMismatchRad < 0.038 &&
      lateralDriftSpeedMps < 1.1
    ) {
      raimState.consistentFixStreak += 1;
      if (raimState.consistentFixStreak >= 5 && Math.abs(raimState.cusum) > 2.5) {
        raimState.cusum *= 0.25;
      }
    } else {
      raimState.consistentFixStreak = 0;
    }

    if (!inPostOutageRecovery) {
      // Sample-rate invariant CUSUM decay (exact `cfg.cusumDecay` at 5 Hz / 0.20 s, proper decay at 1 Hz!)
      const tauCusumSec = -0.20 / Math.log(cfg.cusumDecay);
      const effCusumDecay = Math.exp(-actualFixDtSec / tauCusumSec);

      // Amplify CUSUM sensitivity when GNSS lateral velocity + course simultaneously contradict straight gyro
      const rampAmplifier =
        lateralDriftSpeedMps > 1.6 && absCourseMismatchRad > 0.042 ? 1.55 : 1.0;
      const candidateCusum =
        effCusumDecay * raimState.cusum + clamp(zCross * rampAmplifier, -4.0, 4.0);

      if (
        Math.abs(candidateCusum) > cfg.cusumThreshold &&
        zCross * candidateCusum > 0 &&
        Math.abs(zCross) > 0.85
      ) {
        rampFaultDetected = true;
        raimState.cusum = clamp(candidateCusum, -8.5, 8.5);
      } else {
        raimState.cusum = candidateCusum;
      }
    }
  }

  let okCross = false;
  if (!rampFaultDetected) {
    const dx2 = fix.x - s.px;
    const dy2 = fix.y - s.py;
    const cPsi2 = Math.cos(s.psi);
    const sPsi2 = Math.sin(s.psi);
    const nuCross2 = -sPsi2 * dx2 + cPsi2 * dy2;
    okCross = scalarJosephUpdate(
      s,
      P,
      -sPsi2,
      cPsi2,
      0,
      0,
      0,
      0,
      nuCross2,
      posVar,
      cfg.gateCrossSigma * outageBoost,
      ws
    );
    if (okCross && raimState) {
      raimState.lastCrossAcceptedTMs = fix.tFixMs;
    }
  }
  if (!okCross) gated++;
  if ((okAlong || okCross) && raimState) {
    raimState.acceptedCount += 1;
  }

  // 3. Doppler speed & course updates (with stationary ZUPT clamp)
  let okSpeed = true;
  let okCourse = true;
  let nisSpeed: number | null = null;
  let nisCourse: number | null = null;
  if (isStopped) {
    s.v = 0;
  } else {
    const effSpeedMeas =
      inPullAway && chordAlongSpeedMps !== null && chordAlongSpeedMps > speedGnss + 1.0
        ? 0.55 * chordAlongSpeedMps + 0.45 * speedGnss
        : speedGnss;
    const speedVar = Math.max(0.03, fix.speedAccuracyMps * fix.speedAccuracyMps);
    const nuSpeed = effSpeedMeas - s.v;
    const sSpeedVar = computeInnovationVariance(P, 0, 0, 1, 0, 0, 0, speedVar, ws);
    nisSpeed = sSpeedVar > 1e-12 ? (nuSpeed * nuSpeed) / sSpeedVar : null;
    if (inPullAway || Math.abs(nuSpeed) > 1.0) {
      P[2 * 6 + 4] = 0;
      P[4 * 6 + 2] = 0;
    }
    okSpeed = scalarJosephUpdate(
      s,
      P,
      0,
      0,
      1,
      0,
      0,
      0,
      nuSpeed,
      speedVar,
      cfg.gateSpeedSigma * outageBoost,
      ws
    );
    if (!okSpeed) gated++;

    if (speedGnss > 2.5) {
      const nuCourse = wrapAngle(courseGnss - s.psi);
      const courseVar = Math.max(0.00010, speedVar / (speedGnss * speedGnss));
      const sCourseVar = computeInnovationVariance(P, 0, 0, 0, 1, 0, 0, courseVar, ws);
      nisCourse = sCourseVar > 1e-12 ? (nuCourse * nuCourse) / sCourseVar : null;
      okCourse = rampFaultDetected
        ? false
        : scalarJosephUpdate(
            s,
            P,
            0,
            0,
            0,
            1,
            0,
            0,
            nuCourse,
            courseVar,
            cfg.gateCourseSigma * outageBoost,
            ws
          );
      if (!okCourse) gated++;
    }
  }

  return {
    gatedComponents: gated,
    crossTrackAccepted: okCross,
    alongAccepted: okAlong,
    speedAccepted: okSpeed,
    courseAccepted: okCourse,
    rampFaultDetected,
    nisAlong,
    nisCross,
    nisSpeed,
    nisCourse,
  };
}

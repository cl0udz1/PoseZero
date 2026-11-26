import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { AgeCompCVBaseline, RawOsFixBaseline } from '../src/baseline/ageCompCvBaseline.ts';
import { NaiveBaseline } from '../src/baseline/naiveBaseline.ts';
import { SyntheticCorruptor } from '../src/corruptor/syntheticCorruptor.ts';
import { dot3, mulMat3Vec3, rotate2D, wrapAngle } from '../src/engine/math.ts';
import { PoseZeroEngine, type PoseZeroOptions } from '../src/engine/poseZeroEngine.ts';
import { parseExternalLogBundle, type ParsedExternalLog } from '../src/io/logAdapter.ts';
import type {
  GnssFix,
  GroundTruthState,
  ImuBatch,
  PoseEngineInput,
  PoseEstimate,
  RoadGraph,
  ScenarioId,
} from '../src/types/index.ts';
import { PhysicsGenerator } from '../src/world/physicsGenerator.ts';
import {
  computeFrameErrors,
  MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD,
  percentile,
} from '../src/world/replayRunner.ts';
import { createSharedRoadGraph } from '../src/world/roadGraph.ts';

export const BENCH_DEV_SEEDS = [42, 101, 256, 512, 1337, 2026, 4096, 7777, 31415, 99991] as const;

export interface StepEngine {
  step(input: PoseEngineInput): PoseEstimate;
}

// ============================================================================
// Exact Chi-Square Quantiles & Linear Algebra Helpers (NEES / NIS)
// ============================================================================

function logGamma(z: number): number {
  // Lanczos approximation (g = 7, n = 9), accurate to ~15 digits
  const p = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zm1 = z - 1;
  let x = p[0]!;
  for (let i = 1; i < p.length; i++) {
    x += p[i]! / (zm1 + i);
  }
  const t = zm1 + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm1 + 0.5) * Math.log(t) - t + Math.log(x);
}

function regularizedGammaP(a: number, x: number): number {
  if (x <= 0) return 0;
  const lgA = logGamma(a);
  if (x < a + 1.0) {
    // Power series representation
    let ap = a;
    let sum = 1.0 / a;
    let del = sum;
    for (let n = 1; n <= 400; n++) {
      ap += 1.0;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-14) break;
    }
    return Math.min(1, Math.max(0, sum * Math.exp(-x + a * Math.log(x) - lgA)));
  }
  // Lentz continued fraction for Q(a, x) = 1 - P(a, x)
  const FPMIN = 1e-300;
  let b = x + 1.0 - a;
  let c = 1.0 / FPMIN;
  let d = 1.0 / b;
  let h = d;
  for (let i = 1; i <= 400; i++) {
    const an = -i * (i - a);
    b += 2.0;
    d = an * d + b;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = b + an / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1.0) < 1e-14) break;
  }
  const q = Math.exp(-x + a * Math.log(x) - lgA) * h;
  return Math.min(1, Math.max(0, 1.0 - q));
}

/** Exact chi-square CDF P(X <= x) for X ~ chi^2(df) */
export function chi2Cdf(df: number, x: number): number {
  return regularizedGammaP(0.5 * df, 0.5 * x);
}

/** Exact chi-square inverse CDF (quantile) via bisection, accurate to < 1e-10 */
export function chi2Inv(df: number, p: number): number {
  if (p <= 0) return 0;
  if (p >= 1) return Infinity;
  let lo = 0;
  let hi = Math.max(df + 10 * Math.sqrt(2 * df) + 20, 40);
  while (chi2Cdf(df, hi) < p) hi *= 2;
  for (let iter = 0; iter < 72; iter++) {
    const mid = 0.5 * (lo + hi);
    if (chi2Cdf(df, mid) < p) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** Two-sided 95% acceptance bounds for average NEES/NIS over N samples of dimension d */
export function meanChi2Bounds95(nSamples: number, dof: number): {
  readonly lower: number;
  readonly upper: number;
  readonly singleUpper95: number;
} {
  const totalDof = Math.max(1, nSamples * dof);
  return {
    lower: chi2Inv(totalDof, 0.025) / Math.max(1, nSamples),
    upper: chi2Inv(totalDof, 0.975) / Math.max(1, nSamples),
    singleUpper95: chi2Inv(dof, 0.95),
  };
}

function solveQuadraticForm4x4(P: Float64Array, e: readonly [number, number, number, number]): number | null {
  // Build augmented 4x5 matrix for Gaussian elimination with partial pivoting
  const A: number[][] = [
    [P[0]!, P[1]!, P[2]!, P[3]!, e[0]],
    [P[6]!, P[7]!, P[8]!, P[9]!, e[1]],
    [P[12]!, P[13]!, P[14]!, P[15]!, e[2]],
    [P[18]!, P[19]!, P[20]!, P[21]!, e[3]],
  ];

  for (let col = 0; col < 4; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(A[col]![col]!);
    for (let r = col + 1; r < 4; r++) {
      const v = Math.abs(A[r]![col]!);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-14) return null;
    if (pivotRow !== col) {
      const tmp = A[col]!;
      A[col] = A[pivotRow]!;
      A[pivotRow] = tmp;
    }
    const pivot = A[col]![col]!;
    for (let r = col + 1; r < 4; r++) {
      const factor = A[r]![col]! / pivot;
      for (let c = col; c < 5; c++) {
        A[r]![c] = A[r]![c]! - factor * A[col]![c]!;
      }
    }
  }

  const z = [0, 0, 0, 0];
  for (let r = 3; r >= 0; r--) {
    let sum = A[r]![4]!;
    for (let c = r + 1; c < 4; c++) {
      sum -= A[r]![c]! * z[c]!;
    }
    z[r] = sum / A[r]![r]!;
  }

  const q = e[0] * z[0]! + e[1] * z[1]! + e[2] * z[2]! + e[3] * z[3]!;
  return Number.isFinite(q) && q >= 0 ? q : null;
}

function solveQuadraticForm2x2(P: Float64Array, ex: number, ey: number): number | null {
  const a = P[0]!;
  const b = P[1]!;
  const c = P[6]!;
  const d = P[7]!;
  const det = a * d - b * c;
  if (det <= 1e-14) return null;
  const q = (d * ex * ex - (b + c) * ex * ey + a * ey * ey) / det;
  return Number.isFinite(q) && q >= 0 ? q : null;
}

function avg(arr: readonly number[]): number {
  return arr.length === 0 ? 0 : arr.reduce((a, b) => a + b, 0) / arr.length;
}

export function median(arr: readonly number[]): number {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 === 1 ? s[mid]! : 0.5 * (s[mid - 1]! + s[mid]!);
}

// ============================================================================
// Generic Synthetic & Field Replay Evaluators
// ============================================================================

export interface SyntheticEvalResult {
  readonly p95AlongM: number;
  readonly p95CrossM: number;
  readonly maxOvershootM: number;
  readonly maxLagM: number;
  readonly signedRampCommitMs: number;
  readonly headingAlignMs: number;
  readonly serviceRoadFalseSnaps: number;
  readonly tunnelEndAlongM: number;
  readonly tunnelEndCrossM: number;
}

export function evaluateEngineOnSynthetic(
  scenarioId: ScenarioId,
  seed: number,
  engine: StepEngine
): SyntheticEvalResult {
  const roadGraph = createSharedRoadGraph();
  const physics = new PhysicsGenerator(scenarioId);
  const stream = new SyntheticCorruptor().generate(scenarioId, seed, { imuRateHz: 100 });
  const durationMs = physics.scenario.durationMs;
  const totalFrames = Math.round((durationMs * 60) / 1000);
  const warmupMs = physics.scenario.events.warmupEndMs;

  let gnssIdx = 0;
  let imuIdx = 0;
  const frames: { tMs: number; gt: GroundTruthState; est: PoseEstimate }[] = [];

  for (let frameIdx = 1; frameIdx <= totalFrames; frameIdx++) {
    const tNow = (frameIdx * 1000.0) / 60.0;
    const gt = physics.evaluateAt(tNow);

    const mergedSamples: ImuBatch['samples'][number][] = [];
    let latestDeliv = 0;
    while (imuIdx < stream.imuBatches.length && stream.imuBatches[imuIdx]!.tDeliveryMs <= tNow + 1e-6) {
      const b = stream.imuBatches[imuIdx++]!;
      mergedSamples.push(...b.samples);
      latestDeliv = b.tDeliveryMs;
    }
    const imuBatch: ImuBatch | null =
      mergedSamples.length > 0 ? { tDeliveryMs: latestDeliv, samples: mergedSamples } : null;

    const arrivedFixes: GnssFix[] = [];
    while (gnssIdx < stream.gnssFixes.length && stream.gnssFixes[gnssIdx]!.tArrivalMs <= tNow + 1e-6) {
      arrivedFixes.push(stream.gnssFixes[gnssIdx++]!);
    }

    let est!: PoseEstimate;
    if (arrivedFixes.length <= 1) {
      est = engine.step({ gnssFix: arrivedFixes[0] ?? null, imuBatch, roadGraph, tNow });
    } else {
      for (let k = 0; k < arrivedFixes.length; k++) {
        est = engine.step({
          gnssFix: arrivedFixes[k]!,
          imuBatch: k === 0 ? imuBatch : null,
          roadGraph,
          tNow,
        });
      }
    }
    frames.push({ tMs: tNow, gt, est });
  }

  const absAlongs: number[] = [];
  const absCrosses: number[] = [];
  let maxOvershootM = 0;
  let maxLagM = 0;
  let serviceRoadFalseSnaps = 0;

  for (const f of frames) {
    if (f.tMs >= 1000 && f.est.matchedSegmentId === 'service_road') {
      serviceRoadFalseSnaps += 1;
    }
    if (f.tMs >= warmupMs) {
      const e = computeFrameErrors(f.gt, f.est);
      absAlongs.push(e.absAlongM);
      absCrosses.push(e.absCrossM);
      if (e.signedAlongM > maxOvershootM) maxOvershootM = e.signedAlongM;
      if (-e.signedAlongM > maxLagM) maxLagM = -e.signedAlongM;
    }
  }

  let signedRampCommitMs = Infinity;
  let headingAlignMs = Infinity;
  if (scenarioId === 'narrow_exit_turn') {
    const turnOnsetMs = physics.scenario.events.turnOnsetMs ?? 8000;
    const warmFrames = frames.filter((f) => f.tMs >= warmupMs);
    for (let i = 0; i < warmFrames.length; i++) {
      let ok = true;
      for (let j = i; j < warmFrames.length; j++) {
        const p = warmFrames[j]!.est;
        if (p.matchedSegmentId !== 'exit_ramp' || p.matchConfidence < MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD) {
          ok = false;
          break;
        }
      }
      if (ok) {
        signedRampCommitMs = warmFrames[i]!.tMs - turnOnsetMs;
        break;
      }
    }

    const postTurn = frames.filter((f) => f.tMs >= turnOnsetMs);
    const crossLag = (deg: number): number => {
      const rad = (deg * Math.PI) / 180.0;
      const gtC = postTurn.find((f) => f.gt.headingRad <= rad);
      if (!gtC) return 0;
      const estC = postTurn.find((f) => f.est.headingRad <= rad);
      if (!estC) return Infinity;
      return Math.max(0, estC.tMs - gtC.tMs);
    };
    headingAlignMs = Math.max(crossLag(-4.0), crossLag(-10.0));
  }

  let tunnelEndAlongM = 0;
  let tunnelEndCrossM = 0;
  if (scenarioId === 'gps_tunnel_outage') {
    const tEnd = physics.scenario.events.tunnelEndMs ?? 13000;
    for (const f of frames) {
      if (Math.abs(f.tMs - tEnd) <= 20.0) {
        const e = computeFrameErrors(f.gt, f.est);
        tunnelEndAlongM = e.absAlongM;
        tunnelEndCrossM = e.absCrossM;
      }
    }
  }

  return {
    p95AlongM: percentile(absAlongs, 95),
    p95CrossM: percentile(absCrosses, 95),
    maxOvershootM,
    maxLagM,
    signedRampCommitMs,
    headingAlignMs,
    serviceRoadFalseSnaps,
    tunnelEndAlongM,
    tunnelEndCrossM,
  };
}

export interface FieldEvalResult {
  readonly label: string;
  readonly provider: 'FLP' | 'GPS';
  /** P95 |along-track residual| vs non-causal tFix input interpolation (measures causal latency/tracking, NOT absolute accuracy) */
  readonly p95AbsAlongM: number;
  readonly medSignedAlongM: number;
  readonly maxAbsAlongM: number;
  /** Epoch (s) when non-causal tFix reference passes closest to OSM fork node */
  readonly osmForkNodeSec: number;
  /** Earliest epoch (s) where motorway_link holds with posterior >= 0.70 continuously for >= 3.0 s (null if map-free or never) */
  readonly rampCommitSec: number | null;
  /** Signed delay (s) relative to OSM fork node: rampCommitSec - osmForkNodeSec */
  readonly signedRampCommitAfterForkSec: number | null;
  /** Number of 60 Hz frames in [30 s, 65 s] highway cruise matched off-motorway (null if map-free baseline) */
  readonly cruiseFalseSnaps: number | null;
  /** Median curve heading lag (s) relative to non-causal tFix reference during 76..90 s (-14 deg/s turn) */
  readonly curveHeadingLagVsRefMedSec: number;
  readonly frames: readonly { tMs: number; ref: GroundTruthState; est: PoseEstimate }[];
}

function buildNonCausalTFixRef(log: ParsedExternalLog): (tMs: number) => GroundTruthState {
  const fixes = [...log.gnssFixes].sort((a, b) => a.tFixMs - b.tFixMs);
  const defaultSeg = log.roadGraph.segments[0]?.id ?? 'free_space';
  return (tMs: number): GroundTruthState => {
    if (fixes.length === 0) {
      return {
        tMs, x: 0, y: 0, z: 0, headingRad: 0, speedMps: 0, vx: 0, vy: 0,
        longitudinalAccelMps2: 0, yawRateRadps: 0, trueSegmentId: defaultSeg,
        fxV: 0, fyV: 0, fzV: 9.80665,
      };
    }
    if (tMs <= fixes[0]!.tFixMs) {
      const f = fixes[0]!;
      const sp = Math.hypot(f.vx, f.vy);
      return {
        tMs, x: f.x, y: f.y, z: f.z, headingRad: sp > 0.5 ? Math.atan2(f.vy, f.vx) : 0,
        speedMps: sp, vx: f.vx, vy: f.vy, longitudinalAccelMps2: 0, yawRateRadps: 0,
        trueSegmentId: defaultSeg, fxV: 0, fyV: 0, fzV: 9.80665,
      };
    }
    const last = fixes[fixes.length - 1]!;
    if (tMs >= last.tFixMs) {
      const dt = (tMs - last.tFixMs) / 1000.0;
      const sp = Math.hypot(last.vx, last.vy);
      return {
        tMs, x: last.x + last.vx * dt, y: last.y + last.vy * dt, z: last.z,
        headingRad: sp > 0.5 ? Math.atan2(last.vy, last.vx) : 0,
        speedMps: sp, vx: last.vx, vy: last.vy, longitudinalAccelMps2: 0, yawRateRadps: 0,
        trueSegmentId: defaultSeg, fxV: 0, fyV: 0, fzV: 9.80665,
      };
    }
    let idx = 0;
    while (idx < fixes.length - 2 && fixes[idx + 1]!.tFixMs < tMs) idx++;
    const a = fixes[idx]!;
    const b = fixes[idx + 1]!;
    const u = Math.max(0, Math.min(1, (tMs - a.tFixMs) / Math.max(1, b.tFixMs - a.tFixMs)));
    const vx = a.vx + u * (b.vx - a.vx);
    const vy = a.vy + u * (b.vy - a.vy);
    const sp = Math.hypot(vx, vy);
    return {
      tMs, x: a.x + u * (b.x - a.x), y: a.y + u * (b.y - a.y), z: a.z + u * (b.z - a.z),
      headingRad: sp > 0.5 ? Math.atan2(vy, vx) : 0,
      speedMps: sp, vx, vy, longitudinalAccelMps2: 0, yawRateRadps: 0,
      trueSegmentId: defaultSeg, fxV: 0, fyV: 0, fzV: 9.80665,
    };
  };
}

export function evaluateEngineOnField(
  log: ParsedExternalLog,
  engine: StepEngine,
  label: string,
  provider: 'FLP' | 'GPS'
): FieldEvalResult {
  const totalFrames = Math.round((log.durationMs * 60) / 1000);
  const refAt = buildNonCausalTFixRef(log);
  let gnssIdx = 0;
  let imuIdx = 0;

  const frames: { tMs: number; ref: GroundTruthState; est: PoseEstimate }[] = [];

  for (let frameIdx = 1; frameIdx <= totalFrames; frameIdx++) {
    const tNow = (frameIdx * 1000.0) / 60.0;
    const mergedSamples: ImuBatch['samples'][number][] = [];
    let latestDeliv = 0;
    while (imuIdx < log.imuBatches.length && log.imuBatches[imuIdx]!.tDeliveryMs <= tNow + 1e-6) {
      const b = log.imuBatches[imuIdx++]!;
      mergedSamples.push(...b.samples);
      latestDeliv = b.tDeliveryMs;
    }
    const imuBatch: ImuBatch | null =
      mergedSamples.length > 0 ? { tDeliveryMs: latestDeliv, samples: mergedSamples } : null;

    let gnssFix: GnssFix | null = null;
    while (gnssIdx < log.gnssFixes.length && log.gnssFixes[gnssIdx]!.tArrivalMs <= tNow + 1e-6) {
      gnssFix = log.gnssFixes[gnssIdx++]!;
    }

    const est = engine.step({ gnssFix, imuBatch, roadGraph: log.roadGraph, tNow });
    frames.push({ tMs: tNow, ref: refAt(tNow), est });
  }

  // Locate exact OSM fork node arrival epoch on non-causal tFix reference
  const segById = new Map(log.roadGraph.segments.map((s) => [s.id, s]));
  const rampSeg = log.roadGraph.segments.find((s) => s.id === 'osm_46949269_s0_fwd');
  let osmForkNodeSec = 67.17;
  if (rampSeg?.polyline[0]) {
    const fp = rampSeg.polyline[0];
    let bestD = Infinity;
    for (const f of frames) {
      if (f.tMs < 55000 || f.tMs > 85000) continue;
      const d = Math.hypot(f.ref.x - fp.x, f.ref.y - fp.y);
      if (d < bestD) {
        bestD = d;
        osmForkNodeSec = f.tMs / 1000.0;
      }
    }
  }

  const isMapMatchingEngine = frames.some((f) => f.est.matchedSegmentId !== 'free_space');
  const absAlongs: number[] = [];
  const signedAlongs: number[] = [];
  let maxAbsAlongM = 0;
  let cruiseFalseSnaps = 0;

  for (const f of frames) {
    if (f.tMs > 18000 && f.ref.speedMps > 0.5) {
      const err = computeFrameErrors(f.ref, f.est);
      absAlongs.push(err.absAlongM);
      signedAlongs.push(err.signedAlongM);
      if (err.absAlongM > maxAbsAlongM) maxAbsAlongM = err.absAlongM;
    }
    if (
      !log.isMapFree &&
      isMapMatchingEngine &&
      f.tMs >= 30000 &&
      f.tMs <= 65000 &&
      segById.get(f.est.matchedSegmentId)?.highwayClass !== 'motorway'
    ) {
      cruiseFalseSnaps += 1;
    }
  }

  // Explicit ramp commit: earliest frame >= 60 s where motorway_link holds with posterior >= 0.70
  // continuously for at least 3.0 s (180 frames at 60 Hz)
  let rampCommitSec: number | null = null;
  if (!log.isMapFree && isMapMatchingEngine) {
    const post60 = frames.filter((f) => f.tMs >= 60000 && f.tMs <= 88000);
    const sustainFrames = 180; // 3.0 s sustained ramp commit
    for (let i = 0; i < post60.length - sustainFrames; i++) {
      let ok = true;
      for (let j = i; j < i + sustainFrames; j++) {
        const p = post60[j]!.est;
        const hw = segById.get(p.matchedSegmentId)?.highwayClass;
        if (hw !== 'motorway_link' || p.matchConfidence < MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD) {
          ok = false;
          break;
        }
      }
      if (ok) {
        rampCommitSec = post60[i]!.tMs / 1000.0;
        break;
      }
    }
  }

  // Compute median curve heading lag relative to non-causal tFix reference during 76..90 s
  const curveFrames = frames.filter((f) => f.tMs >= 68000 && f.tMs <= 93000);
  const uw: { tSec: number; refPsi: number; estPsi: number }[] = [];
  let pRef = 0, pEst = 0, aRef = 0, aEst = 0, init = false;
  for (const f of curveFrames) {
    if (!init) {
      pRef = f.ref.headingRad;
      pEst = f.est.headingRad;
      aRef = pRef;
      aEst = pRef + wrapAngle(pEst - pRef);
      init = true;
    } else {
      aRef += wrapAngle(f.ref.headingRad - pRef);
      aEst += wrapAngle(f.est.headingRad - pEst);
      pRef = f.ref.headingRad;
      pEst = f.est.headingRad;
    }
    uw.push({ tSec: f.tMs / 1000.0, refPsi: aRef, estPsi: aEst });
  }
  const lags: number[] = [];
  for (let i = 0; i < uw.length; i++) {
    const cur = uw[i]!;
    if (cur.tSec < 76.0 || cur.tSec > 89.5) continue;
    // Find when estPsi crosses cur.refPsi (positive lag means est reaches that heading AFTER ref)
    let matchT: number | null = null;
    for (let j = Math.max(0, i - 180); j < Math.min(uw.length - 1, i + 240); j++) {
      const e0 = uw[j]!;
      const e1 = uw[j + 1]!;
      if (
        (e0.estPsi >= cur.refPsi && e1.estPsi <= cur.refPsi) ||
        (e0.estPsi <= cur.refPsi && e1.estPsi >= cur.refPsi)
      ) {
        const denom = e1.estPsi - e0.estPsi;
        const frac = Math.abs(denom) > 1e-6 ? (cur.refPsi - e0.estPsi) / denom : 0;
        matchT = e0.tSec + Math.max(0, Math.min(1, frac)) * (e1.tSec - e0.tSec);
        break;
      }
    }
    if (matchT !== null) {
      lags.push(matchT - cur.tSec);
    }
  }

  return {
    label,
    provider,
    p95AbsAlongM: percentile(absAlongs, 95),
    medSignedAlongM: median(signedAlongs),
    maxAbsAlongM,
    osmForkNodeSec,
    rampCommitSec,
    signedRampCommitAfterForkSec: rampCommitSec !== null ? rampCommitSec - osmForkNodeSec : null,
    cruiseFalseSnaps: isMapMatchingEngine && !log.isMapFree ? cruiseFalseSnaps : null,
    curveHeadingLagVsRefMedSec: median(lags),
    frames,
  };
}

// ============================================================================
// Filter Consistency (NEES & NIS)
// ============================================================================

export interface ConsistencyStat {
  readonly name: string;
  readonly dof: number;
  readonly sampleCount: number;
  readonly meanValue: number;
  readonly ci95Lower: number;
  readonly ci95Upper: number;
  readonly inBounds95Pct: number;
  readonly assessment: string;
}

function summarizeChi2(name: string, dof: number, vals: readonly number[]): ConsistencyStat {
  const n = vals.length;
  const meanVal = avg(vals);
  const bounds = meanChi2Bounds95(Math.max(1, n), dof);
  const inside = vals.filter((v) => v <= bounds.singleUpper95).length;
  const pct = n > 0 ? (100.0 * inside) / n : 0;
  let assessment = 'consistent (within 95% chi^2)';
  if (meanVal > bounds.upper) {
    assessment = meanVal > dof * 1.5 ? 'overconfident (P too small)' : 'mildly overconfident (P slightly small)';
  } else if (meanVal < bounds.lower) {
    assessment = meanVal < dof * 0.5 ? 'underconfident (P conservative)' : 'mildly underconfident (P conservative)';
  }
  return {
    name,
    dof,
    sampleCount: n,
    meanValue: meanVal,
    ci95Lower: bounds.lower,
    ci95Upper: bounds.upper,
    inBounds95Pct: pct,
    assessment,
  };
}

export function computeFilterConsistency(
  flpLog: ParsedExternalLog,
  gpsLog: ParsedExternalLog
): {
  readonly nees: readonly ConsistencyStat[];
  readonly nis: readonly ConsistencyStat[];
} {
  const roadGraph = createSharedRoadGraph();
  const nees4S1: number[] = [];
  const nees2S1: number[] = [];
  const nees4S2: number[] = [];
  const nees2S2: number[] = [];

  const nisS1 = { along: [] as number[], cross: [] as number[], speed: [] as number[], course: [] as number[], joint: [] as number[] };
  const nisS2 = { along: [] as number[], cross: [] as number[], speed: [] as number[], course: [] as number[], joint: [] as number[] };

  for (const scen of ['steady_highway', 'hard_braking_exit_gore'] as const) {
    const physics = new PhysicsGenerator(scen);
    const durMs = physics.scenario.durationMs;
    const totalFrames = Math.round((durMs * 60) / 1000);
    const nisBucket = scen === 'steady_highway' ? nisS1 : nisS2;
    const nees4Bucket = scen === 'steady_highway' ? nees4S1 : nees4S2;
    const nees2Bucket = scen === 'steady_highway' ? nees2S1 : nees2S2;

    for (const seed of BENCH_DEV_SEEDS) {
      const stream = new SyntheticCorruptor().generate(scen, seed, { imuRateHz: 100 });
      const engine = new PoseZeroEngine();
      let gIdx = 0;
      let iIdx = 0;
      let nextNeesSampleMs = 4000;

      for (let frameIdx = 1; frameIdx <= totalFrames; frameIdx++) {
        const tNow = (frameIdx * 1000.0) / 60.0;
        const samples: ImuBatch['samples'][number][] = [];
        let lastDeliv = 0;
        while (iIdx < stream.imuBatches.length && stream.imuBatches[iIdx]!.tDeliveryMs <= tNow + 1e-6) {
          const b = stream.imuBatches[iIdx++]!;
          samples.push(...b.samples);
          lastDeliv = b.tDeliveryMs;
        }
        const imuBatch: ImuBatch | null =
          samples.length > 0 ? { tDeliveryMs: lastDeliv, samples } : null;

        const arrived: GnssFix[] = [];
        while (gIdx < stream.gnssFixes.length && stream.gnssFixes[gIdx]!.tArrivalMs <= tNow + 1e-6) {
          arrived.push(stream.gnssFixes[gIdx++]!);
        }

        const stepFix = (fx: GnssFix | null, batch: ImuBatch | null) => {
          engine.step({ gnssFix: fx, imuBatch: batch, roadGraph, tNow });
          if (fx !== null && fx.tFixMs >= 4000) {
            const st = engine.getLastGnssUpdateStats();
            if (st) {
              if (st.nisAlong !== null) nisBucket.along.push(st.nisAlong);
              if (st.nisCross !== null) nisBucket.cross.push(st.nisCross);
              if (st.nisSpeed !== null) nisBucket.speed.push(st.nisSpeed);
              if (st.nisCourse !== null) nisBucket.course.push(st.nisCourse);
              if (
                st.nisAlong !== null &&
                st.nisCross !== null &&
                st.nisSpeed !== null &&
                st.nisCourse !== null
              ) {
                nisBucket.joint.push(st.nisAlong + st.nisCross + st.nisSpeed + st.nisCourse);
              }
            }
          }
        };

        if (arrived.length <= 1) {
          stepFix(arrived[0] ?? null, imuBatch);
        } else {
          for (let k = 0; k < arrived.length; k++) {
            stepFix(arrived[k]!, k === 0 ? imuBatch : null);
          }
        }

        // Sample NEES at 1.0 s intervals post-warmup at the exact EKF snapshot timestamp `snap.tMs`
        if (tNow >= nextNeesSampleMs) {
          nextNeesSampleMs += 1000;
          const snap = engine.getEkfStateAndCovariance();
          if (snap.initialized && snap.headingLocked && snap.tMs > 0) {
            const gt = physics.evaluateAt(snap.tMs);
            const ex = snap.state.px - gt.x;
            const ey = snap.state.py - gt.y;
            const ev = snap.state.v - gt.speedMps;
            const epsi = wrapAngle(snap.state.psi - gt.headingRad);
            const q2 = solveQuadraticForm2x2(snap.cov, ex, ey);
            const q4 = solveQuadraticForm4x4(snap.cov, [ex, ey, ev, epsi]);
            if (q2 !== null) nees2Bucket.push(q2);
            if (q4 !== null) nees4Bucket.push(q4);
          }
        }
      }
    }
  }

  // Haramain FLP & GPS NIS (post-alignment moving fixes: tFix >= 20 s)
  const collectFieldNis = (log: ParsedExternalLog) => {
    const engine = new PoseZeroEngine();
    const totalFrames = Math.round((log.durationMs * 60) / 1000);
    let gIdx = 0;
    let iIdx = 0;
    const out = { along: [] as number[], cross: [] as number[], speed: [] as number[], course: [] as number[], joint: [] as number[] };
    for (let frameIdx = 1; frameIdx <= totalFrames; frameIdx++) {
      const tNow = (frameIdx * 1000.0) / 60.0;
      const samples: ImuBatch['samples'][number][] = [];
      let lastDeliv = 0;
      while (iIdx < log.imuBatches.length && log.imuBatches[iIdx]!.tDeliveryMs <= tNow + 1e-6) {
        const b = log.imuBatches[iIdx++]!;
        samples.push(...b.samples);
        lastDeliv = b.tDeliveryMs;
      }
      const imuBatch: ImuBatch | null =
        samples.length > 0 ? { tDeliveryMs: lastDeliv, samples } : null;

      let fix: GnssFix | null = null;
      while (gIdx < log.gnssFixes.length && log.gnssFixes[gIdx]!.tArrivalMs <= tNow + 1e-6) {
        fix = log.gnssFixes[gIdx++]!;
      }

      engine.step({ gnssFix: fix, imuBatch, roadGraph: log.roadGraph, tNow });
      if (fix !== null && fix.tFixMs >= 20000) {
        const st = engine.getLastGnssUpdateStats();
        if (st) {
          if (st.nisAlong !== null) out.along.push(st.nisAlong);
          if (st.nisCross !== null) out.cross.push(st.nisCross);
          if (st.nisSpeed !== null) out.speed.push(st.nisSpeed);
          if (st.nisCourse !== null) out.course.push(st.nisCourse);
          if (
            st.nisAlong !== null &&
            st.nisCross !== null &&
            st.nisSpeed !== null &&
            st.nisCourse !== null
          ) {
            out.joint.push(st.nisAlong + st.nisCross + st.nisSpeed + st.nisCourse);
          }
        }
      }
    }
    return out;
  };

  const nisFlp = collectFieldNis(flpLog);
  const nisGps = collectFieldNis(gpsLog);

  return {
    nees: [
      summarizeChi2('S1 Highway NEES (2-DOF pos)', 2, nees2S1),
      summarizeChi2('S1 Highway NEES (4-DOF kin)', 4, nees4S1),
      summarizeChi2('S2 Braking NEES (2-DOF pos)', 2, nees2S2),
      summarizeChi2('S2 Braking NEES (4-DOF kin)', 4, nees4S2),
    ],
    nis: [
      summarizeChi2('S1 Highway NIS (Along)', 1, nisS1.along),
      summarizeChi2('S1 Highway NIS (Cross)', 1, nisS1.cross),
      summarizeChi2('S1 Highway NIS (Joint 4-ch)', 4, nisS1.joint),
      summarizeChi2('S2 Braking NIS (Along)', 1, nisS2.along),
      summarizeChi2('S2 Braking NIS (Joint 4-ch)', 4, nisS2.joint),
      summarizeChi2('Haramain FLP NIS (Along)', 1, nisFlp.along),
      summarizeChi2('Haramain FLP NIS (Cross)', 1, nisFlp.cross),
      summarizeChi2('Haramain FLP NIS (Joint 4-ch)', 4, nisFlp.joint),
      summarizeChi2('Haramain GPS NIS (Along)', 1, nisGps.along),
      summarizeChi2('Haramain GPS NIS (Cross)', 1, nisGps.cross),
      summarizeChi2('Haramain GPS NIS (Joint 4-ch)', 4, nisGps.joint),
    ],
  };
}

// ============================================================================
// Worst-Case Runtime Profiling (206-Edge Real OSM Graph)
// ============================================================================

export interface LatencyBucketStats {
  readonly category: string;
  readonly count: number;
  readonly p50Ms: number;
  readonly p95Ms: number;
  readonly p99Ms: number;
  readonly maxMs: number;
}

export interface RuntimeProfileResult {
  readonly cpuModel: string;
  readonly logicalCores: number;
  readonly platformArch: string;
  readonly nodeVersion: string;
  readonly v8Version: string;
  readonly osmEdgeCount: number;
  readonly coldFirstPassMaxMs: number;
  readonly buckets: readonly LatencyBucketStats[];
}

function summarizeLatencies(category: string, samples: readonly number[]): LatencyBucketStats {
  return {
    category,
    count: samples.length,
    p50Ms: percentile(samples, 50),
    p95Ms: percentile(samples, 95),
    p99Ms: percentile(samples, 99),
    maxMs: samples.length > 0 ? Math.max(...samples) : 0,
  };
}

export function profileRuntimeOnOsm(flpLog: ParsedExternalLog): RuntimeProfileResult {
  const totalFrames = Math.round((flpLog.durationMs * 60) / 1000);
  // Pre-build frame inputs outside the timed loop so we profile purely `PoseZeroEngine.step()`
  const prebuilt: PoseEngineInput[] = [];
  let gIdx = 0;
  let iIdx = 0;
  for (let frameIdx = 1; frameIdx <= totalFrames; frameIdx++) {
    const tNow = (frameIdx * 1000.0) / 60.0;
    const samples: ImuBatch['samples'][number][] = [];
    let lastDeliv = 0;
    while (iIdx < flpLog.imuBatches.length && flpLog.imuBatches[iIdx]!.tDeliveryMs <= tNow + 1e-6) {
      const b = flpLog.imuBatches[iIdx++]!;
      samples.push(...b.samples);
      lastDeliv = b.tDeliveryMs;
    }
    const imuBatch: ImuBatch | null =
      samples.length > 0 ? { tDeliveryMs: lastDeliv, samples } : null;
    let gnssFix: GnssFix | null = null;
    while (gIdx < flpLog.gnssFixes.length && flpLog.gnssFixes[gIdx]!.tArrivalMs <= tNow + 1e-6) {
      gnssFix = flpLog.gnssFixes[gIdx++]!;
    }
    prebuilt.push({ gnssFix, imuBatch, roadGraph: flpLog.roadGraph, tNow });
  }

  // Pass 0: cold pass (JIT + WeakMap graph compilation)
  let coldFirstPassMaxMs = 0;
  {
    const coldEng = new PoseZeroEngine();
    for (const inp of prebuilt) {
      const t0 = process.hrtime.bigint();
      coldEng.step(inp);
      const dtMs = Number(process.hrtime.bigint() - t0) / 1e6;
      if (dtMs > coldFirstPassMaxMs) coldFirstPassMaxMs = dtMs;
    }
  }

  // 2 JIT warmup passes
  for (let w = 0; w < 2; w++) {
    const warmEng = new PoseZeroEngine();
    for (const inp of prebuilt) warmEng.step(inp);
  }

  // 5 timed passes (~29,880 step() calls)
  const allTimes: number[] = [];
  const renderOnlyTimes: number[] = [];
  const imuOnlyTimes: number[] = [];
  const bufferedReplayTimes: number[] = [];
  const alignRepropTimes: number[] = [];

  for (let run = 0; run < 5; run++) {
    const eng = new PoseZeroEngine();
    for (const inp of prebuilt) {
      const t0 = process.hrtime.bigint();
      eng.step(inp);
      const dtMs = Number(process.hrtime.bigint() - t0) / 1e6;
      const flags = eng.getLastStepEventFlags();

      allTimes.push(dtMs);
      if (inp.gnssFix !== null) {
        if (flags.didRepropagate) {
          alignRepropTimes.push(dtMs);
        } else {
          bufferedReplayTimes.push(dtMs);
        }
      } else if (inp.imuBatch !== null) {
        imuOnlyTimes.push(dtMs);
      } else {
        renderOnlyTimes.push(dtMs);
      }
    }
  }

  const cpus = os.cpus();
  return {
    cpuModel: cpus[0]?.model.trim() ?? 'Unknown CPU',
    logicalCores: cpus.length,
    platformArch: `${os.platform()}-${os.arch()}`,
    nodeVersion: process.version,
    v8Version: process.versions.v8,
    osmEdgeCount: flpLog.roadGraph.segments.length,
    coldFirstPassMaxMs,
    buckets: [
      summarizeLatencies('All step() frames', allTimes),
      summarizeLatencies('Render-only (readout + HMM)', renderOnlyTimes),
      summarizeLatencies('Regular IMU batch (no GNSS)', imuOnlyTimes),
      summarizeLatencies('Buffered Replay (GNSS rewind+replay)', bufferedReplayTimes),
      summarizeLatencies('Align Repropagation (multi-s replay)', alignRepropTimes),
    ],
  };
}

// ============================================================================
// Master Benchmark Aggregator
// ============================================================================

export interface ComparatorSyntheticRow {
  readonly name: string;
  readonly s1P95AlongM: number;
  readonly s1P95CrossM: number;
  readonly s2OverM: number;
  readonly s2LagM: number;
  readonly s3SignedCommitMs: number;
  readonly s3AlignMs: number;
  readonly s4FalseSnaps: number;
  readonly s5TunnelAlongM: number;
  readonly s5TunnelCrossM: number;
}

export interface HysteresisSweepRow {
  readonly configLabel: string;
  readonly distM: number;
  readonly fixes: number;
  readonly theoryDelayS3Sec: number;
  readonly s3SignedCommitMs: number;
  readonly s4FalseSnaps: number;
  readonly haramainCommitSec: number | null;
  readonly haramainAfterForkSec: number | null;
  readonly haramainLeadVsPoseZeroSec: number | null;
  readonly haramainCruiseFalseSnaps: number;
}

export interface AblationRow {
  readonly stage: string;
  readonly s1P95AlongM: number;
  readonly s2OverM: number;
  readonly s2LagM: number;
  readonly s3SignedCommitMs: number;
  readonly s5TunnelAlongM: number;
  readonly flpP95AlongM: number;
  readonly flpAfterForkSec: number | null;
  readonly gpsP95AlongM: number;
  readonly gpsAfterForkSec: number | null;
}

export interface BlindCalibrationSummary {
  readonly staticRefTiltDeg: number;
  readonly blindTiltFlpDeg: number;
  readonly blindTiltGpsDeg: number;
  readonly osEstBaProjMps2: number;
  readonly blindBaFlpMps2: number;
  readonly blindBaGpsMps2: number;
  readonly osEstBwProjDegps: number;
  readonly blindBwFlpDegps: number;
  readonly blindBwGpsDegps: number;
}

export interface FullBenchmarkReport {
  readonly syntheticComparators: readonly ComparatorSyntheticRow[];
  readonly fieldComparatorsFlp: readonly FieldEvalResult[];
  readonly fieldComparatorsGps: readonly FieldEvalResult[];
  readonly hysteresisSweep: readonly HysteresisSweepRow[];
  readonly ablationTable: readonly AblationRow[];
  readonly consistency: {
    readonly nees: readonly ConsistencyStat[];
    readonly nis: readonly ConsistencyStat[];
  };
  readonly runtimeProfile: RuntimeProfileResult;
  readonly blindCalibration: BlindCalibrationSummary;
  readonly flpLog: ParsedExternalLog;
  readonly gpsLog: ParsedExternalLog;
}

function summarizeSyntheticComparator(
  name: string,
  factory: () => StepEngine
): ComparatorSyntheticRow {
  const s1 = BENCH_DEV_SEEDS.map((s) => evaluateEngineOnSynthetic('steady_highway', s, factory()));
  const s2 = BENCH_DEV_SEEDS.map((s) => evaluateEngineOnSynthetic('hard_braking_exit_gore', s, factory()));
  const s3 = BENCH_DEV_SEEDS.map((s) => evaluateEngineOnSynthetic('narrow_exit_turn', s, factory()));
  const s4 = BENCH_DEV_SEEDS.map((s) => evaluateEngineOnSynthetic('parallel_service_multipath', s, factory()));
  const s5 = BENCH_DEV_SEEDS.map((s) => evaluateEngineOnSynthetic('gps_tunnel_outage', s, factory()));

  return {
    name,
    s1P95AlongM: avg(s1.map((r) => r.p95AlongM)),
    s1P95CrossM: avg(s1.map((r) => r.p95CrossM)),
    s2OverM: avg(s2.map((r) => r.maxOvershootM)),
    s2LagM: avg(s2.map((r) => r.maxLagM)),
    s3SignedCommitMs: avg(s3.map((r) => Math.min(9999, r.signedRampCommitMs))),
    s3AlignMs: avg(s3.map((r) => Math.min(9999, r.headingAlignMs))),
    s4FalseSnaps: s4.reduce((a, r) => a + r.serviceRoadFalseSnaps, 0),
    s5TunnelAlongM: avg(s5.map((r) => r.tunnelEndAlongM)),
    s5TunnelCrossM: avg(s5.map((r) => r.tunnelEndCrossM)),
  };
}

function computeBlindCalibration(
  flpLog: ParsedExternalLog,
  gpsLog: ParsedExternalLog
): BlindCalibrationSummary {
  const runEndSnap = (log: ParsedExternalLog) => {
    const eng = new PoseZeroEngine();
    const totalFrames = Math.round((log.durationMs * 60) / 1000);
    let gIdx = 0;
    let iIdx = 0;
    for (let frameIdx = 1; frameIdx <= totalFrames; frameIdx++) {
      const tNow = (frameIdx * 1000.0) / 60.0;
      const samples: ImuBatch['samples'][number][] = [];
      let lastDeliv = 0;
      while (iIdx < log.imuBatches.length && log.imuBatches[iIdx]!.tDeliveryMs <= tNow + 1e-6) {
        const b = log.imuBatches[iIdx++]!;
        samples.push(...b.samples);
        lastDeliv = b.tDeliveryMs;
      }
      let fix: GnssFix | null = null;
      while (gIdx < log.gnssFixes.length && log.gnssFixes[gIdx]!.tArrivalMs <= tNow + 1e-6) {
        fix = log.gnssFixes[gIdx++]!;
      }
      eng.step({
        gnssFix: fix,
        imuBatch: samples.length > 0 ? { tDeliveryMs: lastDeliv, samples } : null,
        roadGraph: log.roadGraph,
        tNow,
      });
    }
    return eng.getDiagnosticSnapshot();
  };

  const snapFlp = runEndSnap(flpLog);
  const snapGps = runEndSnap(gpsLog);
  const hw = flpLog.diagnosticHardwareCal!;

  // Static gravity reference tilt from initial stationary bay (0..2s)
  let sx = 0, sy = 0, sz = 0, cnt = 0;
  for (const b of flpLog.imuBatches) {
    if (b.tDeliveryMs > 2000) break;
    for (const s of b.samples) {
      sx += s.ax; sy += s.ay; sz += s.az; cnt++;
    }
  }
  const gNorm = Math.hypot(sx / Math.max(1, cnt), sy / Math.max(1, cnt), sz / Math.max(1, cnt));
  const staticRefTiltDeg =
    (Math.acos(Math.max(-1, Math.min(1, (sz / Math.max(1, cnt)) / gNorm))) * 180.0) / Math.PI;

  const hwLevelBias = mulMat3Vec3(snapFlp.rLS, hw.accelBiasS);
  const osEstBaProjMps2 = rotate2D(hwLevelBias.x, hwLevelBias.y, snapFlp.mountYawRad).x;
  const osEstBwProjRadps = dot3(snapFlp.upInSensor, hw.gyroDriftS);
  const totalBwFlp = dot3(snapFlp.upInSensor, snapFlp.frozenGyroSeedS) + snapFlp.ekfState.bw;
  const totalBwGps = dot3(snapGps.upInSensor, snapGps.frozenGyroSeedS) + snapGps.ekfState.bw;

  return {
    staticRefTiltDeg,
    blindTiltFlpDeg: snapFlp.tiltDeg,
    blindTiltGpsDeg: snapGps.tiltDeg,
    osEstBaProjMps2,
    blindBaFlpMps2: snapFlp.ekfState.ba,
    blindBaGpsMps2: snapGps.ekfState.ba,
    osEstBwProjDegps: (osEstBwProjRadps * 180.0) / Math.PI,
    blindBwFlpDegps: (totalBwFlp * 180.0) / Math.PI,
    blindBwGpsDegps: (totalBwGps * 180.0) / Math.PI,
  };
}

export function runAllBenchmarks(rootDir = process.cwd()): FullBenchmarkReport {
  const fieldPath = path.resolve(rootDir, 'data/haramain_drive.txt');
  const osmPath = path.resolve(rootDir, 'data/real_osm_roads.json');
  const rawTxt = fs.readFileSync(fieldPath, 'utf8');
  const rawOsm = fs.readFileSync(osmPath, 'utf8');

  const flpLog = parseExternalLogBundle(
    [
      { name: 'haramain_drive.txt', content: rawTxt },
      { name: 'real_osm_roads.json', content: rawOsm },
    ],
    { gnssProvider: 'FLP', downsampleHighRateImu: true, enableMapMatching: true }
  );
  const gpsLog = parseExternalLogBundle(
    [
      { name: 'haramain_drive.txt', content: rawTxt },
      { name: 'real_osm_roads.json', content: rawOsm },
    ],
    { gnssProvider: 'GPS', downsampleHighRateImu: true, enableMapMatching: true }
  );

  // 1. Honest Comparators (Synthetic)
  const syntheticComparators: ComparatorSyntheticRow[] = [
    summarizeSyntheticComparator('NaiveBaseline (25m/3fix)', () => new NaiveBaseline()),
    summarizeSyntheticComparator('AgeCompCVBaseline (CV+NK-HMM)', () => new AgeCompCVBaseline()),
    summarizeSyntheticComparator('PoseZero (Full Engine)', () => new PoseZeroEngine()),
  ];

  // 1b. Honest Comparators (Field Log: FLP & GPS)
  const fieldComparatorsFlp: FieldEvalResult[] = [
    evaluateEngineOnField(flpLog, new RawOsFixBaseline('arrival_hold'), 'RawOS_FLP (arrival hold)', 'FLP'),
    evaluateEngineOnField(flpLog, new RawOsFixBaseline('age_extrap'), 'RawOS_FLP (fix_age extrap)', 'FLP'),
    evaluateEngineOnField(flpLog, new NaiveBaseline(), 'NaiveBaseline (25m/3fix)', 'FLP'),
    evaluateEngineOnField(flpLog, new AgeCompCVBaseline(), 'AgeCompCVBaseline (CV+NK-HMM)', 'FLP'),
    evaluateEngineOnField(flpLog, new PoseZeroEngine(), 'PoseZero (Full Engine)', 'FLP'),
  ];
  const fieldComparatorsGps: FieldEvalResult[] = [
    evaluateEngineOnField(gpsLog, new RawOsFixBaseline('arrival_hold'), 'RawOS_GPS (arrival hold)', 'GPS'),
    evaluateEngineOnField(gpsLog, new RawOsFixBaseline('age_extrap'), 'RawOS_GPS (fix_age extrap)', 'GPS'),
    evaluateEngineOnField(gpsLog, new NaiveBaseline(), 'NaiveBaseline (25m/3fix)', 'GPS'),
    evaluateEngineOnField(gpsLog, new AgeCompCVBaseline(), 'AgeCompCVBaseline (CV+NK-HMM)', 'GPS'),
    evaluateEngineOnField(gpsLog, new PoseZeroEngine(), 'PoseZero (Full Engine)', 'GPS'),
  ];

  const pzFlpCommitSec = fieldComparatorsFlp[4]!.rampCommitSec;

  // 1c. Hysteresis Sweep {5m/1fix, 10m/2fix, 15m/2fix, 25m/3fix}
  const sweepConfigs = [
    { label: '5 m / 1 fix', distM: 5.0, fixes: 1 },
    { label: '10 m / 2 fix', distM: 10.0, fixes: 2 },
    { label: '15 m / 2 fix', distM: 15.0, fixes: 2 },
    { label: '25 m / 3 fix', distM: 25.0, fixes: 3 },
  ] as const;

  // S3 ramp speed = 68 km/h = 18.89 m/s, angle = 12 deg -> v * sin(12 deg) = 3.927 m/s
  const vSinThetaS3 = (68.0 / 3.6) * Math.sin((12.0 * Math.PI) / 180.0);

  const hysteresisSweep: HysteresisSweepRow[] = sweepConfigs.map((cfg) => {
    const mk = () =>
      new NaiveBaseline({
        corridorDebounceDistM: cfg.distM,
        corridorDebounceFixes: cfg.fixes,
      });
    const s3Res = BENCH_DEV_SEEDS.map((s) => evaluateEngineOnSynthetic('narrow_exit_turn', s, mk()));
    const s4Res = BENCH_DEV_SEEDS.map((s) =>
      evaluateEngineOnSynthetic('parallel_service_multipath', s, mk())
    );
    const flpRes = evaluateEngineOnField(flpLog, mk(), `Naive (${cfg.label})`, 'FLP');
    return {
      configLabel: cfg.label,
      distM: cfg.distM,
      fixes: cfg.fixes,
      theoryDelayS3Sec: cfg.distM / vSinThetaS3,
      s3SignedCommitMs: avg(s3Res.map((r) => Math.min(9999, r.signedRampCommitMs))),
      s4FalseSnaps: s4Res.reduce((a, r) => a + r.serviceRoadFalseSnaps, 0),
      haramainCommitSec: flpRes.rampCommitSec,
      haramainAfterForkSec: flpRes.signedRampCommitAfterForkSec,
      haramainLeadVsPoseZeroSec:
        flpRes.rampCommitSec !== null && pzFlpCommitSec !== null
          ? flpRes.rampCommitSec - pzFlpCommitSec
          : null,
      haramainCruiseFalseSnaps: flpRes.cruiseFalseSnaps ?? 0,
    };
  });

  // 2. 4-Stage Additive Module Ablation Table
  const ablationSpecs: readonly { stage: string; factory: () => StepEngine }[] = [
    {
      stage: '1. Age-Compensated CV + NK-HMM',
      factory: () => new AgeCompCVBaseline(),
    },
    {
      stage: '2. + IMU EKF (no buffered replay, no κ_s)',
      factory: () => new PoseZeroEngine({ enableBufferedReplay: false, enableCurvatureHmm: false }),
    },
    {
      stage: '3. + Buffered Replay (no κ_s)',
      factory: () => new PoseZeroEngine({ enableBufferedReplay: true, enableCurvatureHmm: false }),
    },
    {
      stage: '4. + Curvature-Yaw HMM (κ_s) [Full PoseZero]',
      factory: () => new PoseZeroEngine({ enableBufferedReplay: true, enableCurvatureHmm: true }),
    },
  ];

  const ablationTable: AblationRow[] = ablationSpecs.map((spec) => {
    const syn = summarizeSyntheticComparator(spec.stage, spec.factory);
    const flp = evaluateEngineOnField(flpLog, spec.factory(), spec.stage, 'FLP');
    const gps = evaluateEngineOnField(gpsLog, spec.factory(), spec.stage, 'GPS');
    return {
      stage: spec.stage,
      s1P95AlongM: syn.s1P95AlongM,
      s2OverM: syn.s2OverM,
      s2LagM: syn.s2LagM,
      s3SignedCommitMs: syn.s3SignedCommitMs,
      s5TunnelAlongM: syn.s5TunnelAlongM,
      flpP95AlongM: flp.p95AbsAlongM,
      flpAfterForkSec: flp.signedRampCommitAfterForkSec,
      gpsP95AlongM: gps.p95AbsAlongM,
      gpsAfterForkSec: gps.signedRampCommitAfterForkSec,
    };
  });

  // 3. Filter Consistency (NEES & NIS)
  const consistency = computeFilterConsistency(flpLog, gpsLog);

  // 4. Worst-Case Runtime Profiling (206-edge real OSM)
  const runtimeProfile = profileRuntimeOnOsm(flpLog);

  // 5. Blind Self-Calibration comparison vs Android OS UncalAccel/UncalGyro bias estimates
  const blindCalibration = computeBlindCalibration(flpLog, gpsLog);

  return {
    syntheticComparators,
    fieldComparatorsFlp,
    fieldComparatorsGps,
    hysteresisSweep,
    ablationTable,
    consistency,
    runtimeProfile,
    blindCalibration,
    flpLog,
    gpsLog,
  };
}

export type { PoseZeroOptions, RoadGraph };

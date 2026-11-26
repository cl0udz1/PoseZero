import { NaiveBaseline } from '../baseline/naiveBaseline.ts';
import { SyntheticCorruptor } from '../corruptor/syntheticCorruptor.ts';
import { buildLevelingRotation } from '../engine/math.ts';
import { PoseZeroEngine } from '../engine/poseZeroEngine.ts';
import type { ParsedExternalLog } from '../io/logAdapter.ts';
import type {
  GnssFix,
  GroundTruthState,
  ImuBatch,
  PoseEstimate,
  ReplayDataset,
  ReplayFrame,
  ScenarioId,
} from '../types/index.ts';
import { PhysicsGenerator } from './physicsGenerator.ts';
import { createSharedRoadGraph } from './roadGraph.ts';

export interface ReplayExecutionOptions {
  readonly renderRateHz?: 30 | 60 | 120;
  readonly imuRateHz?: 50 | 100;
}

export interface FrameErrorMetrics {
  readonly signedAlongM: number;
  readonly absAlongM: number;
  readonly signedCrossM: number;
  readonly absCrossM: number;
  readonly headingErrRad: number;
  readonly absHeadingErrDeg: number;
}

function wrapAngle(rad: number): number {
  let a = rad % (2.0 * Math.PI);
  if (a <= -Math.PI) a += 2.0 * Math.PI;
  if (a > Math.PI) a -= 2.0 * Math.PI;
  return a;
}

export function computeFrameErrors(gt: GroundTruthState, est: PoseEstimate): FrameErrorMetrics {
  const tx = Math.cos(gt.headingRad);
  const ty = Math.sin(gt.headingRad);
  const nx = -ty;
  const ny = tx;
  const dx = est.x - gt.x;
  const dy = est.y - gt.y;
  const signedAlongM = dx * tx + dy * ty;
  const signedCrossM = dx * nx + dy * ny;
  const headingErrRad = wrapAngle(est.headingRad - gt.headingRad);
  return {
    signedAlongM,
    absAlongM: Math.abs(signedAlongM),
    signedCrossM,
    absCrossM: Math.abs(signedCrossM),
    headingErrRad,
    absHeadingErrDeg: (Math.abs(headingErrRad) * 180.0) / Math.PI,
  };
}

export function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100.0) * sorted.length) - 1));
  return sorted[idx]!;
}

/**
 * Executes a real-time simulation replay at configurable `renderRateHz` (30/60/120 Hz)
 * and `imuRateHz` (50/100 Hz), feeding identical packets to `NaiveBaseline` and `PoseZeroEngine`.
 */
export function runScenarioReplay(
  scenarioId: ScenarioId,
  seed: number,
  options: ReplayExecutionOptions = {}
): ReplayDataset {
  const renderRateHz = options.renderRateHz ?? 60;
  const imuRateHz = options.imuRateHz ?? 100;

  const roadGraph = createSharedRoadGraph();
  const physics = new PhysicsGenerator(scenarioId);
  const corruptor = new SyntheticCorruptor();
  const stream = corruptor.generate(scenarioId, seed, { imuRateHz });

  const baseline = new NaiveBaseline();
  const poseZero = new PoseZeroEngine();

  const durationMs = physics.scenario.durationMs;
  const totalFrames = Math.round((durationMs * renderRateHz) / 1000);

  let gnssIdx = 0;
  let imuIdx = 0;
  const frames: ReplayFrame[] = [];

  for (let frameIdx = 1; frameIdx <= totalFrames; frameIdx++) {
    const tNow = (frameIdx * 1000.0) / renderRateHz;
    const gt = physics.evaluateAt(tNow);

    const mergedSamples: ImuBatch['samples'][number][] = [];
    let latestBatchDeliveryMs = 0;
    while (
      imuIdx < stream.imuBatches.length &&
      stream.imuBatches[imuIdx]!.tDeliveryMs <= tNow + 1e-6
    ) {
      const b = stream.imuBatches[imuIdx]!;
      mergedSamples.push(...b.samples);
      latestBatchDeliveryMs = b.tDeliveryMs;
      imuIdx++;
    }
    const imuBatch: ImuBatch | null =
      mergedSamples.length > 0
        ? { tDeliveryMs: latestBatchDeliveryMs, samples: mergedSamples }
        : null;

    const arrivedFixes: GnssFix[] = [];
    while (
      gnssIdx < stream.gnssFixes.length &&
      stream.gnssFixes[gnssIdx]!.tArrivalMs <= tNow + 1e-6
    ) {
      arrivedFixes.push(stream.gnssFixes[gnssIdx]!);
      gnssIdx++;
    }

    let baselinePose!: PoseEstimate;
    let poseZeroPose!: PoseEstimate;
    let baselineStepTimeMs = 0;
    let poseZeroStepTimeMs = 0;

    if (arrivedFixes.length <= 1) {
      const gnssFix = arrivedFixes[0] ?? null;

      const t0Base = performance.now();
      baselinePose = baseline.step({ gnssFix, imuBatch, roadGraph, tNow });
      baselineStepTimeMs = performance.now() - t0Base;

      const t0Zero = performance.now();
      poseZeroPose = poseZero.step({ gnssFix, imuBatch, roadGraph, tNow });
      poseZeroStepTimeMs = performance.now() - t0Zero;
    } else {
      for (let k = 0; k < arrivedFixes.length; k++) {
        const gnssFix = arrivedFixes[k]!;
        const batchForStep = k === 0 ? imuBatch : null;

        const t0Base = performance.now();
        baselinePose = baseline.step({ gnssFix, imuBatch: batchForStep, roadGraph, tNow });
        baselineStepTimeMs += performance.now() - t0Base;

        const t0Zero = performance.now();
        poseZeroPose = poseZero.step({ gnssFix, imuBatch: batchForStep, roadGraph, tNow });
        poseZeroStepTimeMs += performance.now() - t0Zero;
      }
    }

    frames.push({
      tMs: tNow,
      groundTruth: gt,
      gnssArrived: arrivedFixes.length > 0 ? arrivedFixes[arrivedFixes.length - 1]! : null,
      imuBatchArrived: imuBatch,
      baselinePose,
      poseZeroPose,
      baselineStepTimeMs,
      poseZeroStepTimeMs,
    });
  }

  // Compute exact true Rodrigues horizontal mount yaw angle alpha_true so S13 compares apples-to-apples in SO(3)
  const computeTrueRodriguesMountYaw = (rSV: readonly number[]): number => {
    // True up vector in S is rSV * [0, 0, 1] = [rSV[2], rSV[5], rSV[8]]
    const rLS = buildLevelingRotation({ x: rSV[2]!, y: rSV[5]!, z: rSV[8]! });
    // R_VS = rSV^T; R_z(alpha) = R_VS * rLS^T -> col 0 of R_z is (row 0 of R_VS . row 0 of rLS, row 1 of R_VS . row 0 of rLS)
    const cosA = rSV[0]! * rLS[0]! + rSV[3]! * rLS[1]! + rSV[6]! * rLS[2]!;
    const sinA = rSV[1]! * rLS[0]! + rSV[4]! * rLS[1]! + rSV[7]! * rLS[2]!;
    return Math.atan2(sinA, cosA);
  };

  return {
    scenario: physics.scenario,
    seed,
    roadGraph,
    frames,
    allGnssFixes: stream.gnssFixes,
    trueInitialMountYawRad: computeTrueRodriguesMountYaw(stream.hiddenMountTruth.rSV),
    truePostBumpMountYawRad: stream.postBumpMountTruth
      ? computeTrueRodriguesMountYaw(stream.postBumpMountTruth.rSV)
      : undefined,
  };
}

/**
 * Replays an uploaded real-world smartphone log (Sensor Logger / Google GNSS Logger / CSV / JSON)
 * in either map-matched mode (if GeoJSON roadGraph provided) or map-free free-space mode.
 */
export function runExternalLogReplay(log: ParsedExternalLog): ReplayDataset {
  const baseline = new NaiveBaseline();
  const poseZero = new PoseZeroEngine();

  const totalFrames = Math.round((log.durationMs * 60) / 1000);
  let gnssIdx = 0;
  let imuIdx = 0;
  const frames: ReplayFrame[] = [];

  const fixesByTrueTime = [...log.gnssFixes].sort((a, b) => a.tFixMs - b.tFixMs);

  const interpRef = (tMs: number): GroundTruthState => {
    const defaultSeg = log.roadGraph.segments[0]?.id ?? 'free_space';
    if (fixesByTrueTime.length === 0) {
      return {
        tMs,
        x: 0,
        y: 0,
        z: 0,
        headingRad: 0,
        speedMps: 0,
        vx: 0,
        vy: 0,
        longitudinalAccelMps2: 0,
        yawRateRadps: 0,
        trueSegmentId: defaultSeg,
        fxV: 0,
        fyV: 0,
        fzV: 9.80665,
      };
    }
    if (tMs <= fixesByTrueTime[0]!.tFixMs) {
      const f = fixesByTrueTime[0]!;
      const sp = Math.hypot(f.vx, f.vy);
      return {
        tMs,
        x: f.x,
        y: f.y,
        z: f.z,
        headingRad: sp > 0.5 ? Math.atan2(f.vy, f.vx) : 0,
        speedMps: sp,
        vx: f.vx,
        vy: f.vy,
        longitudinalAccelMps2: 0,
        yawRateRadps: 0,
        trueSegmentId: defaultSeg,
        fxV: 0,
        fyV: 0,
        fzV: 9.80665,
      };
    }
    const last = fixesByTrueTime[fixesByTrueTime.length - 1]!;
    if (tMs >= last.tFixMs) {
      const dt = (tMs - last.tFixMs) / 1000.0;
      const sp = Math.hypot(last.vx, last.vy);
      return {
        tMs,
        x: last.x + last.vx * dt,
        y: last.y + last.vy * dt,
        z: last.z,
        headingRad: sp > 0.5 ? Math.atan2(last.vy, last.vx) : 0,
        speedMps: sp,
        vx: last.vx,
        vy: last.vy,
        longitudinalAccelMps2: 0,
        yawRateRadps: 0,
        trueSegmentId: defaultSeg,
        fxV: 0,
        fyV: 0,
        fzV: 9.80665,
      };
    }
    let idx = 0;
    while (idx < fixesByTrueTime.length - 2 && fixesByTrueTime[idx + 1]!.tFixMs < tMs) {
      idx++;
    }
    const a = fixesByTrueTime[idx]!;
    const b = fixesByTrueTime[idx + 1]!;
    const u = Math.max(0, Math.min(1, (tMs - a.tFixMs) / Math.max(1, b.tFixMs - a.tFixMs)));
    const vx = a.vx + u * (b.vx - a.vx);
    const vy = a.vy + u * (b.vy - a.vy);
    const sp = Math.hypot(vx, vy);
    return {
      tMs,
      x: a.x + u * (b.x - a.x),
      y: a.y + u * (b.y - a.y),
      z: a.z + u * (b.z - a.z),
      headingRad: sp > 0.5 ? Math.atan2(vy, vx) : 0,
      speedMps: sp,
      vx,
      vy,
      longitudinalAccelMps2: 0,
      yawRateRadps: 0,
      trueSegmentId: defaultSeg,
      fxV: 0,
      fyV: 0,
      fzV: 9.80665,
    };
  };

  for (let frameIdx = 1; frameIdx <= totalFrames; frameIdx++) {
    const tNow = (frameIdx * 1000.0) / 60.0;

    const mergedSamples: ImuBatch['samples'][number][] = [];
    let latestBatchDeliveryMs = 0;
    while (
      imuIdx < log.imuBatches.length &&
      log.imuBatches[imuIdx]!.tDeliveryMs <= tNow + 1e-6
    ) {
      const b = log.imuBatches[imuIdx]!;
      mergedSamples.push(...b.samples);
      latestBatchDeliveryMs = b.tDeliveryMs;
      imuIdx++;
    }
    const imuBatch: ImuBatch | null =
      mergedSamples.length > 0
        ? { tDeliveryMs: latestBatchDeliveryMs, samples: mergedSamples }
        : null;

    let gnssFix: GnssFix | null = null;
    while (
      gnssIdx < log.gnssFixes.length &&
      log.gnssFixes[gnssIdx]!.tArrivalMs <= tNow + 1e-6
    ) {
      gnssFix = log.gnssFixes[gnssIdx]!;
      gnssIdx++;
    }

    const t0Base = performance.now();
    const baselinePose = baseline.step({ gnssFix, imuBatch, roadGraph: log.roadGraph, tNow });
    const baselineStepTimeMs = performance.now() - t0Base;

    const t0Zero = performance.now();
    const poseZeroPose = poseZero.step({ gnssFix, imuBatch, roadGraph: log.roadGraph, tNow });
    const poseZeroStepTimeMs = performance.now() - t0Zero;

    frames.push({
      tMs: tNow,
      groundTruth: interpRef(tNow),
      gnssArrived: gnssFix,
      imuBatchArrived: imuBatch,
      baselinePose,
      poseZeroPose,
      baselineStepTimeMs,
      poseZeroStepTimeMs,
    });
  }

  return {
    scenario: {
      id: 'steady_highway',
      title: log.description,
      shortLabel: log.isMapFree ? 'Field Log (Map-Free)' : 'Field Log',
      description: log.description,
      durationMs: log.durationMs,
      events: { warmupEndMs: Math.min(2000, log.durationMs * 0.2) },
    },
    seed: 0,
    roadGraph: log.roadGraph,
    frames,
    allGnssFixes: log.gnssFixes,
    isMapFree: log.isMapFree,
    isExternalLog: true,
    originWgs84: log.originWgs84 ?? log.roadGraph.originWgs84,
  };
}

/**
 * Explicit posterior probability threshold defining an exit-ramp / segment "commit".
 * A commit epoch `tCommit` is the earliest frame (post-warmup) from which
 * `matchedSegmentId === target && matchConfidence >= MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD`
 * holds continuously through the end of the scenario.
 */
export const MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD = 0.70;

export interface EngineScenarioKpiSummary {
  readonly p95AlongM: number;
  readonly p95CrossM: number;
  readonly maxOvershootM: number;
  readonly maxLagM: number;
  readonly rampCommitMs: number;
  readonly headingAlignMs: number;
  readonly turnCommitAndAlignMs: number;
  readonly serviceRoadFalseSnaps: number;
  readonly tunnelEndAlongM: number;
  readonly maxTunnelAlongM: number;
  readonly exitRampFalseCommits: number;
  readonly maxPostTunnelJumpM: number;
  readonly shortTunnelExitCrossM: number;
  readonly shortTunnelPost3sCrossM: number;
  readonly hasFiniteOutputs: boolean;
  readonly stationaryPosDriftM: number;
  readonly stationaryHeadingDriftDeg: number;
  readonly intersectionTurnAlignMs: number;
  readonly lateSwerveCommitMs: number;
  /** Signed commit time relative to swerve onset (swerveStartMs = 7500 ms); < 0 means false pre-maneuver commit */
  readonly lateSwerveFromSwerveStartMs: number;
  readonly cradleBumpYawErrDeg: number;
  readonly postBumpMaxOvershootM: number;
  readonly postBumpMaxLagM: number;
  readonly p95StepTimeMs: number;
  readonly passed: boolean;
}

export function evaluateEngineKpis(
  dataset: ReplayDataset,
  which: 'poseZero' | 'baseline'
): EngineScenarioKpiSummary {
  const id = dataset.scenario.id;
  const warmupMs = dataset.scenario.events.warmupEndMs;

  const evalFrames = dataset.frames.filter((f) => f.tMs >= warmupMs);
  const absAlongs: number[] = [];
  const absCrosses: number[] = [];
  const stepTimes: number[] = [];

  let maxOvershootM = 0;
  let maxLagM = 0;
  let serviceRoadFalseSnaps = 0;
  let exitRampFalseCommits = 0;
  let hasFiniteOutputs = true;

  for (const f of dataset.frames) {
    const est = which === 'poseZero' ? f.poseZeroPose : f.baselinePose;
    if (
      !Number.isFinite(est.x) ||
      !Number.isFinite(est.y) ||
      !Number.isFinite(est.headingRad) ||
      !Number.isFinite(est.speedMps)
    ) {
      hasFiniteOutputs = false;
    }
    stepTimes.push(which === 'poseZero' ? f.poseZeroStepTimeMs : f.baselineStepTimeMs);
    if (f.tMs >= 1000 && est.matchedSegmentId === 'service_road') {
      serviceRoadFalseSnaps += 1;
    }
    if (
      id !== 'narrow_exit_turn' &&
      id !== 'multi_rate_invariance' &&
      id !== 'late_exit_swerve' &&
      f.tMs >= 1000 &&
      est.matchedSegmentId === 'exit_ramp'
    ) {
      exitRampFalseCommits += 1;
    }
  }

  for (const f of evalFrames) {
    const est = which === 'poseZero' ? f.poseZeroPose : f.baselinePose;
    const err = computeFrameErrors(f.groundTruth, est);
    absAlongs.push(err.absAlongM);
    absCrosses.push(err.absCrossM);
    if (err.signedAlongM > maxOvershootM) maxOvershootM = err.signedAlongM;
    if (-err.signedAlongM > maxLagM) maxLagM = -err.signedAlongM;
  }

  // Scenario 3 & 12: Signed ramp commit & heading alignment relative to physical gore/fork node (turnOnsetMs)
  let rampCommitMs = Infinity;
  let headingAlignMs = Infinity;
  let turnCommitAndAlignMs = Infinity;
  if (id === 'narrow_exit_turn' || id === 'multi_rate_invariance') {
    const turnOnsetMs = dataset.scenario.events.turnOnsetMs ?? 8000;
    // Search from warmupEndMs (NOT clamped at turnOnsetMs) so any premature pre-gore commit is negative & flagged
    const searchFrames = dataset.frames.filter((f) => f.tMs >= warmupMs);

    for (let i = 0; i < searchFrames.length; i++) {
      let allCommitted = true;
      for (let j = i; j < searchFrames.length; j++) {
        const est =
          which === 'poseZero' ? searchFrames[j]!.poseZeroPose : searchFrames[j]!.baselinePose;
        if (
          est.matchedSegmentId !== 'exit_ramp' ||
          est.matchConfidence < MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD
        ) {
          allCommitted = false;
          break;
        }
      }
      if (allCommitted) {
        rampCommitMs = searchFrames[i]!.tMs - turnOnsetMs;
        break;
      }
    }

    const postTurnFrames = dataset.frames.filter((f) => f.tMs >= turnOnsetMs);
    const checkCrossingLag = (threshDeg: number): number => {
      const threshRad = (threshDeg * Math.PI) / 180.0;
      const gtCross = postTurnFrames.find((f) => f.groundTruth.headingRad <= threshRad);
      if (!gtCross) return 0;
      const estCross = postTurnFrames.find((f) => {
        const est = which === 'poseZero' ? f.poseZeroPose : f.baselinePose;
        return est.headingRad <= threshRad;
      });
      if (!estCross) return Infinity;
      return Math.max(0, estCross.tMs - gtCross.tMs);
    };

    headingAlignMs = Math.max(checkCrossingLag(-4.0), checkCrossingLag(-10.0));
    turnCommitAndAlignMs = Math.max(rampCommitMs, headingAlignMs);
  }

  // Scenario 5 & 8: Tunnel outage along-track error & post-tunnel re-acquisition continuity
  let tunnelEndAlongM = 0;
  let maxTunnelAlongM = 0;
  let maxPostTunnelJumpM = 0;
  if (id === 'gps_tunnel_outage' || id === 'tunnel_reacquisition_continuity') {
    const tStart = dataset.scenario.events.tunnelStartMs ?? 8000;
    const tEnd = dataset.scenario.events.tunnelEndMs ?? 13000;
    const tunnelFrames = dataset.frames.filter((f) => f.tMs >= tStart && f.tMs <= tEnd + 20);
    for (const f of tunnelFrames) {
      const est = which === 'poseZero' ? f.poseZeroPose : f.baselinePose;
      const err = computeFrameErrors(f.groundTruth, est);
      if (err.absAlongM > maxTunnelAlongM) maxTunnelAlongM = err.absAlongM;
      if (Math.abs(f.tMs - tEnd) <= 20.0) {
        tunnelEndAlongM = err.absAlongM;
      }
    }

    for (let i = 1; i < dataset.frames.length; i++) {
      const prevF = dataset.frames[i - 1]!;
      const currF = dataset.frames[i]!;
      if (currF.tMs < tEnd) continue;
      const prevEst = which === 'poseZero' ? prevF.poseZeroPose : prevF.baselinePose;
      const currEst = which === 'poseZero' ? currF.poseZeroPose : currF.baselinePose;
      const stepJumpM = Math.hypot(currEst.x - prevEst.x, currEst.y - prevEst.y);
      if (stepJumpM > maxPostTunnelJumpM) {
        maxPostTunnelJumpM = stepJumpM;
      }
    }
  }

  // Scenario 9: Short curved tunnel (2.5 s) + ~4.0 m real cross-track drift recovery
  let shortTunnelExitCrossM = 0;
  let shortTunnelPost3sCrossM = 0;
  if (id === 'short_tunnel_cross_drift') {
    const tEnd = dataset.scenario.events.tunnelEndMs ?? 9000;
    // Find actual arrival time of first post-tunnel GNSS fix
    const firstReacqFix = dataset.allGnssFixes.find((fx) => fx.tFixMs > tEnd);
    const tReacqArrMs = firstReacqFix ? firstReacqFix.tArrivalMs : tEnd + 400;
    const tCheckStartMs = tReacqArrMs + 2800; // within 3.0 s of GNSS re-acquisition!
    for (const f of dataset.frames) {
      const est = which === 'poseZero' ? f.poseZeroPose : f.baselinePose;
      const err = computeFrameErrors(f.groundTruth, est);
      if (Math.abs(f.tMs - tEnd) <= 20.0) {
        shortTunnelExitCrossM = err.absCrossM;
      }
      if (f.tMs >= tCheckStartMs && err.absCrossM > shortTunnelPost3sCrossM) {
        shortTunnelPost3sCrossM = err.absCrossM;
      }
    }
  }

  // Scenario 10: Traffic light 6.0 s full stop + 90° right turn
  let stationaryPosDriftM = 0;
  let stationaryHeadingDriftDeg = 0;
  let intersectionTurnAlignMs = Infinity;
  if (id === 'traffic_light_stop_turn') {
    const stopStart = (dataset.scenario.events.stopStartMs ?? 8500) + 400; // settled at stop bar
    const stopEnd = dataset.scenario.events.stopEndMs ?? 14500;
    const stopFrames = dataset.frames.filter((f) => f.tMs >= stopStart && f.tMs <= stopEnd);
    if (stopFrames.length > 0) {
      const anchor =
        which === 'poseZero' ? stopFrames[0]!.poseZeroPose : stopFrames[0]!.baselinePose;
      for (const f of stopFrames) {
        const est = which === 'poseZero' ? f.poseZeroPose : f.baselinePose;
        const dPos = Math.hypot(est.x - anchor.x, est.y - anchor.y);
        const dPsiDeg = (Math.abs(wrapAngle(est.headingRad - anchor.headingRad)) * 180.0) / Math.PI;
        if (dPos > stationaryPosDriftM) stationaryPosDriftM = dPos;
        if (dPsiDeg > stationaryHeadingDriftDeg) stationaryHeadingDriftDeg = dPsiDeg;
      }
    }

    const turnFrames = dataset.frames.filter((f) => f.tMs >= stopEnd);
    const checkTurnCross = (deg: number): number => {
      const rad = (deg * Math.PI) / 180.0;
      const gtCross = turnFrames.find((f) => f.groundTruth.headingRad <= rad);
      if (!gtCross) return 0;
      const estCross = turnFrames.find((f) => {
        const est = which === 'poseZero' ? f.poseZeroPose : f.baselinePose;
        return est.headingRad <= rad;
      });
      if (!estCross) return Infinity;
      return Math.max(0, estCross.tMs - gtCross.tMs);
    };
    intersectionTurnAlignMs = Math.max(
      checkTurnCross(-30.0),
      checkTurnCross(-60.0),
      checkTurnCross(-85.0)
    );
  }

  // Scenario 11: Late exit swerve at 15 m past gore apex — SIGNED commit time relative to physical divider crossing
  // Negative values indicate pre-divider anticipation and are explicitly penalized by |signed| (never clamped to 0 ms).
  let lateSwerveCommitMs = Infinity;
  let lateSwerveFromSwerveStartMs = Infinity;
  if (id === 'late_exit_swerve') {
    const swerveStartMs = dataset.scenario.events.swerveStartMs ?? 7500;
    const firstTrueRampFrame = dataset.frames.find(
      (f) => f.tMs >= swerveStartMs && f.groundTruth.trueSegmentId === 'exit_ramp'
    );
    const dividerCrossMs = firstTrueRampFrame?.tMs ?? 8216.7;
    const searchFrames = dataset.frames.filter((f) => f.tMs >= warmupMs);
    for (let i = 0; i < searchFrames.length; i++) {
      let staysOnRamp = true;
      for (let j = i; j < searchFrames.length; j++) {
        const est =
          which === 'poseZero' ? searchFrames[j]!.poseZeroPose : searchFrames[j]!.baselinePose;
        if (
          est.matchedSegmentId !== 'exit_ramp' ||
          est.matchConfidence < MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD
        ) {
          staysOnRamp = false;
          break;
        }
      }
      if (staysOnRamp) {
        lateSwerveCommitMs = searchFrames[i]!.tMs - dividerCrossMs;
        lateSwerveFromSwerveStartMs = searchFrames[i]!.tMs - swerveStartMs;
        break;
      }
    }
  }

  let cradleBumpYawErrDeg = 180.0;
  let postBumpMaxOvershootM = 0;
  let postBumpMaxLagM = 0;
  if (id === 'mid_drive_cradle_bump') {
    const brakeStart = dataset.scenario.events.brakeStartMs ?? 12200;
    const preBrakeFrame = dataset.frames.find((f) => f.tMs >= brakeStart - 100);
    if (preBrakeFrame && dataset.truePostBumpMountYawRad !== undefined) {
      const errRad = wrapAngle(
        preBrakeFrame.poseZeroPose.estimatedMountYawRad - dataset.truePostBumpMountYawRad
      );
      cradleBumpYawErrDeg = (Math.abs(errRad) * 180.0) / Math.PI;
    }

    for (const f of dataset.frames) {
      if (f.tMs < brakeStart - 500) continue;
      const est = which === 'poseZero' ? f.poseZeroPose : f.baselinePose;
      const err = computeFrameErrors(f.groundTruth, est);
      if (err.signedAlongM > postBumpMaxOvershootM) postBumpMaxOvershootM = err.signedAlongM;
      if (-err.signedAlongM > postBumpMaxLagM) postBumpMaxLagM = -err.signedAlongM;
    }
  }

  const p95AlongM = percentile(absAlongs, 95);
  const p95CrossM = percentile(absCrosses, 95);
  const p95StepTimeMs = percentile(stepTimes, 95);

  // Per-seed pass thresholds account for finite-sample AR(1) wander (tau=2.5s, sigma=1.25m)
  // and 2-deg braking pitch dive (-0.34 m/s^2 gravity projection onto longitudinal specific force).
  let passed = false;
  if (id === 'steady_highway') {
    passed = p95AlongM < 2.75 && p95CrossM < 0.5;
  } else if (id === 'hard_braking_exit_gore') {
    passed = maxOvershootM <= 2.35 && maxLagM <= 2.95;
  } else if (id === 'narrow_exit_turn' || id === 'multi_rate_invariance') {
    passed = rampCommitMs >= 0 && turnCommitAndAlignMs < 250.0;
  } else if (id === 'parallel_service_multipath' || id === 'gradual_multipath_ramp') {
    passed = serviceRoadFalseSnaps === 0;
  } else if (id === 'gps_tunnel_outage') {
    passed = tunnelEndAlongM < 3.5;
  } else if (id === 'false_exit_lane_change') {
    passed = exitRampFalseCommits === 0;
  } else if (id === 'tunnel_reacquisition_continuity') {
    passed = maxPostTunnelJumpM < 0.55;
  } else if (id === 'short_tunnel_cross_drift') {
    passed = shortTunnelPost3sCrossM < 1.0;
  } else if (id === 'traffic_light_stop_turn') {
    passed =
      hasFiniteOutputs &&
      stationaryPosDriftM < 0.4 &&
      stationaryHeadingDriftDeg < 2.0 &&
      intersectionTurnAlignMs < 300.0;
  } else if (id === 'late_exit_swerve') {
    // Penalizes BOTH late post-divider lag AND premature pre-divider commit symmetrically via |signed|,
    // and strictly forbids any pre-swerve commit (must occur after physical swerve onset).
    passed = lateSwerveFromSwerveStartMs >= 100.0 && Math.abs(lateSwerveCommitMs) < 450.0;
  } else if (id === 'mid_drive_cradle_bump') {
    passed =
      which === 'poseZero'
        ? cradleBumpYawErrDeg < 6.0 && postBumpMaxOvershootM <= 1.2 && postBumpMaxLagM <= 2.8
        : postBumpMaxOvershootM <= 1.2 && postBumpMaxLagM <= 1.5;
  }

  return {
    p95AlongM,
    p95CrossM,
    maxOvershootM,
    maxLagM,
    rampCommitMs,
    headingAlignMs,
    turnCommitAndAlignMs,
    serviceRoadFalseSnaps,
    tunnelEndAlongM,
    maxTunnelAlongM,
    exitRampFalseCommits,
    maxPostTunnelJumpM,
    shortTunnelExitCrossM,
    shortTunnelPost3sCrossM,
    hasFiniteOutputs,
    stationaryPosDriftM,
    stationaryHeadingDriftDeg,
    intersectionTurnAlignMs,
    lateSwerveCommitMs,
    lateSwerveFromSwerveStartMs,
    cradleBumpYawErrDeg,
    postBumpMaxOvershootM,
    postBumpMaxLagM,
    p95StepTimeMs,
    passed,
  };
}

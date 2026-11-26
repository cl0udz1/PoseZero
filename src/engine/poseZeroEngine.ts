import type { GnssFix, PoseEngineInput, PoseEstimate } from '../types/index.ts';
import {
  cloneEkfState,
  createEkfWorkspace,
  createInitialCovariance,
  createInitialRaimState,
  type CrossTrackRaimState,
  type EkfScratchWorkspace,
  type EkfState,
  extrapolateStateReadout,
  type GnssUpdateStats,
} from './ekf.ts';
import { FrameAligner } from './frameAligner.ts';
import { YawMapMatcher } from './mapMatcher.ts';
import { clamp, wrapAngle } from './math.ts';
import { OosmRingBuffer } from './ringBuffer.ts';

export interface PoseZeroOptions {
  /** Enable delayed-measurement buffered replay to `tFixMs` (default `true`; `false` for ablation) */
  readonly enableBufferedReplay?: boolean;
  /** Enable curvature-yaw-rate term `(omega_z - v * kappa_s)` in HMM (default `true`; `false` for ablation) */
  readonly enableCurvatureHmm?: boolean;
}

/**
 * PoseZeroEngine (Blue Puck):
 * Delay-Compensated Planar GNSS+IMU Navigation & Map-Matching Engine.
 *
 * Architectural Isolation Guarantee:
 * - Zero imports from `world/`, `corruptor/`, or `baseline/`.
 * - Consumes strictly `{ gnssFix, imuBatch, roadGraph, tNow }`.
 * - Single global tuning configuration across all scenarios, sample rates, and seeds.
 * - Instance-scoped EKF scratch buffers (reentrant across concurrent engine instances).
 */
export class PoseZeroEngine {
  private readonly ekfWorkspace: EkfScratchWorkspace = createEkfWorkspace();
  private readonly aligner = new FrameAligner();
  private readonly ringBuffer: OosmRingBuffer;
  private readonly mapMatcher: YawMapMatcher;
  private readonly enableBufferedReplay: boolean;

  private initializedFromGnss = false;
  private acceptedFixCount = 0;
  private lastAcceptedFixTMs: number | null = null;
  private lastTNowMs: number | null = null;

  private seedState: EkfState = { px: 0, py: 0, v: 0, psi: 0, ba: 0, bw: 0 };
  private seedCov: Float64Array = createInitialCovariance();
  private raimState: CrossTrackRaimState = createInitialRaimState();

  private readonly residualTauMs = 220.0;
  private readonly maxResidualGlideSpeedMps = 4.0;
  private residualX = 0;
  private residualY = 0;
  private residualHeading = 0;

  private smoothAidX = 0;
  private smoothAidY = 0;

  private retrodictionCount = 0;
  private gatedOutlierCount = 0;
  private gatedAlongCount = 0;
  private consecutiveGatedAlong = 0;
  private maxConsecutiveGatedAlong = 0;
  private gatedCrossCount = 0;
  private gatedSpeedCount = 0;
  private gatedCourseCount = 0;
  private rampFaultCount = 0;
  private maxAbsCusum = 0;
  private lastGnssUpdateStats: GnssUpdateStats | null = null;
  private lastStepDidReplay = false;
  private lastStepDidRepropagate = false;

  constructor(options: PoseZeroOptions = {}) {
    this.enableBufferedReplay = options.enableBufferedReplay ?? true;
    this.ringBuffer = new OosmRingBuffer(4500, this.ekfWorkspace);
    this.mapMatcher = new YawMapMatcher({
      enableCurvatureTerm: options.enableCurvatureHmm ?? true,
    });
  }

  reset(): void {
    this.aligner.reset();
    this.ringBuffer.reset();
    this.mapMatcher.reset();
    this.initializedFromGnss = false;
    this.acceptedFixCount = 0;
    this.lastAcceptedFixTMs = null;
    this.lastTNowMs = null;
    this.seedState = { px: 0, py: 0, v: 0, psi: 0, ba: 0, bw: 0 };
    this.seedCov = createInitialCovariance();
    this.raimState = createInitialRaimState();
    this.residualX = 0;
    this.residualY = 0;
    this.residualHeading = 0;
    this.smoothAidX = 0;
    this.smoothAidY = 0;
    this.retrodictionCount = 0;
    this.gatedOutlierCount = 0;
    this.gatedAlongCount = 0;
    this.consecutiveGatedAlong = 0;
    this.maxConsecutiveGatedAlong = 0;
    this.gatedCrossCount = 0;
    this.gatedSpeedCount = 0;
    this.gatedCourseCount = 0;
    this.rampFaultCount = 0;
    this.maxAbsCusum = 0;
    this.lastGnssUpdateStats = null;
    this.lastStepDidReplay = false;
    this.lastStepDidRepropagate = false;
  }

  getEstimatedMountYawRad(): number {
    return this.aligner.getMountYawRad();
  }

  /** Pre-update GNSS NIS & gating stats from the most recent `step()` (null if no GNSS update ran) */
  getLastGnssUpdateStats(): GnssUpdateStats | null {
    return this.lastGnssUpdateStats;
  }

  /** Flags indicating whether the most recent `step()` executed buffered replay or full repropagation */
  getLastStepEventFlags(): { readonly didReplay: boolean; readonly didRepropagate: boolean } {
    return {
      didReplay: this.lastStepDidReplay,
      didRepropagate: this.lastStepDidRepropagate,
    };
  }

  /** Read-only copy of latest EKF state, exact timestamp, and 6x6 covariance matrix for NEES auditing */
  getEkfStateAndCovariance(): {
    readonly tMs: number;
    readonly state: EkfState;
    readonly cov: Float64Array;
    readonly headingLocked: boolean;
    readonly initialized: boolean;
  } {
    const latest = this.ringBuffer.latest();
    return {
      tMs: latest ? latest.tMs : (this.lastAcceptedFixTMs ?? 0),
      state: cloneEkfState(latest ? latest.stateAfter : this.seedState),
      cov: new Float64Array(latest ? latest.covAfter : this.seedCov),
      headingLocked: this.raimState.headingLocked,
      initialized: this.initializedFromGnss,
    };
  }

  /** Read-only internal filter telemetry for engineering & field diagnostics */
  getDiagnosticSnapshot() {
    const latest = this.ringBuffer.latest();
    const s = latest ? latest.stateAfter : this.seedState;
    const up = this.aligner.getUpInSensor();
    const tiltRad = Math.acos( clamp(up.z, -1, 1) );
    return {
      ekfState: { ...s },
      upInSensor: { ...up },
      tiltDeg: (tiltRad * 180.0) / Math.PI,
      rLS: this.aligner.getLevelingRotation(),
      frozenGyroSeedS: { ...this.aligner.getFrozenGyroSeed() },
      mountYawRad: this.aligner.getMountYawRad(),
      yawConfidence: this.aligner.getYawConfidence(),
      ringBufferSize: this.ringBuffer.size(),
      cusum: this.raimState.cusum,
      maxAbsCusum: this.maxAbsCusum,
      gatedBreakdown: {
        along: this.gatedAlongCount,
        maxConsecutiveAlong: this.maxConsecutiveGatedAlong,
        cross: this.gatedCrossCount,
        speed: this.gatedSpeedCount,
        course: this.gatedCourseCount,
        rampFaults: this.rampFaultCount,
      },
    };
  }

  step(input: PoseEngineInput): PoseEstimate {
    const { gnssFix, imuBatch, roadGraph, tNow } = input;
    this.lastGnssUpdateStats = null;
    this.lastStepDidReplay = false;
    this.lastStepDidRepropagate = false;
    const dtStepMs = this.lastTNowMs !== null ? Math.max(0, tNow - this.lastTNowMs) : 16.67;
    const dtStepSec = dtStepMs / 1000.0;
    this.lastTNowMs = tNow;

    if (dtStepMs > 0) {
      const decay = Math.exp(-dtStepMs / this.residualTauMs);
      const rawStepX = this.residualX * (decay - 1.0);
      const rawStepY = this.residualY * (decay - 1.0);
      const stepMag = Math.hypot(rawStepX, rawStepY);
      const maxStepM = this.maxResidualGlideSpeedMps * dtStepSec;
      if (stepMag > maxStepM && stepMag > 1e-9) {
        const scale = maxStepM / stepMag;
        this.residualX += rawStepX * scale;
        this.residualY += rawStepY * scale;
      } else {
        this.residualX *= decay;
        this.residualY *= decay;
      }
      this.residualHeading *= decay;
    }

    // 1. Ingest batched IMU samples (supports arbitrary 50 Hz / 100 Hz / jittered timestamps)
    if (imuBatch && imuBatch.samples.length > 0) {
      this.aligner.ingestInitialBatchIfNeeded(imuBatch.samples);
      for (const sample of imuBatch.samples) {
        if (sample.tMs <= tNow + 2.0) {
          this.ringBuffer.appendImuSample(
            sample,
            this.aligner,
            this.seedState,
            this.seedCov,
            this.raimState.lastGnssSpeedMps
          );
        }
      }
    }

    // 2. Process delayed GNSS fix via OOSM Ring Buffer Retrodiction
    if (gnssFix !== null) {
      if (!this.initializedFromGnss) {
        this.coldStartInitialize(gnssFix);
      } else {
        const preReadout = this.computeCurrentEkfReadout(tNow);
        const wasHeadingLocked = this.raimState.headingLocked;

        const repropFromMs = this.aligner.updateFromGnssAndImuWindow(gnssFix, (t0, t1) =>
          this.ringBuffer.getSamplesInWindow(t0, t1)
        );
        if (this.enableBufferedReplay && repropFromMs !== null) {
          this.ringBuffer.repropagateFrom(
            repropFromMs,
            this.aligner,
            this.raimState.lastGnssSpeedMps
          );
          this.lastStepDidRepropagate = true;
        }

        const timeSinceFixSec =
          this.lastAcceptedFixTMs !== null
            ? Math.max(0, (gnssFix.tFixMs - this.lastAcceptedFixTMs) / 1000.0)
            : 0.2;

        const stats = this.enableBufferedReplay
          ? this.ringBuffer.retrodictAndUpdate(
              gnssFix,
              this.aligner,
              timeSinceFixSec,
              this.raimState
            )
          : this.ringBuffer.updateAtLatestWithoutReplay(
              gnssFix,
              timeSinceFixSec,
              this.raimState
            );

        if (stats !== null) {
          this.lastGnssUpdateStats = stats;
          this.lastStepDidReplay = this.enableBufferedReplay;
          this.retrodictionCount += 1;
          this.gatedOutlierCount += stats.gatedComponents;
          if (!stats.alongAccepted) {
            this.gatedAlongCount += 1;
            this.consecutiveGatedAlong += 1;
            if (this.consecutiveGatedAlong > this.maxConsecutiveGatedAlong) {
              this.maxConsecutiveGatedAlong = this.consecutiveGatedAlong;
            }
          } else {
            this.consecutiveGatedAlong = 0;
          }
          if (!stats.crossTrackAccepted) this.gatedCrossCount += 1;
          if (!stats.speedAccepted) this.gatedSpeedCount += 1;
          if (!stats.courseAccepted) this.gatedCourseCount += 1;
          if (stats.rampFaultDetected) this.rampFaultCount += 1;
          if (Math.abs(this.raimState.cusum) > this.maxAbsCusum) {
            this.maxAbsCusum = Math.abs(this.raimState.cusum);
          }
          if (stats.gatedComponents < 4) {
            this.lastAcceptedFixTMs = Math.max(
              this.lastAcceptedFixTMs ?? gnssFix.tFixMs,
              gnssFix.tFixMs
            );
            this.acceptedFixCount += 1;
          }

          const postReadout = this.computeCurrentEkfReadout(tNow);
          if (this.acceptedFixCount > 1) {
            const jumpX = postReadout.state.px - preReadout.state.px;
            const jumpY = postReadout.state.py - preReadout.state.py;
            const nextResX = this.residualX - jumpX;
            const nextResY = this.residualY - jumpY;
            const resNorm = Math.hypot(nextResX, nextResY);
            const maxResNorm = 20.0;
            if (resNorm > maxResNorm && resNorm > 1e-9) {
              const sNorm = maxResNorm / resNorm;
              this.residualX = nextResX * sNorm;
              this.residualY = nextResY * sNorm;
            } else {
              this.residualX = nextResX;
              this.residualY = nextResY;
            }
            if (wasHeadingLocked) {
              const jumpPsi = wrapAngle(postReadout.state.psi - preReadout.state.psi);
              this.residualHeading = clamp(this.residualHeading - jumpPsi, -0.35, 0.35);
            }
          }
        }
      }
    }

    if (!this.initializedFromGnss) {
      let defaultSeg = 'free_space';
      if (roadGraph.segments.length > 0) {
        let bestD = Infinity;
        for (const seg of roadGraph.segments) {
          const p0 = seg.polyline[0];
          if (p0) {
            const d = p0.x * p0.x + p0.y * p0.y;
            if (d < bestD) {
              bestD = d;
              defaultSeg = seg.id;
            }
          }
        }
      }
      return {
        tMs: tNow,
        x: 0,
        y: 0,
        headingRad: 0,
        speedMps: 0,
        vx: 0,
        vy: 0,
        yawRateRadps: 0,
        longitudinalAccelMps2: 0,
        matchedSegmentId: defaultSeg,
        matchConfidence: 0,
        estimatedLatencyMs: 0,
        alignmentConfidence: this.aligner.getAlignmentConfidence(),
        estimatedMountYawRad: this.aligner.getMountYawRad(),
        retrodictionCount: this.retrodictionCount,
        gatedOutlierCount: this.gatedOutlierCount,
      };
    }

    const readout = this.computeCurrentEkfReadout(tNow);
    const dispX = readout.state.px + this.residualX;
    const dispY = readout.state.py + this.residualY;
    const dispPsi = wrapAngle(readout.state.psi + this.residualHeading);

    // 4. Continuous-time `dtSec`-invariant Yaw-Aware HMM Map Matching (supports map-free mode!)
    const match = this.mapMatcher.update(
      roadGraph,
      { x: dispX, y: dispY },
      dispPsi,
      readout.state.v,
      readout.yawRateRadps,
      dtStepSec > 0 ? dtStepSec : 1.0 / 60.0
    );

    const matchedSeg = roadGraph.segments.find((s) => s.id === match.segmentId);
    let targetAidM = 0;
    if (matchedSeg && match.corridorConfidence > 0.92 && readout.state.v > 0.5) {
      const headingRelRoad = Math.abs(wrapAngle(dispPsi - match.projection.tangentRad));
      const latM = match.projection.signedLateralM;
      const corridorHalfM = 0.5 * matchedSeg.lanes * matchedSeg.laneWidthM + 1.8;
      if (Math.abs(latM) < corridorHalfM && headingRelRoad < 0.085) {
        const headingTaper = clamp(1.0 - (headingRelRoad - 0.035) / 0.05, 0, 1);
        targetAidM = -0.90 * headingTaper * latM;
      }
    }

    const nx = -Math.sin(match.projection.tangentRad);
    const ny = Math.cos(match.projection.tangentRad);
    const targetAidX = targetAidM * nx;
    const targetAidY = targetAidM * ny;
    const aidAlpha = dtStepMs > 0 ? 1.0 - Math.exp(-dtStepMs / 180.0) : 0.1;
    const dAidX = aidAlpha * (targetAidX - this.smoothAidX);
    const dAidY = aidAlpha * (targetAidY - this.smoothAidY);
    const dAidMag = Math.hypot(dAidX, dAidY);
    const maxAidStepM = 5.5 * Math.max(dtStepSec, 1.0 / 120.0);
    if (dAidMag > maxAidStepM && dAidMag > 1e-9) {
      const sAid = maxAidStepM / dAidMag;
      this.smoothAidX += dAidX * sAid;
      this.smoothAidY += dAidY * sAid;
    } else {
      this.smoothAidX += dAidX;
      this.smoothAidY += dAidY;
    }

    const finalX = dispX + this.smoothAidX;
    const finalY = dispY + this.smoothAidY;

    const vx = readout.state.v * Math.cos(dispPsi);
    const vy = readout.state.v * Math.sin(dispPsi);

    return {
      tMs: tNow,
      x: finalX,
      y: finalY,
      headingRad: dispPsi,
      speedMps: readout.state.v,
      vx,
      vy,
      yawRateRadps: readout.yawRateRadps,
      longitudinalAccelMps2: readout.longitudinalAccelMps2,
      matchedSegmentId: match.segmentId,
      matchConfidence: match.confidence,
      estimatedLatencyMs: readout.subBatchLatencyMs,
      alignmentConfidence: this.aligner.getAlignmentConfidence(),
      estimatedMountYawRad: this.aligner.getMountYawRad(),
      retrodictionCount: this.retrodictionCount,
      gatedOutlierCount: this.gatedOutlierCount,
    };
  }

  private coldStartInitialize(fix: GnssFix): void {
    const speed = Math.hypot(fix.vx, fix.vy);
    const headingLocked = speed >= 1.4;
    const course = speed > 0.5 ? Math.atan2(fix.vy, fix.vx) : 0;

    this.seedState = {
      px: fix.x,
      py: fix.y,
      v: speed < 0.5 ? 0 : speed,
      psi: course,
      ba: 0,
      bw: 0,
    };
    this.seedCov = createInitialCovariance(headingLocked);
    this.raimState.headingLocked = headingLocked;
    this.raimState.lastGnssSpeedMps = speed;
    this.raimState.lastGnssFixTMs = fix.tFixMs;

    const earliest = this.ringBuffer.earliest();
    if (earliest !== null) {
      if (this.enableBufferedReplay) {
        const dtToEarliestSec = (earliest.tMs - fix.tFixMs) / 1000.0;
        earliest.stateAfter = {
          px: fix.x + fix.vx * dtToEarliestSec,
          py: fix.y + fix.vy * dtToEarliestSec,
          v: speed < 0.5 ? 0 : speed,
          psi: course,
          ba: 0,
          bw: 0,
        };
        earliest.covAfter = createInitialCovariance(headingLocked);
        this.ringBuffer.repropagateFrom(earliest.tMs, this.aligner, speed);
      } else {
        const latest = this.ringBuffer.latest()!;
        latest.stateAfter = cloneEkfState(this.seedState);
        latest.covAfter = createInitialCovariance(headingLocked);
      }
    }

    this.initializedFromGnss = true;
    this.acceptedFixCount = 1;
    this.lastAcceptedFixTMs = fix.tFixMs;
    this.retrodictionCount += 1;
  }

  private computeCurrentEkfReadout(tNow: number): {
    state: EkfState;
    yawRateRadps: number;
    longitudinalAccelMps2: number;
    subBatchLatencyMs: number;
  } {
    const latest = this.ringBuffer.latest();
    if (!latest) {
      const dtSec =
        this.lastAcceptedFixTMs !== null
          ? Math.max(0, (tNow - this.lastAcceptedFixTMs) / 1000.0)
          : 0;
      return {
        state: {
          px: this.seedState.px + this.seedState.v * Math.cos(this.seedState.psi) * dtSec,
          py: this.seedState.py + this.seedState.v * Math.sin(this.seedState.psi) * dtSec,
          v: this.seedState.v,
          psi: this.seedState.psi,
          ba: this.seedState.ba,
          bw: this.seedState.bw,
        },
        yawRateRadps: 0,
        longitudinalAccelMps2: 0,
        subBatchLatencyMs: dtSec * 1000.0,
      };
    }

    const uFiltered = this.ringBuffer.getRecentFilteredInput(this.aligner, 75.0);
    const dtSubSec = clamp((tNow - latest.tMs) / 1000.0, 0, 0.25);
    const extrap = extrapolateStateReadout(
      latest.stateAfter,
      uFiltered,
      dtSubSec,
      this.raimState.lastGnssSpeedMps
    );
    const gA = uFiltered.accelAlignGain;

    return {
      state: extrap,
      yawRateRadps: extrap.v === 0 ? 0 : uFiltered.yawRateRadps - latest.stateAfter.bw,
      longitudinalAccelMps2: extrap.v === 0 ? 0 : uFiltered.accelLonMps2 - gA * latest.stateAfter.ba,
      subBatchLatencyMs: 0,
    };
  }
}

import type { GnssFix, ImuSample } from '../types/index.ts';
import {
  cloneEkfState,
  createEkfWorkspace,
  createInitialRaimState,
  type CrossTrackRaimState,
  type EkfScratchWorkspace,
  type EkfState,
  GLOBAL_EKF_CONFIG,
  type GnssUpdateStats,
  propagateEkfInPlace,
  updateEkfWithGnssInPlace,
} from './ekf.ts';
import type { FrameAligner } from './frameAligner.ts';

export interface RingBufferEntry {
  readonly tMs: number;
  readonly imu: ImuSample;
  stateAfter: EkfState;
  covAfter: Float64Array;
}

/**
 * Delayed-Measurement Buffered Replay Ring Buffer (>= 4.5 seconds):
 * Stores historical raw 3D IMU samples + EKF state/covariance snapshots + sorted historical GNSS fixes
 * so delayed fixes (arriving in-order with `fixAgeMs` latency, `tFixMs < tNow`) and alignment
 * refinements can rewind to `tFixMs`, update in the past, and replay buffered IMU ticks to `tNow`.
 */
export class OosmRingBuffer {
  private readonly maxHorizonMs: number;
  private readonly ws: EkfScratchWorkspace;
  private entries: RingBufferEntry[] = [];
  private historicalFixes: GnssFix[] = [];

  constructor(maxHorizonMs = 4500, ws: EkfScratchWorkspace = createEkfWorkspace()) {
    this.maxHorizonMs = maxHorizonMs;
    this.ws = ws;
  }

  reset(): void {
    this.entries = [];
    this.historicalFixes = [];
  }

  size(): number {
    return this.entries.length;
  }

  latest(): RingBufferEntry | null {
    return this.entries.length > 0 ? this.entries[this.entries.length - 1]! : null;
  }

  earliest(): RingBufferEntry | null {
    return this.entries.length > 0 ? this.entries[0]! : null;
  }

  appendImuSample(
    sample: ImuSample,
    aligner: FrameAligner,
    seedState: EkfState,
    seedCov: Float64Array,
    lastGnssSpeedMps = 10.0
  ): void {
    const tail = this.latest();
    if (tail && sample.tMs <= tail.tMs) {
      return;
    }

    const nextState = tail ? cloneEkfState(tail.stateAfter) : cloneEkfState(seedState);
    const nextCov = tail ? new Float64Array(tail.covAfter) : new Float64Array(seedCov);
    const dtSec = tail ? Math.min(0.1, (sample.tMs - tail.tMs) / 1000.0) : 0.01;
    const u = aligner.projectSample(sample);

    propagateEkfInPlace(nextState, nextCov, u, dtSec, lastGnssSpeedMps, GLOBAL_EKF_CONFIG, this.ws);

    this.entries.push({
      tMs: sample.tMs,
      imu: sample,
      stateAfter: nextState,
      covAfter: nextCov,
    });

    const cutoffMs = sample.tMs - this.maxHorizonMs;
    let dropCount = 0;
    while (dropCount < this.entries.length - 2 && this.entries[dropCount]!.tMs < cutoffMs) {
      dropCount++;
    }
    if (dropCount > 0) {
      this.entries.splice(0, dropCount);
    }
    while (this.historicalFixes.length > 0 && this.historicalFixes[0]!.tFixMs < cutoffMs) {
      this.historicalFixes.shift();
    }
  }

  getSamplesInWindow(tStartMs: number, tEndMs: number): ImuSample[] {
    if (this.entries.length === 0) return [];
    let idx = this.findFloorIndex(tStartMs);
    if (idx < 0) idx = 0;
    const out: ImuSample[] = [];
    for (let i = idx; i < this.entries.length; i++) {
      const e = this.entries[i]!;
      if (e.tMs > tEndMs) break;
      if (e.tMs >= tStartMs) {
        out.push(e.imu);
      }
    }
    return out;
  }

  repropagateFrom(fromMs: number, aligner: FrameAligner, lastGnssSpeedMps = 10.0): void {
    if (this.entries.length < 2) return;
    const startIdx = Math.max(1, this.findFloorIndex(fromMs));
    const replayStartMs = this.entries[startIdx - 1]!.tMs;

    const fixesToReplay = this.historicalFixes.filter((f) => f.tFixMs > replayStartMs);
    const priorFixes = this.historicalFixes.filter((f) => f.tFixMs <= replayStartMs);
    let fIdx = 0;
    const tempRaim = createInitialRaimState(
      this.historicalFixes.length === 0 ||
        priorFixes.some((f) => Math.hypot(f.vx, f.vy) >= 1.4)
    );
    tempRaim.acceptedCount = priorFixes.length;
    if (priorFixes.length > 0) {
      tempRaim.lastGnssFixTMs = priorFixes[priorFixes.length - 1]!.tFixMs;
    }
    let curSpeedHint = lastGnssSpeedMps;

    for (let j = startIdx; j < this.entries.length; j++) {
      const prev = this.entries[j - 1]!;
      const cur = this.entries[j]!;
      const u = aligner.projectSample(cur.imu);

      const workState = cloneEkfState(prev.stateAfter);
      const workCov = new Float64Array(prev.covAfter);
      let cursorMs = prev.tMs;

      while (fIdx < fixesToReplay.length && fixesToReplay[fIdx]!.tFixMs <= cur.tMs) {
        const hf = fixesToReplay[fIdx]!;
        const dtSub = Math.max(0, (hf.tFixMs - cursorMs) / 1000.0);
        if (dtSub > 0) {
          propagateEkfInPlace(workState, workCov, u, dtSub, curSpeedHint, GLOBAL_EKF_CONFIG, this.ws);
        }
        const prevFixT = tempRaim.lastGnssFixTMs ?? hf.tFixMs - 200;
        const fixGapSec = Math.max(0, (hf.tFixMs - prevFixT) / 1000.0);
        curSpeedHint = Math.hypot(hf.vx, hf.vy);
        updateEkfWithGnssInPlace(workState, workCov, hf, fixGapSec, tempRaim, GLOBAL_EKF_CONFIG, this.ws);
        cursorMs = hf.tFixMs;
        fIdx++;
      }

      const dtRem = Math.max(0, (cur.tMs - cursorMs) / 1000.0);
      if (dtRem > 0) {
        propagateEkfInPlace(workState, workCov, u, dtRem, curSpeedHint, GLOBAL_EKF_CONFIG, this.ws);
      }

      cur.stateAfter = workState;
      cur.covAfter = workCov;
    }
  }

  /**
   * Ablation helper: applies a delayed GNSS fix directly to the latest EKF state (at arrival time)
   * without rewinding to `tFixMs` or replaying buffered IMU ticks.
   */
  updateAtLatestWithoutReplay(
    fix: GnssFix,
    timeSinceLastAcceptedFixSec: number,
    raimState?: CrossTrackRaimState
  ): GnssUpdateStats | null {
    const tail = this.latest();
    if (!tail) return null;
    this.historicalFixes.push(fix);
    this.historicalFixes.sort((a, b) => a.tFixMs - b.tFixMs);
    return updateEkfWithGnssInPlace(
      tail.stateAfter,
      tail.covAfter,
      fix,
      timeSinceLastAcceptedFixSec,
      raimState,
      GLOBAL_EKF_CONFIG,
      this.ws
    );
  }

  retrodictAndUpdate(
    fix: GnssFix,
    aligner: FrameAligner,
    timeSinceLastAcceptedFixSec: number,
    raimState?: CrossTrackRaimState
  ): GnssUpdateStats | null {
    if (this.entries.length === 0) {
      return null;
    }

    this.historicalFixes.push(fix);
    this.historicalFixes.sort((a, b) => a.tFixMs - b.tFixMs);

    const fixSpeed = Math.hypot(fix.vx, fix.vy);
    const first = this.entries[0]!;
    if (fix.tFixMs < first.tMs) {
      if (first.tMs - fix.tFixMs <= 300) {
        const stats = updateEkfWithGnssInPlace(
          first.stateAfter,
          first.covAfter,
          fix,
          timeSinceLastAcceptedFixSec,
          raimState,
          GLOBAL_EKF_CONFIG,
          this.ws
        );
        this.repropagateFrom(first.tMs, aligner, fixSpeed);
        return stats;
      }
      return null;
    }

    const floorIdx = this.findFloorIndex(fix.tFixMs);
    const baseNode = this.entries[floorIdx]!;

    if (floorIdx === this.entries.length - 1) {
      const dtExtraSec = Math.min(0.15, Math.max(0, (fix.tFixMs - baseNode.tMs) / 1000.0));
      if (dtExtraSec > 1e-4) {
        const u = aligner.projectSample(baseNode.imu);
        const stateAtFix = cloneEkfState(baseNode.stateAfter);
        const covAtFix = new Float64Array(baseNode.covAfter);
        propagateEkfInPlace(stateAtFix, covAtFix, u, dtExtraSec, fixSpeed, GLOBAL_EKF_CONFIG, this.ws);
        const stats = updateEkfWithGnssInPlace(
          stateAtFix,
          covAtFix,
          fix,
          timeSinceLastAcceptedFixSec,
          raimState,
          GLOBAL_EKF_CONFIG,
          this.ws
        );
        const uPost = aligner.projectSample(baseNode.imu);
        const gA = uPost.accelAlignGain ?? 1.0;
        const aPost = uPost.accelLonMps2 - gA * stateAtFix.ba;
        const wPost = uPost.yawRateRadps - stateAtFix.bw;
        baseNode.stateAfter = {
          px: stateAtFix.px - stateAtFix.v * Math.cos(stateAtFix.psi) * dtExtraSec,
          py: stateAtFix.py - stateAtFix.v * Math.sin(stateAtFix.psi) * dtExtraSec,
          v: Math.max(0, stateAtFix.v - aPost * dtExtraSec),
          psi: stateAtFix.psi - wPost * dtExtraSec,
          ba: stateAtFix.ba,
          bw: stateAtFix.bw,
        };
        baseNode.covAfter.set(covAtFix);
        return stats;
      }
      return updateEkfWithGnssInPlace(
        baseNode.stateAfter,
        baseNode.covAfter,
        fix,
        timeSinceLastAcceptedFixSec,
        raimState,
        GLOBAL_EKF_CONFIG,
        this.ws
      );
    }

    const nextNode = this.entries[floorIdx + 1]!;
    const dtPreSec = Math.max(0, (fix.tFixMs - baseNode.tMs) / 1000.0);
    const dtPostSec = Math.max(0, (nextNode.tMs - fix.tFixMs) / 1000.0);
    const uNext = aligner.projectSample(nextNode.imu);

    const stateAtFix = cloneEkfState(baseNode.stateAfter);
    const covAtFix = new Float64Array(baseNode.covAfter);
    if (dtPreSec > 0) {
      propagateEkfInPlace(stateAtFix, covAtFix, uNext, dtPreSec, fixSpeed, GLOBAL_EKF_CONFIG, this.ws);
    }

    const stats = updateEkfWithGnssInPlace(
      stateAtFix,
      covAtFix,
      fix,
      timeSinceLastAcceptedFixSec,
      raimState,
      GLOBAL_EKF_CONFIG,
      this.ws
    );

    if (dtPostSec > 0) {
      propagateEkfInPlace(stateAtFix, covAtFix, uNext, dtPostSec, fixSpeed, GLOBAL_EKF_CONFIG, this.ws);
    }
    nextNode.stateAfter = stateAtFix;
    nextNode.covAfter = covAtFix;

    for (let j = floorIdx + 2; j < this.entries.length; j++) {
      const prev = this.entries[j - 1]!;
      const cur = this.entries[j]!;
      const dtSec = Math.max(0, (cur.tMs - prev.tMs) / 1000.0);
      cur.stateAfter = cloneEkfState(prev.stateAfter);
      cur.covAfter.set(prev.covAfter);
      const u = aligner.projectSample(cur.imu);
      propagateEkfInPlace(cur.stateAfter, cur.covAfter, u, dtSec, fixSpeed, GLOBAL_EKF_CONFIG, this.ws);
    }

    return stats;
  }

  /**
   * Time-windowed (75 ms) inertial readout filter — attenuates 18–32 Hz engine/road sinusoidal
   * vibration identically across 50 Hz and 100 Hz IMU sampling rates.
   */
  getRecentFilteredInput(aligner: FrameAligner, windowMs = 75.0): {
    accelLonMps2: number;
    accelLatMps2: number;
    yawRateRadps: number;
    accelAlignGain: number;
  } {
    if (this.entries.length === 0) {
      return { accelLonMps2: 0, accelLatMps2: 0, yawRateRadps: 0, accelAlignGain: 0 };
    }
    const latestMs = this.entries[this.entries.length - 1]!.tMs;
    const minMs = latestMs - windowMs;
    let saLon = 0, saLat = 0, sw = 0, sGain = 0;
    let count = 0;
    for (let i = this.entries.length - 1; i >= 0; i--) {
      const e = this.entries[i]!;
      if (e.tMs < minMs && count >= 2) break;
      const u = aligner.projectSample(e.imu);
      saLon += u.accelLonMps2;
      saLat += u.accelLatMps2;
      sw += u.yawRateRadps;
      sGain += u.accelAlignGain ?? 1.0;
      count++;
    }
    const inv = 1.0 / Math.max(1, count);
    return {
      accelLonMps2: saLon * inv,
      accelLatMps2: saLat * inv,
      yawRateRadps: sw * inv,
      accelAlignGain: sGain * inv,
    };
  }

  private findFloorIndex(tMs: number): number {
    let lo = 0;
    let hi = this.entries.length - 1;
    let ans = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      if (this.entries[mid]!.tMs <= tMs) {
        ans = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return ans;
  }
}

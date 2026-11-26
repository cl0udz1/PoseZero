import type { GnssFix, ImuSample, Mat3, Vec3 } from '../types/index.ts';
import {
  buildLevelingRotation,
  clamp,
  dot3,
  GRAVITY_STD_MPS2,
  mulMat3Vec3,
  norm3,
  normalize3,
  rotate2D,
  wrapAngle,
} from './math.ts';

export interface VehicleImuInput {
  /** Longitudinal specific force in Vehicle Frame V (m/s^2) */
  readonly accelLonMps2: number;
  /** Lateral specific force in Vehicle Frame V (m/s^2) */
  readonly accelLatMps2: number;
  /** Vertical yaw rate around Vehicle +Z Up axis (rad/s) */
  readonly yawRateRadps: number;
  /** Alignment activation gain in [0, 1] */
  readonly accelAlignGain?: number;
}

/**
 * Dynamic Auto Frame Alignment (`FrameAligner`):
 * - Continuously refines cabin gravity vector `upInSensor` via bounded-horizon EMA exclusively
 *   during GNSS-confirmed straight, zero-acceleration windows (adapting to road grade changes
 *   without permanent hard-locking).
 * - Continuously tracks horizontal mount yaw `mountYawRad` via an exponentially-forgetting
 *   unit-vector 2D Procrustes estimator (`tauExcit = 2.4 m/s^2`) so mid-drive cradle bumps
 *   (e.g. +15° shift) re-converge cleanly on the next accel/brake cycle.
 * - Seeds 3D `gyroBiasS` at most ONCE (`gyroBiasLocked = true`) so `EKF.bw` owns all adaptive
 *   vertical gyro bias tracking without double-counting.
 */
export class FrameAligner {
  private gravityInitialized = false;
  private upInSensor: Vec3 = { x: 0, y: 0, z: 1 };
  private upEffectiveWeight = 0;
  private rLS: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

  private gyroBiasS: Vec3 = { x: 0, y: 0, z: 0 };
  private gyroBiasLocked = false;

  // Exponentially-forgetting Procrustes accumulators (adapts to mid-drive cradle yaw shifts)
  private sumCos = 0;
  private sumSin = 0;
  private cumulativeExcitMps2 = 0;
  private mountYawRad = 0;
  private yawConfidence = 0;

  private recentFixes: GnssFix[] = [];

  reset(): void {
    this.gravityInitialized = false;
    this.upInSensor = { x: 0, y: 0, z: 1 };
    this.upEffectiveWeight = 0;
    this.rLS = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    this.gyroBiasS = { x: 0, y: 0, z: 0 };
    this.gyroBiasLocked = false;
    this.sumCos = 0;
    this.sumSin = 0;
    this.cumulativeExcitMps2 = 0;
    this.mountYawRad = 0;
    this.yawConfidence = 0;
    this.recentFixes = [];
  }

  getAlignmentConfidence(): number {
    if (!this.gravityInitialized) return 0;
    return 0.5 + 0.5 * this.yawConfidence;
  }

  getMountYawRad(): number {
    return this.mountYawRad;
  }

  getYawConfidence(): number {
    return this.yawConfidence;
  }

  getFrozenGyroSeed(): Vec3 {
    return this.gyroBiasS;
  }

  getUpInSensor(): Vec3 {
    return this.upInSensor;
  }

  getLevelingRotation(): Mat3 {
    return this.rLS;
  }

  ingestInitialBatchIfNeeded(samples: readonly ImuSample[]): void {
    if (this.gravityInitialized || samples.length === 0) return;
    let sx = 0, sy = 0, sz = 0;
    let gx = 0, gy = 0, gz = 0;
    for (const s of samples) {
      sx += s.ax;
      sy += s.ay;
      sz += s.az;
      gx += s.gx;
      gy += s.gy;
      gz += s.gz;
    }
    const invN = 1.0 / samples.length;
    const meanA: Vec3 = { x: sx * invN, y: sy * invN, z: sz * invN };
    const mag = norm3(meanA);
    if (mag > 6.0 && mag < 14.0) {
      this.upInSensor = normalize3(meanA);
      this.upEffectiveWeight = Math.abs(mag - GRAVITY_STD_MPS2) < 0.7 ? 2.5 : 0.5;
      this.rLS = buildLevelingRotation(this.upInSensor);
      this.gravityInitialized = true;

      if (!this.gyroBiasLocked) {
        const meanG: Vec3 = { x: gx * invN, y: gy * invN, z: gz * invN };
        if (norm3(meanG) < 0.045) {
          this.gyroBiasS = meanG;
        }
        this.gyroBiasLocked = true;
      }
    }
  }

  projectSample(sample: ImuSample): VehicleImuInput {
    const wx = sample.gx - this.gyroBiasS.x;
    const wy = sample.gy - this.gyroBiasS.y;
    const wz = sample.gz - this.gyroBiasS.z;
    const yawRateRadps = dot3(this.upInSensor, { x: wx, y: wy, z: wz });

    const aLevel = mulMat3Vec3(this.rLS, { x: sample.ax, y: sample.ay, z: sample.az });
    if (this.yawConfidence <= 0.15) {
      return {
        accelLonMps2: 0,
        accelLatMps2: 0,
        yawRateRadps,
        accelAlignGain: 0,
      };
    }

    const rotated = rotate2D(aLevel.x, aLevel.y, this.mountYawRad);
    const gain = clamp((this.yawConfidence - 0.15) / 0.35, 0, 1);
    return {
      accelLonMps2: gain * rotated.x,
      accelLatMps2: gain * rotated.y,
      yawRateRadps,
      accelAlignGain: gain,
    };
  }

  updateFromGnssAndImuWindow(
    fix: GnssFix,
    getImuSamplesInWindow: (tStartMs: number, tEndMs: number) => readonly ImuSample[]
  ): number | null {
    this.recentFixes.push(fix);
    if (this.recentFixes.length > 24) {
      this.recentFixes.shift();
    }
    if (this.recentFixes.length < 3) {
      return null;
    }

    const evalPair = (refFix: GnssFix) => {
      const dtSec = (fix.tFixMs - refFix.tFixMs) / 1000.0;
      if (dtSec <= 0.15) return null;

      const windowSamples = getImuSamplesInWindow(refFix.tFixMs, fix.tFixMs);
      if (windowSamples.length < 4) return null;

      let sax = 0, say = 0, saz = 0;
      for (const s of windowSamples) {
        sax += s.ax;
        say += s.ay;
        saz += s.az;
      }
      const invN = 1.0 / windowSamples.length;
      const meanAS: Vec3 = { x: sax * invN, y: say * invN, z: saz * invN };

      const axW = (fix.vx - refFix.vx) / dtSec;
      const ayW = (fix.vy - refFix.vy) / dtSec;
      const speedAvg = 0.5 * (Math.hypot(fix.vx, fix.vy) + Math.hypot(refFix.vx, refFix.vy));
      if (speedAvg < 1.8) return null;

      const psiRef = Math.atan2(refFix.vy, refFix.vx);
      const psiCur = Math.atan2(fix.vy, fix.vx);
      const dPsi = wrapAngle(psiCur - psiRef);
      const meanPsi = wrapAngle(psiRef + 0.5 * dPsi);
      const yawRateGnss = dPsi / dtSec;

      const cPsi = Math.cos(meanPsi);
      const sPsi = Math.sin(meanPsi);
      const aKinVx = cPsi * axW + sPsi * ayW;
      const aKinVy = -sPsi * axW + cPsi * ayW;
      const aKinMag = Math.hypot(aKinVx, aKinVy);

      const expectedNorm = Math.sqrt(
        aKinVx * aKinVx + aKinVy * aKinVy + GRAVITY_STD_MPS2 * GRAVITY_STD_MPS2
      );
      const measuredNorm = norm3(meanAS);
      if (Math.abs(measuredNorm - expectedNorm) > 2.5) {
        return null;
      }

      return {
        refFix,
        dtSec,
        meanAS,
        dPsi,
        yawRateGnss,
        aKinVx,
        aKinVy,
        aKinMag,
      };
    };

    // 1. Short baseline (~650–1200 ms) for continuous gravity EMA & high-g (> 1.85 m/s^2) maneuvers
    let shortRef: GnssFix | null = null;
    for (let i = this.recentFixes.length - 2; i >= 0; i--) {
      const cand = this.recentFixes[i]!;
      const dtMs = fix.tFixMs - cand.tFixMs;
      if (dtMs >= 650 && dtMs <= 1200) {
        shortRef = cand;
        break;
      }
    }
    if (!shortRef) {
      for (let i = this.recentFixes.length - 2; i >= 0; i--) {
        const cand = this.recentFixes[i]!;
        const dtMs = fix.tFixMs - cand.tFixMs;
        if (dtMs >= 450 && dtMs <= 650) {
          shortRef = cand;
          break;
        }
      }
    }

    const shortWin = shortRef ? evalPair(shortRef) : null;
    if (!shortWin) return null;

    // 1a. Slow, strictly-gated continuous gravity refinement (adapts to grade/tilt without hard lock)
    let upChangedMeaningfully = false;
    if (shortWin.aKinMag < 0.22 && Math.abs(shortWin.yawRateGnss) < 0.018) {
      const prevUp = this.upInSensor;
      const unitMeas = normalize3(shortWin.meanAS);
      const w = 2.0;
      const alphaUp = w / (this.upEffectiveWeight + w);
      this.upInSensor = normalize3({
        x: (1 - alphaUp) * this.upInSensor.x + alphaUp * unitMeas.x,
        y: (1 - alphaUp) * this.upInSensor.y + alphaUp * unitMeas.y,
        z: (1 - alphaUp) * this.upInSensor.z + alphaUp * unitMeas.z,
      });
      this.upEffectiveWeight = Math.min(110.0, this.upEffectiveWeight + w);
      this.rLS = buildLevelingRotation(this.upInSensor);
      this.gravityInitialized = true;
      if (1.0 - dot3(prevUp, this.upInSensor) > 2.5e-4) {
        upChangedMeaningfully = true;
      }
    }

    // 2. Dual-Scale Exponentially-Forgetting Unit-Procrustes Horizontal Mount Yaw Estimator:
    // - Fast Scale (650–1200 ms, aKinMag > 1.85 m/s^2): locks crisp braking/accel & mid-drive bumps.
    // - Calm-Merge Scale (2500–4100 ms, straight sustained accel > 0.48 m/s^2 while yawConfidence < 0.85):
    //   averages 3–4 s inside the OOSM horizon so Doppler sigma drops to ~0.06 m/s^2, locking gentle
    //   real-world highway merges (~0.5–0.8 m/s^2) without ever triggering on steady cruise!
    const prevYaw = this.mountYawRad;
    const prevConf = this.yawConfidence;
    let repropOriginMs = shortWin.refFix.tFixMs;
    let updatedYaw = false;

    if (this.gravityInitialized && shortWin.aKinMag > 1.85) {
      const meanALevel = mulMat3Vec3(this.rLS, shortWin.meanAS);
      const aLx = meanALevel.x;
      const aLy = meanALevel.y;
      const aLMag = Math.hypot(aLx, aLy);

      if (
        Math.abs(aLMag - shortWin.aKinMag) < Math.max(1.5, 0.35 * shortWin.aKinMag) &&
        aLMag > 1.55
      ) {
        const uVx = shortWin.aKinVx / shortWin.aKinMag;
        const uVy = shortWin.aKinVy / shortWin.aKinMag;
        const uLx = aLx / aLMag;
        const uLy = aLy / aLMag;

        const obsCos = uVx * uLx + uVy * uLy;
        const obsSin = uVy * uLx - uVx * uLy;

        const tauExcit = 1.75;
        const stepExcit = shortWin.aKinMag * 0.28;
        const lambda = Math.exp(-Math.min(stepExcit, 1.4) / tauExcit);
        if (this.cumulativeExcitMps2 < 0.01) {
          this.sumCos = obsCos;
          this.sumSin = obsSin;
        } else {
          this.sumCos = lambda * this.sumCos + (1.0 - lambda) * obsCos;
          this.sumSin = lambda * this.sumSin + (1.0 - lambda) * obsSin;
        }
        this.cumulativeExcitMps2 = Math.min(
          10.0,
          this.cumulativeExcitMps2 + shortWin.aKinMag * shortWin.dtSec * 2.0
        );
        this.mountYawRad = Math.atan2(this.sumSin, this.sumCos);
        const coherence = Math.hypot(this.sumCos, this.sumSin);
        this.yawConfidence = clamp((this.cumulativeExcitMps2 / 1.4) * coherence, 0, 1);
        updatedYaw = true;
      }
    }

    if (!updatedYaw && this.gravityInitialized) {
      let longRef: GnssFix | null = null;
      for (let i = 0; i < this.recentFixes.length - 1; i++) {
        const cand = this.recentFixes[i]!;
        const dtMs = fix.tFixMs - cand.tFixMs;
        if (dtMs >= 2500 && dtMs <= 4100) {
          longRef = cand;
          break;
        }
      }
      const longWin = longRef ? evalPair(longRef) : null;
      const maxAllowDPsi = this.yawConfidence < 0.85 ? 0.16 : 0.08;
      const minAllowAKin = this.yawConfidence < 0.85 ? 0.48 : 0.50;
      if (
        longWin &&
        longWin.aKinMag > minAllowAKin &&
        Math.abs(longWin.dPsi) < maxAllowDPsi &&
        Math.abs(longWin.aKinVx) > 0.92 * longWin.aKinMag
      ) {
        const meanALevel = mulMat3Vec3(this.rLS, longWin.meanAS);
        const aLx = meanALevel.x;
        const aLy = meanALevel.y;
        const aLMag = Math.hypot(aLx, aLy);

        if (
          aLMag > 0.40 &&
          Math.abs(aLMag - longWin.aKinMag) < Math.max(0.24, 0.35 * longWin.aKinMag)
        ) {
          const uVx = longWin.aKinVx / longWin.aKinMag;
          const uVy = longWin.aKinVy / longWin.aKinMag;
          const uLx = aLx / aLMag;
          const uLy = aLy / aLMag;

          const obsCos = uVx * uLx + uVy * uLy;
          const obsSin = uVy * uLx - uVx * uLy;

          const lambda = 0.72;
          if (this.cumulativeExcitMps2 < 0.01) {
            this.sumCos = obsCos;
            this.sumSin = obsSin;
          } else {
            this.sumCos = lambda * this.sumCos + (1.0 - lambda) * obsCos;
            this.sumSin = lambda * this.sumSin + (1.0 - lambda) * obsSin;
          }
          this.cumulativeExcitMps2 = Math.min(
            10.0,
            this.cumulativeExcitMps2 + longWin.aKinMag * 0.55
          );
          this.mountYawRad = Math.atan2(this.sumSin, this.sumCos);
          const coherence = Math.hypot(this.sumCos, this.sumSin);
          this.yawConfidence = clamp((this.cumulativeExcitMps2 / 1.4) * coherence, 0, 1);
          repropOriginMs = longWin.refFix.tFixMs;
        }
      }
    }

    const yawShift = Math.abs(wrapAngle(this.mountYawRad - prevYaw));
    const confShift = Math.abs(this.yawConfidence - prevConf);
    if (upChangedMeaningfully || yawShift > 0.035 || confShift > 0.12) {
      return repropOriginMs;
    }
    return null;
  }
}

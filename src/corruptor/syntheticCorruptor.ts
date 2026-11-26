import type {
  GnssFix,
  ImuBatch,
  ImuSample,
  ScenarioId,
} from '../types/index.ts';
import {
  buildMountRotationSV,
  mulMat3Vec3,
  type PhoneMountOrientation,
  PhysicsGenerator,
} from '../world/physicsGenerator.ts';
import { SeededPrng } from './prng.ts';

export interface CorruptorOptions {
  /** Configurable internal IMU sampling rate (50 Hz or 100 Hz) */
  readonly imuRateHz?: 50 | 100;
}

export interface CorruptedSensorStream {
  readonly seed: number;
  readonly scenarioId: ScenarioId;
  readonly hiddenMountTruth: PhoneMountOrientation;
  readonly postBumpMountTruth?: PhoneMountOrientation;
  readonly gnssFixes: readonly GnssFix[];
  readonly imuBatches: readonly ImuBatch[];
}

/**
 * Brutal Automotive SyntheticCorruptor:
 * - Arbitrary 3D phone mount orientation (plus +15° mid-drive cradle bump in Scenario 13)
 * - Automotive IMU vibration: ~0.45 m/s^2 broadband white noise + ~0.65 m/s^2 road/engine
 *   sinusoidal vibration across 18–32 Hz, 0.008 rad/s gyro white noise, and ±1.5 ms timestamp jitter
 * - Chassis pitch nose-dive (~0.5 deg per m/s^2, ~2.0 deg during -4.0 m/s^2 braking) from PhysicsGenerator
 * - Time-correlated AR(1) Gauss-Markov GNSS position drift (tau = 2.5 s, stationary RMS 1.25 m)
 *   + 0.35 m white jitter + occasionally overconfident reported `horizontalAccuracyM` (1.4–1.8 m)
 */
export class SyntheticCorruptor {
  generate(
    scenarioId: ScenarioId,
    seed: number,
    options: CorruptorOptions = {}
  ): CorruptedSensorStream {
    const imuRateHz = options.imuRateHz ?? 100;
    const dtImuNominalMs = 1000.0 / imuRateHz; // 10 ms @ 100 Hz, 20 ms @ 50 Hz
    const samplesPerBatch = Math.round(100.0 / dtImuNominalMs); // 10 @ 100 Hz, 5 @ 50 Hz
    const dtImuSec = dtImuNominalMs / 1000.0;

    const prng = new SeededPrng(seed);
    const physics = new PhysicsGenerator(scenarioId);
    const durationMs = physics.scenario.durationMs;

    const rollRad = (prng.nextRange(-32, 32) * Math.PI) / 180.0;
    const pitchRad = (prng.nextRange(-42, 42) * Math.PI) / 180.0;
    const yawRad = prng.nextRange(-Math.PI, Math.PI);
    const mountInitial = buildMountRotationSV(rollRad, pitchRad, yawRad);
    const mountPostBump =
      scenarioId === 'mid_drive_cradle_bump'
        ? buildMountRotationSV(rollRad, pitchRad, yawRad + (15.0 * Math.PI) / 180.0)
        : undefined;

    // Realistic MEMS turn-on biases in Phone Frame S
    let bax = prng.nextRange(-0.15, 0.15);
    let bay = prng.nextRange(-0.15, 0.15);
    let baz = prng.nextRange(-0.15, 0.15);

    let bgx = prng.nextRange(-0.015, 0.015);
    let bgy = prng.nextRange(-0.015, 0.015);
    let bgz = prng.nextRange(-0.015, 0.015);

    // Continuous-time PSD-consistent discrete noise (0.45 m/s^2 & 0.008 rad/s @ 100 Hz)
    const rateScale = Math.sqrt(imuRateHz / 100.0);
    const accelWhiteSigma = 0.45 * rateScale;
    const gyroWhiteSigma = 0.008 * rateScale;
    const accelRwSigmaStep = 0.005 * Math.sqrt(dtImuSec);
    const gyroRwSigmaStep = 0.00025 * Math.sqrt(dtImuSec);

    // 18–32 Hz automotive engine/road harmonic vibration (~0.65 m/s^2 combined RMS)
    const vibFreq1 = prng.nextRange(18.5, 22.0);
    const vibFreq2 = prng.nextRange(23.5, 27.5);
    const vibFreq3 = prng.nextRange(28.5, 32.0);
    const vibPhase1 = prng.nextRange(0, 2 * Math.PI);
    const vibPhase2 = prng.nextRange(0, 2 * Math.PI);
    const vibPhase3 = prng.nextRange(0, 2 * Math.PI);

    const imuBatches: ImuBatch[] = [];
    let pendingSamples: ImuSample[] = [];
    let prevSampleTMs = 0;
    const totalSamples = Math.round(durationMs / dtImuNominalMs);

    for (let k = 1; k <= totalSamples; k++) {
      const nominalTMs = k * dtImuNominalMs;
      const isBatchEnd = k % samplesPerBatch === 0;
      // ±1.5 ms sample timestamp jitter (clamped <= batch delivery timestamp on batch boundary)
      const rawJitter = prng.nextRange(-1.5, 1.5);
      const maxAllowedT = isBatchEnd ? nominalTMs : nominalTMs + 1.5;
      const tMs = Math.min(maxAllowedT, Math.max(prevSampleTMs + 1.0, nominalTMs + rawJitter));
      prevSampleTMs = tMs;
      const tSec = tMs / 1000.0;

      const gt = physics.evaluateAt(tMs);
      const activeMount =
        mountPostBump && tMs >= 5000.0 ? mountPostBump : mountInitial;

      // Road/engine vibration modulated by motion (idle vibration ~25% when stopped at traffic light)
      const motionEnv = gt.speedMps > 0.2 ? 1.0 : 0.25;
      const vibX =
        motionEnv *
        0.53 *
        (Math.sin(2 * Math.PI * vibFreq1 * tSec + vibPhase1) +
          0.6 * Math.sin(2 * Math.PI * vibFreq2 * tSec + vibPhase2));
      const vibY =
        motionEnv *
        0.53 *
        (Math.cos(2 * Math.PI * vibFreq2 * tSec + vibPhase2) +
          0.6 * Math.sin(2 * Math.PI * vibFreq3 * tSec + vibPhase3));
      const vibZ =
        motionEnv *
        0.60 *
        (Math.sin(2 * Math.PI * vibFreq3 * tSec + vibPhase3) +
          0.5 * Math.cos(2 * Math.PI * vibFreq1 * tSec + vibPhase1));

      // Scenario 9: realistic gyro bias spike inside the 2.5 s curved tunnel ([6500, 9000] ms)
      // inducing ~4.0 m genuine cross-track drift at tunnel exit (0.5 * 27.78 * 0.046 * 2.5^2 = 3.99 m)
      const tunnelGyroSpikeZ =
        scenarioId === 'short_tunnel_cross_drift' && tMs >= 6500 && tMs <= 9000
          ? 0.046
          : 0.0;

      const fS = mulMat3Vec3(activeMount.rSV, {
        x: gt.fxV + vibX,
        y: gt.fyV + vibY,
        z: gt.fzV + vibZ,
      });
      const wS = mulMat3Vec3(activeMount.rSV, {
        x: 0,
        y: 0,
        z: gt.yawRateRadps + tunnelGyroSpikeZ,
      });

      bax += accelRwSigmaStep * prng.nextGaussian();
      bay += accelRwSigmaStep * prng.nextGaussian();
      baz += accelRwSigmaStep * prng.nextGaussian();
      bgx += gyroRwSigmaStep * prng.nextGaussian();
      bgy += gyroRwSigmaStep * prng.nextGaussian();
      bgz += gyroRwSigmaStep * prng.nextGaussian();

      pendingSamples.push({
        tMs,
        ax: fS.x + bax + accelWhiteSigma * prng.nextGaussian(),
        ay: fS.y + bay + accelWhiteSigma * prng.nextGaussian(),
        az: fS.z + baz + accelWhiteSigma * prng.nextGaussian(),
        gx: wS.x + bgx + gyroWhiteSigma * prng.nextGaussian(),
        gy: wS.y + bgy + gyroWhiteSigma * prng.nextGaussian(),
        gz: wS.z + bgz + gyroWhiteSigma * prng.nextGaussian(),
      });

      if (pendingSamples.length === samplesPerBatch) {
        imuBatches.push({
          tDeliveryMs: nominalTMs,
          samples: pendingSamples,
        });
        pendingSamples = [];
      }
    }

    // 2. Generate 5 Hz GNSS fixes with AR(1) Gauss-Markov drift (tau = 2.5 s, RMS = 1.25 m) + white jitter
    const gnssFixes: GnssFix[] = [];
    const tauCorrSec = 2.5;
    const dtGnssSec = 0.20;
    const phiAr = Math.exp(-dtGnssSec / tauCorrSec);
    const arDriveStd = 1.25 * Math.sqrt(1.0 - phiAr * phiAr);
    const whitePosJitterStd = 0.35;
    const velSigmaMps = 0.16;

    // Initialize AR(1) state from stationary N(0, 1.25^2) distribution
    let arErrX = 1.25 * prng.nextGaussian();
    let arErrY = 1.25 * prng.nextGaussian();
    let prevArrivalMs = 0;

    for (let tFixMs = 0; tFixMs <= durationMs; tFixMs += 200) {
      // Advance correlated atmospheric/multipath AR(1) process even across tunnels
      if (tFixMs > 0) {
        arErrX = phiAr * arErrX + arDriveStd * prng.nextGaussian();
        arErrY = phiAr * arErrY + arDriveStd * prng.nextGaussian();
      }

      if (
        (scenarioId === 'gps_tunnel_outage' ||
          scenarioId === 'tunnel_reacquisition_continuity') &&
        tFixMs >= 8000 &&
        tFixMs <= 13000
      ) {
        continue;
      }

      if (
        scenarioId === 'short_tunnel_cross_drift' &&
        tFixMs >= 6500 &&
        tFixMs <= 9000
      ) {
        continue;
      }

      const gt = physics.evaluateAt(tFixMs);
      const rawAge = prng.nextRange(250, 550);
      const tArrivalMs = Math.max(prevArrivalMs + 25, Math.round(tFixMs + rawAge));
      const fixAgeMs = tArrivalMs - tFixMs;
      prevArrivalMs = tArrivalMs;

      if (tArrivalMs > durationMs) {
        continue;
      }

      let multipathOffsetY = 0;
      let trueVx = gt.vx;
      let trueVy = gt.vy;

      if (
        scenarioId === 'parallel_service_multipath' &&
        tFixMs >= 5000 &&
        tFixMs <= 13000
      ) {
        multipathOffsetY = -12.0 + 0.55 * prng.nextGaussian();
      } else if (
        scenarioId === 'gradual_multipath_ramp' &&
        tFixMs >= 5000 &&
        tFixMs <= 13000
      ) {
        const rampFrac = Math.min(1.0, (tFixMs - 5000.0) / 4000.0);
        multipathOffsetY = -12.0 * rampFrac + 0.55 * prng.nextGaussian();
        const courseBiasRad = (-4.0 * Math.PI) / 180.0;
        const biasedHeading = gt.headingRad + courseBiasRad;
        trueVx = gt.speedMps * Math.cos(biasedHeading);
        trueVy = gt.speedMps * Math.sin(biasedHeading);
      }

      // Overconfident reported accuracy (1.4–1.8 m even during multipath or AR(1) drift excursions)
      const reportedAcc = prng.nextRange(1.4, 1.8);

      gnssFixes.push({
        tFixMs,
        tArrivalMs,
        fixAgeMs,
        x: gt.x + arErrX + whitePosJitterStd * prng.nextGaussian(),
        y: gt.y + multipathOffsetY + arErrY + whitePosJitterStd * prng.nextGaussian(),
        z: gt.z + 1.8 * prng.nextGaussian(),
        horizontalAccuracyM: reportedAcc,
        vx: trueVx + velSigmaMps * prng.nextGaussian(),
        vy: trueVy + velSigmaMps * prng.nextGaussian(),
        speedAccuracyMps: 0.22,
      });
    }

    return {
      seed,
      scenarioId,
      hiddenMountTruth: mountInitial,
      postBumpMountTruth: mountPostBump,
      gnssFixes,
      imuBatches,
    };
  }
}

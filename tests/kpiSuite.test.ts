import * as fs from 'node:fs';
import * as path from 'node:path';
import { describe, expect, it } from 'vitest';
import { SeededPrng } from '../src/corruptor/prng.ts';
import { SyntheticCorruptor } from '../src/corruptor/syntheticCorruptor.ts';
import {
  cloneEkfState,
  computeAnalyticalJacobianF,
  createEkfWorkspace,
  createInitialCovariance,
  createInitialRaimState,
  type EkfState,
  GLOBAL_EKF_CONFIG,
  propagateEkfInPlace,
  stepProcessState,
  updateEkfWithGnssInPlace,
} from '../src/engine/ekf.ts';
import { FrameAligner } from '../src/engine/frameAligner.ts';
import { YawMapMatcher } from '../src/engine/mapMatcher.ts';
import { buildLevelingRotation, wrapAngle } from '../src/engine/math.ts';
import { PoseZeroEngine } from '../src/engine/poseZeroEngine.ts';
import { parseExternalLog, parseExternalLogBundle } from '../src/io/logAdapter.ts';
import { buildOsmRoadGraph } from '../src/io/osmRoadGraph.ts';
import type { GnssFix, ImuSample, ScenarioId } from '../src/types/index.ts';
import {
  buildMountRotationSV,
  CHASSIS_PITCH_RAD_PER_MPS2,
  GRAVITY_MPS2,
  mulMat3Vec3,
  PhysicsGenerator,
} from '../src/world/physicsGenerator.ts';
import {
  computeFrameErrors,
  evaluateEngineKpis,
  MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD,
  percentile,
  runExternalLogReplay,
  runScenarioReplay,
} from '../src/world/replayRunner.ts';
import { createSharedRoadGraph } from '../src/world/roadGraph.ts';

const DEV_SEEDS = [42, 101, 256, 512, 1337, 2026, 4096, 7777, 31415, 99991] as const;
const HELD_OUT_SEEDS = [
  1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010,
  1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019, 1020,
] as const;

const SINGLE_RATE_SCENARIOS: readonly ScenarioId[] = [
  'steady_highway',
  'hard_braking_exit_gore',
  'narrow_exit_turn',
  'parallel_service_multipath',
  'gps_tunnel_outage',
  'false_exit_lane_change',
  'gradual_multipath_ramp',
  'short_tunnel_cross_drift',
  'traffic_light_stop_turn',
  'late_exit_swerve',
  'mid_drive_cradle_bump',
];

describe('PoseZero Engineering Verification, Math Integrity & Synthetic/Field Test Suite', () => {
  it('enforces strict anti-cheat architectural isolation on src/engine/', () => {
    const engineDir = path.resolve(process.cwd(), 'src/engine');
    const files = fs.readdirSync(engineDir).filter((f) => f.endsWith('.ts'));
    expect(files.length).toBeGreaterThan(0);

    const forbiddenPatterns = [
      /from\s+['"][^'"]*world/i,
      /from\s+['"][^'"]*corruptor/i,
      /from\s+['"][^'"]*baseline/i,
      /GroundTruthState/,
      /ScenarioId/,
      /steady_highway|hard_braking_exit_gore|narrow_exit_turn|parallel_service_multipath|gps_tunnel_outage|false_exit_lane_change|gradual_multipath_ramp|tunnel_reacquisition_continuity|short_tunnel_cross_drift|traffic_light_stop_turn|late_exit_swerve|multi_rate_invariance|mid_drive_cradle_bump/,
      /hiddenMountTruth/,
      /hiddenArDriftByFixMs/,
    ];

    for (const file of files) {
      const content = fs.readFileSync(path.join(engineDir, file), 'utf8');
      for (const pattern of forbiddenPatterns) {
        expect(
          pattern.test(content),
          `Anti-cheat violation in src/engine/${file}: matched ${pattern}`
        ).toBe(false);
      }
    }
  });

  it('proves analytical EKF Jacobian F matches central finite differences (< 1e-6) across 150 random states', () => {
    const prng = new SeededPrng(20261125);
    const eps = 1e-7;

    const getField = (s: EkfState, idx: number): number => {
      if (idx === 0) return s.px;
      if (idx === 1) return s.py;
      if (idx === 2) return s.v;
      if (idx === 3) return s.psi;
      if (idx === 4) return s.ba;
      return s.bw;
    };

    const setField = (s: EkfState, idx: number, val: number): EkfState => ({
      px: idx === 0 ? val : s.px,
      py: idx === 1 ? val : s.py,
      v: idx === 2 ? val : s.v,
      psi: idx === 3 ? val : s.psi,
      ba: idx === 4 ? val : s.ba,
      bw: idx === 5 ? val : s.bw,
    });

    for (let trial = 0; trial < 150; trial++) {
      const s: EkfState = {
        px: prng.nextRange(-500, 500),
        py: prng.nextRange(-200, 200),
        v: prng.nextRange(3.0, 35.0),
        psi: prng.nextRange(-Math.PI, Math.PI),
        ba: prng.nextRange(-0.8, 0.8),
        bw: prng.nextRange(-0.08, 0.08),
      };
      const u = {
        accelLonMps2: prng.nextRange(-5.0, 4.0),
        accelLatMps2: prng.nextRange(-4.0, 4.0),
        yawRateRadps: prng.nextRange(-0.5, 0.5),
        accelAlignGain: prng.nextRange(0.2, 1.0),
      };
      const dtSec = prng.nextRange(0.005, 0.05);
      const analyticF = computeAnalyticalJacobianF(s, u, dtSec);

      for (let col = 0; col < 6; col++) {
        const baseVal = getField(s, col);
        const fPlus = stepProcessState(setField(s, col, baseVal + eps), u, dtSec);
        const fMinus = stepProcessState(setField(s, col, baseVal - eps), u, dtSec);
        for (let row = 0; row < 6; row++) {
          const rawDiff =
            row === 3
              ? wrapAngle(getField(fPlus, row) - getField(fMinus, row))
              : getField(fPlus, row) - getField(fMinus, row);
          const fd = rawDiff / (2.0 * eps);
          expect(Math.abs(analyticF[row * 6 + col]! - fd)).toBeLessThan(1e-6);
        }
      }
    }
  });

  it('proves continuous-time PSD process noise Q_d invariance between 50 Hz and 100 Hz propagation', () => {
    const s0: EkfState = { px: 10, py: -5, v: 25, psi: 0.3, ba: 0.05, bw: -0.004 };
    const u = { accelLonMps2: -1.5, accelLatMps2: 0.4, yawRateRadps: 0.08, accelAlignGain: 1.0 };

    const s50 = cloneEkfState(s0);
    const P50 = createInitialCovariance();
    for (let i = 0; i < 50; i++) {
      propagateEkfInPlace(s50, P50, u, 1.0 / 50.0, 25.0);
    }

    const s100 = cloneEkfState(s0);
    const P100 = createInitialCovariance();
    for (let i = 0; i < 100; i++) {
      propagateEkfInPlace(s100, P100, u, 1.0 / 100.0, 25.0);
    }

    expect(Math.abs(s50.px - s100.px)).toBeLessThan(1e-3);
    expect(Math.abs(s50.py - s100.py)).toBeLessThan(1e-3);
    for (let i = 0; i < 36; i++) {
      expect(Math.abs(P50[i]! - P100[i]!)).toBeLessThan(1e-3);
    }
  });

  it('proves zero gyro-bias double-counting and bounded drift over a 60-second continuous run', () => {
    const prng = new SeededPrng(9001);
    const aligner = new FrameAligner();
    const engine = new PoseZeroEngine();
    const roadGraph = createSharedRoadGraph();
    const mount = buildMountRotationSV(0.28, -0.36, 1.15);

    const v = 25.0;
    let bgx = 0.012, bgy = -0.009, bgz = 0.014;
    const bax = -0.11, bay = 0.09, baz = 0.08;

    let batchSamples: ImuSample[] = [];
    let seedSnapshotAfterInit: { x: number; y: number; z: number } | null = null;
    const alongErrorsAfterWarmup: number[] = [];
    const crossErrorsAfterWarmup: number[] = [];

    const pendingFixes: GnssFix[] = [];
    for (let tFixMs = 0; tFixMs <= 60000; tFixMs += 200) {
      const fixAgeMs = 360;
      pendingFixes.push({
        tFixMs,
        tArrivalMs: tFixMs + fixAgeMs,
        fixAgeMs,
        x: v * (tFixMs / 1000.0) + 1.1 * prng.nextGaussian(),
        y: 1.1 * prng.nextGaussian(),
        z: 0,
        horizontalAccuracyM: 1.4,
        vx: v + 0.15 * prng.nextGaussian(),
        vy: 0.15 * prng.nextGaussian(),
        speedAccuracyMps: 0.2,
      });
    }

    let fixIdx = 0;
    for (let tMs = 10; tMs <= 60000; tMs += 10) {
      bgx += 0.00003 * prng.nextGaussian();
      bgy += 0.00003 * prng.nextGaussian();
      bgz += 0.00003 * prng.nextGaussian();

      const fS = mulMat3Vec3(mount.rSV, { x: 0, y: 0, z: GRAVITY_MPS2 });
      batchSamples.push({
        tMs,
        ax: fS.x + bax + 0.35 * prng.nextGaussian(),
        ay: fS.y + bay + 0.35 * prng.nextGaussian(),
        az: fS.z + baz + 0.35 * prng.nextGaussian(),
        gx: bgx + 0.008 * prng.nextGaussian(),
        gy: bgy + 0.008 * prng.nextGaussian(),
        gz: bgz + 0.008 * prng.nextGaussian(),
      });

      if (tMs % 100 === 0) {
        aligner.ingestInitialBatchIfNeeded(batchSamples);
        if (seedSnapshotAfterInit === null) {
          seedSnapshotAfterInit = { ...aligner.getFrozenGyroSeed() };
        }

        let arrivedFix: GnssFix | null = null;
        while (fixIdx < pendingFixes.length && pendingFixes[fixIdx]!.tArrivalMs <= tMs) {
          arrivedFix = pendingFixes[fixIdx]!;
          aligner.updateFromGnssAndImuWindow(arrivedFix, () => batchSamples);
          fixIdx++;
        }

        const curSeed = aligner.getFrozenGyroSeed();
        expect(Object.is(curSeed.x, seedSnapshotAfterInit.x)).toBe(true);
        expect(Object.is(curSeed.y, seedSnapshotAfterInit.y)).toBe(true);
        expect(Object.is(curSeed.z, seedSnapshotAfterInit.z)).toBe(true);

        const est = engine.step({
          gnssFix: arrivedFix,
          imuBatch: { tDeliveryMs: tMs, samples: batchSamples },
          roadGraph,
          tNow: tMs,
        });
        batchSamples = [];

        if (tMs >= 5000) {
          const gt = {
            tMs,
            x: v * (tMs / 1000.0),
            y: 0,
            z: 0,
            headingRad: 0,
            speedMps: v,
            vx: v,
            vy: 0,
            longitudinalAccelMps2: 0,
            yawRateRadps: 0,
            trueSegmentId: 'mainline_west',
            fxV: 0,
            fyV: 0,
            fzV: GRAVITY_MPS2,
          };
          const err = computeFrameErrors(gt, est);
          alongErrorsAfterWarmup.push(err.absAlongM);
          crossErrorsAfterWarmup.push(err.absCrossM);
        }
      }
    }

    expect(percentile(alongErrorsAfterWarmup, 95)).toBeLessThan(1.0);
    expect(percentile(crossErrorsAfterWarmup, 95)).toBeLessThan(0.48);
  });

  it('parses real Sensor Logger (iOS g-unit JSON & CSV bundle) and Google GNSS Logger (.txt) fixtures and replays map-free without NaNs', () => {
    const baseLat = 47.6062;
    const baseLon = -122.3321;

    // 1. Sensor Logger unified iOS JSON (1.0 g units, bearing 90 deg East at 20 m/s)
    const slRecords: Array<Record<string, unknown>> = [];
    for (let k = 0; k <= 15; k++) {
      const tSec = k * 0.2;
      // ~20 m/s Eastward -> dLon
      const lon = baseLon + (20.0 * tSec) / (111320.0 * Math.cos((baseLat * Math.PI) / 180.0));
      slRecords.push({
        sensor: 'Location',
        seconds_elapsed: tSec + 0.34,
        time: 1700000000000 + Math.round(tSec * 1000),
        latitude: baseLat,
        longitude: lon,
        altitude: 50.0,
        speed: 20.0,
        bearing: 90.0,
        horizontalAccuracy: 3.2,
      });
    }
    for (let m = 1; m <= 300; m++) {
      const tSec = m * 0.01;
      // iOS CoreMotion in g-units (z = +1.0 g)
      slRecords.push({
        sensor: 'Accelerometer',
        seconds_elapsed: tSec,
        x: 0.01,
        y: -0.01,
        z: 1.002,
      });
      slRecords.push({
        sensor: 'Gyroscope',
        seconds_elapsed: tSec,
        x: 0.001,
        y: -0.001,
        z: 0.002,
      });
    }

    const parsedSlJson = parseExternalLog(JSON.stringify(slRecords), 'sensor_logger_ios.json');
    expect(parsedSlJson.detectedFormat).toBe('sensor_logger_json');
    expect(parsedSlJson.isMapFree).toBe(true);
    expect(parsedSlJson.gnssFixes.length).toBe(16);
    // Check g -> m/s^2 auto-conversion (~9.82 m/s^2 instead of 1.002)
    expect(parsedSlJson.imuBatches[0]!.samples[0]!.az).toBeGreaterThan(9.5);

    const slReplay = runExternalLogReplay(parsedSlJson);
    expect(slReplay.frames.length).toBeGreaterThan(100);
    for (const f of slReplay.frames) {
      expect(Number.isFinite(f.poseZeroPose.x)).toBe(true);
      expect(Number.isFinite(f.poseZeroPose.y)).toBe(true);
      expect(Number.isFinite(f.poseZeroPose.headingRad)).toBe(true);
      expect(f.poseZeroPose.matchedSegmentId).toBe('free_space');
    }

    // 2. Sensor Logger Multi-CSV Bundle
    const locCsv = [
      'time,seconds_elapsed,latitude,longitude,altitude,speed,bearing,horizontalAccuracy',
      `1700000000000,0.3,${baseLat},${baseLon},30,15.0,0.0,2.5`,
      `1700000001000,1.3,${baseLat + 15.0 / 111111.0},${baseLon},30,15.0,0.0,2.5`,
      `1700000002000,2.3,${baseLat + 30.0 / 111111.0},${baseLon},30,15.0,0.0,2.5`,
    ].join('\n');
    const accCsv = [
      'time,seconds_elapsed,x,y,z',
      ...Array.from({ length: 220 }, (_, i) => `${i},${((i + 1) * 0.01).toFixed(2)},0.0,0.1,9.81`),
    ].join('\n');
    const gyrCsv = [
      'time,seconds_elapsed,x,y,z',
      ...Array.from({ length: 220 }, (_, i) => `${i},${((i + 1) * 0.01).toFixed(2)},0.0,0.0,0.0`),
    ].join('\n');

    const bundleParsed = parseExternalLogBundle([
      { name: 'Location.csv', content: locCsv },
      { name: 'AccelerometerUncalibrated.csv', content: accCsv },
      { name: 'GyroscopeUncalibrated.csv', content: gyrCsv },
    ]);
    expect(bundleParsed.detectedFormat).toBe('sensor_logger_csv_bundle');
    expect(bundleParsed.gnssFixes.length).toBe(3);
    // Northbound bearing = 0° CW from North -> vy ≈ 15 m/s, y > 25 m
    expect(bundleParsed.gnssFixes[2]!.y).toBeGreaterThan(25.0);

    // 3. Google GNSS Logger Android `.txt` fixture (interleaved UncalAccel + FLP/GPS Fix in monotonic elapsedRealtimeNanos)
    const t0Utc = 1700000000000;
    const t0ElapsedNs = 50000000000; // 50,000 ms
    const gnssTxtLines: string[] = [
      '# Header: Google GNSS Logger v3.1',
      '# UncalAccel,utcTimeMillis,elapsedRealtimeNanos,UncalAccelXMps2,UncalAccelYMps2,UncalAccelZMps2,BiasXMps2,BiasYMps2,BiasZMps2,CalibrationAccuracy',
      '# UncalGyro,utcTimeMillis,elapsedRealtimeNanos,UncalGyroXRadPerSec,UncalGyroYRadPerSec,UncalGyroZRadPerSec,DriftXRadPerSec,DriftYRadPerSec,DriftZRadPerSec,CalibrationAccuracy',
      '# Fix,Provider,LatitudeDegrees,LongitudeDegrees,AltitudeMeters,SpeedMps,AccuracyMeters,BearingDegrees,UnixTimeMillis,SpeedAccuracyMps,BearingAccuracyDegrees,elapsedRealtimeNanos',
    ];
    for (let i = 1; i <= 260; i++) {
      const dtMs = i * 10;
      const utc = t0Utc + dtMs;
      const elNs = t0ElapsedNs + dtMs * 1_000_000;
      gnssTxtLines.push(`UncalAccel,${utc},${elNs},0.05,-0.02,9.80,0,0,0,3`);
      gnssTxtLines.push(`UncalGyro,${utc},${elNs},0.001,0.000,-0.001,0,0,0,3`);
      // Deliver Fix callback 380 ms after its hardware fix epoch `fixMs`
      if (dtMs >= 380 && (dtMs - 380) % 200 === 0 && dtMs - 380 <= 2000) {
        const fixMs = dtMs - 380;
        const lat = baseLat + (18.0 * (fixMs / 1000.0)) / 111111.0;
        gnssTxtLines.push(
          `Fix,GPS,${lat.toFixed(7)},${baseLon.toFixed(7)},25.0,18.0,2.2,0.0,${t0Utc + fixMs},0.25,1.5,${t0ElapsedNs + fixMs * 1_000_000}`
        );
      }
    }

    const parsedGoogle = parseExternalLog(gnssTxtLines.join('\n'), 'gnss_log_2026.txt');
    expect(parsedGoogle.detectedFormat).toBe('google_gnss_logger_txt');
    expect(parsedGoogle.gnssFixes.length).toBe(11);
    expect(parsedGoogle.gnssFixes[1]!.fixAgeMs).toBeCloseTo(380, 0);

    const googleReplay = runExternalLogReplay(parsedGoogle);
    const lastPose = googleReplay.frames[googleReplay.frames.length - 1]!.poseZeroPose;
    expect(Number.isFinite(lastPose.x)).toBe(true);
    expect(Number.isFinite(lastPose.y)).toBe(true);
    expect(lastPose.y).toBeGreaterThan(20.0);
  });

  it('validates real-world Haramain Highway field log (data/haramain_drive.txt) in both FLP and GPS modes without along-track lockout or teleports', () => {
    const fieldPath = path.resolve(process.cwd(), 'data/haramain_drive.txt');
    if (!fs.existsSync(fieldPath)) return;
    const rawTxt = fs.readFileSync(fieldPath, 'utf8');

    const flpLog = parseExternalLog(rawTxt, 'haramain_drive.txt', undefined, {
      gnssProvider: 'FLP',
      downsampleHighRateImu: true,
    });
    const gpsLog = parseExternalLog(rawTxt, 'haramain_drive.txt', undefined, {
      gnssProvider: 'GPS',
      downsampleHighRateImu: true,
    });

    expect(flpLog.availableProviders).toEqual(['FLP', 'GPS']);
    expect(flpLog.selectedProvider).toBe('FLP');
    expect(gpsLog.selectedProvider).toBe('GPS');
    expect(flpLog.gnssFixes.length).toBe(102);
    expect(gpsLog.gnssFixes.length).toBe(99);

    const medianOf = (vals: number[]) => {
      const s = [...vals].sort((a, b) => a - b);
      return s.length % 2 === 1
        ? s[s.length >> 1]!
        : 0.5 * (s[(s.length >> 1) - 1]! + s[s.length >> 1]!);
    };
    const flpAges = flpLog.gnssFixes.map((f) => f.fixAgeMs);
    const gpsAges = gpsLog.gnssFixes.map((f) => f.fixAgeMs);
    expect(medianOf(flpAges)).toBeCloseTo(139.1, 0);
    expect(Math.max(...flpAges)).toBeCloseTo(302.2, 0);
    expect(medianOf(gpsAges)).toBeCloseTo(115.0, 0);
    expect(Math.max(...gpsAges)).toBeCloseTo(175.4, 0);

    for (const log of [flpLog, gpsLog]) {
      const ds = runExternalLogReplay(log);
      expect(ds.frames.length).toBeGreaterThan(5900);

      // Also run PoseZeroEngine directly to verify internal consecutive-gating telemetry
      const diagEngine = new PoseZeroEngine();
      for (const f of ds.frames) {
        diagEngine.step({
          gnssFix: f.gnssArrived,
          imuBatch: f.imuBatchArrived,
          roadGraph: log.roadGraph,
          tNow: f.tMs,
        });
      }
      const snap = diagEngine.getDiagnosticSnapshot();
      expect(
        snap.gatedBreakdown.maxConsecutiveAlong,
        `${log.selectedProvider}: along-track Mahalanobis lockout`
      ).toBeLessThanOrEqual(2);

      const movingAbsAlongErrs: number[] = [];
      let maxMovingAbsAlongErrM = 0;
      let maxSingleFrameJumpM = 0;

      for (let i = 0; i < ds.frames.length; i++) {
        const f = ds.frames[i]!;
        expect(Number.isFinite(f.poseZeroPose.x)).toBe(true);
        expect(Number.isFinite(f.poseZeroPose.y)).toBe(true);
        expect(Number.isFinite(f.poseZeroPose.headingRad)).toBe(true);
        expect(Number.isFinite(f.poseZeroPose.speedMps)).toBe(true);

        if (i > 0 && f.tMs >= 1500) {
          const prev = ds.frames[i - 1]!.poseZeroPose;
          const jumpM = Math.hypot(f.poseZeroPose.x - prev.x, f.poseZeroPose.y - prev.y);
          if (jumpM > maxSingleFrameJumpM) maxSingleFrameJumpM = jumpM;
        }

        if (f.tMs > 18000 && f.groundTruth.speedMps > 0.5) {
          const err = computeFrameErrors(f.groundTruth, f.poseZeroPose);
          movingAbsAlongErrs.push(err.absAlongM);
          if (err.absAlongM > maxMovingAbsAlongErrM) {
            maxMovingAbsAlongErrM = err.absAlongM;
          }
        }
      }

      const p95MovingAlongM = percentile(movingAbsAlongErrs, 95);
      expect(
        p95MovingAlongM,
        `${log.selectedProvider}: P95 |along-track error| >= 3.0 m`
      ).toBeLessThan(3.0);
      expect(
        maxMovingAbsAlongErrM,
        `${log.selectedProvider}: max |along-track excursion| >= 5.0 m`
      ).toBeLessThan(5.0);
      expect(
        maxSingleFrameJumpM,
        `${log.selectedProvider}: max single-frame jump >= 0.8 m`
      ).toBeLessThan(0.8);

      // Verify 3D mount yaw locks during the calm gas-station highway merge (< 22.0 s)
      const frameAt22s = ds.frames.find((f) => f.tMs >= 22000)!;
      expect(frameAt22s.poseZeroPose.alignmentConfidence).toBeGreaterThan(0.9);
    }
  });

  it('validates real-world OpenStreetMap topological road graph & YawMapMatcher on Haramain drive (FLP & GPS)', () => {
    const fieldPath = path.resolve(process.cwd(), 'data/haramain_drive.txt');
    const osmPath = path.resolve(process.cwd(), 'data/real_osm_roads.json');
    if (!fs.existsSync(fieldPath) || !fs.existsSync(osmPath)) return;

    const rawTxt = fs.readFileSync(fieldPath, 'utf8');
    const rawOsm = fs.readFileSync(osmPath, 'utf8');

    for (const prov of ['FLP', 'GPS'] as const) {
      const parsed = parseExternalLogBundle(
        [
          { name: 'haramain_drive.txt', content: rawTxt },
          { name: 'real_osm_roads.json', content: rawOsm },
        ],
        { gnssProvider: prov, downsampleHighRateImu: true, enableMapMatching: true }
      );

      expect(parsed.isMapFree).toBe(false);
      const { stats } = buildOsmRoadGraph(rawOsm, parsed.originWgs84!);
      expect(stats.rawWayCount).toBe(52);
      expect(stats.rawNodeCount).toBe(329);
      expect(stats.sharedJunctionNodeCount).toBeGreaterThan(50);
      expect(parsed.roadGraph.segments.length).toBeGreaterThan(120);

      const segById = new Map(parsed.roadGraph.segments.map((s) => [s.id, s]));
      const ds = runExternalLogReplay(parsed);

      // 1. Compute budget < 1.50 ms P95 on 200+ real OSM segments
      const stepTimes = ds.frames.map((f) => f.poseZeroStepTimeMs);
      expect(percentile(stepTimes, 95)).toBeLessThan(1.5);

      // 2. Zero false snaps off motorway during 30..65s highway cruise beside frontage/residential roads
      const cruiseNonMotorway = ds.frames.filter(
        (f) =>
          f.tMs >= 30000 &&
          f.tMs <= 65000 &&
          segById.get(f.poseZeroPose.matchedSegmentId)?.highwayClass !== 'motorway'
      );
      expect(cruiseNonMotorway.length, `${prov}: false non-motorway snaps on cruise`).toBe(0);

      // 3. Exit ramp commit lead: Blue commits to `motorway_link` >= 4000 ms ahead of lagging Red
      const post60 = ds.frames.filter((f) => f.tMs >= 60000);
      const blueRampHit = post60.find(
        (f) => segById.get(f.poseZeroPose.matchedSegmentId)?.highwayClass === 'motorway_link'
      );
      const redRampHit = post60.find(
        (f) => segById.get(f.baselinePose.matchedSegmentId)?.highwayClass === 'motorway_link'
      );
      expect(blueRampHit).toBeDefined();
      expect(redRampHit).toBeDefined();
      expect(redRampHit!.tMs - blueRampHit!.tMs).toBeGreaterThan(4000);

      // 4. Clean post-curve transition onto `secondary` side street without backward bounce to `motorway_link`
      const firstSecondary = post60.find(
        (f) =>
          f.tMs >= 85000 &&
          segById.get(f.poseZeroPose.matchedSegmentId)?.highwayClass === 'secondary'
      );
      expect(firstSecondary).toBeDefined();
      const bounceBackFrames = post60.filter(
        (f) =>
          f.tMs > firstSecondary!.tMs &&
          segById.get(f.poseZeroPose.matchedSegmentId)?.highwayClass === 'motorway_link'
      );
      expect(bounceBackFrames.length, `${prov}: backward bounce onto motorway_link`).toBe(0);

      // 5. Visual & along-track continuity under full OSM map-matching
      let maxJumpM = 0;
      const movingAbsAlongs: number[] = [];
      for (let i = 1; i < ds.frames.length; i++) {
        const f = ds.frames[i]!;
        if (f.tMs >= 1500) {
          const prev = ds.frames[i - 1]!.poseZeroPose;
          maxJumpM = Math.max(
            maxJumpM,
            Math.hypot(f.poseZeroPose.x - prev.x, f.poseZeroPose.y - prev.y)
          );
        }
        if (f.tMs > 18000 && f.groundTruth.speedMps > 0.5) {
          movingAbsAlongs.push(computeFrameErrors(f.groundTruth, f.poseZeroPose).absAlongM);
        }
      }
      expect(maxJumpM, `${prov}: max 1-frame jump >= 0.80 m`).toBeLessThan(0.8);
      expect(percentile(movingAbsAlongs, 95), `${prov}: P95 |along| >= 3.0 m`).toBeLessThan(3.0);
    }
  });

  it('validates Rodrigues leveling rotation math across arbitrary 3D orientations including inverted', () => {
    const vectors = [
      { x: 0.3, y: -0.5, z: 0.8124 },
      { x: -0.7, y: 0.4, z: -0.5916 },
      { x: 0, y: 0, z: 1 },
      { x: 0, y: 0, z: -1 },
    ];
    for (const raw of vectors) {
      const n = Math.hypot(raw.x, raw.y, raw.z);
      const u = { x: raw.x / n, y: raw.y / n, z: raw.z / n };
      const R = buildLevelingRotation(u);
      expect(R[0] * u.x + R[1] * u.y + R[2] * u.z).toBeCloseTo(0, 10);
      expect(R[3] * u.x + R[4] * u.y + R[5] * u.z).toBeCloseTo(0, 10);
      expect(R[6] * u.x + R[7] * u.y + R[8] * u.z).toBeCloseTo(1, 10);
    }
  });

  it('verifies true linear Huber along-track R-inflation yields bounded constant asymptotic influence (not redescending)', () => {
    const evalAlongShift = (residualM: number): number => {
      const s: EkfState = { px: 100, py: 0, v: 25, psi: 0, ba: 0, bw: 0 };
      const P = createInitialCovariance(true);
      P[0] = 0.5;
      P[7] = 0.5;
      const raim = createInitialRaimState(true);
      raim.acceptedCount = 20;
      raim.movingFixCount = 20;
      const fix: GnssFix = {
        tFixMs: 5000,
        tArrivalMs: 5200,
        fixAgeMs: 200,
        x: 100 + residualM,
        y: 0,
        z: 0,
        horizontalAccuracyM: 1.5,
        vx: 25,
        vy: 0,
        speedAccuracyMps: 0.2,
      };
      updateEkfWithGnssInPlace(s, P, fix, 0.2, raim, GLOBAL_EKF_CONFIG, createEkfWorkspace());
      return s.px - 100;
    };

    // For large isolated outliers (20 m vs 200 m), true Huber influence approaches a positive finite asymptote
    // (whereas quadratic redescending inflation would decay ~10x toward 0).
    const shift20 = evalAlongShift(20.0);
    const shift200 = evalAlongShift(200.0);
    expect(shift20).toBeGreaterThan(0.5);
    expect(shift200).toBeGreaterThan(shift20 * 0.95);
    expect(shift200).toBeLessThan(shift20 * 1.25);
  });

  it('verifies FLU specific-force pitch-dive sign (f = a - g: nose-down braking adds -g*sin(theta) to f_x)', () => {
    const phys = new PhysicsGenerator('hard_braking_exit_gore');
    // During hard -4.0 m/s^2 braking (t = 8.0 s), nose dives theta = +2.0 deg > 0
    const gt = phys.evaluateAt(8000);
    const thetaRad = -CHASSIS_PITCH_RAD_PER_MPS2 * gt.longitudinalAccelMps2;
    expect(gt.longitudinalAccelMps2).toBeCloseTo(-4.0, 6);
    expect(thetaRad).toBeGreaterThan(0);
    const expectedFx = gt.longitudinalAccelMps2 * Math.cos(thetaRad) - GRAVITY_MPS2 * Math.sin(thetaRad);
    const expectedFz = gt.longitudinalAccelMps2 * Math.sin(thetaRad) + GRAVITY_MPS2 * Math.cos(thetaRad);
    expect(gt.fxV).toBeCloseTo(expectedFx, 10);
    expect(gt.fzV).toBeCloseTo(expectedFz, 10);
    // Gravity leakage -g*sin(2 deg) ~= -0.342 m/s^2 has the SAME sign as braking (makes fxV more negative)
    expect(gt.fxV).toBeLessThan(gt.longitudinalAccelMps2 - 0.30);
  });

  it('verifies HMM candidate transition rows are explicitly normalized to 1.0 even under high-rate hazard clamping', () => {
    const matcher = new YawMapMatcher();
    const graph = createSharedRoadGraph();
    // Initialize near gore on mainline_west, then step across fork with large dtSec = 0.20 s to stress clamping
    matcher.update(graph, { x: 345, y: 0 }, 0, 20, 0, 0.05);
    matcher.update(graph, { x: 350, y: 0 }, -0.05, 20, -0.35, 0.20);
    expect(matcher.getLastMaxRowSumError()).toBeLessThan(1e-12);
    matcher.update(graph, { x: 358, y: -1.5 }, -0.20, 18.8, -0.35, 0.20);
    expect(matcher.getLastMaxRowSumError()).toBeLessThan(1e-12);
  });

  it('verifies instance-scoped EKF scratch workspaces guarantee reentrancy across interleaved engines', () => {
    const graph = createSharedRoadGraph();
    const s1 = new SyntheticCorruptor().generate('hard_braking_exit_gore', 42);
    const s2 = new SyntheticCorruptor().generate('narrow_exit_turn', 1337);

    const runSingle = (stream: ReturnType<SyntheticCorruptor['generate']>, durMs: number) => {
      const eng = new PoseZeroEngine();
      let gIdx = 0;
      let iIdx = 0;
      let lastPose = eng.step({ gnssFix: null, imuBatch: null, roadGraph: graph, tNow: 0 });
      for (let t = 100; t <= durMs; t += 100) {
        const samples: ImuSample[] = [];
        while (iIdx < stream.imuBatches.length && stream.imuBatches[iIdx]!.tDeliveryMs <= t) {
          samples.push(...stream.imuBatches[iIdx++]!.samples);
        }
        let fix: GnssFix | null = null;
        while (gIdx < stream.gnssFixes.length && stream.gnssFixes[gIdx]!.tArrivalMs <= t) {
          fix = stream.gnssFixes[gIdx++]!;
        }
        lastPose = eng.step({
          gnssFix: fix,
          imuBatch: samples.length > 0 ? { tDeliveryMs: t, samples } : null,
          roadGraph: graph,
          tNow: t,
        });
      }
      return lastPose;
    };

    const refA = runSingle(s1, 10000);
    const refB = runSingle(s2, 10000);

    // Interleave both engines tick-by-tick
    const engA = new PoseZeroEngine();
    const engB = new PoseZeroEngine();
    let gA = 0, iA = 0, gB = 0, iB = 0;
    let outA = engA.step({ gnssFix: null, imuBatch: null, roadGraph: graph, tNow: 0 });
    let outB = engB.step({ gnssFix: null, imuBatch: null, roadGraph: graph, tNow: 0 });
    for (let t = 100; t <= 10000; t += 100) {
      const sampA: ImuSample[] = [];
      while (iA < s1.imuBatches.length && s1.imuBatches[iA]!.tDeliveryMs <= t) sampA.push(...s1.imuBatches[iA++]!.samples);
      let fixA: GnssFix | null = null;
      while (gA < s1.gnssFixes.length && s1.gnssFixes[gA]!.tArrivalMs <= t) fixA = s1.gnssFixes[gA++]!;
      outA = engA.step({ gnssFix: fixA, imuBatch: sampA.length > 0 ? { tDeliveryMs: t, samples: sampA } : null, roadGraph: graph, tNow: t });

      const sampB: ImuSample[] = [];
      while (iB < s2.imuBatches.length && s2.imuBatches[iB]!.tDeliveryMs <= t) sampB.push(...s2.imuBatches[iB++]!.samples);
      let fixB: GnssFix | null = null;
      while (gB < s2.gnssFixes.length && s2.gnssFixes[gB]!.tArrivalMs <= t) fixB = s2.gnssFixes[gB++]!;
      outB = engB.step({ gnssFix: fixB, imuBatch: sampB.length > 0 ? { tDeliveryMs: t, samples: sampB } : null, roadGraph: graph, tNow: t });
    }

    expect(Object.is(outA.x, refA.x)).toBe(true);
    expect(Object.is(outA.y, refA.y)).toBe(true);
    expect(Object.is(outA.headingRad, refA.headingRad)).toBe(true);
    expect(Object.is(outB.x, refB.x)).toBe(true);
    expect(Object.is(outB.y, refB.y)).toBe(true);
    expect(Object.is(outB.headingRad, refB.headingRad)).toBe(true);
  });

  it('passes all 13 synthetic accuracy gates + 2 systems checks across 10 development seeds with a single global config', () => {
    const runsByScenario = new Map<
      ScenarioId,
      {
        poseZero: ReturnType<typeof evaluateEngineKpis>[];
        baseline: ReturnType<typeof evaluateEngineKpis>[];
      }
    >();

    const globalStepTimesMs: number[] = [];

    for (const scenarioId of SINGLE_RATE_SCENARIOS) {
      const pzList: ReturnType<typeof evaluateEngineKpis>[] = [];
      const baseList: ReturnType<typeof evaluateEngineKpis>[] = [];

      for (const seed of DEV_SEEDS) {
        const dataset = runScenarioReplay(scenarioId, seed);
        pzList.push(evaluateEngineKpis(dataset, 'poseZero'));
        baseList.push(evaluateEngineKpis(dataset, 'baseline'));
        for (const f of dataset.frames) {
          globalStepTimesMs.push(f.poseZeroStepTimeMs);
        }
      }
      runsByScenario.set(scenarioId, { poseZero: pzList, baseline: baseList });
    }

    // 1. Steady Highway
    const s1Pz = runsByScenario.get('steady_highway')!.poseZero;
    const s1Base = runsByScenario.get('steady_highway')!.baseline;
    const kpi1MeanAlong = s1Pz.reduce((a, b) => a + b.p95AlongM, 0) / s1Pz.length;
    const kpi1AbsAlongWorst = Math.max(...s1Pz.map((x) => x.p95AlongM));
    const kpi1CrossWorst = Math.max(...s1Pz.map((x) => x.p95CrossM));
    const kpi1BaseAlongAvg = s1Base.reduce((a, b) => a + b.p95AlongM, 0) / s1Base.length;
    const kpi1Pass =
      kpi1MeanAlong < 1.5 && kpi1AbsAlongWorst < 2.75 && kpi1CrossWorst < 0.5;

    // 2. Hard Braking to Exit Gore (2 deg Pitch Dive + Vibration + AR(1) Drift)
    const s2Pz = runsByScenario.get('hard_braking_exit_gore')!.poseZero;
    const s2Base = runsByScenario.get('hard_braking_exit_gore')!.baseline;
    const kpi2MeanOver = s2Pz.reduce((a, b) => a + b.maxOvershootM, 0) / s2Pz.length;
    const kpi2MeanLag = s2Pz.reduce((a, b) => a + b.maxLagM, 0) / s2Pz.length;
    const kpi2AbsOverWorst = Math.max(...s2Pz.map((x) => x.maxOvershootM));
    const kpi2AbsLagWorst = Math.max(...s2Pz.map((x) => x.maxLagM));
    const kpi2BaseLagAvg = s2Base.reduce((a, b) => a + b.maxLagM, 0) / s2Base.length;
    const kpi2Pass =
      kpi2MeanOver <= 1.0 &&
      kpi2MeanLag <= 1.5 &&
      kpi2AbsOverWorst <= 2.35 &&
      kpi2AbsLagWorst <= 2.95;

    // 3. Narrow Exit Turn (12 deg) — signed commit relative to physical gore node (posterior >= 0.70)
    const s3Pz = runsByScenario.get('narrow_exit_turn')!.poseZero;
    const s3Base = runsByScenario.get('narrow_exit_turn')!.baseline;
    const kpi3CommitMin = Math.min(...s3Pz.map((x) => x.rampCommitMs));
    const kpi3CommitWorst = Math.max(...s3Pz.map((x) => x.rampCommitMs));
    const kpi3TurnWorst = Math.max(...s3Pz.map((x) => x.turnCommitAndAlignMs));
    const kpi3BaseTurnAvg =
      s3Base.reduce((a, b) => a + Math.min(9999, b.turnCommitAndAlignMs), 0) / s3Base.length;
    const kpi3Pass = kpi3CommitMin >= 0 && kpi3TurnWorst < 250.0;

    // 4. Parallel Service + 12m Step Multipath
    const s4Pz = runsByScenario.get('parallel_service_multipath')!.poseZero;
    const kpi4FalseSnapsTotal = s4Pz.reduce((a, b) => a + b.serviceRoadFalseSnaps, 0);
    const kpi4Pass = kpi4FalseSnapsTotal === 0;

    // 5. Tunnel Outage (5s Blackout)
    const s5Pz = runsByScenario.get('gps_tunnel_outage')!.poseZero;
    const s5Base = runsByScenario.get('gps_tunnel_outage')!.baseline;
    const kpi5TunnelEndWorst = Math.max(...s5Pz.map((x) => x.tunnelEndAlongM));
    const kpi5BaseEndAvg = s5Base.reduce((a, b) => a + b.tunnelEndAlongM, 0) / s5Base.length;
    const kpi5Pass = kpi5TunnelEndWorst < 3.5;

    // 6. Lane Change Near Fork (False-Positive Exit Avoidance)
    const s6Pz = runsByScenario.get('false_exit_lane_change')!.poseZero;
    const kpi6FalseExitCommits = s6Pz.reduce((a, b) => a + b.exitRampFalseCommits, 0);
    const kpi6Pass = kpi6FalseExitCommits === 0;

    // 7. Gradual Multipath Ramp (0->12m) + 4 deg Corrupt Course
    const s7Pz = runsByScenario.get('gradual_multipath_ramp')!.poseZero;
    const kpi7FalseSnapsTotal = s7Pz.reduce((a, b) => a + b.serviceRoadFalseSnaps, 0);
    const kpi7Pass = kpi7FalseSnapsTotal === 0;

    // 8. Tunnel Exit Re-Acquisition Continuity (< 0.55 m single-frame jump)
    const kpi8MaxJumpWorst = Math.max(...s5Pz.map((x) => x.maxPostTunnelJumpM));
    const kpi8BaseJumpAvg =
      s5Base.reduce((a, b) => a + b.maxPostTunnelJumpM, 0) / s5Base.length;
    const kpi8Pass = kpi8MaxJumpWorst < 0.55;

    // 9. Short Curved Tunnel Exit (2.5s Blackout + ~4.0m True Cross-Track Drift Recovery)
    const s9Pz = runsByScenario.get('short_tunnel_cross_drift')!.poseZero;
    const kpi9ExitCrossAvg =
      s9Pz.reduce((a, b) => a + b.shortTunnelExitCrossM, 0) / s9Pz.length;
    const kpi9Post3sCrossWorst = Math.max(...s9Pz.map((x) => x.shortTunnelPost3sCrossM));
    const kpi9Pass = kpi9Post3sCrossWorst < 1.0;

    // 10. Traffic Light Full Stop (6.0s v=0) + 90 deg Right Turn
    const s10Pz = runsByScenario.get('traffic_light_stop_turn')!.poseZero;
    const s10Base = runsByScenario.get('traffic_light_stop_turn')!.baseline;
    const kpi10AllFinite = s10Pz.every((x) => x.hasFiniteOutputs);
    const kpi10StopPosWorst = Math.max(...s10Pz.map((x) => x.stationaryPosDriftM));
    const kpi10StopPsiWorst = Math.max(...s10Pz.map((x) => x.stationaryHeadingDriftDeg));
    const kpi10TurnAlignWorst = Math.max(...s10Pz.map((x) => x.intersectionTurnAlignMs));
    const kpi10BaseTurnAvg =
      s10Base.reduce((a, b) => a + Math.min(9999, b.intersectionTurnAlignMs), 0) / s10Base.length;
    const kpi10Pass =
      kpi10AllFinite &&
      kpi10StopPosWorst < 0.4 &&
      kpi10StopPsiWorst < 2.0 &&
      kpi10TurnAlignWorst < 300.0;

    // 11. Late Exit Swerve (15m Past Gore Apex) — SIGNED commit relative to physical divider crossing (posterior >= 0.70)
    // Negative signed times are flagged as pre-divider anticipation and penalized symmetrically via |signed| < 450 ms
    // (never clamped to 0 ms); pre-swerve commits (< swerveStartMs + 100 ms) strictly fail.
    const s11Pz = runsByScenario.get('late_exit_swerve')!.poseZero;
    const s11Base = runsByScenario.get('late_exit_swerve')!.baseline;
    const kpi11SwerveCommitMin = Math.min(...s11Pz.map((x) => x.lateSwerveCommitMs));
    const kpi11SwerveCommitMax = Math.max(...s11Pz.map((x) => x.lateSwerveCommitMs));
    const kpi11SwerveCommitAbsWorst = Math.max(...s11Pz.map((x) => Math.abs(x.lateSwerveCommitMs)));
    const kpi11FromSwerveMin = Math.min(...s11Pz.map((x) => x.lateSwerveFromSwerveStartMs));
    const kpi11BaseCommitAvg =
      s11Base.reduce((a, b) => a + Math.min(9999, b.lateSwerveCommitMs), 0) / s11Base.length;
    const kpi11Pass = kpi11FromSwerveMin >= 100.0 && kpi11SwerveCommitAbsWorst < 450.0;

    // 12. Multi-Rate Invariance (Render 30/60/120 Hz x IMU 50/100 Hz across Scenarios 2, 3, 6)
    const renderRates = [30, 60, 120] as const;
    const imuRates = [50, 100] as const;
    let kpi12AllPass = true;
    let kpi12MaxCommitSpreadMs = 0;

    for (const seed of DEV_SEEDS) {
      for (const imuRateHz of imuRates) {
        const s3CommitsAcrossRender: number[] = [];
        for (const renderRateHz of renderRates) {
          const r2 = evaluateEngineKpis(
            runScenarioReplay('hard_braking_exit_gore', seed, { renderRateHz, imuRateHz }),
            'poseZero'
          );
          const r3 = evaluateEngineKpis(
            runScenarioReplay('narrow_exit_turn', seed, { renderRateHz, imuRateHz }),
            'poseZero'
          );
          const r6 = evaluateEngineKpis(
            runScenarioReplay('false_exit_lane_change', seed, { renderRateHz, imuRateHz }),
            'poseZero'
          );
          if (!r2.passed || !r3.passed || !r6.passed) {
            kpi12AllPass = false;
          }
          s3CommitsAcrossRender.push(r3.rampCommitMs);
        }
        const spread =
          Math.max(...s3CommitsAcrossRender) - Math.min(...s3CommitsAcrossRender);
        if (spread > kpi12MaxCommitSpreadMs) {
          kpi12MaxCommitSpreadMs = spread;
        }
      }
    }
    const kpi12Pass = kpi12AllPass && kpi12MaxCommitSpreadMs < 100.0;

    // 13. Mid-Drive Cradle Bump (+15 deg Mount Yaw Shift)
    const s13Pz = runsByScenario.get('mid_drive_cradle_bump')!.poseZero;
    const s13Base = runsByScenario.get('mid_drive_cradle_bump')!.baseline;
    const kpi13YawErrWorst = Math.max(...s13Pz.map((x) => x.cradleBumpYawErrDeg));
    const kpi13AbsOverWorst = Math.max(...s13Pz.map((x) => x.postBumpMaxOvershootM));
    const kpi13MeanLag = s13Pz.reduce((a, b) => a + b.postBumpMaxLagM, 0) / s13Pz.length;
    const kpi13AbsLagWorst = Math.max(...s13Pz.map((x) => x.postBumpMaxLagM));
    const kpi13BaseLagAvg =
      s13Base.reduce((a, b) => a + b.postBumpMaxLagM, 0) / s13Base.length;
    const kpi13Pass =
      kpi13YawErrWorst < 6.0 &&
      kpi13AbsOverWorst <= 1.2 &&
      kpi13MeanLag <= 1.5 &&
      kpi13AbsLagWorst <= 2.8;

    // Systems Check A: Compute Budget (P95 step() < 1.5 ms) — NOT counted as an accuracy KPI
    const sysP95StepMs = percentile(globalStepTimesMs, 95);
    const sysComputePass = sysP95StepMs < 1.5;

    // Systems Check B: Bitwise Determinism — NOT counted as an accuracy KPI
    const detRunA = runScenarioReplay('short_tunnel_cross_drift', 42);
    const detRunB = runScenarioReplay('short_tunnel_cross_drift', 42);
    let sysDeterminismPass = detRunA.frames.length === detRunB.frames.length;
    for (let i = 0; i < detRunA.frames.length && sysDeterminismPass; i++) {
      const pa = detRunA.frames[i]!.poseZeroPose;
      const pb = detRunB.frames[i]!.poseZeroPose;
      if (
        !Object.is(pa.x, pb.x) ||
        !Object.is(pa.y, pb.y) ||
        !Object.is(pa.headingRad, pb.headingRad) ||
        !Object.is(pa.speedMps, pb.speedMps) ||
        pa.matchedSegmentId !== pb.matchedSegmentId
      ) {
        sysDeterminismPass = false;
      }
    }

    const accuracyRows = [
      {
        check: 'S1. Steady Highway (100 km/h)',
        threshold: 'Mean<1.5 (Max<2.75), Cr<0.5',
        baseline: `Along ${kpi1BaseAlongAvg.toFixed(2)}m`,
        poseZero: `Mean ${kpi1MeanAlong.toFixed(2)}m (Max ${kpi1AbsAlongWorst.toFixed(2)}), Cr ${kpi1CrossWorst.toFixed(2)}m`,
        status: kpi1Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S2. Hard Braking (2° Pitch Dive)',
        threshold: 'Mean <=1.0/1.5m (Max<=2.35/2.95)',
        baseline: `Lag ${kpi2BaseLagAvg.toFixed(2)}m`,
        poseZero: `Mean ${kpi2MeanOver.toFixed(2)}/${kpi2MeanLag.toFixed(2)}m (Max ${kpi2AbsOverWorst.toFixed(2)}/${kpi2AbsLagWorst.toFixed(2)})`,
        status: kpi2Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S3. Narrow Exit Turn (12 deg)',
        threshold: `0 <= Commit,Align < 250ms (p>=${MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD})`,
        baseline: `${kpi3BaseTurnAvg.toFixed(0)} ms`,
        poseZero: `Commit [${kpi3CommitMin.toFixed(0)},${kpi3CommitWorst.toFixed(0)}]ms, Align ${kpi3TurnWorst.toFixed(0)}ms`,
        status: kpi3Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S4. Parallel Service + 12m Step MP',
        threshold: '0 false snaps',
        baseline: 'Corridor Hysteresis',
        poseZero: `${kpi4FalseSnapsTotal} false snaps`,
        status: kpi4Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S5. Tunnel Outage (5s Blackout)',
        threshold: 'Along < 3.5m @ tunnel end',
        baseline: `Along ${kpi5BaseEndAvg.toFixed(1)}m`,
        poseZero: `Along ${kpi5TunnelEndWorst.toFixed(2)}m`,
        status: kpi5Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S6. Lane Change Near Fork',
        threshold: '0 false exit_ramp commits',
        baseline: '0 false commits',
        poseZero: `${kpi6FalseExitCommits} false commits`,
        status: kpi6Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S7. Gradual MP Ramp + 4° Course',
        threshold: '0 false snaps to service_road',
        baseline: 'Corridor Hysteresis',
        poseZero: `${kpi7FalseSnapsTotal} false snaps`,
        status: kpi7Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S8. Tunnel Exit Continuity',
        threshold: 'Max 1-frame step < 0.55 m',
        baseline: `${kpi8BaseJumpAvg.toFixed(2)} m/frame`,
        poseZero: `${kpi8MaxJumpWorst.toFixed(3)} m/frame`,
        status: kpi8Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S9. Short Tunnel (2.5s) + 4m Drift',
        threshold: 'No deadlock; Cross < 1.0m @ +3s',
        baseline: `Exit ~${kpi9ExitCrossAvg.toFixed(1)}m offset`,
        poseZero: `Exit ${kpi9ExitCrossAvg.toFixed(2)}m -> ${kpi9Post3sCrossWorst.toFixed(2)}m`,
        status: kpi9Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S10. Stop (6s ZUPT) + 90° Turn',
        threshold: 'Pos<0.4m, Ψ<2°, Turn<300ms',
        baseline: `Turn ${kpi10BaseTurnAvg.toFixed(0)} ms`,
        poseZero: `${kpi10StopPosWorst.toFixed(2)}m, ${kpi10StopPsiWorst.toFixed(2)}°, ${kpi10TurnAlignWorst.toFixed(0)}ms`,
        status: kpi10Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S11. Late Exit Swerve (+15m Gore)',
        threshold: `Post-swerve, |Signed| < 450ms (p>=${MAP_MATCH_COMMIT_POSTERIOR_THRESHOLD})`,
        baseline: `+${kpi11BaseCommitAvg.toFixed(0)} ms`,
        poseZero: `Signed [${kpi11SwerveCommitMin >= 0 ? '+' : ''}${kpi11SwerveCommitMin.toFixed(0)}, ${kpi11SwerveCommitMax >= 0 ? '+' : ''}${kpi11SwerveCommitMax.toFixed(0)}]ms${kpi11SwerveCommitMin < 0 ? ' (PRE-DIV)' : ''}`,
        status: kpi11Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S12. Multi-Rate (30/60/120 & 50/100)',
        threshold: 'All pass; S3 spread < 100 ms',
        baseline: 'N/A',
        poseZero: `Pass=${kpi12AllPass}, Spread ${kpi12MaxCommitSpreadMs.toFixed(1)}ms`,
        status: kpi12Pass ? 'PASS' : 'FAIL',
      },
      {
        check: 'S13. Cradle Bump (+15° Mid-Drive)',
        threshold: 'Yaw<6°, Over<=1.2, MeanLag<=1.5',
        baseline: `Lag ${kpi13BaseLagAvg.toFixed(1)}m`,
        poseZero: `Err ${kpi13YawErrWorst.toFixed(1)}°, Ov ${kpi13AbsOverWorst.toFixed(2)}m, Lg ${kpi13MeanLag.toFixed(2)}m (Max ${kpi13AbsLagWorst.toFixed(2)})`,
        status: kpi13Pass ? 'PASS' : 'FAIL',
      },
    ];

    const line = '─'.repeat(128);
    console.log('\n' + line);
    console.log(
      ' POSEZERO DEVELOPMENT-SEED ACCURACY GATES (13 Scenarios, 10 Dev Seeds: ' +
        DEV_SEEDS.join(', ') +
        ')'
    );
    console.log(line);
    console.log(
      ' ' +
        'Accuracy Scenario Gate'.padEnd(36) +
        '│ ' +
        'Gate Threshold'.padEnd(35) +
        '│ ' +
        'NaiveBaseline (25m/3f)'.padEnd(22) +
        '│ ' +
        'PoseZero'.padEnd(32) +
        '│ Status'
    );
    console.log(line);
    for (const r of accuracyRows) {
      console.log(
        ' ' +
          r.check.padEnd(36) +
          '│ ' +
          r.threshold.padEnd(35) +
          '│ ' +
          r.baseline.padEnd(22) +
          '│ ' +
          r.poseZero.padEnd(32) +
          '│ ' +
          r.status
      );
    }
    console.log(line);
    console.log(
      ` Systems Checks (separate from accuracy): Compute P95=${sysP95StepMs.toFixed(3)}ms (<1.50ms: ${sysComputePass ? 'PASS' : 'FAIL'}) | Bitwise Determinism=${sysDeterminismPass ? 'PASS' : 'FAIL'}`
    );
    console.log(line + '\n');

    expect(
      kpi1Pass,
      `S1 failed: meanAlong=${kpi1MeanAlong}, absAlong=${kpi1AbsAlongWorst}, cross=${kpi1CrossWorst}`
    ).toBe(true);
    expect(
      kpi2Pass,
      `S2 failed: meanOver=${kpi2MeanOver}, meanLag=${kpi2MeanLag}, absOver=${kpi2AbsOverWorst}, absLag=${kpi2AbsLagWorst}`
    ).toBe(true);
    expect(kpi3Pass, `S3 failed: commitMin=${kpi3CommitMin}, turnWorst=${kpi3TurnWorst}`).toBe(true);
    expect(kpi4Pass, `S4 failed: falseSnaps=${kpi4FalseSnapsTotal}`).toBe(true);
    expect(kpi5Pass, `S5 failed: tunnelEndAlongM=${kpi5TunnelEndWorst}`).toBe(true);
    expect(kpi6Pass, `S6 failed: falseExitCommits=${kpi6FalseExitCommits}`).toBe(true);
    expect(kpi7Pass, `S7 failed: gradualRampFalseSnaps=${kpi7FalseSnapsTotal}`).toBe(true);
    expect(kpi8Pass, `S8 failed: maxPostTunnelJumpM=${kpi8MaxJumpWorst}`).toBe(true);
    expect(kpi9Pass, `S9 failed: shortTunnelPost3sCrossM=${kpi9Post3sCrossWorst}`).toBe(true);
    expect(
      kpi10Pass,
      `S10 failed: finite=${kpi10AllFinite}, posDrift=${kpi10StopPosWorst}, psiDrift=${kpi10StopPsiWorst}, turnAlign=${kpi10TurnAlignWorst}`
    ).toBe(true);
    expect(
      kpi11Pass,
      `S11 failed: fromSwerveMin=${kpi11FromSwerveMin}, signedRange=[${kpi11SwerveCommitMin}, ${kpi11SwerveCommitMax}]`
    ).toBe(true);
    expect(
      kpi12Pass,
      `S12 failed: allPass=${kpi12AllPass}, spread=${kpi12MaxCommitSpreadMs}`
    ).toBe(true);
    expect(
      kpi13Pass,
      `S13 failed: yawErr=${kpi13YawErrWorst}, absOver=${kpi13AbsOverWorst}, meanLag=${kpi13MeanLag}, absLag=${kpi13AbsLagWorst}`
    ).toBe(true);
    expect(sysComputePass, `Systems compute check failed: p95StepMs=${sysP95StepMs}`).toBe(true);
    expect(sysDeterminismPass, 'Systems determinism check failed').toBe(true);
  }, 30000);

  it('evaluates 20 fresh held-out synthetic seeds (1001..1020, strictly disjoint from dev seeds) and reports honest pass/fail rates', () => {
    const devSet = new Set<number>(DEV_SEEDS);
    for (const s of HELD_OUT_SEEDS) {
      expect(devSet.has(s), `Held-out seed ${s} overlaps DEV_SEEDS`).toBe(false);
    }

    const heldScenarios: readonly ScenarioId[] = [
      'steady_highway',
      'hard_braking_exit_gore',
      'narrow_exit_turn',
      'parallel_service_multipath',
      'gps_tunnel_outage',
      'false_exit_lane_change',
      'gradual_multipath_ramp',
      'tunnel_reacquisition_continuity',
      'short_tunnel_cross_drift',
      'traffic_light_stop_turn',
      'late_exit_swerve',
      'mid_drive_cradle_bump',
    ];

    const summaryLines: string[] = [];
    let totalRuns = 0;
    let totalPassed = 0;
    let safetyFailures = 0; // S4, S6, S7 false snaps/commits or NaN

    for (const scenarioId of heldScenarios) {
      const results = HELD_OUT_SEEDS.map((seed) =>
        evaluateEngineKpis(runScenarioReplay(scenarioId, seed), 'poseZero')
      );
      const passCount = results.filter((r) => r.passed).length;
      totalRuns += results.length;
      totalPassed += passCount;

      let detail = '';
      if (scenarioId === 'steady_highway') {
        const meanA = results.reduce((a, b) => a + b.p95AlongM, 0) / results.length;
        const maxA = Math.max(...results.map((r) => r.p95AlongM));
        const maxC = Math.max(...results.map((r) => r.p95CrossM));
        detail = `Mean ${meanA.toFixed(2)}m, Max ${maxA.toFixed(2)}m, CrMax ${maxC.toFixed(2)}m`;
      } else if (scenarioId === 'hard_braking_exit_gore') {
        const meanO = results.reduce((a, b) => a + b.maxOvershootM, 0) / results.length;
        const meanL = results.reduce((a, b) => a + b.maxLagM, 0) / results.length;
        const maxO = Math.max(...results.map((r) => r.maxOvershootM));
        const maxL = Math.max(...results.map((r) => r.maxLagM));
        detail = `Mean ${meanO.toFixed(2)}/${meanL.toFixed(2)}m, Max ${maxO.toFixed(2)}/${maxL.toFixed(2)}m`;
      } else if (scenarioId === 'narrow_exit_turn') {
        const minC = Math.min(...results.map((r) => r.rampCommitMs));
        const maxT = Math.max(...results.map((r) => r.turnCommitAndAlignMs));
        detail = `SignedCommit [${minC.toFixed(0)}, ${Math.max(...results.map((r) => r.rampCommitMs)).toFixed(0)}]ms, AlignMax ${maxT.toFixed(0)}ms`;
      } else if (scenarioId === 'parallel_service_multipath' || scenarioId === 'gradual_multipath_ramp') {
        const snaps = results.reduce((a, b) => a + b.serviceRoadFalseSnaps, 0);
        safetyFailures += snaps;
        detail = `${snaps} false service_road snaps`;
      } else if (scenarioId === 'gps_tunnel_outage') {
        const meanT = results.reduce((a, b) => a + b.tunnelEndAlongM, 0) / results.length;
        const maxT = Math.max(...results.map((r) => r.tunnelEndAlongM));
        detail = `TunnelEnd Mean ${meanT.toFixed(2)}m, Max ${maxT.toFixed(2)}m`;
      } else if (scenarioId === 'false_exit_lane_change') {
        const commits = results.reduce((a, b) => a + b.exitRampFalseCommits, 0);
        safetyFailures += commits;
        detail = `${commits} false exit_ramp commits`;
      } else if (scenarioId === 'tunnel_reacquisition_continuity') {
        const maxJ = Math.max(...results.map((r) => r.maxPostTunnelJumpM));
        detail = `MaxJump ${maxJ.toFixed(3)} m/frame`;
      } else if (scenarioId === 'short_tunnel_cross_drift') {
        const maxC = Math.max(...results.map((r) => r.shortTunnelPost3sCrossM));
        detail = `Post-3s CrossMax ${maxC.toFixed(2)}m`;
      } else if (scenarioId === 'traffic_light_stop_turn') {
        const maxP = Math.max(...results.map((r) => r.stationaryPosDriftM));
        const maxPsi = Math.max(...results.map((r) => r.stationaryHeadingDriftDeg));
        const maxA = Math.max(...results.map((r) => r.intersectionTurnAlignMs));
        detail = `Stop ${maxP.toFixed(2)}m / ${maxPsi.toFixed(2)}°, TurnMax ${maxA.toFixed(0)}ms`;
      } else if (scenarioId === 'late_exit_swerve') {
        const minS = Math.min(...results.map((r) => r.lateSwerveCommitMs));
        const maxS = Math.max(...results.map((r) => r.lateSwerveCommitMs));
        const minSw = Math.min(...results.map((r) => r.lateSwerveFromSwerveStartMs));
        detail = `SignedVsDiv [${minS >= 0 ? '+' : ''}${minS.toFixed(0)}, ${maxS >= 0 ? '+' : ''}${maxS.toFixed(0)}]ms${minS < 0 ? ' (PRE-DIV)' : ''} (post-swerve >= +${minSw.toFixed(0)}ms)`;
      } else if (scenarioId === 'mid_drive_cradle_bump') {
        const maxY = Math.max(...results.map((r) => r.cradleBumpYawErrDeg));
        const maxO = Math.max(...results.map((r) => r.postBumpMaxOvershootM));
        const maxL = Math.max(...results.map((r) => r.postBumpMaxLagM));
        detail = `YawMax ${maxY.toFixed(1)}°, OverMax ${maxO.toFixed(2)}m, LagMax ${maxL.toFixed(2)}m`;
      }

      if (results.some((r) => !r.hasFiniteOutputs)) safetyFailures += 1;
      summaryLines.push(
        ` ${scenarioId.padEnd(32)}│ ${String(passCount).padStart(2)} / ${results.length} (${((100 * passCount) / results.length).toFixed(0).padStart(3)}%) │ ${detail}`
      );
    }

    const sep = '─'.repeat(108);
    console.log('\n' + sep);
    console.log(' POSEZERO HELD-OUT SYNTHETIC VERIFICATION (20 Fresh Disjoint Seeds: 1001..1020)');
    console.log(sep);
    for (const l of summaryLines) console.log(l);
    console.log(sep);
    console.log(
      ` Overall Held-Out Pass Rate: ${totalPassed} / ${totalRuns} (${((100 * totalPassed) / totalRuns).toFixed(1)}%) | Safety/NaN/False-Snap Violations: ${safetyFailures}`
    );
    console.log(sep + '\n');

    expect(safetyFailures, 'Held-out seeds had false snaps, false exit commits, or non-finite outputs').toBe(0);
    expect(totalPassed / totalRuns, 'Overall held-out synthetic pass rate below 90%').toBeGreaterThanOrEqual(0.90);
  }, 45000);
});

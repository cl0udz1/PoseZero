import type {
  GroundTruthState,
  Mat3,
  ScenarioDefinition,
  ScenarioId,
  Vec3,
} from '../types/index.ts';
import {
  EXIT_ENTRY_ARC_LEN_M,
  EXIT_ENTRY_RADIUS_M,
  EXIT_RAMP_ANGLE_RAD,
  INTERSECTION_STOP_POINT,
  INTERSECTION_TURN_ARC_LEN_M,
  INTERSECTION_TURN_RADIUS_M,
  SURVEYED_GORE_POINT,
  TUNNEL_ARC_LEN_M,
  TUNNEL_CURVE_RADIUS_M,
  TUNNEL_START_X,
} from './roadGraph.ts';

export const GRAVITY_MPS2 = 9.80665;
/** Realistic passenger-car suspension pitch compliance: 0.5 deg nose-dive per m/s^2 of braking */
export const CHASSIS_PITCH_RAD_PER_MPS2 = (0.5 * Math.PI) / 180.0;

const KMH_100 = 100.0 / 3.6;
const KMH_85 = 85.0 / 3.6;
const KMH_75 = 75.0 / 3.6;
const KMH_68 = 68.0 / 3.6;
const KMH_62 = 62.0 / 3.6;
const KMH_60 = 60.0 / 3.6;
const KMH_45 = 45.0 / 3.6;
const KMH_40 = 40.0 / 3.6;
const KMH_36 = 36.0 / 3.6;

export const SCENARIO_DEFINITIONS: Record<ScenarioId, ScenarioDefinition> = {
  steady_highway: {
    id: 'steady_highway',
    title: '1. Steady Highway (100 km/h)',
    shortLabel: 'Steady Highway',
    description: 'Constant 100 km/h straight mainline travel over 20.0 s under automotive vibration + AR(1) GNSS drift.',
    durationMs: 20000,
    events: { warmupEndMs: 2500 },
  },
  hard_braking_exit_gore: {
    id: 'hard_braking_exit_gore',
    title: '2. Hard Braking to Exit Gore (100 → 40 km/h)',
    shortLabel: 'Hard Braking',
    description: 'Sharp -4.0 m/s² deceleration (with 2° chassis pitch nose-dive) arriving precisely at the surveyed exit gore point (350, 0).',
    durationMs: 14000,
    events: {
      warmupEndMs: 3000,
      brakeStartMs: 6500,
      brakeEndMs: 10667,
      goreArrivalMs: 10667,
    },
  },
  narrow_exit_turn: {
    id: 'narrow_exit_turn',
    title: '3. Narrow-Angle Exit Turn (12°)',
    shortLabel: '12° Exit Turn',
    description: 'Braking from 100 km/h to 68 km/h and diverging sharply onto the 12° exit ramp at t = 8.000 s.',
    durationMs: 16500,
    events: {
      warmupEndMs: 3000,
      brakeStartMs: 5500,
      brakeEndMs: 8000,
      turnOnsetMs: 8000,
      turnEndMs: 8600,
    },
  },
  parallel_service_multipath: {
    id: 'parallel_service_multipath',
    title: '4. Parallel Service Road + 12m Step Multipath',
    shortLabel: 'Step Multipath',
    description: 'Straight mainline travel adjacent to a 14 m offset service road under sustained 12 m lateral GNSS multipath jumps.',
    durationMs: 16000,
    events: {
      warmupEndMs: 3000,
      multipathStartMs: 5000,
      multipathEndMs: 13000,
    },
  },
  gps_tunnel_outage: {
    id: 'gps_tunnel_outage',
    title: '5. GPS Tunnel Outage (5.0s Blackout)',
    shortLabel: 'Tunnel Outage',
    description: '5.0 seconds of complete GNSS blackout while moving at 100 km/h through a gently curving highway tunnel, followed by re-acquisition.',
    durationMs: 17000,
    events: {
      warmupEndMs: 3000,
      tunnelStartMs: 8000,
      tunnelEndMs: 13000,
    },
  },
  false_exit_lane_change: {
    id: 'false_exit_lane_change',
    title: '6. Lane Change Near Fork (False-Exit Test)',
    shortLabel: 'Fork Lane Change',
    description: '100 km/h right-hand lane change (-3.5 m over 2.5 s) starting 30 m before the 12° exit gore, staying on mainline.',
    durationMs: 14000,
    events: {
      warmupEndMs: 3000,
      laneChangeStartMs: 6500,
      laneChangeEndMs: 9000,
    },
  },
  gradual_multipath_ramp: {
    id: 'gradual_multipath_ramp',
    title: '7. Gradual Multipath Ramp + 4° Corrupt Course',
    shortLabel: 'Ramp Multipath',
    description: 'Gradual 0 → 12 m lateral GNSS drift over 4 s toward the parallel service road accompanied by +4° biased GNSS course.',
    durationMs: 16000,
    events: {
      warmupEndMs: 3000,
      multipathStartMs: 5000,
      multipathEndMs: 13000,
    },
  },
  tunnel_reacquisition_continuity: {
    id: 'tunnel_reacquisition_continuity',
    title: '8. Tunnel Exit Re-Acquisition Continuity',
    shortLabel: 'Tunnel Continuity',
    description: 'Verifies smooth exponential residual absorption (< 0.55 m single-frame step) when GNSS returns after 5.0 s tunnel blackout.',
    durationMs: 17000,
    events: {
      warmupEndMs: 3000,
      tunnelStartMs: 8000,
      tunnelEndMs: 13000,
    },
  },
  short_tunnel_cross_drift: {
    id: 'short_tunnel_cross_drift',
    title: '9. Short Tunnel (2.5s) + 4.0m Cross-Track Drift',
    shortLabel: 'Short Tunnel Drift',
    description: '2.5 s curved tunnel blackout with gyro bias spike causing ~4.0 m real cross-track exit offset; verifies zero CUSUM deadlock & < 3.0 s recovery.',
    durationMs: 14500,
    events: {
      warmupEndMs: 3000,
      tunnelStartMs: 6500,
      tunnelEndMs: 9000,
    },
  },
  traffic_light_stop_turn: {
    id: 'traffic_light_stop_turn',
    title: '10. Traffic Light Full Stop (6s) + 90° Right Turn',
    shortLabel: 'Stop + 90° Turn',
    description: 'Decelerates 60 → 0 km/h, holds complete 0.0 m/s stop for 6.0 s (ZUPT + ZARU test), then accelerates into a 90° right intersection turn.',
    durationMs: 20000,
    events: {
      warmupEndMs: 2500,
      brakeStartMs: 4000,
      brakeEndMs: 8500,
      stopStartMs: 8500,
      stopEndMs: 14500,
      turnOnsetMs: 14500,
      turnEndMs: 18070,
    },
  },
  late_exit_swerve: {
    id: 'late_exit_swerve',
    title: '11. Late Exit Swerve (15m Past Gore Apex)',
    shortLabel: 'Late Exit Swerve',
    description: 'Drives straight 15 m past the gore nose to x = 365 m, then swerves across the gore divider onto Exit 42B.',
    durationMs: 15000,
    events: {
      warmupEndMs: 3000,
      swerveStartMs: 7500,
      dividerCrossMs: 8140,
    },
  },
  multi_rate_invariance: {
    id: 'multi_rate_invariance',
    title: '12. Multi-Rate Invariance (30/60/120Hz & 50/100Hz IMU)',
    shortLabel: 'Multi-Rate Test',
    description: 'Verifies continuous-time PSD EKF & hazard-rate HMM invariance across 30/60/120 Hz render rates and 50/100 Hz IMU rates.',
    durationMs: 16500,
    events: {
      warmupEndMs: 3000,
      brakeStartMs: 5500,
      brakeEndMs: 8000,
      turnOnsetMs: 8000,
      turnEndMs: 8600,
    },
  },
  mid_drive_cradle_bump: {
    id: 'mid_drive_cradle_bump',
    title: '13. Mid-Drive Cradle Bump (+15° Mount Yaw Shift)',
    shortLabel: 'Cradle Bump +15°',
    description: 'Phone shifts +15° in cradle at t = 5.0 s, re-converges over a gentle speed cycle, then executes -4.0 m/s² hard braking.',
    durationMs: 19000,
    events: {
      warmupEndMs: 3000,
      cradleBumpMs: 5000,
      cradleBumpDeltaYawDeg: 15.0,
      brakeStartMs: 12200,
      brakeEndMs: 16367,
    },
  },
};

export interface PhoneMountOrientation {
  readonly rollRad: number;
  readonly pitchRad: number;
  readonly yawRad: number;
  readonly rSV: Mat3;
}

export function buildMountRotationSV(rollRad: number, pitchRad: number, yawRad: number): PhoneMountOrientation {
  const cr = Math.cos(rollRad), sr = Math.sin(rollRad);
  const cp = Math.cos(pitchRad), sp = Math.sin(pitchRad);
  const cy = Math.cos(yawRad), sy = Math.sin(yawRad);

  const r00 = cy * cp;
  const r01 = cy * sp * sr - sy * cr;
  const r02 = cy * sp * cr + sy * sr;
  const r10 = sy * cp;
  const r11 = sy * sp * sr + cy * cr;
  const r12 = sy * sp * cr - cy * sr;
  const r20 = -sp;
  const r21 = cp * sr;
  const r22 = cp * cr;

  const rSV: Mat3 = [
    r00, r10, r20,
    r01, r11, r21,
    r02, r12, r22,
  ];
  return { rollRad, pitchRad, yawRad, rSV };
}

export function mulMat3Vec3(m: Mat3, v: Vec3): Vec3 {
  return {
    x: m[0] * v.x + m[1] * v.y + m[2] * v.z,
    y: m[3] * v.x + m[4] * v.y + m[5] * v.z,
    z: m[6] * v.x + m[7] * v.y + m[8] * v.z,
  };
}

function evalSmoothSpeedUp(tSec: number, t0: number, t1: number, v0: number, v1: number): {
  s: number;
  v: number;
  a: number;
} {
  const T = t1 - t0;
  if (tSec <= t0) {
    return { s: v0 * tSec, v: v0, a: 0 };
  }
  const sPre = v0 * t0;
  if (tSec < t1) {
    const dt = tSec - t0;
    const u = dt / T;
    const sin2pi = Math.sin(2.0 * Math.PI * u);
    const cos2pi = Math.cos(2.0 * Math.PI * u);
    const dv = v1 - v0;
    const aPeak = (2.0 * dv) / T;
    const sinPi = Math.sin(Math.PI * u);
    const a = aPeak * sinPi * sinPi;
    const v = v0 + dv * (u - sin2pi / (2.0 * Math.PI));
    const s = sPre + v0 * dt + dv * T * (0.5 * u * u - (1.0 - cos2pi) / (4.0 * Math.PI * Math.PI));
    return { s, v, a };
  }
  const sRamp = 0.5 * (v0 + v1) * T;
  return {
    s: sPre + sRamp + v1 * (tSec - t1),
    v: v1,
    a: 0,
  };
}

// Precompute Scenario 6 lane-change arc-length table
const LC_DURATION_SEC = 2.5;
const LC_DELTA_Y_M = -3.5;
const LC_TABLE_STEPS = 2500;
const LC_DX_TABLE: Float64Array = (() => {
  const tbl = new Float64Array(LC_TABLE_STEPS + 1);
  const dt = LC_DURATION_SEC / LC_TABLE_STEPS;
  let xAcc = 0;
  const yDotAt = (tau: number) => {
    const u2 = tau * tau;
    return (LC_DELTA_Y_M / LC_DURATION_SEC) * (30 * u2 - 60 * u2 * tau + 30 * u2 * u2);
  };
  const xDotAt = (tau: number) => {
    const yd = yDotAt(tau);
    return Math.sqrt(Math.max(0, KMH_100 * KMH_100 - yd * yd));
  };
  for (let i = 0; i < LC_TABLE_STEPS; i++) {
    const u0 = i / LC_TABLE_STEPS;
    const uMid = (i + 0.5) / LC_TABLE_STEPS;
    const u1 = (i + 1) / LC_TABLE_STEPS;
    xAcc += (dt / 6.0) * (xDotAt(u0) + 4.0 * xDotAt(uMid) + xDotAt(u1));
    tbl[i + 1] = xAcc;
  }
  return tbl;
})();

function evalLaneChangeKinematics(dtLcSec: number): {
  dx: number;
  y: number;
  psi: number;
  omega: number;
} {
  if (dtLcSec <= 0) return { dx: 0, y: 0, psi: 0, omega: 0 };
  if (dtLcSec >= LC_DURATION_SEC) {
    const totalDx = LC_DX_TABLE[LC_TABLE_STEPS]! + KMH_100 * (dtLcSec - LC_DURATION_SEC);
    return { dx: totalDx, y: LC_DELTA_Y_M, psi: 0, omega: 0 };
  }
  const tau = dtLcSec / LC_DURATION_SEC;
  const u2 = tau * tau;
  const u3 = u2 * tau;
  const y = LC_DELTA_Y_M * (10 * u3 - 15 * u2 * u2 + 6 * u3 * u2);
  const yDot = (LC_DELTA_Y_M / LC_DURATION_SEC) * (30 * u2 - 60 * u3 + 30 * u2 * u2);
  const yDDot =
    (LC_DELTA_Y_M / (LC_DURATION_SEC * LC_DURATION_SEC)) * (60 * tau - 180 * u2 + 120 * u3);
  const xDot = Math.sqrt(Math.max(1e-6, KMH_100 * KMH_100 - yDot * yDot));
  const psi = Math.atan2(yDot, xDot);
  const omega = yDDot / xDot;
  const fIdx = tau * LC_TABLE_STEPS;
  const i0 = Math.min(LC_TABLE_STEPS - 1, Math.floor(fIdx));
  const frac = fIdx - i0;
  const dx = LC_DX_TABLE[i0]! + frac * (LC_DX_TABLE[i0 + 1]! - LC_DX_TABLE[i0]!);
  return { dx, y, psi, omega };
}

// Precompute Scenario 11 Late Exit Swerve C^2 Hermite merge onto exit_ramp starting at (365, 0)
const SWERVE_X_START = SURVEYED_GORE_POINT.x + 15.0; // 365.0 m (15 m past gore nose!)
const SWERVE_SPEED = KMH_75;
const SWERVE_DUR_SEC = 1.65;
const RAMP_ARC_END_X = SURVEYED_GORE_POINT.x + EXIT_ENTRY_RADIUS_M * Math.sin(-EXIT_RAMP_ANGLE_RAD);
const RAMP_ARC_END_Y =
  SURVEYED_GORE_POINT.y - EXIT_ENTRY_RADIUS_M + EXIT_ENTRY_RADIUS_M * Math.cos(-EXIT_RAMP_ANGLE_RAD);
const RAMP_TX = Math.cos(EXIT_RAMP_ANGLE_RAD);
const RAMP_TY = Math.sin(EXIT_RAMP_ANGLE_RAD);
const RAMP_NX = -RAMP_TY;
const RAMP_NY = RAMP_TX;

// Initial coordinates of (365, 0) in straight-ramp frame (uRamp, nRamp)
const SWERVE_U0 =
  (SWERVE_X_START - RAMP_ARC_END_X) * RAMP_TX + (0.0 - RAMP_ARC_END_Y) * RAMP_TY;
const SWERVE_N0 =
  (SWERVE_X_START - RAMP_ARC_END_X) * RAMP_NX + (0.0 - RAMP_ARC_END_Y) * RAMP_NY;
const SWERVE_NDOT0 = SWERVE_SPEED * Math.sin(-EXIT_RAMP_ANGLE_RAD); // v * sin(+12 deg)

// 5th-order Hermite n(tau) for tau in [0, 1]: n(0)=n0, n'(0)=v0*T, n''(0)=0, n(1)=0, n'(1)=0, n''(1)=0
const H_C0 = SWERVE_N0;
const H_C1 = SWERVE_NDOT0 * SWERVE_DUR_SEC;
const H_C3 = -10.0 * H_C0 - 6.0 * H_C1;
const H_C4 = 15.0 * H_C0 + 8.0 * H_C1;
const H_C5 = -6.0 * H_C0 - 3.0 * H_C1;

const SWERVE_STEPS = 1650;
const SWERVE_U_TABLE: Float64Array = (() => {
  const tbl = new Float64Array(SWERVE_STEPS + 1);
  tbl[0] = SWERVE_U0;
  const dt = SWERVE_DUR_SEC / SWERVE_STEPS;
  let uAcc = SWERVE_U0;
  const nDotAt = (tau: number) => {
    const t2 = tau * tau;
    const t3 = t2 * tau;
    return (H_C1 + 3 * H_C3 * t2 + 4 * H_C4 * t3 + 5 * H_C5 * t2 * t2) / SWERVE_DUR_SEC;
  };
  const uDotAt = (tau: number) => {
    const nd = nDotAt(tau);
    return Math.sqrt(Math.max(1.0, SWERVE_SPEED * SWERVE_SPEED - nd * nd));
  };
  for (let i = 0; i < SWERVE_STEPS; i++) {
    const a = i / SWERVE_STEPS;
    const m = (i + 0.5) / SWERVE_STEPS;
    const b = (i + 1) / SWERVE_STEPS;
    uAcc += (dt / 6.0) * (uDotAt(a) + 4.0 * uDotAt(m) + uDotAt(b));
    tbl[i + 1] = uAcc;
  }
  return tbl;
})();

function evalLateSwerveKinematics(dtSwerveSec: number): {
  x: number;
  y: number;
  psi: number;
  omega: number;
  trueSeg: string;
} {
  if (dtSwerveSec >= SWERVE_DUR_SEC) {
    const u = SWERVE_U_TABLE[SWERVE_STEPS]! + SWERVE_SPEED * (dtSwerveSec - SWERVE_DUR_SEC);
    return {
      x: RAMP_ARC_END_X + u * RAMP_TX,
      y: RAMP_ARC_END_Y + u * RAMP_TY,
      psi: EXIT_RAMP_ANGLE_RAD,
      omega: 0,
      trueSeg: 'exit_ramp',
    };
  }
  const tau = Math.max(0, dtSwerveSec / SWERVE_DUR_SEC);
  const t2 = tau * tau;
  const t3 = t2 * tau;
  const n = H_C0 + H_C1 * tau + H_C3 * t3 + H_C4 * t2 * t2 + H_C5 * t3 * t2;
  const nDot = (H_C1 + 3 * H_C3 * t2 + 4 * H_C4 * t3 + 5 * H_C5 * t2 * t2) / SWERVE_DUR_SEC;
  const nDDot =
    (6 * H_C3 * tau + 12 * H_C4 * t2 + 20 * H_C5 * t3) / (SWERVE_DUR_SEC * SWERVE_DUR_SEC);

  const uDot = Math.sqrt(Math.max(1.0, SWERVE_SPEED * SWERVE_SPEED - nDot * nDot));
  const psiRel = Math.atan2(nDot, uDot);
  const omega = nDDot / uDot;

  const fIdx = tau * SWERVE_STEPS;
  const i0 = Math.min(SWERVE_STEPS - 1, Math.floor(fIdx));
  const frac = fIdx - i0;
  const u = SWERVE_U_TABLE[i0]! + frac * (SWERVE_U_TABLE[i0 + 1]! - SWERVE_U_TABLE[i0]!);

  const x = RAMP_ARC_END_X + u * RAMP_TX + n * RAMP_NX;
  const y = RAMP_ARC_END_Y + u * RAMP_TY + n * RAMP_NY;
  const psi = EXIT_RAMP_ANGLE_RAD + psiRel;
  // Crosses geometric divider when closer to exit_ramp (|n|) than mainline_mid (|y|)
  const trueSeg = Math.abs(n) < Math.abs(y) ? 'exit_ramp' : 'mainline_mid';
  return { x, y, psi, omega, trueSeg };
}

export class PhysicsGenerator {
  readonly scenario: ScenarioDefinition;

  constructor(scenarioId: ScenarioId) {
    this.scenario = SCENARIO_DEFINITIONS[scenarioId];
  }

  evaluateAt(tMs: number): GroundTruthState {
    const t = tMs / 1000.0;
    const id = this.scenario.id;

    if (id === 'steady_highway') {
      const x0 = 20.0;
      const v = KMH_100;
      const x = x0 + v * t;
      const seg = x < SURVEYED_GORE_POINT.x ? 'mainline_west' : 'mainline_mid';
      return this.makeState(tMs, x, 0, 0, v, 0, 0, seg);
    }

    if (id === 'hard_braking_exit_gore') {
      const tBrakeStart = 6.5;
      const decel = -4.0;
      const brakeDur = (KMH_100 - KMH_40) / 4.0;
      const tBrakeEnd = tBrakeStart + brakeDur;
      const sAtBrakeStart = evalSmoothSpeedUp(tBrakeStart, 0.8, 2.6, KMH_85, KMH_100).s;
      const brakeDist = (KMH_100 * KMH_100 - KMH_40 * KMH_40) / 8.0;
      const x0 = SURVEYED_GORE_POINT.x - (sAtBrakeStart + brakeDist);

      let s: number;
      let v: number;
      let a: number;
      if (t <= tBrakeStart) {
        const up = evalSmoothSpeedUp(t, 0.8, 2.6, KMH_85, KMH_100);
        s = up.s;
        v = up.v;
        a = up.a;
      } else if (t <= tBrakeEnd) {
        const dt = t - tBrakeStart;
        a = decel;
        v = KMH_100 + decel * dt;
        s = sAtBrakeStart + KMH_100 * dt + 0.5 * decel * dt * dt;
      } else {
        const dt = t - tBrakeEnd;
        a = 0;
        v = KMH_40;
        s = sAtBrakeStart + brakeDist + KMH_40 * dt;
      }
      const x = x0 + s;
      const seg = x < SURVEYED_GORE_POINT.x ? 'mainline_west' : 'mainline_mid';
      return this.makeState(tMs, x, 0, 0, v, a, 0, seg);
    }

    if (id === 'narrow_exit_turn' || id === 'multi_rate_invariance') {
      const tBrakeStart = 5.5;
      const tTurnOnset = 8.0;
      const brakeDur = tTurnOnset - tBrakeStart;
      const decel = (KMH_68 - KMH_100) / brakeDur;
      const sAtBrakeStart = evalSmoothSpeedUp(tBrakeStart, 0.8, 2.6, KMH_85, KMH_100).s;
      const brakeDist = 0.5 * (KMH_100 + KMH_68) * brakeDur;
      const x0 = SURVEYED_GORE_POINT.x - (sAtBrakeStart + brakeDist);

      if (t <= tBrakeStart) {
        const up = evalSmoothSpeedUp(t, 0.8, 2.6, KMH_85, KMH_100);
        return this.makeState(tMs, x0 + up.s, 0, 0, up.v, up.a, 0, 'mainline_west');
      }
      if (t <= tTurnOnset) {
        const dt = t - tBrakeStart;
        const v = KMH_100 + decel * dt;
        const s = sAtBrakeStart + KMH_100 * dt + 0.5 * decel * dt * dt;
        return this.makeState(tMs, x0 + s, 0, 0, v, decel, 0, 'mainline_west');
      }

      const sRamp = KMH_68 * (t - tTurnOnset);
      if (sRamp <= EXIT_ENTRY_ARC_LEN_M) {
        const psi = -sRamp / EXIT_ENTRY_RADIUS_M;
        const omega = -KMH_68 / EXIT_ENTRY_RADIUS_M;
        const cx = SURVEYED_GORE_POINT.x;
        const cy = SURVEYED_GORE_POINT.y - EXIT_ENTRY_RADIUS_M;
        const x = cx + EXIT_ENTRY_RADIUS_M * Math.sin(-psi);
        const y = cy + EXIT_ENTRY_RADIUS_M * Math.cos(-psi);
        return this.makeState(tMs, x, y, psi, KMH_68, 0, omega, 'exit_ramp');
      }

      const sStraight = sRamp - EXIT_ENTRY_ARC_LEN_M;
      const x = RAMP_ARC_END_X + sStraight * RAMP_TX;
      const y = RAMP_ARC_END_Y + sStraight * RAMP_TY;
      return this.makeState(tMs, x, y, EXIT_RAMP_ANGLE_RAD, KMH_68, 0, 0, 'exit_ramp');
    }

    if (id === 'false_exit_lane_change') {
      const tLcStart = 6.5;
      const xLcStart = SURVEYED_GORE_POINT.x - 30.0;
      const sAtLcStart = evalSmoothSpeedUp(tLcStart, 0.8, 2.6, KMH_85, KMH_100).s;
      const x0 = xLcStart - sAtLcStart;

      if (t <= tLcStart) {
        const up = evalSmoothSpeedUp(t, 0.8, 2.6, KMH_85, KMH_100);
        const x = x0 + up.s;
        return this.makeState(tMs, x, 0, 0, up.v, up.a, 0, 'mainline_west');
      }

      const lc = evalLaneChangeKinematics(t - tLcStart);
      const x = xLcStart + lc.dx;
      const seg = x < SURVEYED_GORE_POINT.x ? 'mainline_west' : 'mainline_mid';
      return this.makeState(tMs, x, lc.y, lc.psi, KMH_100, 0, lc.omega, seg);
    }

    if (id === 'late_exit_swerve') {
      const tSwerveStart = 7.5;
      const sAtSwerve = evalSmoothSpeedUp(tSwerveStart, 0.8, 2.6, KMH_62, KMH_75).s;
      const x0 = SWERVE_X_START - sAtSwerve;
      if (t <= tSwerveStart) {
        const up = evalSmoothSpeedUp(t, 0.8, 2.6, KMH_62, KMH_75);
        const x = x0 + up.s;
        const seg = x < SURVEYED_GORE_POINT.x ? 'mainline_west' : 'mainline_mid';
        return this.makeState(tMs, x, 0, 0, up.v, up.a, 0, seg);
      }
      const sw = evalLateSwerveKinematics(t - tSwerveStart);
      return this.makeState(tMs, sw.x, sw.y, sw.psi, SWERVE_SPEED, 0, sw.omega, sw.trueSeg);
    }

    if (id === 'traffic_light_stop_turn') {
      // 0..0.6s: 45 km/h
      // 0.6..2.2s: smooth speed-up 45 -> 60 km/h
      // 2.2..4.0s: 60 km/h cruise
      // 4.0..8.5s: smooth constant brake 60 -> 0 km/h arriving at stop bar (200, 120)
      // 8.5..14.5s: 6.0 s complete stop (v = 0.0 m/s)
      // 14.5..20.0s: accelerate at +2.8 m/s^2 up to 36 km/h around R = 12 m 90° right turn onto arterial_south
      const tBrakeStart = 4.0;
      const tStopStart = 8.5;
      const tStopEnd = 14.5;
      const brakeDur = tStopStart - tBrakeStart; // 4.5 s
      const decel = -KMH_60 / brakeDur; // -3.7037 m/s^2
      const sAtBrakeStart = evalSmoothSpeedUp(tBrakeStart, 0.6, 2.2, KMH_45, KMH_60).s;
      const brakeDist = 0.5 * KMH_60 * brakeDur;
      const x0 = INTERSECTION_STOP_POINT.x - (sAtBrakeStart + brakeDist);
      const yLine = INTERSECTION_STOP_POINT.y;

      if (t <= tBrakeStart) {
        const up = evalSmoothSpeedUp(t, 0.6, 2.2, KMH_45, KMH_60);
        return this.makeState(tMs, x0 + up.s, yLine, 0, up.v, up.a, 0, 'arterial_west');
      }
      if (t <= tStopStart) {
        const dt = t - tBrakeStart;
        const v = Math.max(0, KMH_60 + decel * dt);
        const s = sAtBrakeStart + KMH_60 * dt + 0.5 * decel * dt * dt;
        return this.makeState(tMs, x0 + s, yLine, 0, v, decel, 0, 'arterial_west');
      }
      if (t <= tStopEnd) {
        return this.makeState(
          tMs,
          INTERSECTION_STOP_POINT.x,
          yLine,
          0,
          0,
          0,
          0,
          'arterial_west'
        );
      }

      // Launch from green light into 90-degree right turn (R = 12 m)
      const dtLaunch = t - tStopEnd;
      const accelLaunch = 2.8;
      const tCruiseLaunch = KMH_36 / accelLaunch; // 3.5714 s
      let sTurn = 0;
      let vTurn = 0;
      let aTurn = 0;
      if (dtLaunch <= tCruiseLaunch) {
        aTurn = accelLaunch;
        vTurn = accelLaunch * dtLaunch;
        sTurn = 0.5 * accelLaunch * dtLaunch * dtLaunch;
      } else {
        aTurn = 0;
        vTurn = KMH_36;
        sTurn = 0.5 * accelLaunch * tCruiseLaunch * tCruiseLaunch + KMH_36 * (dtLaunch - tCruiseLaunch);
      }

      if (sTurn <= INTERSECTION_TURN_ARC_LEN_M) {
        const psi = -sTurn / INTERSECTION_TURN_RADIUS_M;
        const omega = -vTurn / INTERSECTION_TURN_RADIUS_M;
        const cx = INTERSECTION_STOP_POINT.x;
        const cy = INTERSECTION_STOP_POINT.y - INTERSECTION_TURN_RADIUS_M;
        const x = cx + INTERSECTION_TURN_RADIUS_M * Math.sin(-psi);
        const y = cy + INTERSECTION_TURN_RADIUS_M * Math.cos(-psi);
        return this.makeState(tMs, x, y, psi, vTurn, aTurn, omega, 'arterial_south');
      }

      const sSouth = sTurn - INTERSECTION_TURN_ARC_LEN_M;
      const xSouth = INTERSECTION_STOP_POINT.x + INTERSECTION_TURN_RADIUS_M;
      const ySouth = INTERSECTION_STOP_POINT.y - INTERSECTION_TURN_RADIUS_M - sSouth;
      return this.makeState(tMs, xSouth, ySouth, -0.5 * Math.PI, vTurn, aTurn, 0, 'arterial_south');
    }

    if (id === 'mid_drive_cradle_bump') {
      // 0..0.8s: 85 km/h
      // 0.8..2.6s: 85 -> 100 km/h (initial mount alignment)
      // 2.6..5.3s: 100 km/h cruise (cradle bumped +15° at t = 5.0 s!)
      // 5.3..8.1s: smooth brake 100 -> 68 km/h (re-aligns FrameAligner to new +15° yaw)
      // 8.1..10.9s: smooth accel 68 -> 100 km/h
      // 10.9..12.2s: steady 100 km/h cruise
      // 12.2..16.3667s: hard -4.0 m/s^2 braking 100 -> 40 km/h
      const x0 = 20.0;
      if (t <= 5.3) {
        const up = evalSmoothSpeedUp(t, 0.8, 2.6, KMH_85, KMH_100);
        const x = x0 + up.s;
        return this.makeState(tMs, x, 0, 0, up.v, up.a, 0, x < 350 ? 'mainline_west' : 'mainline_mid');
      }
      const s53 = evalSmoothSpeedUp(5.3, 0.8, 2.6, KMH_85, KMH_100).s;
      if (t <= 8.1) {
        const down = evalSmoothSpeedUp(t - 5.3, 0.0, 2.8, KMH_100, KMH_68);
        const x = x0 + s53 + down.s;
        return this.makeState(tMs, x, 0, 0, down.v, down.a, 0, x < 350 ? 'mainline_west' : 'mainline_mid');
      }
      const s81 = s53 + evalSmoothSpeedUp(2.8, 0.0, 2.8, KMH_100, KMH_68).s;
      if (t <= 12.2) {
        const reup = evalSmoothSpeedUp(t - 8.1, 0.0, 2.8, KMH_68, KMH_100);
        const x = x0 + s81 + reup.s;
        return this.makeState(tMs, x, 0, 0, reup.v, reup.a, 0, x < 350 ? 'mainline_west' : 'mainline_mid');
      }
      const s122 = s81 + evalSmoothSpeedUp(4.1, 0.0, 2.8, KMH_68, KMH_100).s;
      const decel = -4.0;
      const brakeDur = (KMH_100 - KMH_40) / 4.0;
      const dtB = t - 12.2;
      if (dtB <= brakeDur) {
        const v = KMH_100 + decel * dtB;
        const s = s122 + KMH_100 * dtB + 0.5 * decel * dtB * dtB;
        const x = x0 + s;
        return this.makeState(tMs, x, 0, 0, v, decel, 0, x < 350 ? 'mainline_west' : 'mainline_mid');
      }
      const brakeDist = (KMH_100 * KMH_100 - KMH_40 * KMH_40) / 8.0;
      const x = x0 + s122 + brakeDist + KMH_40 * (dtB - brakeDur);
      return this.makeState(tMs, x, 0, 0, KMH_40, 0, 0, x < 350 ? 'mainline_west' : 'mainline_mid');
    }

    if (id === 'parallel_service_multipath' || id === 'gradual_multipath_ramp') {
      const x0 = 30.0;
      const up = evalSmoothSpeedUp(t, 0.8, 2.6, KMH_85, KMH_100);
      const x = x0 + up.s;
      const seg = x < SURVEYED_GORE_POINT.x ? 'mainline_west' : 'mainline_mid';
      return this.makeState(tMs, x, 0, 0, up.v, up.a, 0, seg);
    }

    // gps_tunnel_outage, tunnel_reacquisition_continuity, short_tunnel_cross_drift
    const tTunnelStart = id === 'short_tunnel_cross_drift' ? 6.5 : 8.0;
    const sAtTunnelStart = evalSmoothSpeedUp(tTunnelStart, 0.8, 2.6, KMH_85, KMH_100).s;
    const x0 = TUNNEL_START_X - sAtTunnelStart;
    const up = evalSmoothSpeedUp(t, 0.8, 2.6, KMH_85, KMH_100);
    if (up.s <= sAtTunnelStart) {
      const x = x0 + up.s;
      return this.makeState(tMs, x, 0, 0, up.v, up.a, 0, 'mainline_mid');
    }

    const sInCurve = up.s - sAtTunnelStart;
    if (sInCurve <= TUNNEL_ARC_LEN_M) {
      const psi = sInCurve / TUNNEL_CURVE_RADIUS_M;
      const omega = up.v / TUNNEL_CURVE_RADIUS_M;
      const x = TUNNEL_START_X + TUNNEL_CURVE_RADIUS_M * Math.sin(psi);
      const y = TUNNEL_CURVE_RADIUS_M - TUNNEL_CURVE_RADIUS_M * Math.cos(psi);
      return this.makeState(tMs, x, y, psi, up.v, up.a, omega, 'mainline_tunnel');
    }

    const sPost = sInCurve - TUNNEL_ARC_LEN_M;
    const exitPsi = TUNNEL_ARC_LEN_M / TUNNEL_CURVE_RADIUS_M;
    const exitX = TUNNEL_START_X + TUNNEL_CURVE_RADIUS_M * Math.sin(exitPsi);
    const exitY = TUNNEL_CURVE_RADIUS_M - TUNNEL_CURVE_RADIUS_M * Math.cos(exitPsi);
    const x = exitX + sPost * Math.cos(exitPsi);
    const y = exitY + sPost * Math.sin(exitPsi);
    return this.makeState(tMs, x, y, exitPsi, up.v, up.a, 0, 'mainline_east');
  }

  private makeState(
    tMs: number,
    x: number,
    y: number,
    headingRad: number,
    speedMps: number,
    longitudinalAccelMps2: number,
    yawRateRadps: number,
    trueSegmentId: string
  ): GroundTruthState {
    const vx = speedMps * Math.cos(headingRad);
    const vy = speedMps * Math.sin(headingRad);
    // Suspension pitch nose-dive (~0.5 deg per m/s^2 of braking):
    // Under FLU (+x forward, +y left, +z up) and specific force f = a - g (f_z = +g at rest),
    // braking (a_lon < 0) pitches the nose down by thetaPitch > 0 (positive rotation about +y Left),
    // so +x_V tilts below horizontal and gravity projects -g*sin(thetaPitch) onto f_{x,V}
    // (same sign as braking deceleration, amplifying measured |f_{x,V}| from -4.0 to -4.34 m/s^2).
    const thetaPitch = -CHASSIS_PITCH_RAD_PER_MPS2 * longitudinalAccelMps2;
    const cp = Math.cos(thetaPitch);
    const sp = Math.sin(thetaPitch);
    const fxV = longitudinalAccelMps2 * cp - GRAVITY_MPS2 * sp;
    const fyV = speedMps * yawRateRadps;
    const fzV = longitudinalAccelMps2 * sp + GRAVITY_MPS2 * cp;

    return {
      tMs,
      x,
      y,
      z: 0,
      headingRad,
      speedMps,
      vx,
      vy,
      longitudinalAccelMps2,
      yawRateRadps,
      trueSegmentId,
      fxV,
      fyV,
      fzV,
    };
  }
}

export interface Vec2 {
  readonly x: number;
  readonly y: number;
}

export interface Vec3 {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

/** Row-major 3x3 rotation or covariance matrix */
export type Mat3 = readonly [
  number, number, number,
  number, number, number,
  number, number, number,
];

export type RoadKind = 'mainline' | 'exit_ramp' | 'service_road';

export interface DivergencePoint {
  readonly atDistanceM: number;
  readonly targetSegmentId: string;
  readonly gorePoint: Vec2;
}

export interface RoadSegment {
  readonly id: string;
  readonly name: string;
  readonly kind: RoadKind;
  /** Ordered polyline vertices in local ENU meters (x = East, y = North) */
  readonly polyline: readonly Vec2[];
  readonly laneWidthM: number;
  readonly lanes: number;
  readonly speedLimitMps: number;
  readonly successors: readonly string[];
  readonly predecessors: readonly string[];
  readonly divergencePoints?: readonly DivergencePoint[];
  /** Optional UI/diagnostic metadata from OpenStreetMap (ignored by PoseZeroEngine core) */
  readonly osmWayId?: number;
  readonly highwayClass?: string;
  readonly isOneWay?: boolean;
  readonly isBridge?: boolean;
}

export interface TunnelZone {
  readonly id: string;
  readonly name: string;
  readonly polyline: readonly Vec2[];
  readonly widthM: number;
}

export interface RoadGraph {
  readonly segments: readonly RoadSegment[];
  readonly gorePoint?: Vec2;
  readonly tunnelZones: readonly TunnelZone[];
  /** Optional WGS84 projection anchor used for basemap tile alignment in UI */
  readonly originWgs84?: {
    readonly latDeg: number;
    readonly lonDeg: number;
    readonly altM: number;
  };
}

export interface GnssFix {
  /** Hardware timestamp when GNSS signal was actually measured (ms) */
  readonly tFixMs: number;
  /** Timestamp when fix arrived at the application processor (ms) */
  readonly tArrivalMs: number;
  /** Delivery age: tArrivalMs - tFixMs (ms) */
  readonly fixAgeMs: number;
  /** Local ENU coordinates (m) */
  readonly x: number;
  readonly y: number;
  readonly z: number;
  /** 1-sigma horizontal accuracy estimate (m) */
  readonly horizontalAccuracyM: number;
  /** ENU Doppler velocity (m/s) */
  readonly vx: number;
  readonly vy: number;
  /** 1-sigma speed accuracy estimate (m/s) */
  readonly speedAccuracyMps: number;
}

export interface ImuSample {
  /** Monotonic hardware timestamp (ms) */
  readonly tMs: number;
  /** Specific force in arbitrary 3D Phone Sensor Frame S (m/s^2) */
  readonly ax: number;
  readonly ay: number;
  readonly az: number;
  /** Angular rate in arbitrary 3D Phone Sensor Frame S (rad/s) */
  readonly gx: number;
  readonly gy: number;
  readonly gz: number;
}

export interface ImuBatch {
  /** Timestamp when batch was delivered to the navigation engine (ms) */
  readonly tDeliveryMs: number;
  readonly samples: readonly ImuSample[];
}

/**
 * Strictly isolated input contract for PoseZeroEngine and NaiveBaseline.
 * Contains ZERO ground truth, scenario identifiers, mount angles, or corruptor internals.
 */
export interface PoseEngineInput {
  readonly gnssFix: GnssFix | null;
  readonly imuBatch: ImuBatch | null;
  readonly roadGraph: RoadGraph;
  readonly tNow: number;
}

export interface PoseEstimate {
  readonly tMs: number;
  readonly x: number;
  readonly y: number;
  /** ENU yaw angle in radians, CCW from +X (East), in (-pi, pi] */
  readonly headingRad: number;
  readonly speedMps: number;
  readonly vx: number;
  readonly vy: number;
  readonly yawRateRadps: number;
  readonly longitudinalAccelMps2: number;
  readonly matchedSegmentId: string;
  readonly matchConfidence: number;
  /** Effective uncompensated sensor age (ms) */
  readonly estimatedLatencyMs: number;
  /** Auto frame alignment confidence in [0, 1] */
  readonly alignmentConfidence: number;
  /** Online estimated horizontal cabin mount yaw angle (rad) */
  readonly estimatedMountYawRad: number;
  /** Cumulative OOSM retrodictions performed */
  readonly retrodictionCount: number;
  /** Cumulative Mahalanobis-gated GNSS components */
  readonly gatedOutlierCount: number;
}

export type ScenarioId =
  | 'steady_highway'
  | 'hard_braking_exit_gore'
  | 'narrow_exit_turn'
  | 'parallel_service_multipath'
  | 'gps_tunnel_outage'
  | 'false_exit_lane_change'
  | 'gradual_multipath_ramp'
  | 'tunnel_reacquisition_continuity'
  | 'short_tunnel_cross_drift'
  | 'traffic_light_stop_turn'
  | 'late_exit_swerve'
  | 'multi_rate_invariance'
  | 'mid_drive_cradle_bump';

export interface GroundTruthState {
  readonly tMs: number;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly headingRad: number;
  readonly speedMps: number;
  readonly vx: number;
  readonly vy: number;
  readonly longitudinalAccelMps2: number;
  readonly yawRateRadps: number;
  readonly trueSegmentId: string;
  /** True specific force in Vehicle Body Frame V including chassis pitch nose-dive (FLU, m/s^2) */
  readonly fxV: number;
  readonly fyV: number;
  readonly fzV: number;
}

export interface ScenarioKeyEvents {
  readonly warmupEndMs: number;
  readonly brakeStartMs?: number;
  readonly brakeEndMs?: number;
  readonly goreArrivalMs?: number;
  readonly turnOnsetMs?: number;
  readonly turnEndMs?: number;
  readonly laneChangeStartMs?: number;
  readonly laneChangeEndMs?: number;
  readonly multipathStartMs?: number;
  readonly multipathEndMs?: number;
  readonly tunnelStartMs?: number;
  readonly tunnelEndMs?: number;
  readonly stopStartMs?: number;
  readonly stopEndMs?: number;
  readonly swerveStartMs?: number;
  readonly dividerCrossMs?: number;
  readonly cradleBumpMs?: number;
  readonly cradleBumpDeltaYawDeg?: number;
}

export interface ScenarioDefinition {
  readonly id: ScenarioId;
  readonly title: string;
  readonly shortLabel: string;
  readonly description: string;
  readonly durationMs: number;
  readonly events: ScenarioKeyEvents;
}

export interface ReplayFrame {
  readonly tMs: number;
  readonly groundTruth: GroundTruthState;
  readonly gnssArrived: GnssFix | null;
  readonly imuBatchArrived: ImuBatch | null;
  readonly baselinePose: PoseEstimate;
  readonly poseZeroPose: PoseEstimate;
  readonly baselineStepTimeMs: number;
  readonly poseZeroStepTimeMs: number;
}

export interface ReplayDataset {
  readonly scenario: ScenarioDefinition;
  readonly seed: number;
  readonly roadGraph: RoadGraph;
  readonly frames: readonly ReplayFrame[];
  readonly allGnssFixes: readonly GnssFix[];
  readonly isMapFree?: boolean;
  readonly isExternalLog?: boolean;
  readonly originWgs84?: {
    readonly latDeg: number;
    readonly lonDeg: number;
    readonly altM: number;
  };
  readonly trueInitialMountYawRad?: number;
  readonly truePostBumpMountYawRad?: number;
}

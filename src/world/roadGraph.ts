import type { RoadGraph, Vec2 } from '../types/index.ts';

export const SURVEYED_GORE_POINT: Vec2 = { x: 350.0, y: 0.0 };
export const EXIT_RAMP_ANGLE_DEG = -12.0;
export const EXIT_RAMP_ANGLE_RAD = (EXIT_RAMP_ANGLE_DEG * Math.PI) / 180.0;
export const EXIT_ENTRY_RADIUS_M = (68.0 / 3.6) / ((20.0 * Math.PI) / 180.0);
export const EXIT_ENTRY_ARC_LEN_M = EXIT_ENTRY_RADIUS_M * Math.abs(EXIT_RAMP_ANGLE_RAD);

export const TUNNEL_START_X = 650.0;
export const TUNNEL_CURVE_RADIUS_M = 700.0;
export const TUNNEL_ARC_LEN_M = 160.0;

export const SERVICE_ROAD_OFFSET_Y = -14.0;

export const INTERSECTION_STOP_POINT: Vec2 = { x: 200.0, y: 120.0 };
export const INTERSECTION_TURN_RADIUS_M = 12.0;
export const INTERSECTION_TURN_ARC_LEN_M = 0.5 * Math.PI * INTERSECTION_TURN_RADIUS_M;

function buildLinePoints(x0: number, y0: number, headingRad: number, lengthM: number, stepM: number): Vec2[] {
  const pts: Vec2[] = [];
  const n = Math.max(1, Math.round(lengthM / stepM));
  for (let i = 0; i <= n; i++) {
    const d = (lengthM * i) / n;
    pts.push({
      x: x0 + d * Math.cos(headingRad),
      y: y0 + d * Math.sin(headingRad),
    });
  }
  return pts;
}

/**
 * Builds the canonical shared local ENU road network used across all synthetic scenarios:
 * - mainline_west / mainline_mid / mainline_tunnel / mainline_east: I-90 highway corridor
 * - exit_ramp: -12° off-ramp diverging at surveyed gore (350, 0)
 * - service_road: barrier-separated parallel frontage road at y = -14.0 m
 * - arterial_west / arterial_south: signalized urban arterial with stop bar at (200, 120) and 90° right turn
 */
export function createSharedRoadGraph(): RoadGraph {
  const mainlineWestPts = buildLinePoints(0, 0, 0, SURVEYED_GORE_POINT.x, 25);
  const mainlineMidPts = buildLinePoints(
    SURVEYED_GORE_POINT.x,
    SURVEYED_GORE_POINT.y,
    0,
    TUNNEL_START_X - SURVEYED_GORE_POINT.x,
    25
  );

  const exitRampPts: Vec2[] = [];
  const arcSteps = 24;
  const cxExit = SURVEYED_GORE_POINT.x;
  const cyExit = SURVEYED_GORE_POINT.y - EXIT_ENTRY_RADIUS_M;
  for (let i = 0; i <= arcSteps; i++) {
    const s = (EXIT_ENTRY_ARC_LEN_M * i) / arcSteps;
    const psi = -s / EXIT_ENTRY_RADIUS_M;
    exitRampPts.push({
      x: cxExit + EXIT_ENTRY_RADIUS_M * Math.sin(-psi),
      y: cyExit + EXIT_ENTRY_RADIUS_M * Math.cos(-psi),
    });
  }
  const arcEnd = exitRampPts[exitRampPts.length - 1]!;
  const straightRampPts = buildLinePoints(arcEnd.x, arcEnd.y, EXIT_RAMP_ANGLE_RAD, 280.0, 20.0);
  for (let i = 1; i < straightRampPts.length; i++) {
    exitRampPts.push(straightRampPts[i]!);
  }

  const serviceRoadPts = buildLinePoints(0, SERVICE_ROAD_OFFSET_Y, 0, TUNNEL_START_X, 25);

  const tunnelPts: Vec2[] = [];
  const tunnelSteps = 80;
  const cxTunnel = TUNNEL_START_X;
  const cyTunnel = TUNNEL_CURVE_RADIUS_M;
  for (let i = 0; i <= tunnelSteps; i++) {
    const s = (TUNNEL_ARC_LEN_M * i) / tunnelSteps;
    const psi = s / TUNNEL_CURVE_RADIUS_M;
    tunnelPts.push({
      x: cxTunnel + TUNNEL_CURVE_RADIUS_M * Math.sin(psi),
      y: cyTunnel - TUNNEL_CURVE_RADIUS_M * Math.cos(psi),
    });
  }

  const tunnelExitPt = tunnelPts[tunnelPts.length - 1]!;
  const tunnelExitHeading = TUNNEL_ARC_LEN_M / TUNNEL_CURVE_RADIUS_M;
  const mainlineEastPts = buildLinePoints(tunnelExitPt.x, tunnelExitPt.y, tunnelExitHeading, 220.0, 20.0);

  // Urban signalized intersection corridor for Scenario 10 (Traffic Light Stop + 90° Right Turn)
  const arterialWestPts = buildLinePoints(20.0, INTERSECTION_STOP_POINT.y, 0, 180.0, 15.0);
  const arterialSouthPts: Vec2[] = [];
  const turnSteps = 24;
  const cxInt = INTERSECTION_STOP_POINT.x;
  const cyInt = INTERSECTION_STOP_POINT.y - INTERSECTION_TURN_RADIUS_M;
  for (let i = 0; i <= turnSteps; i++) {
    const s = (INTERSECTION_TURN_ARC_LEN_M * i) / turnSteps;
    const psi = -s / INTERSECTION_TURN_RADIUS_M; // 0 down to -pi/2 (-90 deg South)
    arterialSouthPts.push({
      x: cxInt + INTERSECTION_TURN_RADIUS_M * Math.sin(-psi),
      y: cyInt + INTERSECTION_TURN_RADIUS_M * Math.cos(-psi),
    });
  }
  const intTurnEnd = arterialSouthPts[arterialSouthPts.length - 1]!;
  const southStraight = buildLinePoints(intTurnEnd.x, intTurnEnd.y, -0.5 * Math.PI, 120.0, 15.0);
  for (let i = 1; i < southStraight.length; i++) {
    arterialSouthPts.push(southStraight[i]!);
  }

  return {
    gorePoint: SURVEYED_GORE_POINT,
    tunnelZones: [
      {
        id: 'tunnel_zone_1',
        name: 'Eastbound Curved Bore Tunnel',
        polyline: tunnelPts,
        widthM: 14.0,
      },
    ],
    segments: [
      {
        id: 'mainline_west',
        name: 'I-90 Eastbound (Gore Approach)',
        kind: 'mainline',
        polyline: mainlineWestPts,
        laneWidthM: 3.7,
        lanes: 3,
        speedLimitMps: 27.78,
        predecessors: [],
        successors: ['mainline_mid', 'exit_ramp'],
        divergencePoints: [
          {
            atDistanceM: SURVEYED_GORE_POINT.x,
            targetSegmentId: 'exit_ramp',
            gorePoint: SURVEYED_GORE_POINT,
          },
        ],
      },
      {
        id: 'mainline_mid',
        name: 'I-90 Eastbound (Mainline Through)',
        kind: 'mainline',
        polyline: mainlineMidPts,
        laneWidthM: 3.7,
        lanes: 3,
        speedLimitMps: 27.78,
        predecessors: ['mainline_west'],
        successors: ['mainline_tunnel'],
      },
      {
        id: 'exit_ramp',
        name: 'Exit 42B (12° Off-Ramp)',
        kind: 'exit_ramp',
        polyline: exitRampPts,
        laneWidthM: 4.2,
        lanes: 1,
        speedLimitMps: 19.44,
        predecessors: ['mainline_west'],
        successors: [],
      },
      {
        id: 'service_road',
        name: 'Frontage Service Rd (14m Offset)',
        kind: 'service_road',
        polyline: serviceRoadPts,
        laneWidthM: 3.5,
        lanes: 1,
        speedLimitMps: 16.67,
        predecessors: [],
        successors: [],
      },
      {
        id: 'mainline_tunnel',
        name: 'I-90 Tunnel Bore',
        kind: 'mainline',
        polyline: tunnelPts,
        laneWidthM: 3.7,
        lanes: 3,
        speedLimitMps: 27.78,
        predecessors: ['mainline_mid'],
        successors: ['mainline_east'],
      },
      {
        id: 'mainline_east',
        name: 'I-90 Eastbound (Post-Tunnel)',
        kind: 'mainline',
        polyline: mainlineEastPts,
        laneWidthM: 3.7,
        lanes: 3,
        speedLimitMps: 27.78,
        predecessors: ['mainline_tunnel'],
        successors: [],
      },
      {
        id: 'arterial_west',
        name: ' Mercer St Eastbound (Signal Approach)',
        kind: 'mainline',
        polyline: arterialWestPts,
        laneWidthM: 3.5,
        lanes: 2,
        speedLimitMps: 16.67,
        predecessors: [],
        successors: ['arterial_south'],
      },
      {
        id: 'arterial_south',
        name: '5th Ave Southbound (90° Turn)',
        kind: 'exit_ramp',
        polyline: arterialSouthPts,
        laneWidthM: 3.6,
        lanes: 1,
        speedLimitMps: 13.89,
        predecessors: ['arterial_west'],
        successors: [],
      },
    ],
  };
}

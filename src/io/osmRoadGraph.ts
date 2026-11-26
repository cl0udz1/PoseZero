import type { RoadGraph, RoadKind, RoadSegment, TunnelZone, Vec2 } from '../types/index.ts';
import { type Wgs84Origin, wgs84ToEnu } from './logAdapter.ts';

export interface OverpassNodeElement {
  readonly type: 'node';
  readonly id: number;
  readonly lat: number;
  readonly lon: number;
}

export interface OverpassWayElement {
  readonly type: 'way';
  readonly id: number;
  readonly nodes: readonly number[];
  readonly tags?: Readonly<Record<string, string>>;
}

export type OverpassElement = OverpassNodeElement | OverpassWayElement | { readonly type: string };

export interface OverpassJson {
  readonly version?: number;
  readonly elements: readonly OverpassElement[];
}

export interface OsmGraphBuildStats {
  readonly rawNodeCount: number;
  readonly rawWayCount: number;
  readonly splitSubWayCount: number;
  readonly directedSegmentCount: number;
  readonly sharedJunctionNodeCount: number;
}

function classifyRoadKind(highway: string): RoadKind {
  if (highway.endsWith('_link')) return 'exit_ramp';
  if (highway === 'service') return 'service_road';
  return 'mainline';
}

function defaultLanesForHighway(highway: string): number {
  switch (highway) {
    case 'motorway':
    case 'trunk':
      return 3;
    case 'primary':
    case 'secondary':
    case 'tertiary':
      return 2;
    case 'motorway_link':
    case 'trunk_link':
    case 'primary_link':
    case 'secondary_link':
    case 'tertiary_link':
      return 1;
    case 'service':
    case 'residential':
    case 'unclassified':
    default:
      return 2;
  }
}

function defaultSpeedKmhForHighway(highway: string): number {
  switch (highway) {
    case 'motorway':
      return 100;
    case 'trunk':
      return 90;
    case 'primary':
      return 80;
    case 'secondary':
      return 70;
    case 'motorway_link':
    case 'trunk_link':
      return 60;
    case 'primary_link':
    case 'secondary_link':
      return 50;
    case 'residential':
    case 'unclassified':
      return 40;
    case 'service':
      return 25;
    default:
      return 50;
  }
}

function parseSpeedLimitMps(tags: Readonly<Record<string, string>>, highway: string): number {
  const raw = tags['maxspeed'];
  if (raw) {
    const num = Number.parseFloat(raw);
    if (Number.isFinite(num) && num > 0) {
      if (raw.toLowerCase().includes('mph')) {
        return num * 0.44704;
      }
      return num / 3.6;
    }
  }
  return defaultSpeedKmhForHighway(highway) / 3.6;
}

function parseLanes(
  tags: Readonly<Record<string, string>>,
  highway: string,
  direction: 'fwd' | 'rev',
  isBidirectional: boolean
): number {
  const dirKey = direction === 'fwd' ? 'lanes:forward' : 'lanes:backward';
  const dirVal = tags[dirKey];
  if (dirVal) {
    const n = Number.parseInt(dirVal, 10);
    if (Number.isFinite(n) && n >= 1) return n;
  }
  const totalVal = tags['lanes'];
  if (totalVal) {
    const n = Number.parseInt(totalVal, 10);
    if (Number.isFinite(n) && n >= 1) {
      return isBidirectional && n >= 2 ? Math.max(1, Math.round(n / 2)) : n;
    }
  }
  return defaultLanesForHighway(highway);
}

function formatOsmRoadName(
  wayId: number,
  tags: Readonly<Record<string, string>>,
  highway: string
): string {
  const baseName = tags['name:en'] ?? tags['name'] ?? '';
  const ref = tags['ref'] ? ` [Rt ${tags['ref']}]` : '';
  if (baseName) {
    return `${baseName}${ref}`;
  }
  const prettyClass = highway
    .split('_')
    .map((w) => (w.length > 0 ? w[0]!.toUpperCase() + w.slice(1) : w))
    .join(' ');
  return `${prettyClass}${ref} (#${wayId})`;
}

/**
 * Converts a standard Overpass API JSON road network (`node` + `way` elements) into a
 * topologically split, directed metric ENU `RoadGraph` anchored at `origin`:
 * 1. Projects all WGS84 nodes into the exact local ENU frame of the vehicle log.
 * 2. Splits every OSM `way` at every internal node shared by `>= 2` highway ways so forks,
 *    merges, and intersections become exact graph vertices with accurate `predecessors`/`successors`.
 * 3. Respects `oneway` tags and implicit motorway/link/roundabout directionality, generating
 *    paired forward/reverse edges for bidirectional streets while preventing 180° twin U-turns.
 */
export function buildOsmRoadGraph(
  overpassInput: string | OverpassJson,
  origin: Wgs84Origin
): { roadGraph: RoadGraph; stats: OsmGraphBuildStats } {
  const data: OverpassJson =
    typeof overpassInput === 'string'
      ? (JSON.parse(overpassInput) as OverpassJson)
      : overpassInput;

  const nodeEnu = new Map<number, Vec2>();
  const ways: OverpassWayElement[] = [];

  for (const el of data.elements ?? []) {
    if (el.type === 'node') {
      const n = el as OverpassNodeElement;
      if (Number.isFinite(n.lat) && Number.isFinite(n.lon)) {
        const p = wgs84ToEnu(n.lat, n.lon, origin.altM, origin);
        nodeEnu.set(n.id, { x: p.x, y: p.y });
      }
    } else if (el.type === 'way') {
      const w = el as OverpassWayElement;
      if (Array.isArray(w.nodes) && w.nodes.length >= 2 && w.tags?.['highway']) {
        ways.push(w);
      }
    }
  }

  // Count how many highway ways reference each node ID to locate all topological junctions
  const nodeWayCount = new Map<number, number>();
  for (const w of ways) {
    const uniqueNodesInWay = new Set<number>();
    for (const nid of w.nodes) {
      if (uniqueNodesInWay.has(nid)) {
        // Self-loop node inside single way is also a junction
        nodeWayCount.set(nid, (nodeWayCount.get(nid) ?? 1) + 1);
      } else {
        uniqueNodesInWay.add(nid);
        nodeWayCount.set(nid, (nodeWayCount.get(nid) ?? 0) + 1);
      }
    }
  }

  let sharedJunctionNodeCount = 0;
  for (const c of nodeWayCount.values()) {
    if (c >= 2) sharedJunctionNodeCount += 1;
  }

  interface PendingDirectedEdge {
    readonly id: string;
    readonly name: string;
    readonly kind: RoadKind;
    readonly polyline: readonly Vec2[];
    readonly laneWidthM: number;
    readonly lanes: number;
    readonly speedLimitMps: number;
    readonly fromNodeId: number;
    readonly toNodeId: number;
    readonly osmWayId: number;
    readonly subIndex: number;
    readonly highwayClass: string;
    readonly isOneWay: boolean;
    readonly isBridge: boolean;
  }

  const pendingEdges: PendingDirectedEdge[] = [];
  const tunnelZones: TunnelZone[] = [];
  let splitSubWayCount = 0;

  for (const w of ways) {
    const tags = w.tags ?? {};
    const highway = (tags['highway'] ?? 'road').toLowerCase();
    const kind = classifyRoadKind(highway);
    const speedLimitMps = parseSpeedLimitMps(tags, highway);
    const roadName = formatOsmRoadName(w.id, tags, highway);
    const isBridge = tags['bridge'] === 'yes' || tags['bridge'] === 'viaduct';
    const isTunnel = tags['tunnel'] === 'yes';

    const onewayRaw = (tags['oneway'] ?? '').toLowerCase();
    const isReverseOnly = onewayRaw === '-1' || onewayRaw === 'reverse';
    const isExplicitTwoWay = onewayRaw === 'no' || onewayRaw === 'false' || onewayRaw === '0';
    const isImplicitOneWay =
      highway === 'motorway' ||
      highway === 'motorway_link' ||
      highway === 'trunk_link' ||
      (tags['junction'] ?? '').toLowerCase() === 'roundabout';
    const isForwardOnly =
      !isExplicitTwoWay &&
      !isReverseOnly &&
      (onewayRaw === 'yes' || onewayRaw === 'true' || onewayRaw === '1' || isImplicitOneWay);
    const isBidirectional = !isForwardOnly && !isReverseOnly;

    // Filter to valid projected node IDs
    const validNids = w.nodes.filter((nid) => nodeEnu.has(nid));
    if (validNids.length < 2) continue;

    // Split `validNids` at every internal node shared by >= 2 ways
    const subChains: number[][] = [];
    let curChain: number[] = [validNids[0]!];
    for (let i = 1; i < validNids.length; i++) {
      const nid = validNids[i]!;
      curChain.push(nid);
      const isInternal = i < validNids.length - 1;
      if (isInternal && (nodeWayCount.get(nid) ?? 0) >= 2) {
        subChains.push(curChain);
        curChain = [nid];
      }
    }
    if (curChain.length >= 2) {
      subChains.push(curChain);
    }

    for (let sIdx = 0; sIdx < subChains.length; sIdx++) {
      const chain = subChains[sIdx]!;
      const polyFwd = chain.map((nid) => nodeEnu.get(nid)!);

      // Skip degenerate zero-length chains
      let totalLen = 0;
      for (let k = 0; k < polyFwd.length - 1; k++) {
        totalLen += Math.hypot(
          polyFwd[k + 1]!.x - polyFwd[k]!.x,
          polyFwd[k + 1]!.y - polyFwd[k]!.y
        );
      }
      if (totalLen < 0.25) continue;
      splitSubWayCount += 1;

      if (isTunnel) {
        tunnelZones.push({
          id: `osm_tunnel_${w.id}_${sIdx}`,
          name: roadName,
          polyline: polyFwd,
          widthM: defaultLanesForHighway(highway) * 3.5 + 3.0,
        });
      }

      const startNid = chain[0]!;
      const endNid = chain[chain.length - 1]!;

      if (!isReverseOnly) {
        pendingEdges.push({
          id: `osm_${w.id}_s${sIdx}_fwd`,
          name: roadName,
          kind,
          polyline: polyFwd,
          laneWidthM: 3.5,
          lanes: parseLanes(tags, highway, 'fwd', isBidirectional),
          speedLimitMps,
          fromNodeId: startNid,
          toNodeId: endNid,
          osmWayId: w.id,
          subIndex: sIdx,
          highwayClass: highway,
          isOneWay: !isBidirectional,
          isBridge,
        });
      }

      if (isReverseOnly || isBidirectional) {
        const polyRev = [...polyFwd].reverse();
        pendingEdges.push({
          id: `osm_${w.id}_s${sIdx}_rev`,
          name: roadName,
          kind,
          polyline: polyRev,
          laneWidthM: 3.5,
          lanes: parseLanes(tags, highway, 'rev', isBidirectional),
          speedLimitMps,
          fromNodeId: endNid,
          toNodeId: startNid,
          osmWayId: w.id,
          subIndex: sIdx,
          highwayClass: highway,
          isOneWay: isReverseOnly,
          isBridge,
        });
      }
    }
  }

  // Wire directed topological `predecessors` and `successors` across shared junction nodes
  const outgoingByNode = new Map<number, PendingDirectedEdge[]>();
  const incomingByNode = new Map<number, PendingDirectedEdge[]>();

  for (const e of pendingEdges) {
    let outList = outgoingByNode.get(e.fromNodeId);
    if (!outList) {
      outList = [];
      outgoingByNode.set(e.fromNodeId, outList);
    }
    outList.push(e);

    let inList = incomingByNode.get(e.toNodeId);
    if (!inList) {
      inList = [];
      incomingByNode.set(e.toNodeId, inList);
    }
    inList.push(e);
  }

  const isTwinUTurn = (a: PendingDirectedEdge, b: PendingDirectedEdge): boolean =>
    a.osmWayId === b.osmWayId &&
    a.subIndex === b.subIndex &&
    a.fromNodeId === b.toNodeId &&
    a.toNodeId === b.fromNodeId;

  const segments: RoadSegment[] = pendingEdges.map((e) => {
    const succs = (outgoingByNode.get(e.toNodeId) ?? [])
      .filter((cand) => cand.id !== e.id && !isTwinUTurn(e, cand))
      .map((cand) => cand.id);
    const preds = (incomingByNode.get(e.fromNodeId) ?? [])
      .filter((cand) => cand.id !== e.id && !isTwinUTurn(cand, e))
      .map((cand) => cand.id);

    return {
      id: e.id,
      name: e.name,
      kind: e.kind,
      polyline: e.polyline,
      laneWidthM: e.laneWidthM,
      lanes: e.lanes,
      speedLimitMps: e.speedLimitMps,
      successors: succs,
      predecessors: preds,
      osmWayId: e.osmWayId,
      highwayClass: e.highwayClass,
      isOneWay: e.isOneWay,
      isBridge: e.isBridge,
    };
  });

  return {
    roadGraph: {
      segments,
      tunnelZones,
      originWgs84: origin,
    },
    stats: {
      rawNodeCount: nodeEnu.size,
      rawWayCount: ways.length,
      splitSubWayCount,
      directedSegmentCount: segments.length,
      sharedJunctionNodeCount,
    },
  };
}

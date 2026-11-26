import type {
  GnssFix,
  PoseEngineInput,
  PoseEstimate,
  RoadGraph,
  RoadSegment,
  Vec2,
} from '../types/index.ts';

function wrapAngle(rad: number): number {
  let a = rad % (2.0 * Math.PI);
  if (a <= -Math.PI) a += 2.0 * Math.PI;
  if (a > Math.PI) a -= 2.0 * Math.PI;
  return a;
}

interface CompiledNkSegment {
  readonly segment: RoadSegment;
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly totalLenM: number;
  readonly neighborIds: ReadonlySet<string>;
}

interface CompiledNkGraph {
  readonly segments: readonly CompiledNkSegment[];
  readonly byId: ReadonlyMap<string, CompiledNkSegment>;
}

const nkGraphCache = new WeakMap<RoadGraph, CompiledNkGraph>();

function compileNkGraph(roadGraph: RoadGraph): CompiledNkGraph {
  const cached = nkGraphCache.get(roadGraph);
  if (cached) return cached;

  const predToSuccs = new Map<string, string[]>();
  for (const seg of roadGraph.segments) {
    for (const p of seg.predecessors) {
      let list = predToSuccs.get(p);
      if (!list) {
        list = [];
        predToSuccs.set(p, list);
      }
      list.push(seg.id);
    }
  }

  const segments: CompiledNkSegment[] = [];
  const byId = new Map<string, CompiledNkSegment>();

  for (const seg of roadGraph.segments) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let totalLenM = 0;

    for (let i = 0; i < seg.polyline.length; i++) {
      const p = seg.polyline[i]!;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
      if (i > 0) {
        const prev = seg.polyline[i - 1]!;
        totalLenM += Math.hypot(p.x - prev.x, p.y - prev.y);
      }
    }

    const neighbors = new Set<string>();
    for (const s of seg.successors) neighbors.add(s);
    for (const p of seg.predecessors) neighbors.add(p);
    for (const p of seg.predecessors) {
      for (const sib of predToSuccs.get(p) ?? []) {
        if (sib !== seg.id) neighbors.add(sib);
      }
    }

    const cs: CompiledNkSegment = {
      segment: seg,
      minX,
      maxX,
      minY,
      maxY,
      totalLenM,
      neighborIds: neighbors,
    };
    segments.push(cs);
    byId.set(seg.id, cs);
  }

  const compiled: CompiledNkGraph = { segments, byId };
  nkGraphCache.set(roadGraph, compiled);
  return compiled;
}

interface NkProjection {
  readonly closestPt: Vec2;
  readonly distanceM: number;
  readonly arcLenM: number;
  readonly tangentRad: number;
}

function projectToNkSegment(pt: Vec2, seg: RoadSegment): NkProjection {
  let bestDistSq = Infinity;
  let bestX = pt.x;
  let bestY = pt.y;
  let bestArc = 0;
  let bestTangent = 0;
  let cumLen = 0;

  for (let i = 0; i < seg.polyline.length - 1; i++) {
    const a = seg.polyline[i]!;
    const b = seg.polyline[i + 1]!;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const lenSq = dx * dx + dy * dy;
    const len = Math.sqrt(lenSq);
    const t =
      lenSq > 1e-9
        ? Math.max(0, Math.min(1, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / lenSq))
        : 0;
    const px = a.x + t * dx;
    const py = a.y + t * dy;
    const dSq = (pt.x - px) * (pt.x - px) + (pt.y - py) * (pt.y - py);
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestX = px;
      bestY = py;
      bestArc = cumLen + t * len;
      bestTangent = Math.atan2(dy, dx);
    }
    cumLen += len;
  }

  return {
    closestPt: { x: bestX, y: bestY },
    distanceM: Math.sqrt(bestDistSq),
    arcLenM: bestArc,
    tangentRad: bestTangent,
  };
}

/**
 * Standard Newson & Krumm (2009) Distance + Heading HMM Map Matcher:
 * - Emission: Gaussian lateral distance (sigma_z = 4.07 m, canonical Newson-Krumm value)
 *   + heading alignment (sigma_psi = 0.30 rad ~= 17 deg) when moving.
 * - Transition: Exponential distance-ratio penalty exp(-|d_route - d_euclid| / beta) with
 *   beta = 6.0 m for connected edges and a soft off-topology jump penalty (no 25m / 3-fix debounce).
 * - Explicit row normalization on every update.
 */
export class NewsonKrummHmm {
  private posteriors = new Map<string, number>();
  private prevPos: Vec2 | null = null;
  private prevProj = new Map<string, NkProjection>();

  private readonly sigmaPosM = 4.07;
  private readonly sigmaHeadingRad = 0.30;
  private readonly betaRouteM = 6.0;

  reset(): void {
    this.posteriors.clear();
    this.prevPos = null;
    this.prevProj.clear();
  }

  update(
    roadGraph: RoadGraph,
    pos: Vec2,
    headingRad: number,
    speedMps: number
  ): { readonly segmentId: string; readonly confidence: number; readonly projection: NkProjection } {
    const compiled = compileNkGraph(roadGraph);
    const nSeg = compiled.segments.length;
    if (nSeg === 0) {
      return {
        segmentId: 'free_space',
        confidence: 0,
        projection: { closestPt: pos, distanceM: 0, arcLenM: 0, tangentRad: headingRad },
      };
    }

    let candidates: readonly CompiledNkSegment[];
    if (nSeg <= 20) {
      candidates = compiled.segments;
    } else {
      const cullSq = 95.0 * 95.0;
      const set = new Set<CompiledNkSegment>();
      let nearest = compiled.segments[0]!;
      let nearestSq = Infinity;
      for (const cs of compiled.segments) {
        const dx = pos.x < cs.minX ? cs.minX - pos.x : pos.x > cs.maxX ? pos.x - cs.maxX : 0;
        const dy = pos.y < cs.minY ? cs.minY - pos.y : pos.y > cs.maxY ? pos.y - cs.maxY : 0;
        const dSq = dx * dx + dy * dy;
        if (dSq < nearestSq) {
          nearestSq = dSq;
          nearest = cs;
        }
        if (dSq <= cullSq) set.add(cs);
        if ((this.posteriors.get(cs.segment.id) ?? 0) > 1e-6) {
          set.add(cs);
          for (const nid of cs.neighborIds) {
            const ncs = compiled.byId.get(nid);
            if (ncs) set.add(ncs);
          }
        }
      }
      if (set.size === 0) set.add(nearest);
      candidates = [...set];
    }

    const projections = new Map<string, NkProjection>();
    for (const cs of candidates) {
      projections.set(cs.segment.id, projectToNkSegment(pos, cs.segment));
    }

    const isInitial = this.posteriors.size === 0 || this.prevPos === null;
    const dEuclid = this.prevPos
      ? Math.hypot(pos.x - this.prevPos.x, pos.y - this.prevPos.y)
      : 0;

    // Build explicitly row-normalized Newson-Krumm transition probabilities
    const rowTrans = new Map<string, Map<string, number>>();
    if (!isInitial) {
      for (const src of candidates) {
        const sid = src.segment.id;
        if ((this.posteriors.get(sid) ?? 0) <= 1e-18) continue;
        const sPrev = this.prevProj.get(sid) ?? projections.get(sid)!;
        const row = new Map<string, number>();
        let rowSum = 0;

        for (const dst of candidates) {
          const did = dst.segment.id;
          const dCurr = projections.get(did)!;
          let score: number;
          if (sid === did) {
            const dRoute = Math.abs(dCurr.arcLenM - sPrev.arcLenM);
            score = Math.exp(-Math.abs(dRoute - dEuclid) / this.betaRouteM);
          } else if (src.segment.successors.includes(did)) {
            const dRoute = Math.max(0, src.totalLenM - sPrev.arcLenM) + dCurr.arcLenM;
            score = Math.exp(-Math.abs(dRoute - dEuclid) / this.betaRouteM);
          } else if (src.segment.predecessors.includes(did)) {
            const dRoute = sPrev.arcLenM + Math.max(0, dst.totalLenM - dCurr.arcLenM);
            score = 0.25 * Math.exp(-Math.abs(dRoute - dEuclid) / this.betaRouteM);
          } else if (src.neighborIds.has(did)) {
            // Sibling fork branch: allow direct crossing penalized by lateral jump
            const jumpM = Math.hypot(
              dCurr.closestPt.x - sPrev.closestPt.x,
              dCurr.closestPt.y - sPrev.closestPt.y
            );
            score = 0.35 * Math.exp(-Math.abs(jumpM - dEuclid) / this.betaRouteM);
          } else {
            // Topologically disconnected edge (soft penalty, no hard 25 m / 3-fix debounce)
            const jumpM = Math.hypot(
              dCurr.closestPt.x - sPrev.closestPt.x,
              dCurr.closestPt.y - sPrev.closestPt.y
            );
            score = 0.015 * Math.exp(-jumpM / this.betaRouteM);
          }
          const w = Math.max(1e-12, score);
          row.set(did, w);
          rowSum += w;
        }

        const inv = 1.0 / rowSum;
        for (const [did, w] of row) {
          row.set(did, w * inv);
        }
        rowTrans.set(sid, row);
      }
    }

    const logUnnorm = new Map<string, number>();
    let maxLog = -Infinity;
    const useHeading = speedMps > 1.5;

    for (const target of candidates) {
      const tid = target.segment.id;
      const tProj = projections.get(tid)!;

      let priorProb = 0;
      if (isInitial) {
        priorProb = 1.0 / candidates.length;
      } else {
        for (const src of candidates) {
          const sid = src.segment.id;
          const pSrc = this.posteriors.get(sid) ?? 0;
          if (pSrc <= 1e-18) continue;
          const tProb = rowTrans.get(sid)?.get(tid) ?? 1e-12;
          priorProb += pSrc * tProb;
        }
      }
      priorProb = Math.max(priorProb, 1e-20);

      const zPos = tProj.distanceM / this.sigmaPosM;
      const zHead = useHeading
        ? wrapAngle(headingRad - tProj.tangentRad) / this.sigmaHeadingRad
        : 0;
      const logEmit = -0.5 * (zPos * zPos + zHead * zHead);
      const lp = Math.log(priorProb) + logEmit;
      logUnnorm.set(tid, lp);
      if (lp > maxLog) maxLog = lp;
    }

    let sumExp = 0;
    const weights = new Map<string, number>();
    for (const [id, lp] of logUnnorm) {
      const w = Math.exp(lp - maxLog);
      weights.set(id, w);
      sumExp += w;
    }

    this.posteriors.clear();
    let bestId = candidates[0]!.segment.id;
    let bestProb = -1;
    for (const [id, w] of weights) {
      const p = w / sumExp;
      this.posteriors.set(id, Math.max(p, 1e-20));
      if (p > bestProb) {
        bestProb = p;
        bestId = id;
      }
    }

    this.prevPos = { x: pos.x, y: pos.y };
    this.prevProj = projections;

    return {
      segmentId: bestId,
      confidence: bestProb,
      projection: projections.get(bestId)!,
    };
  }
}

/**
 * AgeCompCVBaseline:
 * Competent GNSS-only comparator with zero artificial strawman bottlenecks:
 * 1. Compensates `fixAgeMs` via constant-velocity extrapolation from `tFixMs = tArrivalMs - fixAgeMs`
 *    forward to `tNow`: `p(tNow) = p_fix + v_fix * (tNow - tFixMs)`.
 * 2. Coasts smoothly at last Doppler velocity during GNSS outages/tunnels (up to 12 s) instead of freezing dead.
 * 3. Uses unlagged Doppler course (no 500 ms bearing slerp).
 * 4. Map-matches via a standard Newson-Krumm (2009) distance + heading HMM (no 25 m / 3-fix hysteresis).
 */
export class AgeCompCVBaseline {
  private readonly hmm = new NewsonKrummHmm();
  private currFix: GnssFix | null = null;
  private lastHeadingRad = 0;
  private lastMatchSegId = 'free_space';
  private lastMatchConf = 0;
  private readonly maxCoastSec: number;

  constructor(maxCoastSec = 12.0) {
    this.maxCoastSec = maxCoastSec;
  }

  reset(): void {
    this.hmm.reset();
    this.currFix = null;
    this.lastHeadingRad = 0;
    this.lastMatchSegId = 'free_space';
    this.lastMatchConf = 0;
  }

  step(input: PoseEngineInput): PoseEstimate {
    const { gnssFix, roadGraph, tNow } = input;
    let fixArrived = false;

    if (gnssFix !== null) {
      this.currFix = gnssFix;
      fixArrived = true;
      const spd = Math.hypot(gnssFix.vx, gnssFix.vy);
      if (spd > 1.0) {
        this.lastHeadingRad = Math.atan2(gnssFix.vy, gnssFix.vx);
      }
    }

    if (this.currFix === null) {
      const defaultSeg = roadGraph.segments[0]?.id ?? 'free_space';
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
        alignmentConfidence: 0,
        estimatedMountYawRad: 0,
        retrodictionCount: 0,
        gatedOutlierCount: 0,
      };
    }

    const curr = this.currFix;
    const rawAgeSec = Math.max(0, (tNow - curr.tFixMs) / 1000.0);
    const coastSec = Math.min(rawAgeSec, this.maxCoastSec);
    const speed = Math.hypot(curr.vx, curr.vy);
    const isStopped = speed < 0.5;
    const vx = isStopped ? 0 : curr.vx;
    const vy = isStopped ? 0 : curr.vy;

    const predX = curr.x + vx * coastSec;
    const predY = curr.y + vy * coastSec;

    // Update Newson-Krumm HMM on each arriving GNSS fix (canonical discrete-epoch HMM)
    // using the age-compensated position at `tNow`, and also on the initial fix
    if (fixArrived || this.lastMatchSegId === 'free_space') {
      const res = this.hmm.update(
        roadGraph,
        { x: predX, y: predY },
        this.lastHeadingRad,
        isStopped ? 0 : speed
      );
      this.lastMatchSegId = res.segmentId;
      this.lastMatchConf = res.confidence;
    }

    return {
      tMs: tNow,
      x: predX,
      y: predY,
      headingRad: this.lastHeadingRad,
      speedMps: isStopped ? 0 : speed,
      vx,
      vy,
      yawRateRadps: 0,
      longitudinalAccelMps2: 0,
      matchedSegmentId: this.lastMatchSegId,
      matchConfidence: this.lastMatchConf,
      estimatedLatencyMs: 0,
      alignmentConfidence: 0,
      estimatedMountYawRad: 0,
      retrodictionCount: 0,
      gatedOutlierCount: 0,
    };
  }
}

/**
 * Raw OS Location Provider evaluator (`RawOS_FLP` / `RawOS_GPS`):
 * Evaluates raw OS fixes directly in two transparent modes:
 * - `'arrival_hold'`: sample-and-hold raw OS fix `(x, y)` upon `tArrivalMs` (no extrapolation)
 * - `'age_extrap'`: simple linear `fix_age` + inter-fix extrapolation `p_fix + v_fix * (tNow - tFixMs)`
 */
export class RawOsFixBaseline {
  private readonly mode: 'arrival_hold' | 'age_extrap';
  private currFix: GnssFix | null = null;
  private lastHeadingRad = 0;

  constructor(mode: 'arrival_hold' | 'age_extrap') {
    this.mode = mode;
  }

  reset(): void {
    this.currFix = null;
    this.lastHeadingRad = 0;
  }

  step(input: PoseEngineInput): PoseEstimate {
    const { gnssFix, tNow } = input;
    if (gnssFix !== null) {
      this.currFix = gnssFix;
      const sp = Math.hypot(gnssFix.vx, gnssFix.vy);
      if (sp > 1.0) this.lastHeadingRad = Math.atan2(gnssFix.vy, gnssFix.vx);
    }

    if (this.currFix === null) {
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
        matchedSegmentId: 'free_space',
        matchConfidence: 0,
        estimatedLatencyMs: 0,
        alignmentConfidence: 0,
        estimatedMountYawRad: 0,
        retrodictionCount: 0,
        gatedOutlierCount: 0,
      };
    }

    const curr = this.currFix;
    const speed = Math.hypot(curr.vx, curr.vy);
    const dtSec =
      this.mode === 'age_extrap' ? Math.min(5.0, Math.max(0, (tNow - curr.tFixMs) / 1000.0)) : 0;
    const vx = speed < 0.5 ? 0 : curr.vx;
    const vy = speed < 0.5 ? 0 : curr.vy;

    return {
      tMs: tNow,
      x: curr.x + vx * dtSec,
      y: curr.y + vy * dtSec,
      headingRad: this.lastHeadingRad,
      speedMps: speed < 0.5 ? 0 : speed,
      vx,
      vy,
      yawRateRadps: 0,
      longitudinalAccelMps2: 0,
      matchedSegmentId: 'free_space',
      matchConfidence: 0,
      estimatedLatencyMs: this.mode === 'age_extrap' ? 0 : Math.max(0, tNow - curr.tFixMs),
      alignmentConfidence: 0,
      estimatedMountYawRad: 0,
      retrodictionCount: 0,
      gatedOutlierCount: 0,
    };
  }
}

import type { RoadGraph, RoadSegment, Vec2 } from '../types/index.ts';
import { clamp, wrapAngle } from './math.ts';

interface CompiledPiece {
  readonly ax: number;
  readonly ay: number;
  readonly dx: number;
  readonly dy: number;
  readonly len: number;
  readonly lenSq: number;
  readonly cumLenStart: number;
  readonly tangentRad: number;
  readonly curvatureMInv: number;
}

interface CompiledSegment {
  readonly segment: RoadSegment;
  readonly totalLenM: number;
  readonly halfWidthM: number;
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly pieces: readonly CompiledPiece[];
  readonly siblingIds: ReadonlySet<string>;
  readonly neighborIds: ReadonlySet<string>;
}

interface CompiledRoadGraph {
  readonly segments: readonly CompiledSegment[];
  readonly byId: ReadonlyMap<string, CompiledSegment>;
}

const graphCache = new WeakMap<RoadGraph, CompiledRoadGraph>();

function compileRoadGraph(roadGraph: RoadGraph): CompiledRoadGraph {
  const cached = graphCache.get(roadGraph);
  if (cached) return cached;

  const predToSuccs = new Map<string, string[]>();
  for (const seg of roadGraph.segments) {
    for (const p of seg.predecessors) {
      let arr = predToSuccs.get(p);
      if (!arr) {
        arr = [];
        predToSuccs.set(p, arr);
      }
      arr.push(seg.id);
    }
  }

  const compiledSegments: CompiledSegment[] = [];
  const byId = new Map<string, CompiledSegment>();

  for (const seg of roadGraph.segments) {
    const rawTangents: number[] = [];
    const rawLens: number[] = [];
    let cum = 0;

    for (let i = 0; i < seg.polyline.length - 1; i++) {
      const a = seg.polyline[i]!;
      const b = seg.polyline[i + 1]!;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const len = Math.hypot(dx, dy);
      rawTangents.push(Math.atan2(dy, dx));
      rawLens.push(len);
    }

    const pieces: CompiledPiece[] = [];
    for (let i = 0; i < rawLens.length; i++) {
      const a = seg.polyline[i]!;
      const b = seg.polyline[i + 1]!;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const len = rawLens[i]!;

      let kappa = 0;
      if (rawLens.length >= 2) {
        const i0 = Math.max(0, i - 1);
        const i1 = Math.min(rawLens.length - 1, i + 1);
        if (i1 > i0) {
          let spanLen = 0;
          for (let m = i0; m < i1; m++) {
            spanLen += 0.5 * (rawLens[m]! + rawLens[m + 1]!);
          }
          if (spanLen > 1e-4) {
            kappa = wrapAngle(rawTangents[i1]! - rawTangents[i0]!) / spanLen;
          }
        }
      }

      pieces.push({
        ax: a.x,
        ay: a.y,
        dx,
        dy,
        len,
        lenSq: len * len,
        cumLenStart: cum,
        tangentRad: rawTangents[i]!,
        curvatureMInv: kappa,
      });
      cum += len;
    }

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const pt of seg.polyline) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
    }

    const siblings = new Set<string>();
    for (const p of seg.predecessors) {
      const succs = predToSuccs.get(p) ?? [];
      for (const sid of succs) {
        if (sid !== seg.id) siblings.add(sid);
      }
    }

    const neighbors = new Set<string>(siblings);
    for (const s of seg.successors) neighbors.add(s);
    for (const p of seg.predecessors) neighbors.add(p);

    const compiled: CompiledSegment = {
      segment: seg,
      totalLenM: cum,
      halfWidthM: 0.5 * seg.lanes * seg.laneWidthM,
      minX,
      maxX,
      minY,
      maxY,
      pieces,
      siblingIds: siblings,
      neighborIds: neighbors,
    };
    compiledSegments.push(compiled);
    byId.set(seg.id, compiled);
  }

  const out: CompiledRoadGraph = { segments: compiledSegments, byId };
  graphCache.set(roadGraph, out);
  return out;
}

export interface SegmentProjection {
  readonly closestPt: Vec2;
  readonly signedLateralM: number;
  readonly absLateralM: number;
  readonly arcLenM: number;
  readonly totalLenM: number;
  readonly tangentRad: number;
  readonly curvatureMInv: number;
}

function projectOntoCompiled(pt: Vec2, cs: CompiledSegment): SegmentProjection {
  let bestDistSq = Infinity;
  let bestPiece = cs.pieces[0]!;
  let bestT = 0;
  let bestPx = pt.x;
  let bestPy = pt.y;

  for (const piece of cs.pieces) {
    const t =
      piece.lenSq > 1e-9
        ? Math.max(
            0,
            Math.min(1, ((pt.x - piece.ax) * piece.dx + (pt.y - piece.ay) * piece.dy) / piece.lenSq)
          )
        : 0;
    const px = piece.ax + t * piece.dx;
    const py = piece.ay + t * piece.dy;
    const dSq = (pt.x - px) * (pt.x - px) + (pt.y - py) * (pt.y - py);
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestPiece = piece;
      bestT = t;
      bestPx = px;
      bestPy = py;
    }
  }

  const arcLenM = bestPiece.cumLenStart + bestT * bestPiece.len;
  const tangentRad = wrapAngle(
    bestPiece.tangentRad + (bestT - 0.5) * bestPiece.len * bestPiece.curvatureMInv
  );
  const nx = -Math.sin(tangentRad);
  const ny = Math.cos(tangentRad);
  const signedLateralM = (pt.x - bestPx) * nx + (pt.y - bestPy) * ny;

  return {
    closestPt: { x: bestPx, y: bestPy },
    signedLateralM,
    absLateralM: Math.sqrt(bestDistSq),
    arcLenM,
    totalLenM: cs.totalLenM,
    tangentRad,
    curvatureMInv: bestPiece.curvatureMInv,
  };
}

export interface MapMatchResult {
  readonly segmentId: string;
  readonly confidence: number;
  readonly corridorConfidence: number;
  readonly projection: SegmentProjection;
}

export interface YawMapMatcherOptions {
  /** Whether to include the curvature-yaw-rate term (omega_z - v * kappa_s) in HMM scoring/transitions (default true) */
  readonly enableCurvatureTerm?: boolean;
}

/**
 * First-Order Rate-Invariant Yaw-Aware Multi-Hypothesis HMM Road Matcher:
 * 1. Scales emission log-likelihoods by `dtSec / tauObs` (`tauObs = 0.025 s`) and constructs
 *    explicitly row-normalized transition rows from first-order edge hazards `1 - exp(-lambda * dtSec)`
 *    (a first-order approximation to `exp(Q * dtSec)` accurate to O(lambda * dtSec)), keeping
 *    30 Hz, 60 Hz, and 120 Hz update loops closely consistent.
 * 2. Replaces hardcoded gore distance cutoffs with a kinematic + geometric fork model
 *    (curvature yaw-rate alignment OR post-divider fork-bisector heading divergence)
 *    that handles late exit swerves while rejecting mainline lane changes near forks.
 */
export class YawMapMatcher {
  private posteriors = new Map<string, number>();
  private lastMaxRowSumError = 0;

  private readonly sigmaPosM = 3.5;
  private readonly sigmaHeadingRad = 0.105;
  private readonly sigmaYawRateRadps = 0.072;
  /** Reference observation horizon (s) for first-order rate-invariant emission scaling */
  private readonly tauObsSec = 0.025;
  private readonly enableCurvatureTerm: boolean;

  constructor(options: YawMapMatcherOptions = {}) {
    this.enableCurvatureTerm = options.enableCurvatureTerm ?? true;
  }

  reset(): void {
    this.posteriors.clear();
    this.lastMaxRowSumError = 0;
  }

  /** Maximum |sum_j T(i -> j) - 1.0| across active transition rows on the most recent update */
  getLastMaxRowSumError(): number {
    return this.lastMaxRowSumError;
  }

  update(
    roadGraph: RoadGraph,
    pos: Vec2,
    headingRad: number,
    speedMps: number,
    yawRateRadps: number,
    dtSec = 1.0 / 60.0
  ): MapMatchResult {
    const compiled = compileRoadGraph(roadGraph);
    const nSeg = compiled.segments.length;
    if (nSeg === 0) {
      return {
        segmentId: 'free_space',
        confidence: 0,
        corridorConfidence: 0,
        projection: {
          closestPt: pos,
          signedLateralM: 0,
          absLateralM: 0,
          arcLenM: 0,
          totalLenM: 0,
          tangentRad: headingRad,
          curvatureMInv: 0,
        },
      };
    }

    const effDt = clamp(dtSec, 0.002, 0.20);
    const obsScale = effDt / this.tauObsSec;
    const isInitial = this.posteriors.size === 0;

    // Fast AABB spatial pre-filter + active-posterior topological closure for city-scale OSM graphs
    let candidates: readonly CompiledSegment[];
    if (nSeg <= 20) {
      candidates = compiled.segments;
    } else {
      const cullRadiusSq = 95.0 * 95.0;
      const candSet = new Set<CompiledSegment>();
      let nearestCs = compiled.segments[0]!;
      let nearestBoxDistSq = Infinity;

      for (const cs of compiled.segments) {
        const dx = pos.x < cs.minX ? cs.minX - pos.x : pos.x > cs.maxX ? pos.x - cs.maxX : 0;
        const dy = pos.y < cs.minY ? cs.minY - pos.y : pos.y > cs.maxY ? pos.y - cs.maxY : 0;
        const dSq = dx * dx + dy * dy;
        if (dSq < nearestBoxDistSq) {
          nearestBoxDistSq = dSq;
          nearestCs = cs;
        }
        if (dSq <= cullRadiusSq) {
          candSet.add(cs);
        }
        if ((this.posteriors.get(cs.segment.id) ?? 0) > 1e-6) {
          candSet.add(cs);
          for (const nid of cs.neighborIds) {
            const ncs = compiled.byId.get(nid);
            if (ncs) candSet.add(ncs);
          }
        }
      }
      if (candSet.size === 0) {
        candSet.add(nearestCs);
      }
      candidates = [...candSet];
    }

    const projections = new Map<string, SegmentProjection>();
    for (const cs of candidates) {
      projections.set(cs.segment.id, projectOntoCompiled(pos, cs));
    }

    // Sparse first-order rate-invariant Markov transitions with explicit exact row normalization
    const minJumpProb = 1.0 - Math.exp(-1e-9 * effDt);
    const rowTrans = new Map<
      string,
      { selfProb: number; disconnectedProb: number; jumps: Map<string, number> }
    >();
    let maxRowSumErr = 0;
    if (!isInitial) {
      for (const src of candidates) {
        const sid = src.segment.id;
        if ((this.posteriors.get(sid) ?? 0) <= 1e-18) continue;
        const sProj = projections.get(sid)!;
        const jumps = new Map<string, number>();
        let offDiagSum = 0;

        for (const did of src.neighborIds) {
          const dst = compiled.byId.get(did);
          const dProj = projections.get(did);
          if (!dst || !dProj) continue;
          const rate = this.transitionHazardRate(
            src,
            sProj,
            dst,
            dProj,
            headingRad,
            speedMps,
            yawRateRadps
          );
          const pJump = 1.0 - Math.exp(-rate * effDt);
          jumps.set(did, pJump);
          offDiagSum += pJump;
        }

        const disconnectedCount = Math.max(0, candidates.length - 1 - jumps.size);
        offDiagSum += disconnectedCount * minJumpProb;

        let selfProb: number;
        let disconnectedProb = minJumpProb;
        if (offDiagSum > 0.92) {
          const norm = 0.92 / offDiagSum;
          for (const [did, val] of jumps) {
            jumps.set(did, val * norm);
          }
          disconnectedProb = minJumpProb * norm;
          selfProb = 0.08;
        } else {
          selfProb = 1.0 - offDiagSum;
        }

        // Explicitly normalize each transition row so sum_j T(src -> j) === 1.0 across active candidates
        let rowTotal = selfProb + disconnectedCount * disconnectedProb;
        for (const val of jumps.values()) rowTotal += val;
        if (rowTotal > 0) {
          const invRow = 1.0 / rowTotal;
          selfProb *= invRow;
          disconnectedProb *= invRow;
          for (const [did, val] of jumps) {
            jumps.set(did, val * invRow);
          }
        }
        let verifiedTotal = selfProb + disconnectedCount * disconnectedProb;
        for (const val of jumps.values()) verifiedTotal += val;
        const rowErr = Math.abs(verifiedTotal - 1.0);
        if (rowErr > maxRowSumErr) maxRowSumErr = rowErr;

        rowTrans.set(sid, { selfProb, disconnectedProb, jumps });
      }
    }
    this.lastMaxRowSumError = maxRowSumErr;

    const logUnnorm = new Map<string, number>();
    let maxLog = -Infinity;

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
          const rt = rowTrans.get(sid);
          const tProb =
            sid === tid
              ? (rt?.selfProb ?? 1.0)
              : (rt?.jumps.get(tid) ?? rt?.disconnectedProb ?? minJumpProb);
          priorProb += pSrc * tProb;
        }
      }
      priorProb = Math.max(priorProb, 1e-20);

      const legalCorridorHalfM =
        0.5 * Math.max(0, target.segment.lanes - 1) * target.segment.laneWidthM +
        0.35 * target.segment.laneWidthM;
      const effPosErr = Math.max(0, tProj.absLateralM - legalCorridorHalfM);
      const zPos = effPosErr / this.sigmaPosM;
      const zHeading = wrapAngle(headingRad - tProj.tangentRad) / this.sigmaHeadingRad;

      const expectedYawRate = speedMps * tProj.curvatureMInv;
      const moveScale = speedMps > 2.5 ? 1.0 : speedMps / 2.5;
      const zYawRate = this.enableCurvatureTerm
        ? (moveScale * (yawRateRadps - expectedYawRate)) / this.sigmaYawRateRadps
        : 0;

      // First-order rate-invariant emission scaling across 30 Hz / 60 Hz / 120 Hz loops
      const logEmission = -0.5 * obsScale * (zPos * zPos + zHeading * zHeading + zYawRate * zYawRate);
      const logPost = Math.log(priorProb) + logEmission;
      logUnnorm.set(tid, logPost);
      if (logPost > maxLog) maxLog = logPost;
    }

    let sumExp = 0;
    const nextPost = new Map<string, number>();
    for (const [id, lp] of logUnnorm) {
      const w = Math.exp(lp - maxLog);
      nextPost.set(id, w);
      sumExp += w;
    }

    // Clear stale posteriors outside active candidate set and normalize active posteriors
    this.posteriors.clear();
    let bestId = candidates[0]!.segment.id;
    let bestProb = -1;
    for (const [id, w] of nextPost) {
      const p = w / sumExp;
      this.posteriors.set(id, Math.max(p, 1e-20));
      if (p > bestProb) {
        bestProb = p;
        bestId = id;
      }
    }

    const bestProj = projections.get(bestId)!;
    const bestCs = compiled.byId.get(bestId)!;
    let corridorProb = bestProb;
    for (const [otherId, w] of nextPost) {
      if (otherId === bestId) continue;
      const isTopologicalNeighbor =
        bestCs.segment.predecessors.includes(otherId) ||
        bestCs.segment.successors.includes(otherId);
      if (!isTopologicalNeighbor) continue;
      const otherProj = projections.get(otherId)!;
      const dTangent = Math.abs(wrapAngle(bestProj.tangentRad - otherProj.tangentRad));
      const dKappa = Math.abs(bestProj.curvatureMInv - otherProj.curvatureMInv);
      const dLat = Math.abs(bestProj.signedLateralM - otherProj.signedLateralM);
      if (dTangent < 0.04 && dKappa < 0.004 && dLat < 0.6) {
        corridorProb += w / sumExp;
      }
    }

    return {
      segmentId: bestId,
      confidence: bestProb,
      corridorConfidence: Math.min(1.0, corridorProb),
      projection: bestProj,
    };
  }

  /**
   * Continuous-time Markov transition hazard rate lambda(src -> dst) in s^-1.
   * Zero hardcoded gore distances — relies purely on topological connectivity, roadway widths,
   * curvature yaw-rate agreement, and fork-angle bisector divergence.
   */
  private transitionHazardRate(
    src: CompiledSegment,
    srcProj: SegmentProjection,
    dst: CompiledSegment,
    dstProj: SegmentProjection,
    headingRad: number,
    speedMps: number,
    yawRateRadps: number
  ): number {
    const did = dst.segment.id;
    const nearEndOfSrc = srcProj.arcLenM >= srcProj.totalLenM - Math.max(12.0, speedMps * 0.75);
    const isSuccessor = src.segment.successors.includes(did);

    // 1. Standard downstream topological junction transition
    if (isSuccessor && nearEndOfSrc) {
      return 12.0 / Math.max(1, src.segment.successors.length);
    }

    // 2. General Kinematic + Geometric Fork-Sibling Transition (no hardcoded gore distance!)
    if (src.siblingIds.has(did)) {
      const combinedGapM = srcProj.absLateralM + dstProj.absLateralM;
      // Roadways are within physical gore-crossing proximity
      if (combinedGapM < src.halfWidthM + dst.halfWidthM + 8.0) {
        const dstExpectedOmega = speedMps * dstProj.curvatureMInv;
        const srcExpectedOmega = speedMps * srcProj.curvatureMInv;

        // Mechanism A: Active curvature-matched turn initiation (e.g. normal exit turn at gore)
        const curvingOntoDst =
          this.enableCurvatureTerm &&
          Math.abs(dstExpectedOmega - srcExpectedOmega) > 0.12 &&
          Math.abs(yawRateRadps - dstExpectedOmega) < 0.55 * Math.abs(dstExpectedOmega - srcExpectedOmega);

        // Mechanism B: Late swerve across gore divider anywhere downstream:
        // Vehicle has physically crossed the geometric midline closer to `dst` than `src`,
        // heading has crossed past the angular bisector toward `dst`, and vehicle is not counter-steering back.
        const forkAngle = wrapAngle(dstProj.tangentRad - srcProj.tangentRad);
        const errToDst = Math.abs(wrapAngle(headingRad - dstProj.tangentRad));
        const errToSrc = Math.abs(wrapAngle(headingRad - srcProj.tangentRad));
        const pastAngleBisector =
          Math.abs(forkAngle) > 0.12 && errToDst + 0.015 < errToSrc;
        const steeringTowardOrHoldingDst =
          Math.sign(forkAngle) * yawRateRadps >= -0.035 ||
          srcProj.absLateralM > src.halfWidthM - 0.4;
        const crossedPhysicalDivider = dstProj.absLateralM <= srcProj.absLateralM;
        const withinDstCaptureZone =
          dstProj.absLateralM < dst.halfWidthM + 2.5 && crossedPhysicalDivider;

        if (curvingOntoDst || (pastAngleBisector && steeringTowardOrHoldingDst && withinDstCaptureZone)) {
          return 18.0;
        }
        // Only allow a small sibling crawl rate once physically past the divider; before crossing,
        // treat the gore divider as a barrier (1e-9) so swerves still inside mainline do not commit early.
        return crossedPhysicalDivider ? 0.01 : 1e-9;
      }
    }

    // 3. Slight backward boundary jitter near segment start ONLY when crawling/stopped (< 2.0 m/s)
    if (src.segment.predecessors.includes(did) && srcProj.arcLenM < 4.0 && speedMps < 2.0) {
      return 1.5;
    }

    // 4. Topologically disconnected road (e.g. barrier-separated parallel service road)
    return 1e-9;
  }
}

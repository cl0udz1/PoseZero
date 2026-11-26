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

function slerpAngle(fromRad: number, toRad: number, alpha: number): number {
  const diff = wrapAngle(toRad - fromRad);
  return wrapAngle(fromRad + alpha * diff);
}

interface PolylineProjection {
  readonly closestPt: Vec2;
  readonly distanceM: number;
  readonly arcLenM: number;
  readonly totalLenM: number;
  readonly tangentRad: number;
}

function projectToSegment(pt: Vec2, seg: RoadSegment): PolylineProjection {
  let bestDistSq = Infinity;
  let bestPt: Vec2 = seg.polyline[0] ?? pt;
  let bestArc = 0;
  let bestTangent = 0;
  let cumLen = 0;

  for (let i = 0; i < seg.polyline.length - 1; i++) {
    const a = seg.polyline[i]!;
    const b = seg.polyline[i + 1]!;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const lenSq = dx * dx + dy * dy;
    const segLen = Math.sqrt(lenSq);
    const t = lenSq > 1e-9 ? Math.max(0, Math.min(1, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / lenSq)) : 0;
    const px = a.x + t * dx;
    const py = a.y + t * dy;
    const dSq = (pt.x - px) * (pt.x - px) + (pt.y - py) * (pt.y - py);
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestPt = { x: px, y: py };
      bestArc = cumLen + t * segLen;
      bestTangent = Math.atan2(dy, dx);
    }
    cumLen += segLen;
  }

  return {
    closestPt: bestPt,
    distanceM: Math.sqrt(bestDistSq),
    arcLenM: bestArc,
    totalLenM: cumLen,
    tangentRad: bestTangent,
  };
}

export interface NaiveBaselineOptions {
  /** Corridor lateral deviation threshold before counting an off-corridor fix (default 25.0 m) */
  readonly corridorDebounceDistM?: number;
  /** Consecutive off-corridor fixes required before switching segments (default 3) */
  readonly corridorDebounceFixes?: number;
  /** Bearing exponential slerp time constant in ms (default 500.0 ms; 0 disables slerp) */
  readonly bearingSlerpTauMs?: number;
}

/**
 * NaiveBaseline (Red Puck):
 * Uncompensated OS-location baseline with configurable corridor hysteresis:
 * 1. Ignores `fixAgeMs` (treats arrival time as measurement time)
 * 2. Smoothly interpolates between consecutive arrived fixes over nominal period
 * 3. Applies a single exponential bearing slerp per step (default 500 ms)
 * 4. Uses a configurable lateral corridor debounce (default 25 m / 3 consecutive fixes)
 * 5. IMU Dead Reckoning disabled (supports map-free mode when roadGraph.segments is empty)
 */
export class NaiveBaseline {
  private readonly corridorDebounceDistM: number;
  private readonly corridorDebounceFixes: number;
  private readonly bearingSlerpTauMs: number;

  private prevFix: GnssFix | null = null;
  private currFix: GnssFix | null = null;
  private lastTNow: number | null = null;
  private smoothedHeadingRad = 0;
  private headingInitialized = false;
  private activeSegmentId = '';
  private consecutiveOffCorridorFixes = 0;

  constructor(options: NaiveBaselineOptions = {}) {
    this.corridorDebounceDistM = options.corridorDebounceDistM ?? 25.0;
    this.corridorDebounceFixes = options.corridorDebounceFixes ?? 3;
    this.bearingSlerpTauMs = options.bearingSlerpTauMs ?? 500.0;
  }

  reset(): void {
    this.prevFix = null;
    this.currFix = null;
    this.lastTNow = null;
    this.smoothedHeadingRad = 0;
    this.headingInitialized = false;
    this.activeSegmentId = '';
    this.consecutiveOffCorridorFixes = 0;
  }

  step(input: PoseEngineInput): PoseEstimate {
    const { gnssFix, roadGraph, tNow } = input;
    const dtMs = this.lastTNow !== null ? Math.max(0, tNow - this.lastTNow) : 16.67;
    this.lastTNow = tNow;

    if (gnssFix !== null) {
      this.prevFix = this.currFix ?? gnssFix;
      this.currFix = gnssFix;
      this.updateCorridorOnFix(gnssFix, roadGraph);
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

    const prev = this.prevFix ?? this.currFix;
    const curr = this.currFix;
    const nominalPeriodMs = Math.max(180, curr.tArrivalMs - prev.tArrivalMs || 200);
    const elapsedSinceArrivalMs = Math.max(0, tNow - curr.tArrivalMs);

    let rawX: number;
    let rawY: number;
    if (elapsedSinceArrivalMs <= nominalPeriodMs) {
      const alpha = elapsedSinceArrivalMs / nominalPeriodMs;
      rawX = prev.x + alpha * (curr.x - prev.x);
      rawY = prev.y + alpha * (curr.y - prev.y);
    } else {
      rawX = curr.x;
      rawY = curr.y;
    }

    const rawSpeed = Math.hypot(curr.vx, curr.vy);
    const rawCourse = rawSpeed > 0.6 ? Math.atan2(curr.vy, curr.vx) : this.smoothedHeadingRad;

    let outX = rawX;
    let outY = rawY;
    let targetBearingRad = rawCourse;

    const activeSeg = roadGraph.segments.find((s) => s.id === this.activeSegmentId);
    if (activeSeg) {
      const proj = projectToSegment({ x: rawX, y: rawY }, activeSeg);
      if (proj.distanceM <= this.corridorDebounceDistM) {
        outX = proj.closestPt.x;
        outY = proj.closestPt.y;
        targetBearingRad = proj.tangentRad;
      }
    }

    // Single exponential bearing slerp per step
    if (!this.headingInitialized || this.bearingSlerpTauMs <= 0) {
      this.smoothedHeadingRad = targetBearingRad;
      this.headingInitialized = true;
    } else {
      const slerpAlpha = 1.0 - Math.exp(-dtMs / this.bearingSlerpTauMs);
      this.smoothedHeadingRad = slerpAngle(this.smoothedHeadingRad, targetBearingRad, slerpAlpha);
    }

    const effectiveLatencyMs = curr.fixAgeMs + Math.min(elapsedSinceArrivalMs, nominalPeriodMs);

    return {
      tMs: tNow,
      x: outX,
      y: outY,
      headingRad: this.smoothedHeadingRad,
      speedMps: elapsedSinceArrivalMs > 500 ? 0 : rawSpeed,
      vx: rawSpeed * Math.cos(this.smoothedHeadingRad),
      vy: rawSpeed * Math.sin(this.smoothedHeadingRad),
      yawRateRadps: 0,
      longitudinalAccelMps2: 0,
      matchedSegmentId: activeSeg ? this.activeSegmentId : 'free_space',
      matchConfidence: activeSeg ? 0.8 : 0,
      estimatedLatencyMs: effectiveLatencyMs,
      alignmentConfidence: 0,
      estimatedMountYawRad: 0,
      retrodictionCount: 0,
      gatedOutlierCount: 0,
    };
  }

  private updateCorridorOnFix(fix: GnssFix, roadGraph: RoadGraph): void {
    if (roadGraph.segments.length === 0) {
      this.activeSegmentId = 'free_space';
      return;
    }

    const fixPt = { x: fix.x, y: fix.y };
    if (!this.activeSegmentId || this.activeSegmentId === 'free_space') {
      this.activeSegmentId = this.findNearestSegment(fixPt, roadGraph);
      this.consecutiveOffCorridorFixes = 0;
      return;
    }

    let currentSeg = roadGraph.segments.find((s) => s.id === this.activeSegmentId);
    if (!currentSeg) {
      this.activeSegmentId = this.findNearestSegment(fixPt, roadGraph);
      return;
    }

    let proj = projectToSegment(fixPt, currentSeg);
    if (proj.arcLenM >= proj.totalLenM - 2.0 && currentSeg.successors.length > 0) {
      let bestSucc: RoadSegment | null = null;
      let bestAngleDiff = Infinity;
      for (const succId of currentSeg.successors) {
        const succ = roadGraph.segments.find((s) => s.id === succId);
        if (!succ) continue;
        const succProj = projectToSegment(fixPt, succ);
        const angleDiff = Math.abs(wrapAngle(succProj.tangentRad - proj.tangentRad));
        if (angleDiff < bestAngleDiff) {
          bestAngleDiff = angleDiff;
          bestSucc = succ;
        }
      }
      if (bestSucc) {
        currentSeg = bestSucc;
        this.activeSegmentId = bestSucc.id;
        proj = projectToSegment(fixPt, currentSeg);
      }
    }

    if (proj.distanceM > this.corridorDebounceDistM) {
      this.consecutiveOffCorridorFixes += 1;
      if (this.consecutiveOffCorridorFixes >= this.corridorDebounceFixes) {
        this.activeSegmentId = this.findNearestSegment(fixPt, roadGraph);
        this.consecutiveOffCorridorFixes = 0;
      }
    } else {
      this.consecutiveOffCorridorFixes = 0;
    }
  }

  private findNearestSegment(pt: Vec2, roadGraph: RoadGraph): string {
    let bestId = roadGraph.segments[0]?.id ?? 'free_space';
    let bestDist = Infinity;
    for (const seg of roadGraph.segments) {
      const proj = projectToSegment(pt, seg);
      if (proj.distanceM < bestDist) {
        bestDist = proj.distanceM;
        bestId = seg.id;
      }
    }
    return bestId;
  }
}

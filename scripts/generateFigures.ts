import * as fs from 'node:fs';
import * as path from 'node:path';
import { wrapAngle } from '../src/engine/math.ts';
import type { RoadSegment, Vec2 } from '../src/types/index.ts';
import { computeFrameErrors } from '../src/world/replayRunner.ts';
import { type FullBenchmarkReport, runAllBenchmarks } from './benchmarkCore.ts';

const FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";
const FONT_MONO = "'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace";

function esc(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmt(n: number | null, digits = 2): string {
  return n !== null && Number.isFinite(n) ? n.toFixed(digits) : 'N/A';
}

function fmtSigned(n: number | null, digits = 2): string {
  if (n === null || !Number.isFinite(n)) return 'N/A';
  return `${n >= 0 ? '+' : ''}${n.toFixed(digits)}`;
}

function projectPointToSegment(pt: Vec2, seg: RoadSegment): { x: number; y: number } {
  let bestDistSq = Infinity;
  let bestX = pt.x;
  let bestY = pt.y;
  for (let i = 0; i < seg.polyline.length - 1; i++) {
    const a = seg.polyline[i]!;
    const b = seg.polyline[i + 1]!;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const lenSq = dx * dx + dy * dy;
    const u =
      lenSq > 1e-9 ? Math.max(0, Math.min(1, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / lenSq)) : 0;
    const px = a.x + u * dx;
    const py = a.y + u * dy;
    const dSq = (pt.x - px) * (pt.x - px) + (pt.y - py) * (pt.y - py);
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestX = px;
      bestY = py;
    }
  }
  return { x: bestX, y: bestY };
}

// ============================================================================
// FIGURE 1: Real OSM Exit Fork & Curve Trajectory (Factual, Includes AgeCompCV)
// ============================================================================
function buildFig1ExitForkSvg(report: FullBenchmarkReport): string {
  const W = 1100;
  const H = 640;
  const roadGraph = report.flpLog.roadGraph;
  const segById = new Map(roadGraph.segments.map((s) => [s.id, s]));

  const naiveRes = report.fieldComparatorsFlp.find((r) => r.label.startsWith('NaiveBaseline'))!;
  const cvRes = report.fieldComparatorsFlp.find((r) => r.label.startsWith('AgeCompCVBaseline'))!;
  const pzRes = report.fieldComparatorsFlp.find((r) => r.label.startsWith('PoseZero'))!;

  const pzWindow = pzRes.frames.filter((f) => f.tMs >= 63000);
  const naiveWindow = naiveRes.frames.filter((f) => f.tMs >= 63000);
  const cvWindow = cvRes.frames.filter((f) => f.tMs >= 63000);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < pzWindow.length; i++) {
    const p = pzWindow[i]!.est;
    const n = naiveWindow[i]!.est;
    const c = cvWindow[i]!.est;
    minX = Math.min(minX, p.x, n.x, c.x);
    maxX = Math.max(maxX, p.x, n.x, c.x);
    minY = Math.min(minY, p.y, n.y, c.y);
    maxY = Math.max(maxY, p.y, n.y, c.y);
  }

  const worldMinX = minX - 38;
  const worldMaxX = maxX + 32;
  const worldMinY = minY - 28;
  const worldMaxY = maxY + 40;

  const mapX0 = 28;
  const mapY0 = 66;
  const mapW = 706;
  const mapH = 542;
  const sideX0 = 752;
  const sideW = 320;

  const scale = Math.min((mapW - 24) / (worldMaxX - worldMinX), (mapH - 24) / (worldMaxY - worldMinY));
  const cxWorld = 0.5 * (worldMinX + worldMaxX);
  const cyWorld = 0.5 * (worldMinY + worldMaxY);
  const cxScreen = mapX0 + 0.5 * mapW;
  const cyScreen = mapY0 + 0.5 * mapH;

  const sx = (wx: number) => cxScreen + (wx - cxWorld) * scale;
  const sy = (wy: number) => cyScreen - (wy - cyWorld) * scale;

  const visMinX = cxWorld - (0.5 * mapW) / scale;
  const visMaxX = cxWorld + (0.5 * mapW) / scale;
  const visMinY = cyWorld - (0.5 * mapH) / scale;
  const visMaxY = cyWorld + (0.5 * mapH) / scale;

  // ENU 50 m grid
  const gridLines: string[] = [];
  for (let gx = Math.ceil(visMinX / 50) * 50; gx <= visMaxX; gx += 50) {
    const px = sx(gx);
    gridLines.push(
      `<line x1="${fmt(px, 1)}" y1="${mapY0}" x2="${fmt(px, 1)}" y2="${mapY0 + mapH}" stroke="#17202e" stroke-width="1"/>`,
      `<text x="${fmt(px, 1)}" y="${mapY0 + mapH - 6}" fill="#48566a" font-family="${FONT_MONO}" font-size="9.5" text-anchor="middle">${gx}m E</text>`
    );
  }
  for (let gy = Math.ceil(visMinY / 50) * 50; gy <= visMaxY; gy += 50) {
    const py = sy(gy);
    if (py > mapY0 + 18 && py < mapY0 + mapH - 22) {
      gridLines.push(
        `<line x1="${mapX0}" y1="${fmt(py, 1)}" x2="${mapX0 + mapW}" y2="${fmt(py, 1)}" stroke="#17202e" stroke-width="1"/>`,
        `<text x="${mapX0 + 8}" y="${fmt(py - 4, 1)}" fill="#48566a" font-family="${FONT_MONO}" font-size="9.5">${gy}m N</text>`
      );
    }
  }

  // Deduplicated OSM polylines
  const drawnGeomKeys = new Set<string>();
  const roadCasings: string[] = [];
  const roadSurfaces: string[] = [];
  const roadCenterlines: string[] = [];

  for (const seg of roadGraph.segments) {
    let inBounds = false;
    for (const p of seg.polyline) {
      if (p.x >= visMinX - 80 && p.x <= visMaxX + 80 && p.y >= visMinY - 80 && p.y <= visMaxY + 80) {
        inBounds = true;
        break;
      }
    }
    if (!inBounds) continue;

    const p0 = seg.polyline[0]!;
    const p1 = seg.polyline[seg.polyline.length - 1]!;
    const fwdKey = `${fmt(p0.x, 1)},${fmt(p0.y, 1)}->${fmt(p1.x, 1)},${fmt(p1.y, 1)}`;
    const revKey = `${fmt(p1.x, 1)},${fmt(p1.y, 1)}->${fmt(p0.x, 1)},${fmt(p0.y, 1)}`;
    if (drawnGeomKeys.has(fwdKey) || drawnGeomKeys.has(revKey)) continue;
    drawnGeomKeys.add(fwdKey);

    const pts = seg.polyline.map((p) => `${fmt(sx(p.x), 1)},${fmt(sy(p.y), 1)}`).join(' ');
    const widthPx = Math.max(6.0, Math.max(5.5, seg.lanes * seg.laneWidthM) * scale);
    const hw = seg.highwayClass ?? 'unclassified';

    const surfaceColor =
      hw === 'motorway' ? '#1e2b3d' : hw === 'motorway_link' ? '#1b3536' : hw === 'secondary' ? '#222b38' : '#18202c';
    const casingColor =
      hw === 'motorway' ? '#334663' : hw === 'motorway_link' ? '#2d625e' : '#2b3648';

    roadCasings.push(
      `<polyline points="${pts}" fill="none" stroke="${casingColor}" stroke-width="${fmt(widthPx + 3.0, 1)}" stroke-linecap="round" stroke-linejoin="round"/>`
    );
    roadSurfaces.push(
      `<polyline points="${pts}" fill="none" stroke="${surfaceColor}" stroke-width="${fmt(widthPx, 1)}" stroke-linecap="round" stroke-linejoin="round"/>`
    );
    if (seg.lanes >= 2) {
      roadCenterlines.push(
        `<polyline points="${pts}" fill="none" stroke="#3b4c66" stroke-width="1" stroke-dasharray="6 6" opacity="0.75"/>`
      );
    }
  }

  // Trajectories
  const redCorridorPts: string[] = [];
  const cvPts: string[] = [];
  const bluePts: string[] = [];
  for (let i = 0; i < pzWindow.length; i += 2) {
    const pz = pzWindow[i]!.est;
    const nv = naiveWindow[i]!.est;
    const cv = cvWindow[i]!.est;
    bluePts.push(`${fmt(sx(pz.x), 1)},${fmt(sy(pz.y), 1)}`);
    cvPts.push(`${fmt(sx(cv.x), 1)},${fmt(sy(cv.y), 1)}`);
    const redSeg = segById.get(nv.matchedSegmentId);
    if (redSeg) {
      const snapped = projectPointToSegment({ x: nv.x, y: nv.y }, redSeg);
      redCorridorPts.push(`${fmt(sx(snapped.x), 1)},${fmt(sy(snapped.y), 1)}`);
    }
  }

  // Delayed 1 Hz FLP fixes in window
  const windowFixes = report.flpLog.gnssFixes.filter((fx) => fx.tArrivalMs >= 63000 && fx.tArrivalMs <= 99600);
  const gnssDots = windowFixes.map(
    (fx) =>
      `<circle cx="${fmt(sx(fx.x), 1)}" cy="${fmt(sy(fx.y), 1)}" r="3.2" fill="#fbbf24" fill-opacity="0.88" stroke="#0d1117" stroke-width="1"/>`
  );

  // Objective OSM fork node marker
  const rampSeg = roadGraph.segments.find((s) => s.id === 'osm_46949269_s0_fwd')!;
  const forkNodePt = rampSeg.polyline[0]!;
  const fnX = sx(forkNodePt.x);
  const fnY = sy(forkNodePt.y);

  // Commit positions for AgeCompCV, PoseZero, and NaiveBaseline
  const fCvCommit = cvWindow.find((f) => f.tMs >= (cvRes.rampCommitSec ?? 68.15) * 1000)!;
  const fPzCommit = pzWindow.find((f) => f.tMs >= (pzRes.rampCommitSec ?? 70.20) * 1000)!;
  const idxRedCommit = naiveWindow.findIndex((f) => f.tMs >= (naiveRes.rampCommitSec ?? 76.22) * 1000);
  const fRedBefore = naiveWindow[Math.max(0, idxRedCommit - 1)]!;
  const fRedCommit = naiveWindow[Math.max(0, idxRedCommit)]!;
  const snapFrom = projectPointToSegment(
    { x: fRedBefore.est.x, y: fRedBefore.est.y },
    segById.get(fRedBefore.est.matchedSegmentId)!
  );
  const snapTo = projectPointToSegment(
    { x: fRedCommit.est.x, y: fRedCommit.est.y },
    segById.get(fRedCommit.est.matchedSegmentId)!
  );

  // Simultaneous pucks @ t = 81.50 s inside -14 deg/s curve
  const fCurveIdx = pzWindow.findIndex((f) => f.tMs >= 81500);
  const cPz = pzWindow[fCurveIdx]!.est;
  const cCv = cvWindow[fCurveIdx]!.est;
  const cNv = naiveWindow[fCurveIdx]!.est;

  const renderPuck = (x: number, y: number, headingRad: number, fill: string, stroke: string) => {
    const deg = (-headingRad * 180.0) / Math.PI;
    return `<g transform="translate(${fmt(x, 1)},${fmt(y, 1)}) rotate(${fmt(deg, 1)})">
      <circle cx="0" cy="0" r="8" fill="${fill}" fill-opacity="0.22"/>
      <polygon points="8.5,0 -5.5,-5 -2.8,0 -5.5,5" fill="${fill}" stroke="${stroke}" stroke-width="1.3" stroke-linejoin="round"/>
    </g>`;
  };

  const bcX = sx(fPzCommit.est.x);
  const bcY = sy(fPzCommit.est.y);
  const cvcX = sx(fCvCommit.est.x);
  const cvcY = sy(fCvCommit.est.y);
  const rsFromX = sx(snapFrom.x);
  const rsFromY = sy(snapFrom.y);
  const rsToX = sx(snapTo.x);
  const rsToY = sy(snapTo.y);
  const cBlueX = sx(cPz.x);
  const cBlueY = sy(cPz.y);
  const cCvX = sx(cCv.x);
  const cCvY = sy(cCv.y);
  const cRedX = sx(cNv.x);
  const cRedY = sy(cNv.y);

  // Non-overlapping factual callout badges
  const tagForkX = mapX0 + 18;
  const tagForkY = Math.min(mapY0 + mapH - 130, fnY + 34);

  const tagPzX = mapX0 + 18;
  const tagPzY = Math.max(mapY0 + 16, bcY - 12);

  const tagRedX = Math.max(mapX0 + 18, Math.min(mapX0 + mapW - 252, rsFromX - 245));
  const tagRedY = Math.max(mapY0 + 16, rsFromY - 64);

  const tagCurveX = Math.min(mapX0 + mapW - 224, Math.max(mapX0 + 230, cBlueX + 26));
  const tagCurveY = Math.max(mapY0 + 18, cBlueY - 72);

  const scaleBarPx = 25.0 * scale;
  const sbX = mapX0 + 18;
  const sbY = mapY0 + mapH - 22;

  const stepAll = report.runtimeProfile.buckets[0]!;
  const stepReprop = report.runtimeProfile.buckets[4]!;

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">
  <defs>
    <clipPath id="mapClip">
      <rect x="${mapX0}" y="${mapY0}" width="${mapW}" height="${mapH}" rx="8"/>
    </clipPath>
  </defs>

  <rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="12" fill="#0d1117" stroke="#30363d" stroke-width="1.5"/>

  <text x="28" y="31" fill="#e6edf3" font-family="${FONT_SANS}" font-size="16" font-weight="700">Haramain Exit Fork &amp; Curve — OSM Replay (n = 1 Development Drive, Al Harameen Rd, Jeddah)</text>
  <text x="28" y="50" fill="#8b949e" font-family="${FONT_MONO}" font-size="11">FLP 1 Hz (med fix_age = 139.1 ms) + UncalIMU (106.3 Hz) · 206 Directed OSM Edges · t ∈ [63.0, 99.6] s · Commit defined as p ≥ 0.70 (≥ 3 s)</text>

  <rect x="${mapX0}" y="${mapY0}" width="${mapW}" height="${mapH}" rx="8" fill="#090d14" stroke="#21262d" stroke-width="1.2"/>

  <g clip-path="url(#mapClip)">
    ${gridLines.join('\n    ')}
    ${roadCasings.join('\n    ')}
    ${roadSurfaces.join('\n    ')}
    ${roadCenterlines.join('\n    ')}

    <!-- NaiveBaseline (25 m / 3-fix) corridor-snapped path & lateral snap -->
    <polyline points="${redCorridorPts.join(' ')}" fill="none" stroke="#f87171" stroke-width="2.4" stroke-dasharray="7 5" opacity="0.90"/>
    <line x1="${fmt(rsFromX, 1)}" y1="${fmt(rsFromY, 1)}" x2="${fmt(rsToX, 1)}" y2="${fmt(rsToY, 1)}" stroke="#ef4444" stroke-width="2.6" stroke-dasharray="3 3"/>

    <!-- AgeCompCVBaseline (CV + Newson-Krumm HMM) trajectory -->
    <polyline points="${cvPts.join(' ')}" fill="none" stroke="#c084fc" stroke-width="2.1" stroke-dasharray="4 3" opacity="0.88"/>

    <!-- PoseZero trajectory -->
    <polyline points="${bluePts.join(' ')}" fill="none" stroke="#0284c7" stroke-width="5.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.26"/>
    <polyline points="${bluePts.join(' ')}" fill="none" stroke="#38bdf8" stroke-width="2.9" stroke-linecap="round" stroke-linejoin="round"/>

    <!-- Delayed 1 Hz FLP fixes -->
    ${gnssDots.join('\n    ')}

    <!-- Simultaneous pucks at t = 81.50 s -->
    <line x1="${fmt(cRedX, 1)}" y1="${fmt(cRedY, 1)}" x2="${fmt(cBlueX, 1)}" y2="${fmt(cBlueY, 1)}" stroke="#fbbf24" stroke-width="1.3" stroke-dasharray="3 3"/>
    ${renderPuck(cRedX, cRedY, cNv.headingRad, '#f87171', '#7f1d1d')}
    ${renderPuck(cCvX, cCvY, cCv.headingRad, '#c084fc', '#581c87')}
    ${renderPuck(cBlueX, cBlueY, cPz.headingRad, '#38bdf8', '#0c4a6e')}

    <!-- Objective OSM fork node diamond -->
    <polygon points="${fmt(fnX, 1)},${fmt(fnY - 7, 1)} ${fmt(fnX + 7, 1)},${fmt(fnY, 1)} ${fmt(fnX, 1)},${fmt(fnY + 7, 1)} ${fmt(fnX - 7, 1)},${fmt(fnY, 1)}" fill="#facc15" stroke="#0d1117" stroke-width="1.6"/>
    <!-- Commit markers -->
    <circle cx="${fmt(cvcX, 1)}" cy="${fmt(cvcY, 1)}" r="5" fill="#c084fc" stroke="#2e1065" stroke-width="1.5"/>
    <circle cx="${fmt(bcX, 1)}" cy="${fmt(bcY, 1)}" r="5.5" fill="#38bdf8" stroke="#082f49" stroke-width="1.6"/>
    <circle cx="${fmt(rsFromX, 1)}" cy="${fmt(rsFromY, 1)}" r="5" fill="#ef4444" stroke="#450a0a" stroke-width="1.5"/>

    <!-- Callout: OSM Fork Node & AgeCompCV Commit -->
    <line x1="${fmt(fnX, 1)}" y1="${fmt(fnY, 1)}" x2="${fmt(tagForkX + 232, 1)}" y2="${fmt(tagForkY + 22, 1)}" stroke="#facc15" stroke-width="1.2"/>
    <rect x="${fmt(tagForkX, 1)}" y="${fmt(tagForkY, 1)}" width="232" height="54" rx="6" fill="#0d1117" fill-opacity="0.93" stroke="#ca8a04" stroke-width="1.1"/>
    <text x="${fmt(tagForkX + 10, 1)}" y="${fmt(tagForkY + 17, 1)}" fill="#facc15" font-family="${FONT_SANS}" font-size="10.8" font-weight="700">OSM Fork Node (t_ref = ${fmt(pzRes.osmForkNodeSec, 2)} s)</text>
    <text x="${fmt(tagForkX + 10, 1)}" y="${fmt(tagForkY + 33, 1)}" fill="#d8b4fe" font-family="${FONT_MONO}" font-size="9.6">AgeCompCV commit: ${fmt(cvRes.rampCommitSec, 2)}s (${fmtSigned(cvRes.signedRampCommitAfterForkSec, 2)}s)</text>
    <text x="${fmt(tagForkX + 10, 1)}" y="${fmt(tagForkY + 47, 1)}" fill="#8b949e" font-family="${FONT_MONO}" font-size="9">No MP defense (4,816 S4 false snaps)</text>

    <!-- Callout: PoseZero Commit -->
    <line x1="${fmt(bcX, 1)}" y1="${fmt(bcY, 1)}" x2="${fmt(tagPzX + 220, 1)}" y2="${fmt(tagPzY + 22, 1)}" stroke="#38bdf8" stroke-width="1.2"/>
    <rect x="${fmt(tagPzX, 1)}" y="${fmt(tagPzY, 1)}" width="220" height="44" rx="6" fill="#0d1117" fill-opacity="0.93" stroke="#38bdf8" stroke-width="1.1"/>
    <text x="${fmt(tagPzX + 10, 1)}" y="${fmt(tagPzY + 17, 1)}" fill="#38bdf8" font-family="${FONT_SANS}" font-size="10.8" font-weight="700">PoseZero Commit (t = ${fmt(pzRes.rampCommitSec, 2)} s)</text>
    <text x="${fmt(tagPzX + 10, 1)}" y="${fmt(tagPzY + 33, 1)}" fill="#cbd5e1" font-family="${FONT_MONO}" font-size="9.6">${fmtSigned(pzRes.signedRampCommitAfterForkSec, 2)}s post-fork · 0 S4/cruise snaps</text>

    <!-- Callout: NaiveBaseline Hang & Snap -->
    <line x1="${fmt(rsFromX, 1)}" y1="${fmt(rsFromY, 1)}" x2="${fmt(tagRedX + 120, 1)}" y2="${fmt(tagRedY + 44, 1)}" stroke="#f87171" stroke-width="1.2"/>
    <rect x="${fmt(tagRedX, 1)}" y="${fmt(tagRedY, 1)}" width="242" height="44" rx="6" fill="#0d1117" fill-opacity="0.93" stroke="#ef4444" stroke-width="1.1"/>
    <text x="${fmt(tagRedX + 10, 1)}" y="${fmt(tagRedY + 17, 1)}" fill="#f87171" font-family="${FONT_SANS}" font-size="10.8" font-weight="700">NaiveBaseline Snap (t = ${fmt(naiveRes.rampCommitSec, 2)} s)</text>
    <text x="${fmt(tagRedX + 10, 1)}" y="${fmt(tagRedY + 33, 1)}" fill="#cbd5e1" font-family="${FONT_MONO}" font-size="9.6">${fmtSigned(naiveRes.signedRampCommitAfterForkSec, 2)}s post-fork (25m/3-fix debounce)</text>

    <!-- Callout: Simultaneous Curve Pucks @ t = 81.50 s -->
    <line x1="${fmt(cBlueX, 1)}" y1="${fmt(cBlueY, 1)}" x2="${fmt(tagCurveX, 1)}" y2="${fmt(tagCurveY + 26, 1)}" stroke="#38bdf8" stroke-width="1.2"/>
    <rect x="${fmt(tagCurveX, 1)}" y="${fmt(tagCurveY, 1)}" width="218" height="54" rx="6" fill="#0d1117" fill-opacity="0.93" stroke="#30363d" stroke-width="1.1"/>
    <text x="${fmt(tagCurveX + 10, 1)}" y="${fmt(tagCurveY + 17, 1)}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.8" font-weight="700">Simultaneous Pose @ t = 81.50 s</text>
    <text x="${fmt(tagCurveX + 10, 1)}" y="${fmt(tagCurveY + 33, 1)}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="9.4">PZ Ψ vs ref: ${fmtSigned(pzRes.curveHeadingLagVsRefMedSec, 2)}s (IMU gyro)</text>
    <text x="${fmt(tagCurveX + 10, 1)}" y="${fmt(tagCurveY + 47, 1)}" fill="#d8b4fe" font-family="${FONT_MONO}" font-size="9.4">CV: ${fmtSigned(cvRes.curveHeadingLagVsRefMedSec, 2)}s · Naive: ${fmtSigned(naiveRes.curveHeadingLagVsRefMedSec, 2)}s</text>
  </g>

  <rect x="${mapX0}" y="${mapY0}" width="${mapW}" height="${mapH}" rx="8" fill="none" stroke="#30363d" stroke-width="1.2"/>

  <!-- North arrow -->
  <g transform="translate(${mapX0 + 30}, ${mapY0 + 34})">
    <circle cx="0" cy="0" r="18" fill="#0d1117" fill-opacity="0.86" stroke="#30363d" stroke-width="1"/>
    <polygon points="0,-11 -5,6 0,2 5,6" fill="#e6edf3"/>
    <text x="0" y="15" fill="#8b949e" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" text-anchor="middle">N</text>
  </g>

  <!-- 25 m scale bar -->
  <rect x="${sbX - 8}" y="${sbY - 22}" width="${fmt(scaleBarPx + 24, 1)}" height="30" rx="5" fill="#0d1117" fill-opacity="0.86" stroke="#30363d" stroke-width="1"/>
  <line x1="${sbX}" y1="${sbY}" x2="${fmt(sbX + scaleBarPx, 1)}" y2="${sbY}" stroke="#e6edf3" stroke-width="2"/>
  <line x1="${sbX}" y1="${sbY - 4}" x2="${sbX}" y2="${sbY + 4}" stroke="#e6edf3" stroke-width="2"/>
  <line x1="${fmt(sbX + scaleBarPx, 1)}" y1="${sbY - 4}" x2="${fmt(sbX + scaleBarPx, 1)}" y2="${sbY + 4}" stroke="#e6edf3" stroke-width="2"/>
  <text x="${fmt(sbX + 0.5 * scaleBarPx, 1)}" y="${sbY - 7}" fill="#e6edf3" font-family="${FONT_MONO}" font-size="10.5" text-anchor="middle">25 m</text>

  <!-- Right Panel: Legend & Honest Field Comparison -->
  <rect x="${sideX0}" y="${mapY0}" width="${sideW}" height="${mapH}" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1.2"/>

  <text x="${sideX0 + 18}" y="${mapY0 + 26}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="13" font-weight="700">Trajectories &amp; Landmarks</text>

  <line x1="${sideX0 + 18}" y1="${mapY0 + 48}" x2="${sideX0 + 48}" y2="${mapY0 + 48}" stroke="#38bdf8" stroke-width="3.0" stroke-linecap="round"/>
  <text x="${sideX0 + 58}" y="${mapY0 + 52}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="11.2" font-weight="600">PoseZero (6-State EKF + HMM)</text>

  <line x1="${sideX0 + 18}" y1="${mapY0 + 72}" x2="${sideX0 + 48}" y2="${mapY0 + 72}" stroke="#c084fc" stroke-width="2.2" stroke-dasharray="4 3"/>
  <text x="${sideX0 + 58}" y="${mapY0 + 76}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="11.2">AgeCompCV (CV + NK-HMM)</text>

  <line x1="${sideX0 + 18}" y1="${mapY0 + 96}" x2="${sideX0 + 48}" y2="${mapY0 + 96}" stroke="#f87171" stroke-width="2.4" stroke-dasharray="6 4"/>
  <text x="${sideX0 + 58}" y="${mapY0 + 100}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="11.2">NaiveBaseline (25m / 3-fix)</text>

  <circle cx="${sideX0 + 33}" cy="${mapY0 + 120}" r="3.8" fill="#fbbf24" stroke="#0d1117" stroke-width="1"/>
  <text x="${sideX0 + 58}" y="${mapY0 + 124}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="11.2">Delayed 1 Hz FLP Fixes</text>

  <polygon points="${sideX0 + 33},${mapY0 + 138} ${sideX0 + 39},${mapY0 + 144} ${sideX0 + 33},${mapY0 + 150} ${sideX0 + 27},${mapY0 + 144}" fill="#facc15" stroke="#0d1117" stroke-width="1"/>
  <text x="${sideX0 + 58}" y="${mapY0 + 148}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="11.2">OSM Fork Node (t_ref = ${fmt(pzRes.osmForkNodeSec, 2)}s)</text>

  <line x1="${sideX0 + 18}" y1="${mapY0 + 168}" x2="${sideX0 + sideW - 18}" y2="${mapY0 + 168}" stroke="#30363d" stroke-width="1"/>

  <text x="${sideX0 + 18}" y="${mapY0 + 190}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="13" font-weight="700">Measured Field Metrics (FLP)</text>

  <!-- Card 1 -->
  <rect x="${sideX0 + 16}" y="${mapY0 + 204}" width="${sideW - 32}" height="74" rx="6" fill="#0d1117" stroke="#21262d" stroke-width="1"/>
  <text x="${sideX0 + 28}" y="${mapY0 + 223}" fill="#8b949e" font-family="${FONT_SANS}" font-size="10.8">OSM motorway_link Commit (Post-Fork)</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 244}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="12.5" font-weight="700">PoseZero: ${fmtSigned(pzRes.signedRampCommitAfterForkSec, 2)}s (${fmt(pzRes.rampCommitSec, 2)}s)</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 260}" fill="#d8b4fe" font-family="${FONT_MONO}" font-size="10.2">AgeCompCV: ${fmtSigned(cvRes.signedRampCommitAfterForkSec, 2)}s · Naive: ${fmtSigned(naiveRes.signedRampCommitAfterForkSec, 2)}s</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 273}" fill="#6e7681" font-family="${FONT_SANS}" font-size="9.2">Naive delay scales linearly with debounce d</text>

  <!-- Card 2 -->
  <rect x="${sideX0 + 16}" y="${mapY0 + 288}" width="${sideW - 32}" height="74" rx="6" fill="#0d1117" stroke="#21262d" stroke-width="1"/>
  <text x="${sideX0 + 28}" y="${mapY0 + 307}" fill="#8b949e" font-family="${FONT_SANS}" font-size="10.8">Curve Heading Lag vs. Non-Causal t_fix</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 328}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="12.5" font-weight="700">PoseZero: ${fmtSigned(pzRes.curveHeadingLagVsRefMedSec, 2)} s (Leads 1 Hz)</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 344}" fill="#d8b4fe" font-family="${FONT_MONO}" font-size="10.2">AgeCompCV: ${fmtSigned(cvRes.curveHeadingLagVsRefMedSec, 2)}s · Naive: ${fmtSigned(naiveRes.curveHeadingLagVsRefMedSec, 2)}s</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 357}" fill="#6e7681" font-family="${FONT_SANS}" font-size="9.2">Continuous 106.3 Hz gyro during −14°/s turn</text>

  <!-- Card 3 -->
  <rect x="${sideX0 + 16}" y="${mapY0 + 372}" width="${sideW - 32}" height="74" rx="6" fill="#0d1117" stroke="#21262d" stroke-width="1"/>
  <text x="${sideX0 + 28}" y="${mapY0 + 391}" fill="#8b949e" font-family="${FONT_SANS}" font-size="10.8">Along-Track P95 (vs Non-Causal t_fix)</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 412}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="12.5" font-weight="700">PZ: ${fmt(pzRes.p95AbsAlongM, 2)}m · CV: ${fmt(cvRes.p95AbsAlongM, 2)}m</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 428}" fill="#f87171" font-family="${FONT_MONO}" font-size="10.2">Naive: ${fmt(naiveRes.p95AbsAlongM, 2)}m (GPS PZ: ${fmt(report.fieldComparatorsGps[4]!.p95AbsAlongM, 2)}m)</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 441}" fill="#6e7681" font-family="${FONT_SANS}" font-size="9.2">Latency/tracking residual, NOT RTK truth</text>

  <!-- Card 4 -->
  <rect x="${sideX0 + 16}" y="${mapY0 + 456}" width="${sideW - 32}" height="72" rx="6" fill="#0d1117" stroke="#21262d" stroke-width="1"/>
  <text x="${sideX0 + 28}" y="${mapY0 + 475}" fill="#8b949e" font-family="${FONT_SANS}" font-size="10.8">206-Edge OSM Compute &amp; Safety</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 496}" fill="#34d399" font-family="${FONT_MONO}" font-size="11.5" font-weight="700">All P95: ${fmt(stepAll.p95Ms, 3)}ms · Reprop Max: ${fmt(stepReprop.maxMs, 2)}ms</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 512}" fill="#cbd5e1" font-family="${FONT_MONO}" font-size="9.8">Cruise false snaps: 0 (open-sky drive)</text>
  <text x="${sideX0 + 28}" y="${mapY0 + 524}" fill="#6e7681" font-family="${FONT_SANS}" font-size="9">i7-1355U, Node ${esc(report.runtimeProfile.nodeVersion)} (5 warmed passes)</text>

  <text x="${W - 26}" y="${H - 10}" fill="#6e7681" font-family="${FONT_SANS}" font-size="9.5" text-anchor="end">Road geometry © OpenStreetMap contributors · Single development-set field log (n = 1), not held-out validation</text>
</svg>
`;
}

// ============================================================================
// FIGURE 2: System Architecture Block Diagram (Accurate Labels & Constants)
// ============================================================================
function buildFig2ArchitectureSvg(report: FullBenchmarkReport): string {
  const W = 1140;
  const H = 440;
  const allB = report.runtimeProfile.buckets[0]!;
  const replayB = report.runtimeProfile.buckets[3]!;
  const repropB = report.runtimeProfile.buckets[4]!;

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">
  <defs>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#38bdf8"/>
    </marker>
    <marker id="arrowGold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#fbbf24"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#34d399"/>
    </marker>
  </defs>

  <rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="12" fill="#0d1117" stroke="#30363d" stroke-width="1.5"/>

  <text x="28" y="31" fill="#e6edf3" font-family="${FONT_SANS}" font-size="16" font-weight="700">PoseZero Architecture — 6-State Planar EKF, Delayed-Measurement Buffered Replay &amp; Rate-Invariant HMM</text>
  <text x="28" y="50" fill="#8b949e" font-family="${FONT_MONO}" font-size="11">Single Global Config · Instance-Scoped EKF Workspace (Reentrant) · 206 OSM Edges: All P95=${fmt(allB.p95Ms, 3)}ms, Replay P95=${fmt(replayB.p95Ms, 3)}ms, Align Reprop P95=${fmt(repropB.p95Ms, 2)}ms</text>

  <!-- LEFT: EXTERNAL I/O -->
  <rect x="24" y="72" width="196" height="338" rx="9" fill="#121720" stroke="#30363d" stroke-width="1.2"/>
  <text x="122" y="93" fill="#8b949e" font-family="${FONT_MONO}" font-size="10.5" font-weight="700" text-anchor="middle">EXTERNAL I/O (src/io/)</text>

  <rect x="36" y="108" width="172" height="84" rx="7" fill="#161b22" stroke="#38bdf8" stroke-width="1.2"/>
  <text x="48" y="128" fill="#38bdf8" font-family="${FONT_SANS}" font-size="12" font-weight="700">3D Uncalibrated IMU</text>
  <text x="48" y="146" fill="#e6edf3" font-family="${FONT_MONO}" font-size="10">UncalAccel + UncalGyro</text>
  <text x="48" y="162" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.5">212.6 Hz → 106.3 Hz Boxcar</text>
  <text x="48" y="178" fill="#6e7681" font-family="${FONT_MONO}" font-size="9.5">Arbitrary rigid 3D mount</text>

  <rect x="36" y="208" width="172" height="90" rx="7" fill="#161b22" stroke="#fbbf24" stroke-width="1.2"/>
  <text x="48" y="228" fill="#fbbf24" font-family="${FONT_SANS}" font-size="12" font-weight="700">Delayed GNSS Fixes</text>
  <text x="48" y="246" fill="#e6edf3" font-family="${FONT_MONO}" font-size="10">1–5 Hz (FLP or GPS)</text>
  <text x="48" y="262" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.5">In-order with fix_age:</text>
  <text x="48" y="278" fill="#fbbf24" font-family="${FONT_MONO}" font-size="9.5">t_fix = t_arr − fixAgeMs</text>
  <text x="48" y="292" fill="#6e7681" font-family="${FONT_MONO}" font-size="8.8">elapsedRealtimeNanos domain</text>

  <rect x="36" y="314" width="172" height="80" rx="7" fill="#161b22" stroke="#34d399" stroke-width="1.2"/>
  <text x="48" y="334" fill="#34d399" font-family="${FONT_SANS}" font-size="12" font-weight="700">OSM RoadGraph</text>
  <text x="48" y="352" fill="#e6edf3" font-family="${FONT_MONO}" font-size="10">Junction-Split Directed</text>
  <text x="48" y="368" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.5">206 edges (or Map-Free)</text>
  <text x="48" y="384" fill="#6e7681" font-family="${FONT_MONO}" font-size="9">Pre-computed AABBs + κ_s</text>

  <!-- CENTER: ISOLATED CORE -->
  <rect x="246" y="72" width="702" height="338" rx="10" fill="#0f1724" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="7 4"/>
  <rect x="262" y="62" width="448" height="20" rx="4" fill="#0d1117"/>
  <text x="268" y="76" fill="#38bdf8" font-family="${FONT_MONO}" font-size="10.5" font-weight="700">ISOLATED CORE · src/engine/ (Zero Sim / DOM / Baseline Imports)</text>

  <!-- Stage 1 -->
  <rect x="266" y="102" width="204" height="126" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1.3"/>
  <text x="278" y="123" fill="#38bdf8" font-family="${FONT_SANS}" font-size="12.2" font-weight="700">1. 3D FrameAligner</text>
  <text x="278" y="142" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Rodrigues gravity leveling R_LS</text>
  <text x="278" y="159" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Bounded-weight gravity EMA</text>
  <text x="278" y="176" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Dual-scale 2D Procrustes yaw:</text>
  <text x="286" y="191" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.3">0.65–1.2s fast + 2.5–4.1s calm</text>
  <text x="278" y="208" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• One-shot 3D gyro bias seed b_g0</text>
  <text x="278" y="222" fill="#8b949e" font-family="${FONT_MONO}" font-size="9">• Exp. forgetting for cradle shifts</text>

  <!-- Stage 2 -->
  <rect x="494" y="102" width="234" height="126" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1.3"/>
  <text x="506" y="123" fill="#fbbf24" font-family="${FONT_SANS}" font-size="12.2" font-weight="700">2. Delayed-Measurement Replay</text>
  <text x="506" y="142" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• 4.5 s rolling IMU + EKF buffer</text>
  <text x="506" y="159" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Binary search t_k ≤ t_fix &lt; t_k+1</text>
  <text x="506" y="176" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Fractional split propagation</text>
  <text x="506" y="193" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Past EKF update @ t_fix &amp; full</text>
  <text x="514" y="208" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.3">IMU replay forward → t_lastImu</text>
  <text x="506" y="222" fill="#8b949e" font-family="${FONT_MONO}" font-size="9">• 75 ms filtered readout → t_now</text>

  <!-- Stage 3 -->
  <rect x="266" y="260" width="318" height="134" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1.3"/>
  <text x="278" y="281" fill="#38bdf8" font-family="${FONT_SANS}" font-size="12.2" font-weight="700">3. 6-State Planar EKF (4 DOF + 2 Biases)</text>
  <text x="278" y="300" fill="#fbbf24" font-family="${FONT_MONO}" font-size="10.2">x = [p_x, p_y, v, ψ, b_a, b_ω]ᵀ  (P ∈ ℝ⁶ˣ⁶)</text>
  <text x="278" y="318" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Midpoint RK2 + analytical F(g_A), Q_d(Δt)</text>
  <text x="278" y="335" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Linear Huber R_∥ = R(|z|/γ) + P_∥ recovery</text>
  <text x="278" y="352" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Cross-track Mahalanobis + Page CUSUM RAIM</text>
  <text x="278" y="369" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Cold-start isotropic lock &amp; ZUPT / ZARU</text>
  <text x="278" y="384" fill="#8b949e" font-family="${FONT_MONO}" font-size="9">• Instance-scoped Float64Array scratch buffers</text>

  <!-- Stage 4 -->
  <rect x="610" y="260" width="320" height="134" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1.3"/>
  <text x="622" y="281" fill="#34d399" font-family="${FONT_SANS}" font-size="12.2" font-weight="700">4. AABB Rate-Invariant Curvature HMM</text>
  <text x="622" y="300" fill="#34d399" font-family="${FONT_MONO}" font-size="9.8">Row-normalized 1st-order hazards 1 − exp(−λΔt)</text>
  <text x="622" y="318" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Emission scaled by Δt / τ_obs (τ_obs = 25 ms)</text>
  <text x="622" y="335" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Curvature score: (ω_z − v · κ_s)² / σ_ω²</text>
  <text x="622" y="352" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• Post-divider heading-alignment sibling rule</text>
  <text x="622" y="369" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• 2D vector road aid (τ=180ms, ≤5.5 m/s)</text>
  <text x="622" y="384" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2">• C⁰ jump decay (τ=220ms, ≤4.0 m/s glide)</text>

  <!-- RIGHT: OUTPUT POSE -->
  <rect x="970" y="152" width="146" height="182" rx="9" fill="#132235" stroke="#38bdf8" stroke-width="1.6"/>
  <text x="1043" y="177" fill="#38bdf8" font-family="${FONT_SANS}" font-size="12.2" font-weight="700" text-anchor="middle">Delay-Compensated</text>
  <text x="1043" y="194" fill="#e6edf3" font-family="${FONT_MONO}" font-size="10.5" font-weight="700" text-anchor="middle">Pose @ t_now</text>
  <line x1="984" y1="206" x2="1102" y2="206" stroke="#264060" stroke-width="1"/>
  <text x="984" y="226" fill="#e6edf3" font-family="${FONT_MONO}" font-size="10">• x, y (ENU m)</text>
  <text x="984" y="244" fill="#e6edf3" font-family="${FONT_MONO}" font-size="10">• ψ, v, ω_z, a_∥</text>
  <text x="984" y="262" fill="#34d399" font-family="${FONT_MONO}" font-size="10">• matchedSegId</text>
  <text x="984" y="280" fill="#fbbf24" font-family="${FONT_MONO}" font-size="10">• posterior p</text>
  <text x="984" y="298" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.5">• alignConf, g_A</text>
  <text x="984" y="316" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.5">• per-ch NIS</text>

  <!-- ARROWS -->
  <line x1="208" y1="150" x2="262" y2="150" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrowBlue)"/>
  <line x1="470" y1="150" x2="490" y2="150" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrowBlue)"/>
  <text x="480" y="140" fill="#8b949e" font-family="${FONT_MONO}" font-size="8.2" text-anchor="middle">u_a,ω</text>

  <path d="M 208 242 L 234 242 L 234 202 L 262 202" fill="none" stroke="#fbbf24" stroke-width="1.6" marker-end="url(#arrowGold)"/>
  <path d="M 208 246 L 752 246 L 752 164 L 732 164" fill="none" stroke="#fbbf24" stroke-width="1.8" marker-end="url(#arrowGold)"/>
  <text x="485" y="241" fill="#fbbf24" font-family="${FONT_MONO}" font-size="9.4" text-anchor="middle">Delayed GNSS Fix (x, y, v_D, ψ_D, fixAgeMs) → Buffered Replay</text>

  <line x1="540" y1="228" x2="540" y2="256" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrowBlue)"/>
  <line x1="564" y1="260" x2="564" y2="232" stroke="#fbbf24" stroke-width="1.8" marker-end="url(#arrowGold)"/>
  <text x="468" y="255" fill="#8b949e" font-family="${FONT_MONO}" font-size="9" text-anchor="end">Propagate &amp; Update</text>

  <line x1="584" y1="326" x2="606" y2="326" stroke="#38bdf8" stroke-width="2" marker-end="url(#arrowBlue)"/>

  <path d="M 208 354 L 234 354 L 234 402 L 770 402 L 770 398" fill="none" stroke="#34d399" stroke-width="1.8" marker-end="url(#arrowGreen)"/>
  <text x="502" y="420" fill="#34d399" font-family="${FONT_MONO}" font-size="9.5" text-anchor="middle">Directed OSM Segments + AABBs + Piecewise-Linear Curvature κ_s (d_⊥, ψ_s, κ_s)</text>

  <path d="M 930 314 L 952 314 L 952 244 L 966 244" fill="none" stroke="#38bdf8" stroke-width="2.2" marker-end="url(#arrowBlue)"/>
</svg>
`;
}

// ============================================================================
// FIGURE 3: Haramain Telemetry (Explicit Non-Causal tFix Residual Disclaimer)
// ============================================================================
function buildFig3TelemetrySvg(report: FullBenchmarkReport): string {
  const W = 1100;
  const H = 605;

  const naiveRes = report.fieldComparatorsFlp.find((r) => r.label.startsWith('NaiveBaseline'))!;
  const cvRes = report.fieldComparatorsFlp.find((r) => r.label.startsWith('AgeCompCVBaseline'))!;
  const pzRes = report.fieldComparatorsFlp.find((r) => r.label.startsWith('PoseZero'))!;

  const plotX0 = 78;
  const plotW = 940;
  const plotX1 = plotX0 + plotW;
  const tMax = 99.6;
  const tx = (tSec: number) => plotX0 + (Math.max(0, Math.min(tMax, tSec)) / tMax) * plotW;

  const pAY0 = 104;
  const pAH = 196;
  const pAY1 = pAY0 + pAH;
  const aMin = -28.0;
  const aMax = 8.0;
  const ya = (val: number) =>
    pAY1 - ((Math.max(aMin, Math.min(aMax, val)) - aMin) / (aMax - aMin)) * pAH;

  const pBY0 = 352;
  const pBH = 196;
  const pBY1 = pBY0 + pBH;
  const bMin = -6.0;
  const bMax = 28.0;
  const ybLead = (val: number) =>
    pBY1 - ((Math.max(bMin, Math.min(bMax, val)) - bMin) / (bMax - bMin)) * pBH;

  const hMin = -135.0;
  const hMax = 25.0;
  const ybHead = (deg: number) =>
    pBY1 - ((Math.max(hMin, Math.min(hMax, deg)) - hMin) / (hMax - hMin)) * pBH;

  const phases = [
    { t0: 0.0, t1: 11.8, label: 'Stationary Bay', bg: '#141a24' },
    { t0: 11.8, t1: 30.0, label: 'Merge (0.55 m/s²)', bg: '#111c29' },
    { t0: 30.0, t1: 67.2, label: 'Highway Cruise (70 km/h)', bg: '#141a24' },
    { t0: 67.2, t1: 91.5, label: 'Exit Fork & −14°/s Curve', bg: '#122126' },
    { t0: 91.5, t1: 99.6, label: 'Stop', bg: '#141a24' },
  ];

  const phaseBandsA: string[] = [];
  const phaseBandsB: string[] = [];
  const phasePills: string[] = [];
  for (const ph of phases) {
    const x0 = tx(ph.t0);
    const w = tx(ph.t1) - x0;
    phaseBandsA.push(`<rect x="${fmt(x0, 1)}" y="${pAY0}" width="${fmt(w, 1)}" height="${pAH}" fill="${ph.bg}"/>`);
    phaseBandsB.push(`<rect x="${fmt(x0, 1)}" y="${pBY0}" width="${fmt(w, 1)}" height="${pBH}" fill="${ph.bg}"/>`);
    phasePills.push(
      `<rect x="${fmt(x0 + 1.5, 1)}" y="66" width="${fmt(Math.max(4, w - 3), 1)}" height="21" rx="4" fill="#161b22" stroke="#30363d" stroke-width="0.9"/>`,
      `<text x="${fmt(x0 + 0.5 * w, 1)}" y="80" fill="#c9d1d9" font-family="${FONT_SANS}" font-size="10" font-weight="600" text-anchor="middle">${esc(ph.label)}</text>`
    );
  }

  const blueAlongPts: string[] = [];
  const cvAlongPts: string[] = [];
  const redAlongPts: string[] = [];
  const signedLeadPts: string[] = [];
  const leadAreaPts: string[] = [`${fmt(tx(0), 1)},${fmt(ybLead(0), 1)}`];
  const blueHeadPts: string[] = [];
  const redHeadPts: string[] = [];

  let refCourse0: number | null = null;
  let prevB = 0;
  let prevR = 0;
  let uwB = 0;
  let uwR = 0;

  const yawLockFrame = pzRes.frames.find((f) => f.est.alignmentConfidence >= 0.75);
  const yawLockSec = (yawLockFrame?.tMs ?? 19150) / 1000.0;

  for (let i = 0; i < pzRes.frames.length; i += 3) {
    const pf = pzRes.frames[i]!;
    const cf = cvRes.frames[i]!;
    const nf = naiveRes.frames[i]!;
    const tSec = pf.tMs / 1000.0;
    const xPx = tx(tSec);

    const errBlue = pf.ref.speedMps > 0.35 ? computeFrameErrors(pf.ref, pf.est).signedAlongM : 0;
    const errCv = cf.ref.speedMps > 0.35 ? computeFrameErrors(cf.ref, cf.est).signedAlongM : 0;
    const errRed = nf.ref.speedMps > 0.35 ? computeFrameErrors(nf.ref, nf.est).signedAlongM : 0;

    blueAlongPts.push(`${fmt(xPx, 1)},${fmt(ya(errBlue), 1)}`);
    cvAlongPts.push(`${fmt(xPx, 1)},${fmt(ya(errCv), 1)}`);
    redAlongPts.push(`${fmt(xPx, 1)},${fmt(ya(errRed), 1)}`);

    const tanRad = pf.est.speedMps > 0.8 ? pf.est.headingRad : pf.ref.headingRad;
    const signedLeadM =
      pf.est.speedMps > 0.3 || nf.est.speedMps > 0.3
        ? (pf.est.x - nf.est.x) * Math.cos(tanRad) + (pf.est.y - nf.est.y) * Math.sin(tanRad)
        : 0;
    signedLeadPts.push(`${fmt(xPx, 1)},${fmt(ybLead(signedLeadM), 1)}`);
    leadAreaPts.push(`${fmt(xPx, 1)},${fmt(ybLead(signedLeadM), 1)}`);

    if (tSec >= 58.0) {
      if (refCourse0 === null) {
        refCourse0 = pf.est.headingRad;
        prevB = pf.est.headingRad;
        prevR = nf.est.headingRad;
        uwB = 0;
        uwR = wrapAngle(prevR - refCourse0);
      } else {
        uwB += wrapAngle(pf.est.headingRad - prevB);
        uwR += wrapAngle(nf.est.headingRad - prevR);
        prevB = pf.est.headingRad;
        prevR = nf.est.headingRad;
      }
      blueHeadPts.push(`${fmt(xPx, 1)},${fmt(ybHead((uwB * 180.0) / Math.PI), 1)}`);
      redHeadPts.push(`${fmt(xPx, 1)},${fmt(ybHead((uwR * 180.0) / Math.PI), 1)}`);
    }
  }
  leadAreaPts.push(`${fmt(tx(tMax), 1)},${fmt(ybLead(0), 1)}`);

  const gridA: string[] = [];
  for (const v of [-25, -20, -15, -10, -5, 0, 5]) {
    const py = ya(v);
    const isZero = v === 0;
    gridA.push(
      `<line x1="${plotX0}" y1="${fmt(py, 1)}" x2="${plotX1}" y2="${fmt(py, 1)}" stroke="${isZero ? '#48566a' : '#21262d'}" stroke-width="${isZero ? '1.3' : '1'}" ${isZero ? 'stroke-dasharray="5 4"' : ''}/>`,
      `<text x="${plotX0 - 8}" y="${fmt(py + 3.5, 1)}" fill="#8b949e" font-family="${FONT_MONO}" font-size="10" text-anchor="end">${v > 0 ? `+${v}` : v} m</text>`
    );
  }

  const gridB: string[] = [];
  for (const v of [-5, 0, 5, 10, 15, 20, 25]) {
    const py = ybLead(v);
    const isZero = v === 0;
    gridB.push(
      `<line x1="${plotX0}" y1="${fmt(py, 1)}" x2="${plotX1}" y2="${fmt(py, 1)}" stroke="${isZero ? '#48566a' : '#21262d'}" stroke-width="${isZero ? '1.3' : '1'}" ${isZero ? 'stroke-dasharray="5 4"' : ''}/>`,
      `<text x="${plotX0 - 8}" y="${fmt(py + 3.5, 1)}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="10" text-anchor="end">${v > 0 ? `+${v}` : v} m</text>`
    );
  }
  for (const hd of [0, -30, -60, -90, -120]) {
    gridB.push(
      `<text x="${plotX1 + 8}" y="${fmt(ybHead(hd) + 3.5, 1)}" fill="#fbbf24" font-family="${FONT_MONO}" font-size="10">${hd}°</text>`
    );
  }

  const timeTicks: string[] = [];
  for (let t = 0; t <= 100; t += 10) {
    if (t > tMax + 0.5) continue;
    const px = tx(Math.min(t, tMax));
    timeTicks.push(
      `<line x1="${fmt(px, 1)}" y1="${pAY0}" x2="${fmt(px, 1)}" y2="${pAY1}" stroke="#1e2633" stroke-width="1"/>`,
      `<line x1="${fmt(px, 1)}" y1="${pBY0}" x2="${fmt(px, 1)}" y2="${pBY1}" stroke="#1e2633" stroke-width="1"/>`,
      `<text x="${fmt(px, 1)}" y="${pBY1 + 18}" fill="#8b949e" font-family="${FONT_MONO}" font-size="10.5" text-anchor="middle">${t} s</text>`
    );
  }

  const xYawLock = tx(yawLockSec);
  const xFork = tx(pzRes.osmForkNodeSec);
  const xBlueCommit = tx(pzRes.rampCommitSec ?? 70.20);
  const xRedCommit = tx(naiveRes.rampCommitSec ?? 76.22);

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">
  <rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="12" fill="#0d1117" stroke="#30363d" stroke-width="1.5"/>

  <text x="28" y="31" fill="#e6edf3" font-family="${FONT_SANS}" font-size="16" font-weight="700">Haramain Field Telemetry (99.6 s, n = 1 Training Drive) — Latency/Tracking Residual &amp; Exit Turn</text>
  <text x="28" y="50" fill="#8b949e" font-family="${FONT_MONO}" font-size="10.8">Reference = Non-Causal t_fix Interpolation of Filter's Own FLP Input (Measures Causal Latency/Tracking Consistency, NOT Absolute Accuracy)</text>

  ${phasePills.join('\n  ')}

  <!-- PANEL A -->
  ${phaseBandsA.join('\n  ')}
  ${timeTicks.filter((_, idx) => idx % 3 === 0).join('\n  ')}
  ${gridA.join('\n  ')}

  <rect x="${plotX0}" y="${fmt(ya(3.0), 1)}" width="${plotW}" height="${fmt(ya(-3.0) - ya(3.0), 1)}" fill="#38bdf8" fill-opacity="0.05"/>

  <polyline points="${redAlongPts.join(' ')}" fill="none" stroke="#f87171" stroke-width="1.9" opacity="0.90"/>
  <polyline points="${cvAlongPts.join(' ')}" fill="none" stroke="#c084fc" stroke-width="1.7" stroke-dasharray="4 3" opacity="0.85"/>
  <polyline points="${blueAlongPts.join(' ')}" fill="none" stroke="#38bdf8" stroke-width="2.2"/>

  <line x1="${fmt(xYawLock, 1)}" y1="${pAY0}" x2="${fmt(xYawLock, 1)}" y2="${pAY1}" stroke="#34d399" stroke-width="1.3" stroke-dasharray="4 3"/>
  <rect x="${fmt(xYawLock + 6, 1)}" y="${pAY0 + 10}" width="206" height="22" rx="4" fill="#0d1117" fill-opacity="0.9" stroke="#34d399" stroke-width="1"/>
  <text x="${fmt(xYawLock + 14, 1)}" y="${pAY0 + 25}" fill="#34d399" font-family="${FONT_MONO}" font-size="9.8">Mount Yaw Lock @ ${fmt(yawLockSec, 2)} s</text>

  <!-- Panel A Legend -->
  <rect x="${plotX1 - 548}" y="${pAY0 + 8}" width="538" height="24" rx="5" fill="#0d1117" fill-opacity="0.90" stroke="#30363d" stroke-width="1"/>
  <line x1="${plotX1 - 538}" y1="${pAY0 + 20}" x2="${plotX1 - 518}" y2="${pAY0 + 20}" stroke="#38bdf8" stroke-width="2.4"/>
  <text x="${plotX1 - 512}" y="${pAY0 + 24}" fill="#e6edf3" font-family="${FONT_MONO}" font-size="9.5">PoseZero (${fmt(pzRes.p95AbsAlongM, 2)}m P95)</text>
  <line x1="${plotX1 - 364}" y1="${pAY0 + 20}" x2="${plotX1 - 344}" y2="${pAY0 + 20}" stroke="#c084fc" stroke-width="1.9" stroke-dasharray="4 3"/>
  <text x="${plotX1 - 338}" y="${pAY0 + 24}" fill="#d8b4fe" font-family="${FONT_MONO}" font-size="9.5">AgeCompCV (${fmt(cvRes.p95AbsAlongM, 2)}m)</text>
  <line x1="${plotX1 - 196}" y1="${pAY0 + 20}" x2="${plotX1 - 176}" y2="${pAY0 + 20}" stroke="#f87171" stroke-width="2.1"/>
  <text x="${plotX1 - 170}" y="${pAY0 + 24}" fill="#f87171" font-family="${FONT_MONO}" font-size="9.5">NaiveBaseline (${fmt(naiveRes.p95AbsAlongM, 2)}m)</text>

  <rect x="${plotX0}" y="${pAY0}" width="${plotW}" height="${pAH}" fill="none" stroke="#30363d" stroke-width="1.2"/>
  <text x="${plotX0}" y="${pAY0 - 6}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="11.8" font-weight="700">Panel A — Signed Along-Track Residual vs. Non-Causal t_fix Input Interpolation (Latency/Tracking Only, NOT Absolute Accuracy)</text>
  <text x="20" y="${pAY0 + 0.5 * pAH}" fill="#8b949e" font-family="${FONT_SANS}" font-size="11" text-anchor="middle" transform="rotate(-90 20 ${pAY0 + 0.5 * pAH})">Signed Along Residual (m)</text>

  <!-- PANEL B -->
  ${phaseBandsB.join('\n  ')}
  ${timeTicks.join('\n  ')}
  ${gridB.join('\n  ')}

  <polygon points="${leadAreaPts.join(' ')}" fill="#38bdf8" fill-opacity="0.12"/>
  <polyline points="${signedLeadPts.join(' ')}" fill="none" stroke="#38bdf8" stroke-width="2.1"/>
  <polyline points="${redHeadPts.join(' ')}" fill="none" stroke="#f87171" stroke-width="2.0" stroke-dasharray="5 3"/>
  <polyline points="${blueHeadPts.join(' ')}" fill="none" stroke="#fbbf24" stroke-width="2.2"/>

  <!-- Objective OSM Fork & Commit Markers -->
  <line x1="${fmt(xFork, 1)}" y1="${pBY0}" x2="${fmt(xFork, 1)}" y2="${pBY1}" stroke="#facc15" stroke-width="1.3" stroke-dasharray="3 3"/>
  <line x1="${fmt(xBlueCommit, 1)}" y1="${pBY0}" x2="${fmt(xBlueCommit, 1)}" y2="${pBY1}" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="4 3"/>
  <line x1="${fmt(xRedCommit, 1)}" y1="${pBY0}" x2="${fmt(xRedCommit, 1)}" y2="${pBY1}" stroke="#ef4444" stroke-width="1.5" stroke-dasharray="4 3"/>

  <rect x="${fmt(xFork - 224, 1)}" y="${pBY0 + 10}" width="218" height="50" rx="5" fill="#0d1117" fill-opacity="0.93" stroke="#30363d" stroke-width="1"/>
  <text x="${fmt(xFork - 214, 1)}" y="${pBY0 + 25}" fill="#facc15" font-family="${FONT_MONO}" font-size="9.5">OSM Fork Node: ${fmt(pzRes.osmForkNodeSec, 2)} s</text>
  <text x="${fmt(xFork - 214, 1)}" y="${pBY0 + 39}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="9.5">PZ Commit: ${fmt(pzRes.rampCommitSec, 2)}s (${fmtSigned(pzRes.signedRampCommitAfterForkSec, 2)}s)</text>
  <text x="${fmt(xFork - 214, 1)}" y="${pBY0 + 53}" fill="#f87171" font-family="${FONT_MONO}" font-size="9.5">Naive (25m/3f): ${fmt(naiveRes.rampCommitSec, 2)}s (${fmtSigned(naiveRes.signedRampCommitAfterForkSec, 2)}s)</text>

  <rect x="${plotX0 + 10}" y="${pBY0 + 8}" width="452" height="24" rx="5" fill="#0d1117" fill-opacity="0.88" stroke="#30363d" stroke-width="1"/>
  <line x1="${plotX0 + 20}" y1="${pBY0 + 20}" x2="${plotX0 + 40}" y2="${pBY0 + 20}" stroke="#38bdf8" stroke-width="2.4"/>
  <text x="${plotX0 + 46}" y="${pBY0 + 24}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="9.6">Signed Lead (p_PZ−p_Naive)·t̂</text>
  <line x1="${plotX0 + 228}" y1="${pBY0 + 20}" x2="${plotX0 + 248}" y2="${pBY0 + 20}" stroke="#fbbf24" stroke-width="2.2"/>
  <text x="${plotX0 + 254}" y="${pBY0 + 24}" fill="#fbbf24" font-family="${FONT_MONO}" font-size="9.6">PoseZero Δψ</text>
  <line x1="${plotX0 + 346}" y1="${pBY0 + 20}" x2="${plotX0 + 366}" y2="${pBY0 + 20}" stroke="#f87171" stroke-width="2.0" stroke-dasharray="4 3"/>
  <text x="${plotX0 + 372}" y="${pBY0 + 24}" fill="#f87171" font-family="${FONT_MONO}" font-size="9.6">Naive Δψ</text>

  <rect x="${plotX0}" y="${pBY0}" width="${plotW}" height="${pBH}" fill="none" stroke="#30363d" stroke-width="1.2"/>
  <text x="${plotX0}" y="${pBY0 - 8}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="11.8" font-weight="700">Panel B — Signed Longitudinal Separation vs. NaiveBaseline (m, left) &amp; Unwrapped Exit Turn Δψ (deg, right)</text>
  <text x="20" y="${pBY0 + 0.5 * pBH}" fill="#38bdf8" font-family="${FONT_SANS}" font-size="11" text-anchor="middle" transform="rotate(-90 20 ${pBY0 + 0.5 * pBH})">Signed Separation (m)</text>
  <text x="${W - 18}" y="${pBY0 + 0.5 * pBH}" fill="#fbbf24" font-family="${FONT_SANS}" font-size="11" text-anchor="middle" transform="rotate(90 ${W - 18} ${pBY0 + 0.5 * pBH})">Exit Heading Change Δψ (deg)</text>
  <text x="${plotX0 + 0.5 * plotW}" y="${H - 14}" fill="#8b949e" font-family="${FONT_SANS}" font-size="11.2" font-weight="600" text-anchor="middle">Drive Time Since Cold Start t (seconds)</text>
</svg>
`;
}

// ============================================================================
// FIGURE 4: Module Ablation, Hysteresis Sweep & Filter Consistency (NEES/NIS)
// Zero broken axes, zero CRLB — strictly continuous linear / log10 scales.
// ============================================================================
function buildFig4AblationAndConsistencySvg(report: FullBenchmarkReport): string {
  const W = 1140;
  const H = 640;

  // ================= LEFT PANEL A: Ablation + Hysteresis Sweep =================
  const leftX = 24;
  const leftY = 70;
  const leftW = 542;
  const leftH = 548;

  // Sub-panel A1: Additive Module Ablation (Linear 0..12.5 m scale — NO broken axis!)
  const a1X0 = leftX + 142;
  const a1W = 336;
  const a1MaxM = 12.5;
  const xmA1 = (m: number) => a1X0 + (Math.min(a1MaxM, Math.max(0, m)) / a1MaxM) * a1W;

  const a1Grid: string[] = [];
  for (const tick of [0, 2, 4, 6, 8, 10, 12]) {
    const px = xmA1(tick);
    a1Grid.push(
      `<line x1="${fmt(px, 1)}" y1="${leftY + 58}" x2="${fmt(px, 1)}" y2="${leftY + 238}" stroke="#21262d" stroke-width="1"/>`,
      `<text x="${fmt(px, 1)}" y="${leftY + 252}" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.3" text-anchor="middle">${tick}m</text>`
    );
  }

  const abShortLabels = [
    '1. AgeCompCV',
    '2. +IMU (No Replay)',
    '3. +Buffered Replay',
    '4. +Curvature κ_s',
  ];
  const a1Rows: string[] = [];
  report.ablationTable.forEach((row, idx) => {
    const yBase = leftY + 66 + idx * 43;
    a1Rows.push(
      `<text x="${a1X0 - 8}" y="${yBase + 16}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2" font-weight="600" text-anchor="end">${esc(abShortLabels[idx]!)}</text>`
    );

    // 3 compact linear bars per stage: S1 P95 (cyan), S2 Brake Lag (amber), Haramain FLP P95 (violet)
    const bars = [
      { val: row.s1P95AlongM, yOff: 0, fill: '#38bdf8' },
      { val: row.s2LagM, yOff: 10, fill: '#fbbf24' },
      { val: row.flpP95AlongM, yOff: 20, fill: '#c084fc' },
    ];
    for (const b of bars) {
      const w = Math.max(2, xmA1(b.val) - a1X0);
      a1Rows.push(
        `<rect x="${a1X0}" y="${yBase + b.yOff}" width="${fmt(w, 1)}" height="8" rx="2" fill="${b.fill}" fill-opacity="0.88"/>`,
        `<text x="${fmt(a1X0 + w + 4, 1)}" y="${yBase + b.yOff + 7.2}" fill="${b.fill}" font-family="${FONT_MONO}" font-size="8.5">${fmt(b.val, 2)}m</text>`
      );
    }
  });

  // Sub-panel A2: Exit-Ramp Commit Delay vs Multipath Safety (Linear 0..8.5 s scale — NO broken axis!)
  const a2YTop = leftY + 286;
  const a2X0 = leftX + 142;
  const a2W = 282;
  const a2MaxSec = 8.5;
  const xmA2 = (sec: number) => a2X0 + (Math.min(a2MaxSec, Math.max(0, sec)) / a2MaxSec) * a2W;

  const a2Grid: string[] = [];
  for (const tick of [0, 2, 4, 6, 8]) {
    const px = xmA2(tick);
    a2Grid.push(
      `<line x1="${fmt(px, 1)}" y1="${a2YTop + 34}" x2="${fmt(px, 1)}" y2="${a2YTop + 218}" stroke="#21262d" stroke-width="1"/>`,
      `<text x="${fmt(px, 1)}" y="${a2YTop + 232}" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.3" text-anchor="middle">${tick}s</text>`
    );
  }

  const abFull = report.ablationTable[3]!;
  const abNoKappa = report.ablationTable[2]!;
  const abCv = report.ablationTable[0]!;

  const commitBars = [
    { label: 'PoseZero (+κ_s)', sec: abFull.s3SignedCommitMs / 1000.0, snaps: 0, safe: true, color: '#38bdf8' },
    { label: 'PoseZero (No κ_s)', sec: abNoKappa.s3SignedCommitMs / 1000.0, snaps: 0, safe: true, color: '#34d399' },
    { label: 'AgeCompCV (NK)', sec: abCv.s3SignedCommitMs / 1000.0, snaps: report.syntheticComparators[1]!.s4FalseSnaps, safe: false, color: '#c084fc' },
    ...report.hysteresisSweep.map((h) => ({
      label: `Naive (${h.configLabel})`,
      sec: h.s3SignedCommitMs / 1000.0,
      snaps: h.s4FalseSnaps,
      safe: h.s4FalseSnaps === 0,
      color: h.s4FalseSnaps === 0 ? '#f59e0b' : '#f87171',
    })),
  ];

  const a2Rows: string[] = [];
  commitBars.forEach((b, idx) => {
    const y = a2YTop + 42 + idx * 25;
    const w = Math.max(3, xmA2(b.sec) - a2X0);
    const snapText = b.snaps === 0 ? '0 S4 snaps' : `${b.snaps} S4 snaps`;
    a2Rows.push(
      `<text x="${a2X0 - 8}" y="${y + 11.5}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="9.8" text-anchor="end">${esc(b.label)}</text>`,
      `<rect x="${a2X0}" y="${y + 2}" width="${fmt(w, 1)}" height="12" rx="2.5" fill="${b.color}" fill-opacity="0.82"/>`,
      `<text x="${fmt(a2X0 + w + 5, 1)}" y="${y + 11.5}" fill="${b.safe ? '#34d399' : '#fca5a5'}" font-family="${FONT_MONO}" font-size="8.8">${fmt(b.sec, 2)}s (${snapText})</text>`
    );
  });

  // ================= RIGHT PANEL B: NEES/NIS Consistency + Blind Cal =================
  const rightX = 584;
  const rightY = 70;
  const rightW = 532;
  const rightH = 548;

  // Sub-panel B1: Normalized Consistency Ratio (Mean / DOF) on continuous log10 scale [0.04, 12.0]
  const b1X0 = rightX + 148;
  const b1W = 264;
  const logMin = Math.log10(0.04);
  const logMax = Math.log10(12.0);
  const xLog = (ratio: number) => {
    const clamped = Math.max(0.04, Math.min(12.0, ratio));
    return b1X0 + ((Math.log10(clamped) - logMin) / (logMax - logMin)) * b1W;
  };

  const b1Grid: string[] = [];
  for (const tick of [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]) {
    const px = xLog(tick);
    const isOne = tick === 1.0;
    b1Grid.push(
      `<line x1="${fmt(px, 1)}" y1="${rightY + 56}" x2="${fmt(px, 1)}" y2="${rightY + 290}" stroke="${isOne ? '#34d399' : '#21262d'}" stroke-width="${isOne ? '1.5' : '1'}" ${isOne ? 'stroke-dasharray="4 3"' : ''}/>`,
      `<text x="${fmt(px, 1)}" y="${rightY + 304}" fill="${isOne ? '#34d399' : '#8b949e'}" font-family="${FONT_MONO}" font-size="9" text-anchor="middle">${tick}×</text>`
    );
  }

  const pickStat = (substr: string) =>
    [...report.consistency.nees, ...report.consistency.nis].find((s) => s.name.includes(substr))!;

  const consistencyItems = [
    { label: 'S1 NEES (2-DOF pos)', stat: pickStat('S1 Highway NEES (2-DOF'), kind: 'NEES' },
    { label: 'S1 NEES (4-DOF kin)', stat: pickStat('S1 Highway NEES (4-DOF'), kind: 'NEES' },
    { label: 'S2 NEES (4-DOF kin)', stat: pickStat('S2 Braking NEES (4-DOF'), kind: 'NEES' },
    { label: 'S1 NIS (Joint 4-ch)', stat: pickStat('S1 Highway NIS (Joint'), kind: 'NIS' },
    { label: 'S2 NIS (Joint 4-ch)', stat: pickStat('S2 Braking NIS (Joint'), kind: 'NIS' },
    { label: 'Haramain FLP NIS (4-ch)', stat: pickStat('Haramain FLP NIS (Joint'), kind: 'NIS' },
    { label: 'Haramain GPS NIS (4-ch)', stat: pickStat('Haramain GPS NIS (Joint'), kind: 'NIS' },
  ];

  const b1Rows: string[] = [];
  consistencyItems.forEach((item, idx) => {
    const y = rightY + 72 + idx * 31;
    const s = item.stat;
    const ratio = s.meanValue / s.dof;
    const ciLo = s.ci95Lower / s.dof;
    const ciHi = s.ci95Upper / s.dof;
    const px = xLog(ratio);
    const xLo = xLog(ciLo);
    const xHi = xLog(ciHi);
    const dotColor = ratio > ciHi ? '#f87171' : ratio < ciLo ? '#fbbf24' : '#34d399';

    b1Rows.push(
      `<text x="${b1X0 - 8}" y="${y + 4}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="9.8" text-anchor="end">${esc(item.label)}</text>`,
      // 95% chi^2 acceptance band for this sample size
      `<rect x="${fmt(xLo, 1)}" y="${y - 6}" width="${fmt(Math.max(2, xHi - xLo), 1)}" height="12" rx="2" fill="#34d399" fill-opacity="0.22" stroke="#34d399" stroke-width="0.9"/>`,
      // Connector from 1.0 to observed mean ratio
      `<line x1="${fmt(xLog(1.0), 1)}" y1="${y}" x2="${fmt(px, 1)}" y2="${y}" stroke="${dotColor}" stroke-width="2.2"/>`,
      `<circle cx="${fmt(px, 1)}" cy="${y}" r="4.5" fill="${dotColor}" stroke="#0d1117" stroke-width="1.2"/>`,
      `<text x="${b1X0 + b1W + 8}" y="${y + 3.5}" fill="${dotColor}" font-family="${FONT_MONO}" font-size="9">${fmt(s.meanValue, 2)}/${s.dof} (${fmt(s.inBounds95Pct, 0)}%)</text>`
    );
  });

  // Sub-panel B2: Blind Self-Calibration Sanity Check (Haramain)
  const b2Y = rightY + 340;
  const cal = report.blindCalibration;
  const tiltDiff = Math.abs(cal.blindTiltFlpDeg - cal.staticRefTiltDeg);
  const baDiff = Math.abs(cal.blindBaFlpMps2 - cal.osEstBaProjMps2);
  const bwDiff = Math.abs(cal.blindBwFlpDegps - cal.osEstBwProjDegps);

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">
  <rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="12" fill="#0d1117" stroke="#30363d" stroke-width="1.5"/>

  <text x="24" y="31" fill="#e6edf3" font-family="${FONT_SANS}" font-size="16" font-weight="700">Module Ablation, Hysteresis Sweep &amp; Filter Consistency (NEES / NIS)</text>
  <text x="24" y="50" fill="#8b949e" font-family="${FONT_MONO}" font-size="10.8">Left: Additive Ablation &amp; Debounce Sweep (Unbroken Linear Axes) · Right: χ² Filter Consistency Audit &amp; Blind IMU Sanity Check</text>

  <!-- ==================== LEFT PANEL A ==================== -->
  <rect x="${leftX}" y="${leftY}" width="${leftW}" height="${leftH}" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1.2"/>

  <text x="${leftX + 14}" y="${leftY + 22}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="12.5" font-weight="700">A1. Additive Module Ablation — Longitudinal Error (Linear 0–12.5 m)</text>
  <rect x="${leftX + 14}" y="${leftY + 33}" width="10" height="7" rx="1.5" fill="#38bdf8"/>
  <text x="${leftX + 28}" y="${leftY + 40}" fill="#c9d1d9" font-family="${FONT_MONO}" font-size="9.2">S1 P95 Along</text>
  <rect x="${leftX + 122}" y="${leftY + 33}" width="10" height="7" rx="1.5" fill="#fbbf24"/>
  <text x="${leftX + 136}" y="${leftY + 40}" fill="#fbbf24" font-family="${FONT_MONO}" font-size="9.2">S2 Braking Lag</text>
  <rect x="${leftX + 244}" y="${leftY + 33}" width="10" height="7" rx="1.5" fill="#c084fc"/>
  <text x="${leftX + 258}" y="${leftY + 40}" fill="#d8b4fe" font-family="${FONT_MONO}" font-size="9.2">Haramain FLP P95 (vs t_fix)</text>

  ${a1Grid.join('\n  ')}
  ${a1Rows.join('\n  ')}

  <line x1="${leftX + 14}" y1="${leftY + 266}" x2="${leftX + leftW - 14}" y2="${leftY + 266}" stroke="#30363d" stroke-width="1"/>

  <text x="${leftX + 14}" y="${a2YTop + 4}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="12.5" font-weight="700">A2. S3 12° Ramp Commit vs. S4 Multipath Safety (Linear 0–8.5 s)</text>
  <text x="${leftX + 14}" y="${a2YTop + 20}" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.2">NaiveBaseline commit delay scales as d / (v·sin 12°); low thresholds fail S4 multipath</text>

  ${a2Grid.join('\n  ')}
  ${a2Rows.join('\n  ')}

  <!-- ==================== RIGHT PANEL B ==================== -->
  <rect x="${rightX}" y="${rightY}" width="${rightW}" height="${rightH}" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1.2"/>

  <text x="${rightX + 14}" y="${rightY + 22}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="12.5" font-weight="700">B1. Filter Consistency — Mean NEES &amp; NIS / DOF (Log₁₀ Scale)</text>
  <rect x="${rightX + 14}" y="${rightY + 33}" width="11" height="8" rx="1.5" fill="#34d399" fill-opacity="0.28" stroke="#34d399" stroke-width="0.9"/>
  <text x="${rightX + 29}" y="${rightY + 40}" fill="#34d399" font-family="${FONT_MONO}" font-size="9">95% χ² Mean Band</text>
  <circle cx="${rightX + 152}" cy="${rightY + 37}" r="4" fill="#f87171"/>
  <text x="${rightX + 160}" y="${rightY + 40}" fill="#f87171" font-family="${FONT_MONO}" font-size="9">&gt;1× Overconfident (AR(1))</text>
  <circle cx="${rightX + 324}" cy="${rightY + 37}" r="4" fill="#fbbf24"/>
  <text x="${rightX + 332}" y="${rightY + 40}" fill="#fbbf24" font-family="${FONT_MONO}" font-size="9">&lt;1× Conservative R / Smoothed</text>

  ${b1Grid.join('\n  ')}
  ${b1Rows.join('\n  ')}

  <text x="${b1X0 + 0.5 * b1W}" y="${rightY + 320}" fill="#8b949e" font-family="${FONT_SANS}" font-size="9.6" text-anchor="middle">Observed Mean / DOF (1.0× = Ideal; Right column = Mean/DOF &amp; ≤χ²₉₅% rate)</text>

  <line x1="${rightX + 14}" y1="${b2Y - 8}" x2="${rightX + rightW - 14}" y2="${b2Y - 8}" stroke="#30363d" stroke-width="1"/>

  <text x="${rightX + 14}" y="${b2Y + 12}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="12.5" font-weight="700">B2. Blind Self-Calibration Sanity Check (Haramain n = 1 Drive)</text>
  <text x="${rightX + 14}" y="${b2Y + 28}" fill="#fbbf24" font-family="${FONT_MONO}" font-size="9.2">Caveat: Android UncalAccel/UncalGyro bias fields are OS estimates, NOT hardware truth</text>

  <!-- Compact Structured Sanity Table -->
  <rect x="${rightX + 14}" y="${b2Y + 40}" width="${rightW - 28}" height="150" rx="6" fill="#0d1117" stroke="#21262d" stroke-width="1"/>
  <text x="${rightX + 26}" y="${b2Y + 60}" fill="#8b949e" font-family="${FONT_MONO}" font-size="9.5" font-weight="700">Parameter</text>
  <text x="${rightX + 158}" y="${b2Y + 60}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="9.5" font-weight="700">PoseZero (FLP)</text>
  <text x="${rightX + 268}" y="${b2Y + 60}" fill="#34d399" font-family="${FONT_MONO}" font-size="9.5" font-weight="700">PoseZero (GPS)</text>
  <text x="${rightX + 378}" y="${b2Y + 60}" fill="#fbbf24" font-family="${FONT_MONO}" font-size="9.5" font-weight="700">OS / Static Est.</text>
  <line x1="${rightX + 22}" y1="${b2Y + 68}" x2="${rightX + rightW - 22}" y2="${b2Y + 68}" stroke="#21262d" stroke-width="1"/>

  <text x="${rightX + 26}" y="${b2Y + 90}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2" font-weight="600">3D Cradle Tilt</text>
  <text x="${rightX + 158}" y="${b2Y + 90}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="10">${fmt(cal.blindTiltFlpDeg, 2)}°</text>
  <text x="${rightX + 268}" y="${b2Y + 90}" fill="#34d399" font-family="${FONT_MONO}" font-size="10">${fmt(cal.blindTiltGpsDeg, 2)}°</text>
  <text x="${rightX + 378}" y="${b2Y + 90}" fill="#fbbf24" font-family="${FONT_MONO}" font-size="10">${fmt(cal.staticRefTiltDeg, 2)}° (Δ ${fmt(tiltDiff, 2)}°)</text>

  <text x="${rightX + 26}" y="${b2Y + 122}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2" font-weight="600">Lon Accel Bias b_a</text>
  <text x="${rightX + 158}" y="${b2Y + 122}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="10">${fmt(cal.blindBaFlpMps2, 3)} m/s²</text>
  <text x="${rightX + 268}" y="${b2Y + 122}" fill="#34d399" font-family="${FONT_MONO}" font-size="10">${fmt(cal.blindBaGpsMps2, 3)} m/s²</text>
  <text x="${rightX + 378}" y="${b2Y + 122}" fill="#fbbf24" font-family="${FONT_MONO}" font-size="10">${fmt(cal.osEstBaProjMps2, 3)} (|Δ| ${fmt(baDiff, 3)})</text>

  <text x="${rightX + 26}" y="${b2Y + 154}" fill="#e6edf3" font-family="${FONT_SANS}" font-size="10.2" font-weight="600">Vert Gyro Bias b_ω</text>
  <text x="${rightX + 158}" y="${b2Y + 154}" fill="#38bdf8" font-family="${FONT_MONO}" font-size="10">${fmt(cal.blindBwFlpDegps, 4)}°/s</text>
  <text x="${rightX + 268}" y="${b2Y + 154}" fill="#34d399" font-family="${FONT_MONO}" font-size="10">${fmt(cal.blindBwGpsDegps, 4)}°/s</text>
  <text x="${rightX + 378}" y="${b2Y + 154}" fill="#fbbf24" font-family="${FONT_MONO}" font-size="10">${fmt(cal.osEstBwProjDegps, 4)} (|Δ| ${fmt(bwDiff, 4)})</text>

  <text x="${rightX + 26}" y="${b2Y + 178}" fill="#8b949e" font-family="${FONT_SANS}" font-size="8.6">Note: b_a absorbs constant grade g·sin(θ_grade); OS biases are withheld from PoseZeroEngine.</text>
</svg>
`;
}

function main(): void {
  const rootDir = process.cwd();
  const outDir = path.resolve(rootDir, 'docs/figures');
  fs.mkdirSync(outDir, { recursive: true });

  // Remove obsolete CRLB figure if present
  const oldFig4 = path.join(outDir, 'fig4_crlb_and_calibration.svg');
  if (fs.existsSync(oldFig4)) {
    fs.unlinkSync(oldFig4);
  }

  console.log('[figures] Running full benchmark, ablation, consistency, and profiling suite...');
  const report = runAllBenchmarks(rootDir);

  const outputs = [
    { name: 'fig1_exit_fork_map.svg', content: buildFig1ExitForkSvg(report) },
    { name: 'fig2_architecture.svg', content: buildFig2ArchitectureSvg(report) },
    { name: 'fig3_haramain_telemetry.svg', content: buildFig3TelemetrySvg(report) },
    { name: 'fig4_ablation_and_consistency.svg', content: buildFig4AblationAndConsistencySvg(report) },
  ] as const;

  for (const out of outputs) {
    const target = path.join(outDir, out.name);
    fs.writeFileSync(target, out.content, 'utf8');
    console.log(`[figures] Wrote ${target} (${(out.content.length / 1024).toFixed(1)} KB)`);
  }
}

main();

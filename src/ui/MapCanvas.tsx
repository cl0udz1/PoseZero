import React, { useEffect, useRef, useState } from 'react';
import { enuToWgs84, wgs84ToEnu } from '../io/logAdapter.ts';
import type { ReplayDataset, RoadSegment } from '../types/index.ts';

interface MapCanvasProps {
  readonly dataset: ReplayDataset;
  readonly frameIndex: number;
  readonly showGnssDots: boolean;
  readonly showMapTiles?: boolean;
}

interface CachedTile {
  readonly img: HTMLImageElement;
  status: 'loading' | 'loaded' | 'error';
}

const tileCache = new Map<string, CachedTile>();

function lonToTileX(lonDeg: number, z: number): number {
  return Math.floor(((lonDeg + 180.0) / 360.0) * (1 << z));
}

function latToTileY(latDeg: number, z: number): number {
  const latRad = (Math.max(-85.05, Math.min(85.05, latDeg)) * Math.PI) / 180.0;
  const n = Math.log(Math.tan(Math.PI / 4.0 + latRad / 2.0));
  return Math.floor(((1.0 - n / Math.PI) / 2.0) * (1 << z));
}

function tileXToLon(tx: number, z: number): number {
  return (tx / (1 << z)) * 360.0 - 180.0;
}

function tileYToLat(ty: number, z: number): number {
  const n = Math.PI - (2.0 * Math.PI * ty) / (1 << z);
  return (180.0 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
}

export const MapCanvas: React.FC<MapCanvasProps> = ({
  dataset,
  frameIndex,
  showGnssDots,
  showMapTiles = true,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [followMode, setFollowMode] = useState<boolean>(true);
  const [zoomPxPerM, setZoomPxPerM] = useState<number>(6.2);
  const [panOffsetM, setPanOffsetM] = useState<{ x: number; y: number }>({ x: 260, y: 0 });
  const [tileTick, setTileTick] = useState<number>(0);

  const dragRef = useRef<{ active: boolean; lastX: number; lastY: number }>({
    active: false,
    lastX: 0,
    lastY: 0,
  });

  const frame = dataset.frames[Math.min(frameIndex, dataset.frames.length - 1)];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !frame) return;

    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(300, Math.floor(rect.width));
    const height = Math.max(260, Math.floor(rect.height));
    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#060911';
    ctx.fillRect(0, 0, width, height);

    const isFieldView = Boolean(dataset.isExternalLog || dataset.isMapFree);
    const focusPose = isFieldView ? frame.poseZeroPose : frame.groundTruth;
    const camX = followMode ? (isFieldView ? focusPose.x : focusPose.x + 12.0) : panOffsetM.x;
    const camY = followMode ? (isFieldView ? focusPose.y : focusPose.y - 2.0) : panOffsetM.y;
    const scale = zoomPxPerM;

    const screenAnchorX = isFieldView ? width * 0.5 : width * 0.45;
    const toScreenX = (wx: number) => screenAnchorX + (wx - camX) * scale;
    const toScreenY = (wy: number) => height * 0.5 - (wy - camY) * scale;

    const viewMinX = camX - screenAnchorX / scale - 30;
    const viewMaxX = camX + (width - screenAnchorX) / scale + 30;
    const viewMinY = camY - (height * 0.5) / scale - 30;
    const viewMaxY = camY + (height * 0.5) / scale + 30;

    // 0. Optional Esri World Dark Gray Canvas Basemap Tiles Aligned to Local ENU Origin
    const origin = dataset.originWgs84 ?? dataset.roadGraph.originWgs84;
    if (showMapTiles && origin && typeof Image !== 'undefined') {
      const cosLat = Math.cos((origin.latDeg * Math.PI) / 180.0);
      const rawZ = Math.round(Math.log2(Math.max(1, 156543.03 * cosLat * scale)));
      const z = Math.max(12, Math.min(16, rawZ));
      const maxTileIdx = (1 << z) - 1;

      const swWgs = enuToWgs84(viewMinX, viewMinY, origin);
      const neWgs = enuToWgs84(viewMaxX, viewMaxY, origin);

      const txMin = Math.max(0, Math.min(maxTileIdx, lonToTileX(swWgs.lonDeg, z)));
      const txMax = Math.max(0, Math.min(maxTileIdx, lonToTileX(neWgs.lonDeg, z)));
      const tyMin = Math.max(0, Math.min(maxTileIdx, latToTileY(neWgs.latDeg, z)));
      const tyMax = Math.max(0, Math.min(maxTileIdx, latToTileY(swWgs.latDeg, z)));

      if ((txMax - txMin + 1) * (tyMax - tyMin + 1) <= 48) {
        ctx.save();
        ctx.globalAlpha = 0.78;
        for (let tx = txMin; tx <= txMax; tx++) {
          for (let ty = tyMin; ty <= tyMax; ty++) {
            const key = `esri_dark_${z}/${ty}/${tx}`;
            let entry = tileCache.get(key);
            if (!entry) {
              if (tileCache.size > 256) {
                const firstKey = tileCache.keys().next().value;
                if (firstKey !== undefined) tileCache.delete(firstKey);
              }
              const img = new Image();
              img.crossOrigin = 'anonymous';
              const record: CachedTile = { img, status: 'loading' };
              tileCache.set(key, record);
              img.onload = () => {
                record.status = 'loaded';
                setTileTick((c) => c + 1);
              };
              img.onerror = () => {
                record.status = 'error';
              };
              img.src = `https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/${z}/${ty}/${tx}`;
              entry = record;
            }

            if (entry.status === 'loaded') {
              const latTop = tileYToLat(ty, z);
              const lonLeft = tileXToLon(tx, z);
              const latBot = tileYToLat(ty + 1, z);
              const lonRight = tileXToLon(tx + 1, z);
              const nwEnu = wgs84ToEnu(latTop, lonLeft, origin.altM, origin);
              const seEnu = wgs84ToEnu(latBot, lonRight, origin.altM, origin);
              const sx0 = toScreenX(nwEnu.x);
              const sy0 = toScreenY(nwEnu.y);
              const sx1 = toScreenX(seEnu.x);
              const sy1 = toScreenY(seEnu.y);
              ctx.drawImage(entry.img, sx0, sy0, sx1 - sx0 + 0.6, sy1 - sy0 + 0.6);
            }
          }
        }
        ctx.restore();
      }
    }

    // 1. Metric ENU Grid (20 m minor, 100 m major)
    const minWorldX = Math.floor(viewMinX / 20) * 20;
    const maxWorldX = Math.ceil(viewMaxX / 20) * 20;
    const minWorldY = Math.floor(viewMinY / 20) * 20;
    const maxWorldY = Math.ceil(viewMaxY / 20) * 20;

    const gridStep = scale < 0.8 ? 100 : 20;
    for (let gx = minWorldX; gx <= maxWorldX; gx += gridStep) {
      const sx = toScreenX(gx);
      const isMajor = gx % 100 === 0;
      ctx.strokeStyle = isMajor ? 'rgba(51, 65, 85, 0.36)' : 'rgba(30, 41, 59, 0.25)';
      ctx.lineWidth = isMajor ? 1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, height);
      ctx.stroke();
      if (isMajor && scale > 0.7) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.45)';
        ctx.font = '10px ui-monospace, monospace';
        ctx.fillText(`E ${gx}m`, sx + 4, height - 8);
      }
    }

    for (let gy = minWorldY; gy <= maxWorldY; gy += gridStep) {
      const sy = toScreenY(gy);
      const isMajor = gy % 100 === 0;
      ctx.strokeStyle = isMajor ? 'rgba(51, 65, 85, 0.36)' : 'rgba(30, 41, 59, 0.25)';
      ctx.lineWidth = isMajor ? 1 : 0.7;
      ctx.beginPath();
      ctx.moveTo(0, sy);
      ctx.lineTo(width, sy);
      ctx.stroke();
    }

    // Helper: check if a segment's polyline AABB intersects the visible viewport
    const isSegmentVisible = (seg: RoadSegment): boolean => {
      if (seg.polyline.length < 2) return false;
      let sMinX = Infinity, sMaxX = -Infinity, sMinY = Infinity, sMaxY = -Infinity;
      for (const p of seg.polyline) {
        if (p.x < sMinX) sMinX = p.x;
        if (p.x > sMaxX) sMaxX = p.x;
        if (p.y < sMinY) sMinY = p.y;
        if (p.y > sMaxY) sMaxY = p.y;
      }
      return !(sMaxX < viewMinX || sMinX > viewMaxX || sMaxY < viewMinY || sMinY > viewMaxY);
    };

    const visibleSegs = dataset.roadGraph.segments.filter(isSegmentVisible);

    // 2. Render RoadGraph Segments (Asphalt, Lane Markings & Directional Arrows)
    const placedLabelBoxes: Array<{ x: number; y: number }> = [];

    for (const seg of visibleSegs) {
      // Skip duplicate reverse asphalt pass on bidirectional OSM twins unless it is the active matched segment
      const isActiveBlue = seg.id === frame.poseZeroPose.matchedSegmentId;
      const isActiveRed = seg.id === frame.baselinePose.matchedSegmentId;
      if (seg.id.endsWith('_rev') && !seg.isOneWay && !isActiveBlue && !isActiveRed) {
        continue;
      }

      const hw = seg.highwayClass ?? seg.kind;
      const displayLanes = seg.osmWayId && !seg.isOneWay ? seg.lanes * 2 : seg.lanes;
      const totalWidthM = displayLanes * seg.laneWidthM;

      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle =
        hw === 'motorway'
          ? 'rgba(56, 189, 248, 0.32)'
          : hw === 'motorway_link' || seg.kind === 'exit_ramp'
            ? 'rgba(45, 212, 191, 0.34)'
            : hw === 'secondary'
              ? 'rgba(129, 140, 248, 0.30)'
              : '#263248';
      ctx.lineWidth = Math.max(2.6, (totalWidthM + 1.4) * scale);
      ctx.beginPath();
      seg.polyline.forEach((p, idx) => {
        const sx = toScreenX(p.x);
        const sy = toScreenY(p.y);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      ctx.strokeStyle =
        hw === 'motorway'
          ? 'rgba(20, 32, 54, 0.90)'
          : hw === 'motorway_link' || seg.kind === 'exit_ramp'
            ? 'rgba(19, 38, 56, 0.90)'
            : hw === 'service' || seg.kind === 'service_road'
              ? 'rgba(19, 27, 43, 0.85)'
              : 'rgba(22, 31, 48, 0.88)';
      ctx.lineWidth = Math.max(1.8, totalWidthM * scale);
      ctx.stroke();

      // Centerline dashes
      if (scale >= 1.1) {
        ctx.save();
        ctx.setLineDash([Math.max(4, 2.8 * scale), Math.max(4, 2.8 * scale)]);
        ctx.strokeStyle =
          hw === 'motorway_link' || seg.kind === 'exit_ramp'
            ? 'rgba(56, 189, 248, 0.35)'
            : hw === 'service' || seg.kind === 'service_road'
              ? 'rgba(245, 158, 11, 0.32)'
              : 'rgba(148, 163, 184, 0.28)';
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.restore();
      }

      // Directional flow chevrons on one-way roads
      if ((seg.isOneWay ?? true) && scale >= 1.5) {
        ctx.save();
        ctx.fillStyle = 'rgba(148, 163, 184, 0.52)';
        let accumPx = 30;
        for (let k = 0; k < seg.polyline.length - 1; k++) {
          const a = seg.polyline[k]!;
          const b = seg.polyline[k + 1]!;
          const sx0 = toScreenX(a.x);
          const sy0 = toScreenY(a.y);
          const sx1 = toScreenX(b.x);
          const sy1 = toScreenY(b.y);
          const segPx = Math.hypot(sx1 - sx0, sy1 - sy0);
          if (segPx < 8) continue;
          const ang = Math.atan2(sy1 - sy0, sx1 - sx0);
          while (accumPx < segPx) {
            const u = accumPx / segPx;
            const cx = sx0 + u * (sx1 - sx0);
            const cy = sy0 + u * (sy1 - sy0);
            ctx.beginPath();
            ctx.moveTo(cx + 4.5 * Math.cos(ang), cy + 4.5 * Math.sin(ang));
            ctx.lineTo(cx - 3.5 * Math.cos(ang - 0.6), cy - 3.5 * Math.sin(ang - 0.6));
            ctx.lineTo(cx - 3.5 * Math.cos(ang + 0.6), cy - 3.5 * Math.sin(ang + 0.6));
            ctx.closePath();
            ctx.fill();
            accumPx += 95;
          }
          accumPx -= segPx;
        }
        ctx.restore();
      }

      // Non-overlapping road labels
      if (scale >= 1.3 && (!seg.osmWayId || hw !== 'residential' || scale >= 2.8)) {
        const midPt = seg.polyline[Math.floor(seg.polyline.length / 2)]!;
        const lx = toScreenX(midPt.x);
        const ly = toScreenY(midPt.y) - (0.5 * totalWidthM + 2.4) * scale;
        if (lx > 30 && lx < width - 80 && ly > 20 && ly < height - 20) {
          const tooClose = placedLabelBoxes.some(
            (b) => Math.abs(b.x - lx) < 125 && Math.abs(b.y - ly) < 26
          );
          if (!tooClose) {
            placedLabelBoxes.push({ x: lx, y: ly });
            ctx.fillStyle = 'rgba(203, 213, 225, 0.76)';
            ctx.font = '10px Inter, sans-serif';
            ctx.fillText(seg.name, lx - 36, ly);
          }
        }
      }
    }

    // 2b. Highlight Active Matched Segments for Red (Lagging) vs Blue (PoseZero)
    const strokeMatchedHighlight = (
      segId: string,
      glowColor: string,
      spineColor: string,
      dashed: boolean
    ) => {
      const seg = dataset.roadGraph.segments.find((s) => s.id === segId);
      if (!seg || seg.polyline.length < 2) return;
      const totalWidthM = seg.lanes * seg.laneWidthM;
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle = glowColor;
      ctx.lineWidth = Math.max(6, (totalWidthM + 3.2) * scale);
      ctx.beginPath();
      seg.polyline.forEach((p, idx) => {
        const sx = toScreenX(p.x);
        const sy = toScreenY(p.y);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      if (dashed) {
        ctx.setLineDash([7, 5]);
      }
      ctx.strokeStyle = spineColor;
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.restore();
    };

    if (!dataset.isMapFree && dataset.roadGraph.segments.length > 0) {
      if (frame.baselinePose.matchedSegmentId !== frame.poseZeroPose.matchedSegmentId) {
        strokeMatchedHighlight(
          frame.baselinePose.matchedSegmentId,
          'rgba(239, 68, 68, 0.28)',
          'rgba(248, 113, 113, 0.85)',
          true
        );
      }
      strokeMatchedHighlight(
        frame.poseZeroPose.matchedSegmentId,
        'rgba(56, 189, 248, 0.30)',
        'rgba(56, 189, 248, 0.92)',
        false
      );
    }

    // 3. Tunnel Zone Canopy Overlay
    for (const tz of dataset.roadGraph.tunnelZones) {
      if (tz.polyline.length < 2) continue;
      ctx.save();
      ctx.strokeStyle = 'rgba(168, 85, 247, 0.22)';
      ctx.lineWidth = Math.max(6, tz.widthM * scale);
      ctx.lineCap = 'butt';
      ctx.beginPath();
      tz.polyline.forEach((p, idx) => {
        const sx = toScreenX(p.x);
        const sy = toScreenY(p.y);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      ctx.setLineDash([6, 5]);
      ctx.strokeStyle = 'rgba(192, 132, 252, 0.75)';
      ctx.lineWidth = 1.6;
      ctx.stroke();

      const pStart = tz.polyline[0]!;
      ctx.setLineDash([]);
      ctx.fillStyle = '#d8b4fe';
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.fillText(
        'TUNNEL PORTAL (GNSS BLACKOUT ZONE)',
        toScreenX(pStart.x) - 20,
        toScreenY(pStart.y) - 12 * scale * 0.4 - 14
      );
      ctx.restore();
    }

    // 4. Surveyed Exit Gore Marker (if present on roadGraph)
    if (dataset.roadGraph.gorePoint) {
      const gore = dataset.roadGraph.gorePoint;
      const gx = toScreenX(gore.x);
      const gy = toScreenY(gore.y);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(toScreenX(gore.x + 18), toScreenY(gore.y - 0.5));
      ctx.lineTo(toScreenX(gore.x + 18), toScreenY(gore.y - 3.6));
      ctx.closePath();
      ctx.fillStyle = 'rgba(245, 158, 11, 0.25)';
      ctx.fill();
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(gx, gy, 6, 0, Math.PI * 2);
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(gx - 10, gy);
      ctx.lineTo(gx + 10, gy);
      ctx.moveTo(gx, gy - 10);
      ctx.lineTo(gx, gy + 10);
      ctx.stroke();
      ctx.fillStyle = '#fde68a';
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.fillText('SURVEYED EXIT GORE (350, 0)', gx - 55, gy - 14);
      ctx.restore();
    }

    // 5. Raw Noisy Delayed GNSS Dots
    if (showGnssDots) {
      for (const fix of dataset.allGnssFixes) {
        if (fix.tArrivalMs > frame.tMs) break;
        const ageSec = (frame.tMs - fix.tArrivalMs) / 1000.0;
        if (!isFieldView && ageSec > 5.0) continue;
        const alpha = isFieldView ? 0.55 : Math.max(0.18, 0.85 - ageSec * 0.15);
        const fx = toScreenX(fix.x);
        const fy = toScreenY(fix.y);
        ctx.beginPath();
        ctx.arc(fx, fy, Math.max(2.5, 0.42 * scale), 0, Math.PI * 2);
        ctx.fillStyle = `rgba(250, 204, 21, ${alpha.toFixed(2)})`;
        ctx.fill();
      }
    }

    // 6. Trajectory Ribbons
    const trailStart = isFieldView ? 0 : Math.max(0, frameIndex - 240);
    const drawTrail = (
      pick: (f: ReplayDataset['frames'][number]) => { x: number; y: number },
      color: string,
      widthPx: number
    ) => {
      ctx.beginPath();
      for (let i = trailStart; i <= frameIndex; i++) {
        const f = dataset.frames[i];
        if (!f) continue;
        const p = pick(f);
        const sx = toScreenX(p.x);
        const sy = toScreenY(p.y);
        if (i === trailStart) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = widthPx;
      ctx.stroke();
    };

    if (!isFieldView) {
      drawTrail((f) => f.groundTruth, 'rgba(34, 197, 94, 0.45)', 2.0);
    }
    drawTrail((f) => f.baselinePose, 'rgba(239, 68, 68, 0.62)', 2.0);
    drawTrail((f) => f.poseZeroPose, 'rgba(56, 189, 248, 0.88)', 2.6);

    // 7. Synchronized Pucks with Heading Arrows
    const drawPuck = (
      x: number,
      y: number,
      headingRad: number,
      fillColor: string,
      ringColor: string,
      label: string,
      radiusPx: number
    ) => {
      const sx = toScreenX(x);
      const sy = toScreenY(y);
      const dirX = Math.cos(headingRad);
      const dirY = -Math.sin(headingRad);

      ctx.save();
      const arrowLen = radiusPx + 13;
      const tipX = sx + dirX * arrowLen;
      const tipY = sy + dirY * arrowLen;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(tipX, tipY);
      ctx.strokeStyle = ringColor;
      ctx.lineWidth = 2.6;
      ctx.stroke();

      const headAngle = Math.atan2(dirY, dirX);
      ctx.beginPath();
      ctx.moveTo(tipX, tipY);
      ctx.lineTo(tipX - 7 * Math.cos(headAngle - 0.45), tipY - 7 * Math.sin(headAngle - 0.45));
      ctx.lineTo(tipX - 7 * Math.cos(headAngle + 0.45), tipY - 7 * Math.sin(headAngle + 0.45));
      ctx.closePath();
      ctx.fillStyle = ringColor;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(sx, sy, radiusPx + 3, 0, Math.PI * 2);
      ctx.strokeStyle = ringColor;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.globalAlpha = 1.0;

      ctx.beginPath();
      ctx.arc(sx, sy, radiusPx, 0, Math.PI * 2);
      ctx.fillStyle = fillColor;
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = ringColor;
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText(label, sx + 10, sy - 10);
      ctx.restore();
    };

    if (!isFieldView) {
      drawPuck(
        frame.groundTruth.x,
        frame.groundTruth.y,
        frame.groundTruth.headingRad,
        '#16a34a',
        '#4ade80',
        'GT',
        7.5
      );
    }
    drawPuck(
      frame.baselinePose.x,
      frame.baselinePose.y,
      frame.baselinePose.headingRad,
      '#dc2626',
      '#f87171',
      'RED (Lag)',
      7.0
    );
    drawPuck(
      frame.poseZeroPose.x,
      frame.poseZeroPose.y,
      frame.poseZeroPose.headingRad,
      '#0284c7',
      '#38bdf8',
      'POSEZERO',
      7.5
    );

    // 8. Metric Scale Bar
    const barMeters = scale > 4 ? 10 : scale > 1.8 ? 25 : scale > 0.7 ? 50 : 100;
    const barPx = barMeters * scale;
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(16, height - 18);
    ctx.lineTo(16 + barPx, height - 18);
    ctx.moveTo(16, height - 22);
    ctx.lineTo(16, height - 14);
    ctx.moveTo(16 + barPx, height - 22);
    ctx.lineTo(16 + barPx, height - 14);
    ctx.stroke();
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText(`${barMeters} m`, 16, height - 25);

    // 9. Subtle Map Attribution (Bottom-Right)
    if ((showMapTiles && origin) || (dataset.isExternalLog && !dataset.isMapFree)) {
      const attrText = '© OpenStreetMap contributors · Esri';
      ctx.font = '10px ui-sans-serif, system-ui, sans-serif';
      const tw = ctx.measureText(attrText).width;
      const padX = 7;
      const boxW = tw + padX * 2;
      const boxH = 18;
      const bx = width - boxW - 10;
      const by = height - boxH - 8;
      ctx.fillStyle = 'rgba(6, 9, 17, 0.72)';
      ctx.fillRect(bx, by, boxW, boxH);
      ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
      ctx.fillText(attrText, bx + padX, by + 12.5);
    }

    ctx.restore();
  }, [dataset, frameIndex, frame, followMode, zoomPxPerM, panOffsetM, showGnssDots, showMapTiles, tileTick]);

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    setZoomPxPerM((z) => Math.max(0.22, Math.min(24.0, z * factor)));
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (followMode && frame) {
      const isFieldView = Boolean(dataset.isExternalLog || dataset.isMapFree);
      const fp = isFieldView ? frame.poseZeroPose : frame.groundTruth;
      setPanOffsetM({
        x: isFieldView ? fp.x : fp.x + 12,
        y: isFieldView ? fp.y : fp.y - 2,
      });
      setFollowMode(false);
    }
    dragRef.current = { active: true, lastX: e.clientX, lastY: e.clientY };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.active) return;
    const dxPx = e.clientX - dragRef.current.lastX;
    const dyPx = e.clientY - dragRef.current.lastY;
    dragRef.current.lastX = e.clientX;
    dragRef.current.lastY = e.clientY;
    setPanOffsetM((p) => ({
      x: p.x - dxPx / zoomPxPerM,
      y: p.y + dyPx / zoomPxPerM,
    }));
  };

  const handleMouseUp = () => {
    dragRef.current.active = false;
  };

  const blueMatchedSeg = frame
    ? dataset.roadGraph.segments.find((s) => s.id === frame.poseZeroPose.matchedSegmentId)
    : undefined;
  const redMatchedSeg = frame
    ? dataset.roadGraph.segments.find((s) => s.id === frame.baselinePose.matchedSegmentId)
    : undefined;

  return (
    <div className="canvas-wrap">
      <canvas
        ref={canvasRef}
        className="map-canvas"
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      />

      {frame && (
        <div className="canvas-overlay-hud">
          <div className="hud-pill">
            t = {(frame.tMs / 1000).toFixed(2)}s / {(dataset.scenario.durationMs / 1000).toFixed(1)}s
            {'  '}|{'  '}Speed: {(frame.poseZeroPose.speedMps * 3.6).toFixed(1)} km/h
            {'  '}|{'  '}aLon: {frame.poseZeroPose.longitudinalAccelMps2.toFixed(2)} m/s²
          </div>
          <div className="hud-pill">
            {dataset.isMapFree ? (
              <>
                Mode: <strong style={{ color: '#fbbf24' }}>MAP-FREE ENU REPLAY</strong>
                {'  '}|{'  '}ENU: ({frame.poseZeroPose.x.toFixed(1)}m, {frame.poseZeroPose.y.toFixed(1)}m)
              </>
            ) : dataset.isExternalLog ? (
              <>
                Blue:{' '}
                <strong style={{ color: '#38bdf8' }}>
                  {blueMatchedSeg ? `${blueMatchedSeg.name} (${blueMatchedSeg.highwayClass ?? blueMatchedSeg.kind})` : frame.poseZeroPose.matchedSegmentId}
                </strong>
                {'  '}|{'  '}Red:{' '}
                <strong style={{ color: '#f87171' }}>
                  {redMatchedSeg ? `${redMatchedSeg.name} (${redMatchedSeg.highwayClass ?? redMatchedSeg.kind})` : frame.baselinePose.matchedSegmentId}
                </strong>
              </>
            ) : (
              <>
                GT Seg: <strong style={{ color: '#4ade80' }}>{frame.groundTruth.trueSegmentId}</strong>
                {'  '}|{'  '}Red: <strong style={{ color: '#f87171' }}>{frame.baselinePose.matchedSegmentId}</strong>
                {'  '}|{'  '}Blue: <strong style={{ color: '#38bdf8' }}>{frame.poseZeroPose.matchedSegmentId}</strong>
              </>
            )}
          </div>
        </div>
      )}

      <div className="canvas-camera-btns">
        <button
          type="button"
          className={`ctrl-btn ${followMode ? 'active' : ''}`}
          onClick={() => {
            setFollowMode(true);
            setZoomPxPerM(dataset.isExternalLog ? 4.2 : 6.2);
          }}
        >
          Follow Puck
        </button>
        <button
          type="button"
          className={`ctrl-btn ${!followMode ? 'active' : ''}`}
          onClick={() => {
            setFollowMode(false);
            if (dataset.frames.length > 0) {
              const isFieldView = Boolean(dataset.isExternalLog || dataset.isMapFree);
              let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
              for (const f of dataset.frames) {
                const p = isFieldView ? f.poseZeroPose : f.groundTruth;
                if (p.x < minX) minX = p.x;
                if (p.x > maxX) maxX = p.x;
                if (p.y < minY) minY = p.y;
                if (p.y > maxY) maxY = p.y;
              }
              const spanX = Math.max(60, maxX - minX + 70);
              const spanY = Math.max(60, maxY - minY + 70);
              const rect = canvasRef.current?.getBoundingClientRect();
              const w = rect?.width ?? 760;
              const h = rect?.height ?? 500;
              const fitScale = Math.max(
                0.24,
                Math.min(8.0, Math.min((w * 0.85) / spanX, (h * 0.85) / spanY))
              );
              setZoomPxPerM(fitScale);
              setPanOffsetM({ x: 0.5 * (minX + maxX), y: 0.5 * (minY + maxY) });
            } else {
              setZoomPxPerM(1.1);
              setPanOffsetM({ x: 420, y: 25 });
            }
          }}
        >
          Overview Map
        </button>
      </div>
    </div>
  );
};

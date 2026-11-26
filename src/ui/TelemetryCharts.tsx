import React, { useMemo } from 'react';
import type { ReplayDataset } from '../types/index.ts';
import { computeFrameErrors } from '../world/replayRunner.ts';

interface TelemetryChartsProps {
  readonly dataset: ReplayDataset;
  readonly frameIndex: number;
}

interface MiniChartProps {
  readonly title: string;
  readonly rightSummary: string;
  readonly redSeries: readonly number[];
  readonly blueSeries: readonly number[];
  readonly greenSeries?: readonly number[];
  readonly playheadIndex: number;
  readonly yMin: number;
  readonly yMax: number;
  readonly thresholdBand?: number;
}

const MiniSvgChart: React.FC<MiniChartProps> = ({
  title,
  rightSummary,
  redSeries,
  blueSeries,
  greenSeries,
  playheadIndex,
  yMin,
  yMax,
  thresholdBand,
}) => {
  const w = 440;
  const h = 92;
  const n = Math.max(1, blueSeries.length - 1);
  const span = Math.max(1e-6, yMax - yMin);

  const mapX = (i: number) => (i / n) * w;
  const mapY = (v: number) => {
    const clamped = Math.max(yMin, Math.min(yMax, v));
    return h - ((clamped - yMin) / span) * (h - 10) - 5;
  };

  // Downsample every 2nd point for crisp SVG rendering
  const buildPath = (arr: readonly number[]) => {
    const parts: string[] = [];
    const step = arr.length > 500 ? 2 : 1;
    for (let i = 0; i < arr.length; i += step) {
      const x = mapX(i).toFixed(1);
      const y = mapY(arr[i]!).toFixed(1);
      parts.push(`${i === 0 ? 'M' : 'L'}${x},${y}`);
    }
    return parts.join(' ');
  };

  const zeroY = mapY(0);
  const playX = mapX(Math.min(playheadIndex, n));

  return (
    <div className="chart-card">
      <div className="chart-title-row">
        <span>{title}</span>
        <span className="mono">{rightSummary}</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 92, display: 'block' }}>
        <rect x={0} y={0} width={w} height={h} fill="#0b1120" rx={4} />
        {thresholdBand !== undefined && (
          <rect
            x={0}
            y={mapY(thresholdBand)}
            width={w}
            height={Math.max(1, mapY(-thresholdBand) - mapY(thresholdBand))}
            fill="rgba(34, 197, 94, 0.08)"
          />
        )}
        <line
          x1={0}
          y1={zeroY}
          x2={w}
          y2={zeroY}
          stroke="rgba(148, 163, 184, 0.28)"
          strokeDasharray="3 3"
        />
        {greenSeries && (
          <path
            d={buildPath(greenSeries)}
            fill="none"
            stroke="#22c55e"
            strokeWidth={1.6}
            opacity={0.85}
          />
        )}
        <path
          d={buildPath(redSeries)}
          fill="none"
          stroke="#ef4444"
          strokeWidth={1.4}
          opacity={0.85}
        />
        <path d={buildPath(blueSeries)} fill="none" stroke="#38bdf8" strokeWidth={1.8} />
        <line x1={playX} y1={0} x2={playX} y2={h} stroke="#fbbf24" strokeWidth={1.3} />
      </svg>
    </div>
  );
};

export const TelemetryCharts: React.FC<TelemetryChartsProps> = ({ dataset, frameIndex }) => {
  const series = useMemo(() => {
    const redAlong: number[] = [];
    const blueAlong: number[] = [];
    const redCross: number[] = [];
    const blueCross: number[] = [];
    const gtHeadingDeg: number[] = [];
    const redHeadingDeg: number[] = [];
    const blueHeadingDeg: number[] = [];

    for (const f of dataset.frames) {
      const eRed = computeFrameErrors(f.groundTruth, f.baselinePose);
      const eBlue = computeFrameErrors(f.groundTruth, f.poseZeroPose);
      redAlong.push(eRed.signedAlongM);
      blueAlong.push(eBlue.signedAlongM);
      redCross.push(eRed.signedCrossM);
      blueCross.push(eBlue.signedCrossM);
      gtHeadingDeg.push((f.groundTruth.headingRad * 180) / Math.PI);
      redHeadingDeg.push((f.baselinePose.headingRad * 180) / Math.PI);
      blueHeadingDeg.push((f.poseZeroPose.headingRad * 180) / Math.PI);
    }

    return {
      redAlong,
      blueAlong,
      redCross,
      blueCross,
      gtHeadingDeg,
      redHeadingDeg,
      blueHeadingDeg,
    };
  }, [dataset]);

  const idx = Math.min(frameIndex, dataset.frames.length - 1);
  const curFrame = dataset.frames[idx];
  const bAlong = series.blueAlong[idx] ?? 0;
  const rAlong = series.redAlong[idx] ?? 0;
  const bCross = series.blueCross[idx] ?? 0;
  const rCross = series.redCross[idx] ?? 0;
  const gyroDegps = curFrame ? (curFrame.poseZeroPose.yawRateRadps * 180) / Math.PI : 0;

  const headingBounds = useMemo(() => {
    if (!dataset.isMapFree || series.blueHeadingDeg.length === 0) {
      return { yMin: -18, yMax: 18 };
    }
    let lo = -18;
    let hi = 18;
    for (let i = 0; i < series.blueHeadingDeg.length; i++) {
      const b = series.blueHeadingDeg[i]!;
      const r = series.redHeadingDeg[i]!;
      if (b < lo) lo = b;
      if (r < lo) lo = r;
      if (b > hi) hi = b;
      if (r > hi) hi = r;
    }
    return { yMin: Math.floor(lo - 10), yMax: Math.ceil(hi + 10) };
  }, [dataset.isMapFree, series.blueHeadingDeg, series.redHeadingDeg]);

  return (
    <>
      <MiniSvgChart
        title="Signed Along-Track Error (+Overshoot / -Lag)"
        rightSummary={`Blue: ${bAlong >= 0 ? '+' : ''}${bAlong.toFixed(2)}m | Red: ${rAlong.toFixed(1)}m`}
        redSeries={series.redAlong}
        blueSeries={series.blueAlong}
        playheadIndex={idx}
        yMin={-24}
        yMax={6}
        thresholdBand={1.5}
      />
      <MiniSvgChart
        title="Signed Cross-Track Error (m)"
        rightSummary={`Blue: ${bCross >= 0 ? '+' : ''}${bCross.toFixed(2)}m | Red: ${rCross.toFixed(2)}m`}
        redSeries={series.redCross}
        blueSeries={series.blueCross}
        playheadIndex={idx}
        yMin={-15}
        yMax={15}
        thresholdBand={0.5}
      />
      <MiniSvgChart
        title="Heading Alignment (°) & Gyro Yaw Response"
        rightSummary={`Blue ψ: ${(series.blueHeadingDeg[idx] ?? 0).toFixed(1)}° | ωz: ${gyroDegps.toFixed(1)}°/s`}
        greenSeries={series.gtHeadingDeg}
        redSeries={series.redHeadingDeg}
        blueSeries={series.blueHeadingDeg}
        playheadIndex={idx}
        yMin={headingBounds.yMin}
        yMax={headingBounds.yMax}
      />
    </>
  );
};

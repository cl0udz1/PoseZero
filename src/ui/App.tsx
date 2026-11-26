import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  type NamedFileInput,
  type ParsedExternalLog,
  parseExternalLogBundle,
} from '../io/logAdapter.ts';
import type { ReplayDataset, ScenarioId } from '../types/index.ts';
import { wrapAngle } from '../engine/math.ts';
import { SCENARIO_DEFINITIONS } from '../world/physicsGenerator.ts';
import {
  computeFrameErrors,
  evaluateEngineKpis,
  percentile,
  runExternalLogReplay,
  runScenarioReplay,
} from '../world/replayRunner.ts';
import { MapCanvas } from './MapCanvas.tsx';
import { TelemetryCharts } from './TelemetryCharts.tsx';

const BUILTIN_HARAMAIN_KEY = '__haramain_drive__';

const SCENARIO_ORDER: readonly ScenarioId[] = [
  'narrow_exit_turn',
  'hard_braking_exit_gore',
  'false_exit_lane_change',
  'late_exit_swerve',
  'short_tunnel_cross_drift',
  'traffic_light_stop_turn',
  'mid_drive_cradle_bump',
  'gradual_multipath_ramp',
  'parallel_service_multipath',
  'gps_tunnel_outage',
  'tunnel_reacquisition_continuity',
  'multi_rate_invariance',
  'steady_highway',
];

const SPEED_OPTIONS = [0.1, 0.25, 0.5, 1.0] as const;

export const App: React.FC = () => {
  const [scenarioId, setScenarioId] = useState<ScenarioId>('narrow_exit_turn');
  const [seed, setSeed] = useState<number>(42);
  const [rawExternalFiles, setRawExternalFiles] = useState<NamedFileInput[] | null>(null);
  const [isBuiltInHaramain, setIsBuiltInHaramain] = useState<boolean>(false);
  const [gnssProvider, setGnssProvider] = useState<'FLP' | 'GPS'>('FLP');
  const [enableFieldMapMatch, setEnableFieldMapMatch] = useState<boolean>(true);
  const [showMapTiles, setShowMapTiles] = useState<boolean>(true);
  const [isLoadingBuiltIn, setIsLoadingBuiltIn] = useState<boolean>(false);
  const [logError, setLogError] = useState<string | null>(null);

  const [frameIndex, setFrameIndex] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [showGnssDots, setShowGnssDots] = useState<boolean>(true);
  const [draggingFile, setDraggingFile] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const accumMsRef = useRef<number>(0);
  const lastRafRef = useRef<number | null>(null);
  const cachedHaramainTxtRef = useRef<string | null>(null);
  const cachedHaramainOsmRef = useRef<string | null>(null);

  const hasRoadOverlayInBundle = useMemo(() => {
    if (!rawExternalFiles) return false;
    return rawExternalFiles.some(
      (f) =>
        f.name.toLowerCase().endsWith('.geojson') ||
        f.content.includes('"FeatureCollection"') ||
        (f.content.includes('"elements"') && f.content.includes('"highway"'))
    );
  }, [rawExternalFiles]);

  const externalBundleResult = useMemo((): {
    parsed: ParsedExternalLog;
    dataset: ReplayDataset;
  } | null => {
    if (!rawExternalFiles || rawExternalFiles.length === 0) return null;
    const parsed = parseExternalLogBundle(rawExternalFiles, {
      gnssProvider,
      downsampleHighRateImu: true,
      enableMapMatching: enableFieldMapMatch,
    });
    return {
      parsed,
      dataset: runExternalLogReplay(parsed),
    };
  }, [rawExternalFiles, gnssProvider, enableFieldMapMatch]);

  const externalDataset = externalBundleResult?.dataset ?? null;
  const parsedLogMeta = externalBundleResult?.parsed ?? null;

  const syntheticDataset = useMemo(
    () => runScenarioReplay(scenarioId, seed),
    [scenarioId, seed]
  );

  const dataset = externalDataset ?? syntheticDataset;

  const kpiComparison = useMemo(() => {
    return {
      poseZero: evaluateEngineKpis(dataset, 'poseZero'),
      baseline: evaluateEngineKpis(dataset, 'baseline'),
    };
  }, [dataset]);

  const fieldStats = useMemo(() => {
    if (!dataset.isExternalLog) return null;
    let minSignedAlongM = Infinity;
    let maxSignedAlongM = -Infinity;
    let redMinSignedAlongM = Infinity;
    const absAlongs: number[] = [];
    const redAbsAlongs: number[] = [];
    let maxJumpM = 0;

    for (let i = 0; i < dataset.frames.length; i++) {
      const f = dataset.frames[i]!;
      if (i > 0 && f.tMs >= 1500) {
        const prev = dataset.frames[i - 1]!.poseZeroPose;
        const jmp = Math.hypot(f.poseZeroPose.x - prev.x, f.poseZeroPose.y - prev.y);
        if (jmp > maxJumpM) maxJumpM = jmp;
      }
      if (f.tMs > 18000 && f.groundTruth.speedMps > 0.5) {
        const eBlue = computeFrameErrors(f.groundTruth, f.poseZeroPose);
        const eRed = computeFrameErrors(f.groundTruth, f.baselinePose);
        if (eBlue.signedAlongM < minSignedAlongM) minSignedAlongM = eBlue.signedAlongM;
        if (eBlue.signedAlongM > maxSignedAlongM) maxSignedAlongM = eBlue.signedAlongM;
        if (eRed.signedAlongM < redMinSignedAlongM) redMinSignedAlongM = eRed.signedAlongM;
        absAlongs.push(eBlue.absAlongM);
        redAbsAlongs.push(eRed.absAlongM);
      }
    }
    return {
      minSignedAlongM: Number.isFinite(minSignedAlongM) ? minSignedAlongM : 0,
      maxSignedAlongM: Number.isFinite(maxSignedAlongM) ? maxSignedAlongM : 0,
      p95AbsAlongM: percentile(absAlongs, 95),
      redMinSignedAlongM: Number.isFinite(redMinSignedAlongM) ? redMinSignedAlongM : 0,
      redP95AbsAlongM: percentile(redAbsAlongs, 95),
      maxJumpM,
    };
  }, [dataset]);

  useEffect(() => {
    setFrameIndex(0);
    accumMsRef.current = 0;
  }, [dataset]);

  useEffect(() => {
    if (!isPlaying) {
      lastRafRef.current = null;
      return;
    }

    let rafId = 0;
    const framePeriodMs = 1000.0 / 60.0;

    const tick = (now: number) => {
      if (lastRafRef.current !== null) {
        const dtWall = Math.min(100, now - lastRafRef.current);
        accumMsRef.current += dtWall * playbackSpeed;
        const steps = Math.floor(accumMsRef.current / framePeriodMs);
        if (steps > 0) {
          accumMsRef.current -= steps * framePeriodMs;
          setFrameIndex((prev) => {
            const next = prev + steps;
            if (next >= dataset.frames.length - 1) {
              setIsPlaying(false);
              return dataset.frames.length - 1;
            }
            return next;
          });
        }
      }
      lastRafRef.current = now;
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, playbackSpeed, dataset.frames.length]);

  const currentFrame = dataset.frames[Math.min(frameIndex, dataset.frames.length - 1)];

  const handleSelectBuiltInHaramain = async () => {
    try {
      setLogError(null);
      setIsLoadingBuiltIn(true);
      let txt = cachedHaramainTxtRef.current;
      if (!txt) {
        let resp = await fetch('/data/haramain_drive.txt');
        if (!resp.ok) {
          resp = await fetch('/data/haramain_drive.txt.txt');
        }
        if (!resp.ok) {
          throw new Error(`Could not fetch /data/haramain_drive.txt (HTTP ${resp.status})`);
        }
        txt = await resp.text();
        cachedHaramainTxtRef.current = txt;
      }

      let osmJson = cachedHaramainOsmRef.current;
      if (!osmJson) {
        const osmResp = await fetch('/data/real_osm_roads.json');
        if (osmResp.ok) {
          osmJson = await osmResp.text();
          cachedHaramainOsmRef.current = osmJson;
        }
      }

      const bundle: NamedFileInput[] = [{ name: 'haramain_drive.txt', content: txt }];
      if (osmJson) {
        bundle.push({ name: 'real_osm_roads.json', content: osmJson });
      }
      setIsBuiltInHaramain(true);
      setEnableFieldMapMatch(true);
      setRawExternalFiles(bundle);
      setFrameIndex(0);
      setIsPlaying(true);
    } catch (err) {
      setLogError(err instanceof Error ? err.message : 'Failed to load data/haramain_drive.txt.');
    } finally {
      setIsLoadingBuiltIn(false);
    }
  };

  const handleLoadLogFiles = async (fileList: FileList) => {
    try {
      setLogError(null);
      const inputs: NamedFileInput[] = [];
      for (let i = 0; i < fileList.length; i++) {
        const f = fileList[i]!;
        inputs.push({ name: f.name, content: await f.text() });
      }
      // Validate parse upfront to surface clear error if malformed
      parseExternalLogBundle(inputs, { gnssProvider, downsampleHighRateImu: true });
      setIsBuiltInHaramain(false);
      setRawExternalFiles(inputs);
      setFrameIndex(0);
      setIsPlaying(true);
    } catch (err) {
      setLogError(err instanceof Error ? err.message : 'Failed to parse field log file(s).');
    }
  };

  const handleExportSampleCsv = () => {
    const lines: string[] = [
      '# PoseZero GnssLogger + IMU Replay CSV Export',
      '# Format: FIX,tFixMs,tArrivalMs,x,y,z,horizontalAccuracyM,vx,vy,speedAccuracyMps',
      '# Format: IMU,tMs,ax,ay,az,gx,gy,gz',
    ];
    for (const fix of dataset.allGnssFixes) {
      lines.push(
        `FIX,${fix.tFixMs},${fix.tArrivalMs},${fix.x.toFixed(4)},${fix.y.toFixed(4)},${fix.z.toFixed(4)},${fix.horizontalAccuracyM.toFixed(2)},${fix.vx.toFixed(4)},${fix.vy.toFixed(4)},${fix.speedAccuracyMps.toFixed(3)}`
      );
    }
    for (const f of dataset.frames) {
      if (f.imuBatchArrived) {
        for (const s of f.imuBatchArrived.samples) {
          lines.push(
            `IMU,${s.tMs.toFixed(2)},${s.ax.toFixed(5)},${s.ay.toFixed(5)},${s.az.toFixed(5)},${s.gx.toFixed(6)},${s.gy.toFixed(6)},${s.gz.toFixed(6)}`
          );
        }
      }
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `posezero_${dataset.scenario.id}_seed${dataset.seed}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const pz = kpiComparison.poseZero;
  const base = kpiComparison.baseline;

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand-group">
          <span className="brand-badge">POSEZERO</span>
          <div>
            <h1 className="brand-title">Delay-Compensated Planar GNSS+IMU &amp; Map-Matching Harness</h1>
            <p className="brand-subtitle">
              6-State Planar EKF + Delayed-Measurement Buffered Replay + Rate-Invariant Curvature HMM
            </p>
          </div>
        </div>

        <div className="toolbar-controls">
          <select
            className="ctrl-select"
            value={
              externalDataset
                ? isBuiltInHaramain
                  ? BUILTIN_HARAMAIN_KEY
                  : '__external__'
                : scenarioId
            }
            onChange={(e) => {
              const val = e.target.value;
              if (val === BUILTIN_HARAMAIN_KEY) {
                void handleSelectBuiltInHaramain();
              } else if (val !== '__external__') {
                setIsBuiltInHaramain(false);
                setRawExternalFiles(null);
                setScenarioId(val as ScenarioId);
                setIsPlaying(true);
              }
            }}
          >
            <optgroup label="Real-World Field Validation (Jeddah Al Harameen Rd)">
              <option value={BUILTIN_HARAMAIN_KEY}>
                {isLoadingBuiltIn
                  ? 'Loading Haramain Log + Real OSM Graph...'
                  : 'Field Log: Haramain Highway Drive (99.6s + Real OSM)'}
              </option>
              {externalDataset && !isBuiltInHaramain && (
                <option value="__external__">
                  Uploaded Log: {externalDataset.scenario.title}
                </option>
              )}
            </optgroup>
            <optgroup label="13 Brutal Synthetic Scenarios">
              {SCENARIO_ORDER.map((id) => (
                <option key={id} value={id}>
                  {SCENARIO_DEFINITIONS[id].title}
                </option>
              ))}
            </optgroup>
          </select>

          {externalDataset &&
            (parsedLogMeta?.availableProviders?.length ?? 0) >= 2 && (
              <div className="btn-group" title="Switch GNSS Fix Provider (never mixed in same run)">
                <span style={{ fontSize: 11.5, color: '#94a3b8', marginRight: 4 }}>Provider:</span>
                {(['FLP', 'GPS'] as const).map((prov) => (
                  <button
                    key={prov}
                    type="button"
                    className={`ctrl-btn ${
                      (parsedLogMeta?.selectedProvider ?? gnssProvider) === prov ? 'active' : ''
                    }`}
                    onClick={() => setGnssProvider(prov)}
                  >
                    {prov === 'FLP' ? 'FLP (Fused)' : 'GPS'}
                  </button>
                ))}
              </div>
            )}

          {!externalDataset && (
            <>
              <label className="seed-box">
                <span>Seed:</span>
                <input
                  type="number"
                  className="ctrl-input"
                  value={seed}
                  onChange={(e) => {
                    setRawExternalFiles(null);
                    setIsBuiltInHaramain(false);
                    setSeed(Number(e.target.value) || 0);
                  }}
                />
              </label>

              <button
                type="button"
                className="ctrl-btn"
                onClick={() => {
                  setRawExternalFiles(null);
                  setIsBuiltInHaramain(false);
                  setSeed(Math.floor(Math.random() * 99999) + 1);
                  setIsPlaying(true);
                }}
              >
                Random Seed
              </button>
            </>
          )}

          {externalDataset && hasRoadOverlayInBundle && (
            <div className="btn-group" title="Toggle YawMapMatcher on real OSM road topology vs Map-Free ENU">
              <button
                type="button"
                className={`ctrl-btn ${enableFieldMapMatch ? 'active' : ''}`}
                onClick={() => setEnableFieldMapMatch(true)}
              >
                Real OSM Map-Matched
              </button>
              <button
                type="button"
                className={`ctrl-btn ${!enableFieldMapMatch ? 'active' : ''}`}
                onClick={() => setEnableFieldMapMatch(false)}
              >
                Map-Free
              </button>
            </div>
          )}

          {dataset.originWgs84 && (
            <button
              type="button"
              className={`ctrl-btn ${showMapTiles ? 'active' : ''}`}
              onClick={() => setShowMapTiles((v) => !v)}
              title="Toggle Esri World Dark Gray basemap tiles aligned to local ENU projection"
            >
              Map Tiles
            </button>
          )}

          <button
            type="button"
            className={`ctrl-btn ${showGnssDots ? 'active' : ''}`}
            onClick={() => setShowGnssDots((v) => !v)}
          >
            Raw GNSS Dots
          </button>
        </div>
      </header>

      <main className="main-grid">
        <section className="canvas-panel">
          <div className="panel-header">
            <div className="puck-legend">
              {!dataset.isExternalLog && (
                <span className="legend-item">
                  <span className="dot" style={{ background: '#22c55e' }} />
                  Green: Ground Truth
                </span>
              )}
              <span className="legend-item">
                <span className="dot" style={{ background: '#ef4444' }} />
                Red: Naive Baseline (1 Hz + Hysteresis)
              </span>
              <span className="legend-item">
                <span className="dot" style={{ background: '#38bdf8' }} />
                Blue: PoseZero Engine
              </span>
              <span className="legend-item">
                <span className="dot" style={{ background: '#facc15' }} />
                Delayed GNSS Fixes
              </span>
            </div>
            <span className="mono" style={{ color: '#94a3b8' }}>
              {dataset.isMapFree
                ? 'WGS84 → ENU Map-Free View'
                : dataset.isExternalLog
                  ? `Real OSM Road Topology (${dataset.roadGraph.segments.length} Directed Segs)`
                  : '60 FPS ENU Metric View'}
            </span>
          </div>

          <MapCanvas
            dataset={dataset}
            frameIndex={frameIndex}
            showGnssDots={showGnssDots}
            showMapTiles={showMapTiles}
          />

          <div className="scrubber-bar">
            <input
              type="range"
              className="scrubber-input"
              min={0}
              max={Math.max(0, dataset.frames.length - 1)}
              value={frameIndex}
              onChange={(e) => {
                setIsPlaying(false);
                setFrameIndex(Number(e.target.value));
              }}
            />

            <div className="playback-row">
              <div className="btn-group">
                <button
                  type="button"
                  className="ctrl-btn primary"
                  onClick={() => {
                    if (frameIndex >= dataset.frames.length - 1) {
                      setFrameIndex(0);
                    }
                    setIsPlaying((p) => !p);
                  }}
                >
                  {isPlaying ? '⏸ Pause' : '▶ Play'}
                </button>
                <button
                  type="button"
                  className="ctrl-btn"
                  onClick={() => {
                    setIsPlaying(false);
                    setFrameIndex(0);
                  }}
                >
                  ⏮ Reset
                </button>
                <button
                  type="button"
                  className="ctrl-btn"
                  onClick={() => {
                    setIsPlaying(false);
                    setFrameIndex((i) => Math.max(0, i - 1));
                  }}
                >
                  ◀ -1 Frame
                </button>
                <button
                  type="button"
                  className="ctrl-btn"
                  onClick={() => {
                    setIsPlaying(false);
                    setFrameIndex((i) => Math.min(dataset.frames.length - 1, i + 1));
                  }}
                >
                  +1 Frame ▶
                </button>
              </div>

              <div className="btn-group">
                <span style={{ fontSize: 12, color: '#94a3b8', marginRight: 4 }}>Speed:</span>
                {SPEED_OPTIONS.map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    className={`ctrl-btn ${playbackSpeed === spd ? 'active' : ''}`}
                    onClick={() => setPlaybackSpeed(spd)}
                  >
                    {spd}x
                  </button>
                ))}
              </div>

              <span className="mono" style={{ fontSize: 12, color: '#cbd5e1' }}>
                Frame {frameIndex + 1} / {dataset.frames.length}
              </span>
            </div>
          </div>
        </section>

        <aside className="telemetry-panel">
          <div className="panel-header">
            <strong style={{ fontSize: 12.5 }}>Live Telemetry &amp; Brutal KPI Verification</strong>
            <span className="mono" style={{ color: '#38bdf8' }}>
              P95 step(): {pz.p95StepTimeMs.toFixed(3)} ms
            </span>
          </div>

          <div className="telemetry-body">
            {dataset.isExternalLog && parsedLogMeta && currentFrame && (
              <div className="kpi-compare-card">
                <div className="kpi-card-header">
                  <span className="kpi-card-title">
                    Field Validation — {parsedLogMeta.selectedProvider ?? 'GNSS'}
                    {dataset.isMapFree ? ' (Map-Free)' : ' + Real OSM HMM'}
                  </span>
                  <div className="badge-row">
                    <span className="status-badge pass">
                      {parsedLogMeta.gnssFixes.length} Fixes ·{' '}
                      {dataset.isMapFree
                        ? 'Map-Free'
                        : `${dataset.roadGraph.segments.length} OSM Segs`}
                    </span>
                  </div>
                </div>

                <table className="kpi-table mono">
                  <thead>
                    <tr>
                      <th>Field Metric</th>
                      <th>Clock / Source</th>
                      <th style={{ color: '#f87171' }}>Red (Lagging)</th>
                      <th style={{ color: '#38bdf8' }}>Blue (PoseZero)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {!dataset.isMapFree && (
                      <tr>
                        <td>Matched OSM Road</td>
                        <td>YawMapMatcher</td>
                        <td>
                          {(() => {
                            const rs = dataset.roadGraph.segments.find(
                              (s) => s.id === currentFrame.baselinePose.matchedSegmentId
                            );
                            return rs
                              ? `${rs.highwayClass ?? rs.kind}: ${rs.name}`
                              : currentFrame.baselinePose.matchedSegmentId;
                          })()}
                        </td>
                        <td>
                          {(() => {
                            const bs = dataset.roadGraph.segments.find(
                              (s) => s.id === currentFrame.poseZeroPose.matchedSegmentId
                            );
                            return bs
                              ? `${bs.highwayClass ?? bs.kind}: ${bs.name}`
                              : currentFrame.poseZeroPose.matchedSegmentId;
                          })()}
                        </td>
                      </tr>
                    )}
                    <tr>
                      <td>Monotonic fix_age</td>
                      <td>elapsedRealtimeNs</td>
                      <td colSpan={2} style={{ color: '#fde68a' }}>
                        Median {percentile(parsedLogMeta.gnssFixes.map((f) => f.fixAgeMs), 50).toFixed(1)} ms
                        {' / '}Max {Math.max(...parsedLogMeta.gnssFixes.map((f) => f.fixAgeMs)).toFixed(1)} ms
                      </td>
                    </tr>
                    <tr>
                      <td>Signed Puck Lead</td>
                      <td>(p_B − p_R) · t̂</td>
                      <td>0.00 m (Ref)</td>
                      <td>
                        {(() => {
                          const refPsi =
                            currentFrame.groundTruth.speedMps > 0.5
                              ? currentFrame.groundTruth.headingRad
                              : currentFrame.poseZeroPose.headingRad;
                          const dx =
                            currentFrame.poseZeroPose.x - currentFrame.baselinePose.x;
                          const dy =
                            currentFrame.poseZeroPose.y - currentFrame.baselinePose.y;
                          const signedLeadM =
                            dx * Math.cos(refPsi) + dy * Math.sin(refPsi);
                          const dPsiDeg =
                            (wrapAngle(
                              currentFrame.poseZeroPose.headingRad -
                                currentFrame.baselinePose.headingRad
                            ) *
                              180) /
                            Math.PI;
                          return (
                            <span
                              style={{
                                color: signedLeadM < -0.25 ? '#f87171' : '#38bdf8',
                              }}
                            >
                              {signedLeadM >= 0 ? '+' : ''}
                              {signedLeadM.toFixed(2)} m (ΔΨ {dPsiDeg >= 0 ? '+' : ''}
                              {dPsiDeg.toFixed(1)}°)
                            </span>
                          );
                        })()}
                      </td>
                    </tr>
                    {fieldStats && (
                      <tr>
                        <td>Along Err (Min / P95)</td>
                        <td>vs Offline tFix</td>
                        <td>
                          {fieldStats.redMinSignedAlongM.toFixed(1)}m /{' '}
                          {fieldStats.redP95AbsAlongM.toFixed(1)}m
                        </td>
                        <td>
                          {fieldStats.minSignedAlongM >= 0 ? '+' : ''}
                          {fieldStats.minSignedAlongM.toFixed(2)}m /{' '}
                          {fieldStats.p95AbsAlongM.toFixed(2)}m
                        </td>
                      </tr>
                    )}
                    <tr>
                      <td>Speed @ tNow</td>
                      <td>60 Hz Readout</td>
                      <td>{(currentFrame.baselinePose.speedMps * 3.6).toFixed(1)} km/h</td>
                      <td>{(currentFrame.poseZeroPose.speedMps * 3.6).toFixed(1)} km/h</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            )}

            {!dataset.isExternalLog && (
              <div className="kpi-compare-card">
                <div className="kpi-card-header">
                  <span className="kpi-card-title">{dataset.scenario.shortLabel} — Verdict</span>
                  <div className="badge-row">
                    <span className={`status-badge ${base.passed ? 'pass' : 'fail'}`}>
                      RED: {base.passed ? 'PASS' : 'FAIL'}
                    </span>
                    <span className={`status-badge ${pz.passed ? 'pass' : 'fail'}`}>
                      BLUE: {pz.passed ? 'PASS' : 'FAIL'}
                    </span>
                  </div>
                </div>

                <table className="kpi-table mono">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>Strict Gate</th>
                      <th style={{ color: '#f87171' }}>Red (Baseline)</th>
                      <th style={{ color: '#38bdf8' }}>Blue (PoseZero)</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>P95 Along / Cross</td>
                      <td>&lt;1.5m (Ens) / &lt;0.5m</td>
                      <td>{base.p95AlongM.toFixed(2)}m / {base.p95CrossM.toFixed(2)}m</td>
                      <td>{pz.p95AlongM.toFixed(2)}m / {pz.p95CrossM.toFixed(2)}m</td>
                    </tr>
                    <tr>
                      <td>Braking Over / Lag</td>
                      <td>&le;2.35m / &le;2.95m</td>
                      <td>{base.maxOvershootM.toFixed(2)}m / {base.maxLagM.toFixed(2)}m</td>
                      <td>{pz.maxOvershootM.toFixed(2)}m / {pz.maxLagM.toFixed(2)}m</td>
                    </tr>
                    {(dataset.scenario.id === 'narrow_exit_turn' ||
                      dataset.scenario.id === 'multi_rate_invariance') && (
                      <tr>
                        <td>12° Ramp Commit</td>
                        <td>&lt; 250 ms</td>
                        <td>
                          {Number.isFinite(base.turnCommitAndAlignMs)
                            ? `${base.turnCommitAndAlignMs.toFixed(0)} ms`
                            : 'Never'}
                        </td>
                        <td>{pz.turnCommitAndAlignMs.toFixed(0)} ms</td>
                      </tr>
                    )}
                    {dataset.scenario.id === 'late_exit_swerve' && (
                      <tr>
                        <td>Late Swerve Commit</td>
                        <td>&lt; 450 ms</td>
                        <td>
                          {Number.isFinite(base.lateSwerveCommitMs)
                            ? `${base.lateSwerveCommitMs.toFixed(0)} ms`
                            : 'Never'}
                        </td>
                        <td>{pz.lateSwerveCommitMs.toFixed(0)} ms</td>
                      </tr>
                    )}
                    {(dataset.scenario.id === 'parallel_service_multipath' ||
                      dataset.scenario.id === 'gradual_multipath_ramp') && (
                      <tr>
                        <td>Service Rd Snaps</td>
                        <td>=== 0</td>
                        <td>{base.serviceRoadFalseSnaps}</td>
                        <td>{pz.serviceRoadFalseSnaps}</td>
                      </tr>
                    )}
                    {dataset.scenario.id === 'false_exit_lane_change' && (
                      <tr>
                        <td>False Exit Commits</td>
                        <td>=== 0</td>
                        <td>{base.exitRampFalseCommits}</td>
                        <td>{pz.exitRampFalseCommits}</td>
                      </tr>
                    )}
                    {(dataset.scenario.id === 'gps_tunnel_outage' ||
                      dataset.scenario.id === 'tunnel_reacquisition_continuity') && (
                      <>
                        <tr>
                          <td>5s Tunnel End Err</td>
                          <td>&lt; 3.50 m</td>
                          <td>{base.tunnelEndAlongM.toFixed(2)} m</td>
                          <td>{pz.tunnelEndAlongM.toFixed(2)} m</td>
                        </tr>
                        <tr>
                          <td>Max Post-Tunnel Step</td>
                          <td>&lt; 0.55 m</td>
                          <td>{base.maxPostTunnelJumpM.toFixed(2)} m</td>
                          <td>{pz.maxPostTunnelJumpM.toFixed(3)} m</td>
                        </tr>
                      </>
                    )}
                    {dataset.scenario.id === 'short_tunnel_cross_drift' && (
                      <tr>
                        <td>Post-3s Cross Recovery</td>
                        <td>&lt; 1.00 m</td>
                        <td>{base.shortTunnelPost3sCrossM.toFixed(2)} m</td>
                        <td>{pz.shortTunnelPost3sCrossM.toFixed(2)} m</td>
                      </tr>
                    )}
                    {dataset.scenario.id === 'traffic_light_stop_turn' && (
                      <>
                        <tr>
                          <td>6s Stop Pos / Ψ Drift</td>
                          <td>&lt;0.4m / &lt;2.0°</td>
                          <td>
                            {base.stationaryPosDriftM.toFixed(2)}m / {base.stationaryHeadingDriftDeg.toFixed(2)}°
                          </td>
                          <td>
                            {pz.stationaryPosDriftM.toFixed(2)}m / {pz.stationaryHeadingDriftDeg.toFixed(2)}°
                          </td>
                        </tr>
                        <tr>
                          <td>90° Turn Align Lag</td>
                          <td>&lt; 300 ms</td>
                          <td>{base.intersectionTurnAlignMs.toFixed(0)} ms</td>
                          <td>{pz.intersectionTurnAlignMs.toFixed(0)} ms</td>
                        </tr>
                      </>
                    )}
                    {dataset.scenario.id === 'mid_drive_cradle_bump' && (
                      <>
                        <tr>
                          <td>+15° Bump Yaw Err</td>
                          <td>&lt; 6.0°</td>
                          <td>N/A</td>
                          <td>{pz.cradleBumpYawErrDeg.toFixed(2)}°</td>
                        </tr>
                        <tr>
                          <td>Post-Bump Over / Lag</td>
                          <td>&le;1.2m / &le;2.8m</td>
                          <td>
                            {base.postBumpMaxOvershootM.toFixed(2)}m / {base.postBumpMaxLagM.toFixed(2)}m
                          </td>
                          <td>
                            {pz.postBumpMaxOvershootM.toFixed(2)}m / {pz.postBumpMaxLagM.toFixed(2)}m
                          </td>
                        </tr>
                      </>
                    )}
                  </tbody>
                </table>
              </div>
            )}

            {currentFrame && (
              <div className="metrics-grid">
                <div className="metric-box">
                  <div className="metric-label">Effective Latency</div>
                  <div className="metric-val">
                    <span style={{ color: '#f87171' }}>
                      {currentFrame.baselinePose.estimatedLatencyMs.toFixed(0)}ms
                    </span>
                    {' vs '}
                    <span style={{ color: '#38bdf8' }}>
                      {currentFrame.poseZeroPose.estimatedLatencyMs.toFixed(0)}ms
                    </span>
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">3D Auto Alignment</div>
                  <div className="metric-val" style={{ color: '#4ade80' }}>
                    {(currentFrame.poseZeroPose.alignmentConfidence * 100).toFixed(0)}% (
                    {((currentFrame.poseZeroPose.estimatedMountYawRad * 180) / Math.PI).toFixed(0)}°)
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Retrodictions / Gated</div>
                  <div className="metric-val" style={{ color: '#38bdf8' }}>
                    {currentFrame.poseZeroPose.retrodictionCount} /{' '}
                    <span style={{ color: '#fbbf24' }}>
                      {currentFrame.poseZeroPose.gatedOutlierCount}
                    </span>
                  </div>
                </div>
              </div>
            )}

            <TelemetryCharts dataset={dataset} frameIndex={frameIndex} />

            <div
              className={`dropzone ${draggingFile ? 'dragging' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDraggingFile(true);
              }}
              onDragLeave={() => setDraggingFile(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDraggingFile(false);
                if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                  void handleLoadLogFiles(e.dataTransfer.files);
                }
              }}
            >
              <div>
                <strong style={{ color: '#e2e8f0' }}>
                  Field-Log Loader (Sensor Logger &amp; Google GNSS Logger)
                </strong>
                <div style={{ color: '#94a3b8', marginTop: 2 }}>
                  Drop `.json`, multi-CSV (`Location` + `Accel` + `Gyro`), `.txt`, + optional `.geojson`
                </div>
                {logError && <div style={{ color: '#f87171', marginTop: 4 }}>{logError}</div>}
              </div>

              <div className="btn-group">
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept=".csv,.json,.txt,.geojson"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      void handleLoadLogFiles(e.target.files);
                    }
                  }}
                />
                <button
                  type="button"
                  className="ctrl-btn"
                  onClick={() => fileInputRef.current?.click()}
                >
                  Upload Log(s)
                </button>
                <button
                  type="button"
                  className="ctrl-btn"
                  onClick={handleExportSampleCsv}
                  title="Export current scenario sensor stream as CSV"
                >
                  Export CSV
                </button>
              </div>
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
};

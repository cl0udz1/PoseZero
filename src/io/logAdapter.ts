import type {
  GnssFix,
  ImuBatch,
  ImuSample,
  RoadGraph,
  RoadSegment,
  Vec2,
  Vec3,
} from '../types/index.ts';
import { buildOsmRoadGraph } from './osmRoadGraph.ts';

const WGS84_A = 6378137.0;
const WGS84_E2 = 0.00669437999014;
const GRAVITY_G = 9.80665;

export interface Wgs84Origin {
  readonly latDeg: number;
  readonly lonDeg: number;
  readonly altM: number;
}

/**
 * Projects WGS84 geodetic coordinates `(latDeg, lonDeg, altM)` into local tangent-plane
 * metric ENU (`x = East`, `y = North`, `z = Up`) anchored at `origin`.
 */
export function wgs84ToEnu(
  latDeg: number,
  lonDeg: number,
  altM: number,
  origin: Wgs84Origin
): Vec3 {
  const lat0 = (origin.latDeg * Math.PI) / 180.0;
  const dLat = ((latDeg - origin.latDeg) * Math.PI) / 180.0;
  const dLon = ((lonDeg - origin.lonDeg) * Math.PI) / 180.0;

  const sinLat0 = Math.sin(lat0);
  const denom = Math.sqrt(1.0 - WGS84_E2 * sinLat0 * sinLat0);
  const rn = WGS84_A / denom;
  const rm = (WGS84_A * (1.0 - WGS84_E2)) / (denom * denom * denom);

  return {
    x: dLon * (rn + origin.altM) * Math.cos(lat0),
    y: dLat * (rm + origin.altM),
    z: altM - origin.altM,
  };
}

/**
 * Exact inverse of `wgs84ToEnu`: converts local ENU `(x = East, y = North)` meters back to WGS84 `(latDeg, lonDeg)`.
 */
export function enuToWgs84(
  xEastM: number,
  yNorthM: number,
  origin: Wgs84Origin
): { latDeg: number; lonDeg: number } {
  const lat0 = (origin.latDeg * Math.PI) / 180.0;
  const sinLat0 = Math.sin(lat0);
  const denom = Math.sqrt(1.0 - WGS84_E2 * sinLat0 * sinLat0);
  const rn = WGS84_A / denom;
  const rm = (WGS84_A * (1.0 - WGS84_E2)) / (denom * denom * denom);

  const dLonRad = xEastM / ((rn + origin.altM) * Math.cos(lat0));
  const dLatRad = yNorthM / (rm + origin.altM);
  return {
    latDeg: origin.latDeg + (dLatRad * 180.0) / Math.PI,
    lonDeg: origin.lonDeg + (dLonRad * 180.0) / Math.PI,
  };
}

export interface NamedFileInput {
  readonly name: string;
  readonly content: string;
}

export interface GnssImuLogJson {
  readonly version?: string;
  readonly description?: string;
  readonly gnssFixes: readonly GnssFix[];
  readonly imuSamples?: readonly ImuSample[];
  readonly imuBatches?: readonly ImuBatch[];
  readonly roadGraph?: RoadGraph;
}

export interface DiagnosticHardwareCalibration {
  readonly accelBiasS: Vec3;
  readonly gyroDriftS: Vec3;
  readonly accelCalAccuracy: number;
  readonly gyroCalAccuracy: number;
  readonly rawImuRateHz: number;
  readonly effectiveImuRateHz: number;
}

export interface ExternalLogParseOptions {
  /** Preferred GNSS Fix provider when multiple exist (defaults to `'FLP'` for OS Fused Location) */
  readonly gnssProvider?: string;
  /** Whether to apply a zero-phase 2x boxcar downsample when raw IMU > 150 Hz (default `true`) */
  readonly downsampleHighRateImu?: boolean;
  /** Whether to enable map-matching when an OSM/GeoJSON road network is supplied (default `true`) */
  readonly enableMapMatching?: boolean;
}

export interface ParsedExternalLog {
  readonly description: string;
  readonly durationMs: number;
  readonly roadGraph: RoadGraph;
  readonly gnssFixes: readonly GnssFix[];
  readonly imuBatches: readonly ImuBatch[];
  readonly isMapFree: boolean;
  readonly detectedFormat:
    | 'posezero_json'
    | 'posezero_csv'
    | 'sensor_logger_json'
    | 'sensor_logger_csv_bundle'
    | 'google_gnss_logger_txt';
  readonly originWgs84?: Wgs84Origin;
  readonly availableProviders?: readonly string[];
  readonly selectedProvider?: string;
  /** Strictly read-only hardware calibration metadata for diagnostics — NEVER fed into PoseZeroEngine */
  readonly diagnosticHardwareCal?: DiagnosticHardwareCalibration;
}

export function createEmptyRoadGraph(): RoadGraph {
  return {
    segments: [],
    tunnelZones: [],
  };
}

export function batchImuSamples(samples: readonly ImuSample[], batchIntervalMs = 100): ImuBatch[] {
  const sorted = [...samples].sort((a, b) => a.tMs - b.tMs);
  if (sorted.length === 0) return [];

  // Deduplicate identical timestamps
  const deduped: ImuSample[] = [sorted[0]!];
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i]!.tMs > deduped[deduped.length - 1]!.tMs + 0.1) {
      deduped.push(sorted[i]!);
    }
  }

  const batches: ImuBatch[] = [];
  const t0 = deduped[0]!.tMs;
  let currentWindowEnd = Math.ceil(t0 / batchIntervalMs) * batchIntervalMs;
  if (currentWindowEnd <= t0) currentWindowEnd += batchIntervalMs;
  let bucket: ImuSample[] = [];

  for (const s of deduped) {
    while (s.tMs > currentWindowEnd) {
      if (bucket.length > 0) {
        batches.push({ tDeliveryMs: currentWindowEnd, samples: bucket });
        bucket = [];
      }
      currentWindowEnd += batchIntervalMs;
    }
    bucket.push(s);
  }
  if (bucket.length > 0) {
    const lastT = bucket[bucket.length - 1]!.tMs;
    batches.push({ tDeliveryMs: Math.max(lastT, currentWindowEnd), samples: bucket });
  }
  return batches;
}

/**
 * Automatically detects iOS CoreMotion `g`-units (~1.0 norm) vs SI `m/s^2` (~9.81 norm)
 * and converts accelerometer readings cleanly into SI `m/s^2`.
 */
function normalizeAccelUnitsToMps2<T extends { ax: number; ay: number; az: number }>(
  records: T[]
): T[] {
  if (records.length === 0) return records;
  const sampleSlice = records.slice(0, Math.min(200, records.length));
  const norms = sampleSlice
    .map((r) => Math.hypot(r.ax, r.ay, r.az))
    .filter((n) => Number.isFinite(n) && n > 0.05)
    .sort((a, b) => a - b);
  if (norms.length === 0) return records;
  const medianNorm = norms[Math.floor(norms.length / 2)]!;
  // If median specific-force norm is in [0.55, 1.65], measurements are in `g` units!
  if (medianNorm >= 0.55 && medianNorm <= 1.65) {
    return records.map((r) => ({
      ...r,
      ax: r.ax * GRAVITY_G,
      ay: r.ay * GRAVITY_G,
      az: r.az * GRAVITY_G,
    }));
  }
  return records;
}

interface RawTimedAccel {
  tMs: number;
  ax: number;
  ay: number;
  az: number;
}

interface RawTimedGyro {
  tMs: number;
  gx: number;
  gy: number;
  gz: number;
}

/**
 * Merges separate asynchronous Accelerometer and Gyroscope streams onto a unified monotonic
 * `ImuSample[]` timeline by linearly interpolating gyroscope angular velocity onto accelerometer ticks.
 */
function fuseAsyncAccelAndGyro(
  rawAccels: RawTimedAccel[],
  rawGyros: RawTimedGyro[]
): ImuSample[] {
  const accels = normalizeAccelUnitsToMps2(
    [...rawAccels].sort((a, b) => a.tMs - b.tMs)
  );
  const gyros = [...rawGyros].sort((a, b) => a.tMs - b.tMs);
  if (accels.length === 0) return [];

  let gIdx = 0;
  const out: ImuSample[] = [];

  for (const a of accels) {
    let gx = 0, gy = 0, gz = 0;
    if (gyros.length > 0) {
      while (gIdx < gyros.length - 2 && gyros[gIdx + 1]!.tMs < a.tMs) {
        gIdx++;
      }
      const g0 = gyros[gIdx]!;
      const g1 = gyros[Math.min(gyros.length - 1, gIdx + 1)]!;
      if (a.tMs <= g0.tMs || g1.tMs <= g0.tMs) {
        gx = g0.gx;
        gy = g0.gy;
        gz = g0.gz;
      } else if (a.tMs >= g1.tMs) {
        gx = g1.gx;
        gy = g1.gy;
        gz = g1.gz;
      } else {
        const alpha = (a.tMs - g0.tMs) / (g1.tMs - g0.tMs);
        gx = g0.gx + alpha * (g1.gx - g0.gx);
        gy = g0.gy + alpha * (g1.gy - g0.gy);
        gz = g0.gz + alpha * (g1.gz - g0.gz);
      }
    }
    out.push({
      tMs: a.tMs,
      ax: a.ax,
      ay: a.ay,
      az: a.az,
      gx,
      gy,
      gz,
    });
  }
  return out;
}

/**
 * Zero-phase 2x boxcar downsampler for high-rate (> 150 Hz, e.g. 212.6 Hz) smartphone IMU streams:
 * averages adjacent sample pairs `(2k, 2k+1)` when `dt <= 15 ms`, preserving exact midpoint
 * timestamps `0.5 * (t0 + t1)` so `OosmRingBuffer` stays compact (~106 Hz) with zero phase lag.
 */
function downsampleImu2xIfHighRate(
  samples: readonly ImuSample[],
  enableDownsample = true
): { samples: ImuSample[]; rawRateHz: number; effectiveRateHz: number } {
  if (samples.length < 4) {
    return { samples: [...samples], rawRateHz: 100, effectiveRateHz: 100 };
  }
  const dts: number[] = [];
  const stepLimit = Math.min(samples.length - 1, 500);
  for (let i = 0; i < stepLimit; i++) {
    const dt = samples[i + 1]!.tMs - samples[i]!.tMs;
    if (dt > 0.2 && dt < 100) dts.push(dt);
  }
  dts.sort((a, b) => a - b);
  const medianDtMs = dts.length > 0 ? dts[dts.length >> 1]! : 10.0;
  const rawRateHz = 1000.0 / medianDtMs;

  if (!enableDownsample || medianDtMs >= 6.8) {
    return { samples: [...samples], rawRateHz, effectiveRateHz: rawRateHz };
  }

  const out: ImuSample[] = [];
  let i = 0;
  while (i < samples.length) {
    if (i + 1 < samples.length && samples[i + 1]!.tMs - samples[i]!.tMs <= 15.0) {
      const a = samples[i]!;
      const b = samples[i + 1]!;
      out.push({
        tMs: 0.5 * (a.tMs + b.tMs),
        ax: 0.5 * (a.ax + b.ax),
        ay: 0.5 * (a.ay + b.ay),
        az: 0.5 * (a.az + b.az),
        gx: 0.5 * (a.gx + b.gx),
        gy: 0.5 * (a.gy + b.gy),
        gz: 0.5 * (a.gz + b.gz),
      });
      i += 2;
    } else {
      out.push(samples[i]!);
      i += 1;
    }
  }

  return {
    samples: out,
    rawRateHz,
    effectiveRateHz: 0.5 * rawRateHz,
  };
}

interface RawGeodeticFix {
  tFixRawMs: number;
  tArrivalRawMs?: number;
  latDeg: number;
  lonDeg: number;
  altM: number;
  speedMps?: number;
  bearingDegCwNorth?: number;
  horizontalAccuracyM?: number;
  speedAccuracyMps?: number;
}

function convertGeodeticFixesToEnu(
  rawFixes: RawGeodeticFix[],
  tZeroMs: number
): { fixes: GnssFix[]; origin?: Wgs84Origin } {
  const valid = rawFixes
    .filter((f) => Number.isFinite(f.latDeg) && Number.isFinite(f.lonDeg))
    .sort((a, b) => a.tFixRawMs - b.tFixRawMs);
  if (valid.length === 0) return { fixes: [] };

  const first = valid[0]!;
  const origin: Wgs84Origin = {
    latDeg: first.latDeg,
    lonDeg: first.lonDeg,
    altM: Number.isFinite(first.altM) ? first.altM : 0,
  };

  const enuPts = valid.map((f) =>
    wgs84ToEnu(f.latDeg, f.lonDeg, Number.isFinite(f.altM) ? f.altM : origin.altM, origin)
  );

  let prevArrMs = 0;
  const fixes: GnssFix[] = [];
  for (let i = 0; i < valid.length; i++) {
    const f = valid[i]!;
    const p = enuPts[i]!;
    const tFixMs = Math.max(0, f.tFixRawMs - tZeroMs);
    const rawArr =
      f.tArrivalRawMs !== undefined && f.tArrivalRawMs >= f.tFixRawMs
        ? f.tArrivalRawMs - tZeroMs
        : tFixMs + 320; // Realistic OS delivery age default when logger only records fix epoch
    const tArrivalMs = Math.max(prevArrMs + 10, tFixMs, rawArr);
    prevArrMs = tArrivalMs;

    let vx = 0;
    let vy = 0;
    if (f.speedMps !== undefined && Number.isFinite(f.speedMps) && f.speedMps <= 0.2) {
      vx = 0;
      vy = 0;
    } else if (
      f.speedMps !== undefined &&
      Number.isFinite(f.speedMps) &&
      f.bearingDegCwNorth !== undefined &&
      Number.isFinite(f.bearingDegCwNorth) &&
      f.speedMps > 0.2
    ) {
      // Compass bearing is clockwise from North (+Y): vx = speed * sin(bearing), vy = speed * cos(bearing)
      const bRad = (f.bearingDegCwNorth * Math.PI) / 180.0;
      vx = f.speedMps * Math.sin(bRad);
      vy = f.speedMps * Math.cos(bRad);
    } else if (i > 0) {
      const dt = (valid[i]!.tFixRawMs - valid[i - 1]!.tFixRawMs) / 1000.0;
      if (dt > 0.05) {
        const dx = p.x - enuPts[i - 1]!.x;
        const dy = p.y - enuPts[i - 1]!.y;
        const dist = Math.hypot(dx, dy);
        if (f.speedMps !== undefined && Number.isFinite(f.speedMps) && dist > 0.05) {
          vx = (dx / dist) * f.speedMps;
          vy = (dy / dist) * f.speedMps;
        } else {
          vx = dx / dt;
          vy = dy / dt;
        }
      }
    } else if (valid.length > 1) {
      const dt = (valid[1]!.tFixRawMs - valid[0]!.tFixRawMs) / 1000.0;
      if (dt > 0.05) {
        vx = (enuPts[1]!.x - p.x) / dt;
        vy = (enuPts[1]!.y - p.y) / dt;
      }
    }
    if (!Number.isFinite(vx)) vx = 0;
    if (!Number.isFinite(vy)) vy = 0;

    fixes.push({
      tFixMs,
      tArrivalMs,
      fixAgeMs: tArrivalMs - tFixMs,
      x: p.x,
      y: p.y,
      z: p.z,
      horizontalAccuracyM:
        f.horizontalAccuracyM !== undefined && f.horizontalAccuracyM > 0
          ? f.horizontalAccuracyM
          : 3.0,
      vx,
      vy,
      speedAccuracyMps:
        f.speedAccuracyMps !== undefined && f.speedAccuracyMps > 0
          ? f.speedAccuracyMps
          : 0.35,
    });
  }

  return { fixes, origin };
}

/**
 * Parses either an Overpass API OSM JSON (`{ elements: [...] }`) or a GeoJSON `FeatureCollection`
 * of `LineString`s into a local ENU `RoadGraph` anchored at `origin`.
 */
export function parseGeoJsonRoadGraph(roadJsonText: string, origin: Wgs84Origin): RoadGraph {
  const parsed = JSON.parse(roadJsonText) as {
    type?: string;
    elements?: unknown[];
    features?: Array<{
      id?: string | number;
      properties?: Record<string, unknown>;
      geometry?: { type?: string; coordinates?: number[][] };
    }>;
  };
  if (Array.isArray(parsed.elements)) {
    return buildOsmRoadGraph(roadJsonText, origin).roadGraph;
  }
  if (!Array.isArray(parsed.features)) {
    return createEmptyRoadGraph();
  }

  const segments: RoadSegment[] = [];
  let idx = 0;
  for (const feat of parsed.features) {
    if (feat.geometry?.type !== 'LineString' || !Array.isArray(feat.geometry.coordinates)) {
      continue;
    }
    const poly: Vec2[] = [];
    for (const coord of feat.geometry.coordinates) {
      if (Array.isArray(coord) && coord.length >= 2) {
        const lon = Number(coord[0]);
        const lat = Number(coord[1]);
        const alt = coord.length >= 3 ? Number(coord[2]) : origin.altM;
        if (Number.isFinite(lat) && Number.isFinite(lon)) {
          const enu = wgs84ToEnu(lat, lon, alt, origin);
          poly.push({ x: enu.x, y: enu.y });
        }
      }
    }
    if (poly.length >= 2) {
      const id = String(feat.id ?? feat.properties?.['id'] ?? `osm_seg_${idx++}`);
      const name = String(feat.properties?.['name'] ?? id);
      const lanes = Number(feat.properties?.['lanes']) || 2;
      segments.push({
        id,
        name,
        kind: 'mainline',
        polyline: poly,
        laneWidthM: 3.6,
        lanes,
        speedLimitMps: 25.0,
        predecessors: [],
        successors: [],
      });
    }
  }

  // Auto-link segments whose endpoints meet within 4.0 m
  for (const a of segments) {
    const aEnd = a.polyline[a.polyline.length - 1]!;
    for (const b of segments) {
      if (a.id === b.id) continue;
      const bStart = b.polyline[0]!;
      if (Math.hypot(aEnd.x - bStart.x, aEnd.y - bStart.y) <= 4.0) {
        (a.successors as string[]).push(b.id);
        (b.predecessors as string[]).push(a.id);
      }
    }
  }

  return { segments, tunnelZones: [] };
}

function parseTimestampToRawMs(rec: Record<string, unknown>): number {
  if (typeof rec['seconds_elapsed'] === 'number' && Number.isFinite(rec['seconds_elapsed'])) {
    return rec['seconds_elapsed'] * 1000.0;
  }
  if (typeof rec['seconds_elapsed'] === 'string' && rec['seconds_elapsed'].trim() !== '') {
    const v = Number(rec['seconds_elapsed']);
    if (Number.isFinite(v)) return v * 1000.0;
  }
  const rawTime = Number(rec['time'] ?? rec['timestamp'] ?? 0);
  if (!Number.isFinite(rawTime)) return 0;
  // Detect nanoseconds (> 1e15) vs milliseconds (> 1e11) vs seconds
  if (rawTime > 1e15) return rawTime / 1e6;
  if (rawTime > 1e11) return rawTime;
  return rawTime * 1000.0;
}

function parseSensorLoggerJsonRecords(
  records: Array<Record<string, unknown>>,
  filename: string,
  geoJsonText?: string,
  options: ExternalLogParseOptions = {}
): ParsedExternalLog {
  const rawFixes: RawGeodeticFix[] = [];
  const rawAccels: RawTimedAccel[] = [];
  const rawGyros: RawTimedGyro[] = [];
  const rawUncalAccels: RawTimedAccel[] = [];
  const rawUncalGyros: RawTimedGyro[] = [];

  for (const r of records) {
    const sensor = String(r['sensor'] ?? '').toLowerCase();
    const tRawMs = parseTimestampToRawMs(r);

    if (sensor === 'location' || (r['latitude'] !== undefined && r['longitude'] !== undefined)) {
      const vals = (r['values'] as Record<string, unknown> | undefined) ?? r;
      const lat = Number(vals['latitude'] ?? r['latitude']);
      const lon = Number(vals['longitude'] ?? r['longitude']);
      const alt = Number(vals['altitude'] ?? r['altitude'] ?? 0);
      const speed = Number(vals['speed'] ?? r['speed']);
      const bearing = Number(vals['bearing'] ?? vals['course'] ?? r['bearing'] ?? r['course']);
      const hAcc = Number(vals['horizontalAccuracy'] ?? r['horizontalAccuracy'] ?? 3.0);
      const sAcc = Number(vals['speedAccuracy'] ?? r['speedAccuracy'] ?? 0.35);
      const fixEpochMs =
        vals['time'] !== undefined && Number(vals['time']) > 1e11
          ? Number(vals['time'])
          : undefined;
      const logEpochMs =
        r['time'] !== undefined && Number(r['time']) > 1e14
          ? Number(r['time']) / 1e6
          : undefined;
      const estAgeMs =
        fixEpochMs !== undefined && logEpochMs !== undefined && logEpochMs >= fixEpochMs
          ? Math.min(1500, logEpochMs - fixEpochMs)
          : undefined;

      rawFixes.push({
        tFixRawMs: estAgeMs !== undefined ? tRawMs - estAgeMs : tRawMs,
        tArrivalRawMs: tRawMs,
        latDeg: lat,
        lonDeg: lon,
        altM: alt,
        speedMps: Number.isFinite(speed) && speed >= 0 ? speed : undefined,
        bearingDegCwNorth: Number.isFinite(bearing) ? bearing : undefined,
        horizontalAccuracyM: Number.isFinite(hAcc) ? hAcc : 3.0,
        speedAccuracyMps: Number.isFinite(sAcc) ? sAcc : 0.35,
      });
    } else if (sensor === 'accelerometeruncalibrated' || sensor === 'accelerometer') {
      const vals = (r['values'] as Record<string, unknown> | undefined) ?? r;
      const item: RawTimedAccel = {
        tMs: tRawMs,
        ax: Number(vals['x'] ?? r['x'] ?? 0),
        ay: Number(vals['y'] ?? r['y'] ?? 0),
        az: Number(vals['z'] ?? r['z'] ?? 0),
      };
      if (sensor === 'accelerometeruncalibrated') rawUncalAccels.push(item);
      else rawAccels.push(item);
    } else if (sensor === 'gyroscopeuncalibrated' || sensor === 'gyroscope') {
      const vals = (r['values'] as Record<string, unknown> | undefined) ?? r;
      const item: RawTimedGyro = {
        tMs: tRawMs,
        gx: Number(vals['x'] ?? r['x'] ?? 0),
        gy: Number(vals['y'] ?? r['y'] ?? 0),
        gz: Number(vals['z'] ?? r['z'] ?? 0),
      };
      if (sensor === 'gyroscopeuncalibrated') rawUncalGyros.push(item);
      else rawGyros.push(item);
    }
  }

  const chosenAccels = rawUncalAccels.length > 0 ? rawUncalAccels : rawAccels;
  const chosenGyros = rawUncalGyros.length > 0 ? rawUncalGyros : rawGyros;

  const allStarts: number[] = [];
  if (rawFixes.length > 0) allStarts.push(Math.min(...rawFixes.map((f) => f.tFixRawMs)));
  if (chosenAccels.length > 0) allStarts.push(Math.min(...chosenAccels.map((a) => a.tMs)));
  const tZeroMs = allStarts.length > 0 ? Math.min(...allStarts) : 0;

  const shiftedAccels = chosenAccels.map((a) => ({ ...a, tMs: Math.max(0, a.tMs - tZeroMs) }));
  const shiftedGyros = chosenGyros.map((g) => ({ ...g, tMs: Math.max(0, g.tMs - tZeroMs) }));

  const { fixes, origin } = convertGeodeticFixesToEnu(rawFixes, tZeroMs);
  const imuSamples = fuseAsyncAccelAndGyro(shiftedAccels, shiftedGyros);
  const imuBatches = batchImuSamples(imuSamples, 100);

  const useMap = options.enableMapMatching !== false;
  const roadGraph =
    useMap && geoJsonText && origin
      ? parseGeoJsonRoadGraph(geoJsonText, origin)
      : createEmptyRoadGraph();

  const maxGnssT = fixes.reduce((m, f) => Math.max(m, f.tArrivalMs), 0);
  const maxImuT = imuBatches.reduce((m, b) => Math.max(m, b.tDeliveryMs), 0);

  return {
    description: `Sensor Logger Recording (${filename})`,
    durationMs: Math.max(1000, maxGnssT, maxImuT),
    roadGraph,
    gnssFixes: fixes,
    imuBatches,
    isMapFree: roadGraph.segments.length === 0,
    detectedFormat: 'sensor_logger_json',
    originWgs84: origin,
  };
}

function parseHeaderedCsvObjects(text: string): Array<Record<string, string>> {
  const lines = text.trim().split(/\r?\n/).filter((l) => l.trim() && !l.trim().startsWith('#'));
  if (lines.length < 2) return [];
  const headers = lines[0]!.split(',').map((h) => h.trim());
  const rows: Array<Record<string, string>> = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i]!.split(',').map((c) => c.trim());
    if (cols.length < 2) continue;
    const obj: Record<string, string> = {};
    for (let j = 0; j < headers.length; j++) {
      obj[headers[j]!] = cols[j] ?? '';
    }
    rows.push(obj);
  }
  return rows;
}

function parseOptionalFinite(val: string | undefined): number | undefined {
  if (val === undefined || val === '') return undefined;
  const n = Number(val);
  return Number.isFinite(n) ? n : undefined;
}

function parseOptionalBigInt(val: string | undefined): bigint | null {
  if (val === undefined || val === '') return null;
  try {
    if (val.includes('.') || val.includes('e') || val.includes('E')) {
      const n = Number(val);
      return Number.isFinite(n) ? BigInt(Math.round(n)) : null;
    }
    return BigInt(val);
  } catch {
    return null;
  }
}

function getHeaderIndex(
  headerMap: Map<string, number> | undefined,
  colName: string,
  fallbackIdx: number
): number {
  if (!headerMap) return fallbackIdx;
  const exact = headerMap.get(colName.toLowerCase());
  return exact !== undefined ? exact : fallbackIdx;
}

/**
 * Parses Google GNSS Logger Android `.txt` logs (`# Fix,...`, `# UncalAccel,...`, `# UncalGyro,...`):
 * - Dynamically maps column indices from `#` header comments.
 * - Strictly separates providers (`FLP` vs `GPS`) without ever mixing them in the same run
 *   (defaulting to `'FLP'` when present for OS Fused Location Provider).
 * - Derives exact monotonic `fixAgeMs` strictly within the `elapsedRealtimeNanos` clock domain
 *   via `(adjacentUncalAccel.elapsedRealtimeNanos - fix.elapsedRealtimeNanos) / 1e6` (clamped >= 0),
 *   never mixing `elapsedRealtimeNanos` with `UnixTimeMillis`.
 * - Preserves logged hardware `BiasX/Y/Z` and `DriftX/Y/Z` strictly in `diagnosticHardwareCal`
 *   (never passed to `PoseZeroEngine`).
 */
function parseGoogleGnssLoggerTxt(
  content: string,
  filename: string,
  geoJsonText?: string,
  options: ExternalLogParseOptions = {}
): ParsedExternalLog {
  const lines = content.split(/\r?\n/);
  const headerMaps = new Map<string, Map<string, number>>();

  interface TimedNsAccel {
    lineIdx: number;
    elNs: bigint | null;
    fallbackMs: number;
    ax: number;
    ay: number;
    az: number;
  }
  interface TimedNsGyro {
    elNs: bigint | null;
    fallbackMs: number;
    gx: number;
    gy: number;
    gz: number;
  }
  interface PendingFixRecord {
    lineIdx: number;
    provider: string;
    elNs: bigint | null;
    fallbackMs: number;
    latDeg: number;
    lonDeg: number;
    altM: number;
    speedMps?: number;
    bearingDegCwNorth?: number;
    horizontalAccuracyM: number;
    speedAccuracyMps: number;
  }

  const uncalAccels: TimedNsAccel[] = [];
  const calAccels: TimedNsAccel[] = [];
  const uncalGyros: TimedNsGyro[] = [];
  const calGyros: TimedNsGyro[] = [];
  const pendingFixes: PendingFixRecord[] = [];

  let lastAccelBiasS: Vec3 = { x: 0, y: 0, z: 0 };
  let lastGyroDriftS: Vec3 = { x: 0, y: 0, z: 0 };
  let lastAccelCalAcc = 0;
  let lastGyroCalAcc = 0;
  let hasDiagnosticCal = false;

  for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
    const line = lines[lineIdx]!.trim();
    if (!line) continue;

    if (line.startsWith('#')) {
      const body = line.replace(/^#+\s*/, '').trim();
      if (body.includes(',')) {
        const hCols = body.split(',').map((s) => s.trim());
        const recType = hCols[0] ?? '';
        if (
          recType === 'Fix' ||
          recType === 'UncalAccel' ||
          recType === 'Accel' ||
          recType === 'UncalGyro' ||
          recType === 'Gyro'
        ) {
          const map = new Map<string, number>();
          for (let c = 0; c < hCols.length; c++) {
            map.set(hCols[c]!.toLowerCase(), c);
          }
          headerMaps.set(recType, map);
        }
      }
      continue;
    }

    const cols = line.split(',').map((c) => c.trim());
    const tag = cols[0];

    if (tag === 'UncalAccel' || tag === 'Accel') {
      const h = headerMaps.get(tag);
      const iUtc = getHeaderIndex(h, 'utcTimeMillis', 1);
      const iEl = getHeaderIndex(h, 'elapsedRealtimeNanos', 2);
      const iAx = getHeaderIndex(
        h,
        tag === 'UncalAccel' ? 'UncalAccelXMps2' : 'AccelXMps2',
        3
      );
      const iAy = getHeaderIndex(
        h,
        tag === 'UncalAccel' ? 'UncalAccelYMps2' : 'AccelYMps2',
        4
      );
      const iAz = getHeaderIndex(
        h,
        tag === 'UncalAccel' ? 'UncalAccelZMps2' : 'AccelZMps2',
        5
      );

      const elNs = parseOptionalBigInt(cols[iEl]);
      const fallbackMs = parseOptionalFinite(cols[iUtc]) ?? 0;
      const ax = parseOptionalFinite(cols[iAx]);
      const ay = parseOptionalFinite(cols[iAy]);
      const az = parseOptionalFinite(cols[iAz]);
      if (ax !== undefined && ay !== undefined && az !== undefined) {
        const item: TimedNsAccel = { lineIdx, elNs, fallbackMs, ax, ay, az };
        if (tag === 'UncalAccel') {
          uncalAccels.push(item);
          const iBx = getHeaderIndex(h, 'BiasXMps2', 6);
          const iBy = getHeaderIndex(h, 'BiasYMps2', 7);
          const iBz = getHeaderIndex(h, 'BiasZMps2', 8);
          const iCal = getHeaderIndex(h, 'CalibrationAccuracy', 9);
          const bx = parseOptionalFinite(cols[iBx]);
          const by = parseOptionalFinite(cols[iBy]);
          const bz = parseOptionalFinite(cols[iBz]);
          if (bx !== undefined && by !== undefined && bz !== undefined) {
            lastAccelBiasS = { x: bx, y: by, z: bz };
            lastAccelCalAcc = parseOptionalFinite(cols[iCal]) ?? 0;
            hasDiagnosticCal = true;
          }
        } else {
          calAccels.push(item);
        }
      }
    } else if (tag === 'UncalGyro' || tag === 'Gyro') {
      const h = headerMaps.get(tag);
      const iUtc = getHeaderIndex(h, 'utcTimeMillis', 1);
      const iEl = getHeaderIndex(h, 'elapsedRealtimeNanos', 2);
      const iGx = getHeaderIndex(
        h,
        tag === 'UncalGyro' ? 'UncalGyroXRadPerSec' : 'GyroXRadPerSec',
        3
      );
      const iGy = getHeaderIndex(
        h,
        tag === 'UncalGyro' ? 'UncalGyroYRadPerSec' : 'GyroYRadPerSec',
        4
      );
      const iGz = getHeaderIndex(
        h,
        tag === 'UncalGyro' ? 'UncalGyroZRadPerSec' : 'GyroZRadPerSec',
        5
      );

      const elNs = parseOptionalBigInt(cols[iEl]);
      const fallbackMs = parseOptionalFinite(cols[iUtc]) ?? 0;
      const gx = parseOptionalFinite(cols[iGx]);
      const gy = parseOptionalFinite(cols[iGy]);
      const gz = parseOptionalFinite(cols[iGz]);
      if (gx !== undefined && gy !== undefined && gz !== undefined) {
        const item: TimedNsGyro = { elNs, fallbackMs, gx, gy, gz };
        if (tag === 'UncalGyro') {
          uncalGyros.push(item);
          const iDx = getHeaderIndex(h, 'DriftXRadPerSec', 6);
          const iDy = getHeaderIndex(h, 'DriftYRadPerSec', 7);
          const iDz = getHeaderIndex(h, 'DriftZRadPerSec', 8);
          const iCal = getHeaderIndex(h, 'CalibrationAccuracy', 9);
          const dx = parseOptionalFinite(cols[iDx]);
          const dy = parseOptionalFinite(cols[iDy]);
          const dz = parseOptionalFinite(cols[iDz]);
          if (dx !== undefined && dy !== undefined && dz !== undefined) {
            lastGyroDriftS = { x: dx, y: dy, z: dz };
            lastGyroCalAcc = parseOptionalFinite(cols[iCal]) ?? 0;
            hasDiagnosticCal = true;
          }
        } else {
          calGyros.push(item);
        }
      }
    } else if (tag === 'Fix' && cols.length >= 7) {
      const h = headerMaps.get('Fix');
      const iProv = getHeaderIndex(h, 'Provider', 1);
      const iLat = getHeaderIndex(h, 'LatitudeDegrees', 2);
      const iLon = getHeaderIndex(h, 'LongitudeDegrees', 3);
      const iAlt = getHeaderIndex(h, 'AltitudeMeters', 4);
      const iSpd = getHeaderIndex(h, 'SpeedMps', 5);
      const iAcc = getHeaderIndex(h, 'AccuracyMeters', 6);
      const iBrg = getHeaderIndex(h, 'BearingDegrees', 7);
      const iUnix = getHeaderIndex(h, 'UnixTimeMillis', 8);
      const iSpdAcc = getHeaderIndex(h, 'SpeedAccuracyMps', 9);
      const iEl = getHeaderIndex(h, 'elapsedRealtimeNanos', 11);

      const provider = (cols[iProv] || 'GPS').toUpperCase();
      const lat = parseOptionalFinite(cols[iLat]);
      const lon = parseOptionalFinite(cols[iLon]);
      if (lat === undefined || lon === undefined) continue;

      const alt = parseOptionalFinite(cols[iAlt]) ?? 0;
      const speedMps = parseOptionalFinite(cols[iSpd]);
      const horizontalAccuracyM = parseOptionalFinite(cols[iAcc]) ?? 3.0;
      const bearingDegCwNorth = parseOptionalFinite(cols[iBrg]);
      const speedAccuracyMps = parseOptionalFinite(cols[iSpdAcc]) ?? 0.4;
      const elNs = parseOptionalBigInt(cols[iEl]);
      const fallbackMs = parseOptionalFinite(cols[iUnix]) ?? 0;

      pendingFixes.push({
        lineIdx,
        provider,
        elNs,
        fallbackMs,
        latDeg: lat,
        lonDeg: lon,
        altM: alt,
        speedMps,
        bearingDegCwNorth,
        horizontalAccuracyM,
        speedAccuracyMps,
      });
    }
  }

  const chosenAccels = uncalAccels.length > 0 ? uncalAccels : calAccels;
  const chosenGyros = uncalGyros.length > 0 ? uncalGyros : calGyros;

  // Establish common BigInt monotonic origin `baseNs` strictly within `elapsedRealtimeNanos`
  let baseNs: bigint | null = null;
  const considerNs = (ns: bigint | null) => {
    if (ns !== null && ns > 0n && (baseNs === null || ns < baseNs)) {
      baseNs = ns;
    }
  };
  for (const a of chosenAccels) considerNs(a.elNs);
  for (const g of chosenGyros) considerNs(g.elNs);
  for (const f of pendingFixes) considerNs(f.elNs);

  const toRelMs = (elNs: bigint | null, fallbackMs: number): number => {
    if (elNs !== null && baseNs !== null) {
      return Number(elNs - baseNs) / 1e6;
    }
    return fallbackMs;
  };

  // Group fixes strictly by provider (NEVER mix FLP and GPS!)
  const fixesByProvider = new Map<string, RawGeodeticFix[]>();
  for (const pf of pendingFixes) {
    const tFixRawMs = toRelMs(pf.elNs, pf.fallbackMs);
    let fixAgeMs = 300.0;

    // Derive exact monotonic `fixAgeMs` strictly within `elapsedRealtimeNanos`:
    // `(adjacentUncalAccel.elapsedRealtimeNanos - fix.elapsedRealtimeNanos) / 1e6` (clamped >= 0)
    if (pf.elNs !== null && chosenAccels.length > 0) {
      let lo = 0;
      let hi = chosenAccels.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (chosenAccels[mid]!.lineIdx < pf.lineIdx) lo = mid + 1;
        else hi = mid;
      }
      const candAfter = chosenAccels[lo]!;
      const candBefore = lo > 0 ? chosenAccels[lo - 1]! : candAfter;
      const adjacent = candBefore.lineIdx < pf.lineIdx ? candBefore : candAfter;
      if (adjacent.elNs !== null) {
        fixAgeMs = Math.max(0, Number(adjacent.elNs - pf.elNs) / 1e6);
      }
    }

    const rawFix: RawGeodeticFix = {
      tFixRawMs,
      tArrivalRawMs: tFixRawMs + fixAgeMs,
      latDeg: pf.latDeg,
      lonDeg: pf.lonDeg,
      altM: pf.altM,
      speedMps: pf.speedMps,
      bearingDegCwNorth: pf.bearingDegCwNorth,
      horizontalAccuracyM: pf.horizontalAccuracyM,
      speedAccuracyMps: pf.speedAccuracyMps,
    };

    let list = fixesByProvider.get(pf.provider);
    if (!list) {
      list = [];
      fixesByProvider.set(pf.provider, list);
    }
    list.push(rawFix);
  }

  // Provider ordering: FLP first (default OS Fused Location Provider), then GPS, then any others
  const availableProviders = [...fixesByProvider.keys()].sort((a, b) => {
    if (a === 'FLP') return -1;
    if (b === 'FLP') return 1;
    if (a === 'GPS') return -1;
    if (b === 'GPS') return 1;
    return a.localeCompare(b);
  });

  const requestedProv = options.gnssProvider?.toUpperCase();
  const selectedProvider =
    requestedProv && fixesByProvider.has(requestedProv)
      ? requestedProv
      : fixesByProvider.has('FLP')
        ? 'FLP'
        : availableProviders[0] ?? 'GPS';

  const rawFixes = fixesByProvider.get(selectedProvider) ?? [];

  const timedAccels: RawTimedAccel[] = chosenAccels.map((a) => ({
    tMs: toRelMs(a.elNs, a.fallbackMs),
    ax: a.ax,
    ay: a.ay,
    az: a.az,
  }));
  const timedGyros: RawTimedGyro[] = chosenGyros.map((g) => ({
    tMs: toRelMs(g.elNs, g.fallbackMs),
    gx: g.gx,
    gy: g.gy,
    gz: g.gz,
  }));

  const starts: number[] = [];
  if (rawFixes.length > 0) starts.push(Math.min(...rawFixes.map((f) => f.tFixRawMs)));
  if (timedAccels.length > 0) starts.push(Math.min(...timedAccels.map((a) => a.tMs)));
  const tZeroMs = starts.length > 0 ? Math.min(...starts) : 0;

  const { fixes, origin } = convertGeodeticFixesToEnu(rawFixes, tZeroMs);
  const fusedImu = fuseAsyncAccelAndGyro(
    timedAccels.map((a) => ({ ...a, tMs: Math.max(0, a.tMs - tZeroMs) })),
    timedGyros.map((g) => ({ ...g, tMs: Math.max(0, g.tMs - tZeroMs) }))
  );
  const { samples: downsampledImu, rawRateHz, effectiveRateHz } = downsampleImu2xIfHighRate(
    fusedImu,
    options.downsampleHighRateImu ?? true
  );
  const imuBatches = batchImuSamples(downsampledImu, 100);
  const useMap = options.enableMapMatching !== false;
  const roadGraph =
    useMap && geoJsonText && origin
      ? parseGeoJsonRoadGraph(geoJsonText, origin)
      : createEmptyRoadGraph();

  const maxGnssT = fixes.reduce((m, f) => Math.max(m, f.tArrivalMs), 0);
  const maxImuT = imuBatches.reduce((m, b) => Math.max(m, b.tDeliveryMs), 0);

  return {
    description: `Google GNSS Logger (${filename} · ${selectedProvider})`,
    durationMs: Math.max(1000, maxGnssT, maxImuT),
    roadGraph,
    gnssFixes: fixes,
    imuBatches,
    isMapFree: roadGraph.segments.length === 0,
    detectedFormat: 'google_gnss_logger_txt',
    originWgs84: origin,
    availableProviders,
    selectedProvider,
    diagnosticHardwareCal: hasDiagnosticCal
      ? {
          accelBiasS: lastAccelBiasS,
          gyroDriftS: lastGyroDriftS,
          accelCalAccuracy: lastAccelCalAcc,
          gyroCalAccuracy: lastGyroCalAcc,
          rawImuRateHz: rawRateHz,
          effectiveImuRateHz: effectiveRateHz,
        }
      : undefined,
  };
}

/**
 * Parses a multi-file bundle dropped in the UI (e.g. Sensor Logger `Location.csv` +
 * `Accelerometer.csv`/`AccelerometerUncalibrated.csv` + `Gyroscope.csv` + optional `.geojson`).
 */
export function parseExternalLogBundle(
  files: readonly NamedFileInput[],
  options: ExternalLogParseOptions = {}
): ParsedExternalLog {
  if (files.length === 0) {
    throw new Error('No log files provided.');
  }

  const geoJsonFile = files.find(
    (f) =>
      f.name.toLowerCase().endsWith('.geojson') ||
      f.content.includes('"FeatureCollection"') ||
      (f.content.includes('"elements"') && f.content.includes('"highway"'))
  );
  const dataFiles = files.filter((f) => f !== geoJsonFile);

  if (dataFiles.length === 1) {
    return parseExternalLog(
      dataFiles[0]!.content,
      dataFiles[0]!.name,
      geoJsonFile?.content,
      options
    );
  }

  // Multi-CSV Sensor Logger bundle
  const rawFixes: RawGeodeticFix[] = [];
  const rawAccels: RawTimedAccel[] = [];
  const rawGyros: RawTimedGyro[] = [];

  for (const f of dataFiles) {
    const lname = f.name.toLowerCase();
    const rows = parseHeaderedCsvObjects(f.content);
    if (rows.length === 0) continue;

    if (lname.includes('location') || rows[0]!['latitude'] !== undefined) {
      for (const r of rows) {
        const tMs = parseTimestampToRawMs(r);
        rawFixes.push({
          tFixRawMs: tMs,
          tArrivalRawMs: tMs + 300,
          latDeg: Number(r['latitude']),
          lonDeg: Number(r['longitude']),
          altM: Number(r['altitude'] ?? 0),
          speedMps: r['speed'] !== undefined && r['speed'] !== '' ? Number(r['speed']) : undefined,
          bearingDegCwNorth:
            r['bearing'] !== undefined && r['bearing'] !== ''
              ? Number(r['bearing'])
              : r['course'] !== undefined && r['course'] !== ''
                ? Number(r['course'])
                : undefined,
          horizontalAccuracyM: Number(r['horizontalAccuracy'] ?? 3.0),
          speedAccuracyMps: Number(r['speedAccuracy'] ?? 0.35),
        });
      }
    } else if (lname.includes('accel')) {
      for (const r of rows) {
        rawAccels.push({
          tMs: parseTimestampToRawMs(r),
          ax: Number(r['x'] ?? r['ax'] ?? 0),
          ay: Number(r['y'] ?? r['ay'] ?? 0),
          az: Number(r['z'] ?? r['az'] ?? 0),
        });
      }
    } else if (lname.includes('gyro')) {
      for (const r of rows) {
        rawGyros.push({
          tMs: parseTimestampToRawMs(r),
          gx: Number(r['x'] ?? r['gx'] ?? 0),
          gy: Number(r['y'] ?? r['gy'] ?? 0),
          gz: Number(r['z'] ?? r['gz'] ?? 0),
        });
      }
    }
  }

  if (rawFixes.length === 0 && rawAccels.length === 0) {
    throw new Error('Could not find Location or Accelerometer CSV tables in uploaded bundle.');
  }

  const starts: number[] = [];
  if (rawFixes.length > 0) starts.push(Math.min(...rawFixes.map((x) => x.tFixRawMs)));
  if (rawAccels.length > 0) starts.push(Math.min(...rawAccels.map((x) => x.tMs)));
  const tZeroMs = starts.length > 0 ? Math.min(...starts) : 0;

  const { fixes, origin } = convertGeodeticFixesToEnu(rawFixes, tZeroMs);
  const imuSamples = fuseAsyncAccelAndGyro(
    rawAccels.map((a) => ({ ...a, tMs: Math.max(0, a.tMs - tZeroMs) })),
    rawGyros.map((g) => ({ ...g, tMs: Math.max(0, g.tMs - tZeroMs) }))
  );
  const imuBatches = batchImuSamples(imuSamples, 100);
  const useMap = options.enableMapMatching !== false;
  const roadGraph =
    useMap && geoJsonFile && origin
      ? parseGeoJsonRoadGraph(geoJsonFile.content, origin)
      : createEmptyRoadGraph();

  const maxGnssT = fixes.reduce((m, f) => Math.max(m, f.tArrivalMs), 0);
  const maxImuT = imuBatches.reduce((m, b) => Math.max(m, b.tDeliveryMs), 0);

  return {
    description: `Sensor Logger CSV Bundle (${dataFiles.length} files)`,
    durationMs: Math.max(1000, maxGnssT, maxImuT),
    roadGraph,
    gnssFixes: fixes,
    imuBatches,
    isMapFree: roadGraph.segments.length === 0,
    detectedFormat: 'sensor_logger_csv_bundle',
    originWgs84: origin,
  };
}

/**
 * Auto-detecting single-file parser supporting:
 * 1. Sensor Logger unified JSON (`[...]`, `{ payload: [...] }`)
 * 2. PoseZero metric JSON (`{ gnssFixes: [...] }`)
 * 3. Google GNSS Logger Android `.txt` (`Fix,gps,...`, `UncalAccel,...`, `UncalGyro,...`)
 * 4. PoseZero metric CSV (`FIX,tFixMs,tArrivalMs,x,y,...`, `IMU,tMs,...`)
 */
export function parseExternalLog(
  content: string,
  filename = 'uploaded_log',
  geoJsonText?: string,
  options: ExternalLogParseOptions = {}
): ParsedExternalLog {
  const trimmed = content.trim();
  if (!trimmed) {
    throw new Error('Log file is empty.');
  }

  // 1. JSON formats (Sensor Logger array/payload JSON vs PoseZero metric JSON)
  if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
    const parsed = JSON.parse(trimmed) as unknown;
    if (Array.isArray(parsed)) {
      return parseSensorLoggerJsonRecords(
        parsed as Array<Record<string, unknown>>,
        filename,
        geoJsonText,
        options
      );
    }
    const obj = parsed as Record<string, unknown>;
    if (Array.isArray(obj['payload'])) {
      return parseSensorLoggerJsonRecords(
        obj['payload'] as Array<Record<string, unknown>>,
        filename,
        geoJsonText,
        options
      );
    }
    const pzJson = parsed as GnssImuLogJson;
    if (!Array.isArray(pzJson.gnssFixes)) {
      throw new Error('Invalid JSON log: expected Sensor Logger array or PoseZero gnssFixes.');
    }
    const gnssFixes = [...pzJson.gnssFixes]
      .map((f) => ({
        ...f,
        fixAgeMs: f.fixAgeMs ?? f.tArrivalMs - f.tFixMs,
      }))
      .sort((a, b) => a.tArrivalMs - b.tArrivalMs);

    const imuBatches = pzJson.imuBatches
      ? [...pzJson.imuBatches].sort((a, b) => a.tDeliveryMs - b.tDeliveryMs)
      : batchImuSamples(pzJson.imuSamples ?? [], 100);

    const maxGnssT = gnssFixes.reduce((m, f) => Math.max(m, f.tArrivalMs), 0);
    const maxImuT = imuBatches.reduce((m, b) => Math.max(m, b.tDeliveryMs), 0);
    const roadGraph = pzJson.roadGraph ?? createEmptyRoadGraph();

    return {
      description: pzJson.description ?? `PoseZero JSON Log (${filename})`,
      durationMs: Math.max(1000, maxGnssT, maxImuT),
      roadGraph,
      gnssFixes,
      imuBatches,
      isMapFree: roadGraph.segments.length === 0,
      detectedFormat: 'posezero_json',
    };
  }

  // 2. Detect Google GNSS Logger Android `.txt` (has `UncalAccel,`, `UncalGyro,`, or `Fix,<Provider>,<Lat>,<Lon>`)
  if (
    /(?:^|\n)\s*(?:UncalAccel|UncalGyro|Accel|Gyro),/m.test(trimmed) ||
    /(?:^|\n)\s*Fix,[A-Za-z]+,/m.test(trimmed)
  ) {
    return parseGoogleGnssLoggerTxt(trimmed, filename, geoJsonText, options);
  }

  // 3. PoseZero metric CSV (`FIX,tFixMs,tArrivalMs,x,y,...` + `IMU,tMs,ax,ay,az,gx,gy,gz`)
  const lines = trimmed.split(/\r?\n/);
  const gnssFixes: GnssFix[] = [];
  const imuSamples: ImuSample[] = [];

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#') || line.toLowerCase().startsWith('type,')) continue;
    const cols = line.split(',').map((c) => c.trim());
    const tag = cols[0]?.toUpperCase();

    if (tag === 'FIX' && cols.length >= 10) {
      const tFixMs = Number(cols[1]);
      const tArrivalMs = Number(cols[2]);
      gnssFixes.push({
        tFixMs,
        tArrivalMs,
        fixAgeMs: tArrivalMs - tFixMs,
        x: Number(cols[3]),
        y: Number(cols[4]),
        z: Number(cols[5]),
        horizontalAccuracyM: Number(cols[6]),
        vx: Number(cols[7]),
        vy: Number(cols[8]),
        speedAccuracyMps: Number(cols[9]),
      });
    } else if (tag === 'IMU' && cols.length >= 8) {
      imuSamples.push({
        tMs: Number(cols[1]),
        ax: Number(cols[2]),
        ay: Number(cols[3]),
        az: Number(cols[4]),
        gx: Number(cols[5]),
        gy: Number(cols[6]),
        gz: Number(cols[7]),
      });
    }
  }

  if (gnssFixes.length === 0 && imuSamples.length === 0) {
    throw new Error('No valid Sensor Logger, Google GNSS Logger, or PoseZero records found.');
  }

  gnssFixes.sort((a, b) => a.tArrivalMs - b.tArrivalMs);
  const imuBatches = batchImuSamples(imuSamples, 100);
  const maxGnssT = gnssFixes.reduce((m, f) => Math.max(m, f.tArrivalMs), 0);
  const maxImuT = imuBatches.reduce((m, b) => Math.max(m, b.tDeliveryMs), 0);

  return {
    description: `External Metric CSV (${filename})`,
    durationMs: Math.max(1000, maxGnssT, maxImuT),
    roadGraph: createEmptyRoadGraph(),
    gnssFixes,
    imuBatches,
    isMapFree: true,
    detectedFormat: 'posezero_csv',
  };
}

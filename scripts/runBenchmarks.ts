import { runAllBenchmarks } from './benchmarkCore.ts';

function fmt(n: number | null, digits = 2, suffix = ''): string {
  if (n === null || !Number.isFinite(n)) return 'N/A';
  return `${n.toFixed(digits)}${suffix}`;
}

function fmtSigned(n: number | null, digits = 2, suffix = ''): string {
  if (n === null || !Number.isFinite(n)) return 'N/A';
  return `${n >= 0 ? '+' : ''}${n.toFixed(digits)}${suffix}`;
}

function main(): void {
  const report = runAllBenchmarks();
  const sep = '─'.repeat(118);

  console.log('\n' + sep);
  console.log(' 1A. HONEST COMPARATORS — SYNTHETIC BENCHMARK (Mean Across 10 Dev Seeds)');
  console.log(sep);
  console.log(
    ' ' +
      'Engine / Baseline'.padEnd(32) +
      '│ ' +
      'S1 Along/Cr'.padEnd(13) +
      '│ ' +
      'S2 Over/Lag'.padEnd(13) +
      '│ ' +
      'S3 Commit/Align'.padEnd(17) +
      '│ ' +
      'S4 Snaps'.padEnd(9) +
      '│ ' +
      'S5 Tun Along/Cr'
  );
  console.log(sep);
  for (const r of report.syntheticComparators) {
    console.log(
      ' ' +
        r.name.padEnd(32) +
        '│ ' +
        `${fmt(r.s1P95AlongM)}/${fmt(r.s1P95CrossM)}m`.padEnd(13) +
        '│ ' +
        `${fmt(r.s2OverM)}/${fmt(r.s2LagM)}m`.padEnd(13) +
        '│ ' +
        `${fmt(r.s3SignedCommitMs, 0)}/${fmt(r.s3AlignMs, 0)}ms`.padEnd(17) +
        '│ ' +
        String(r.s4FalseSnaps).padEnd(9) +
        '│ ' +
        `${fmt(r.s5TunnelAlongM)}/${fmt(r.s5TunnelCrossM)}m`
    );
  }

  console.log('\n' + sep);
  console.log(' 1B. HONEST COMPARATORS — HARAMAIN FIELD LOG (n = 1 Drive, 99.6 s, 206 OSM Edges)');
  console.log('     Note: Along-track residual is vs. non-causal tFix input interpolation (latency/tracking, NOT absolute accuracy)');
  console.log(sep);
  console.log(
    ' ' +
      'Provider / Method'.padEnd(34) +
      '│ ' +
      'P95 |Along|'.padEnd(12) +
      '│ ' +
      'Med Signed'.padEnd(11) +
      '│ ' +
      'Ramp Commit (Δt_fork)'.padEnd(23) +
      '│ ' +
      'Cruise Snaps'.padEnd(13) +
      '│ ' +
      'Curve Ψ Lag vs Ref'
  );
  console.log(sep);
  for (const list of [report.fieldComparatorsFlp, report.fieldComparatorsGps]) {
    for (const r of list) {
      const commitStr =
        r.rampCommitSec !== null
          ? `${fmt(r.rampCommitSec, 2)}s (${fmtSigned(r.signedRampCommitAfterForkSec, 2, 's')})`
          : 'N/A (map-free)';
      console.log(
        ' ' +
          `[${r.provider}] ${r.label}`.padEnd(34) +
          '│ ' +
          `${fmt(r.p95AbsAlongM)} m`.padEnd(12) +
          '│ ' +
          `${fmtSigned(r.medSignedAlongM)} m`.padEnd(11) +
          '│ ' +
          commitStr.padEnd(23) +
          '│ ' +
          (r.cruiseFalseSnaps !== null ? String(r.cruiseFalseSnaps) : 'N/A').padEnd(13) +
          '│ ' +
          `${fmtSigned(r.curveHeadingLagVsRefMedSec, 2, ' s')}`
      );
    }
    console.log(sep);
  }

  console.log('\n' + sep);
  console.log(' 1C. CORRIDOR HYSTERESIS SWEEP (NaiveBaseline across debounce thresholds; S3 theoretical d/(v*sin 12 deg))');
  console.log(sep);
  console.log(
    ' ' +
      'Debounce Config'.padEnd(17) +
      '│ ' +
      'd/(v·sin12°)'.padEnd(13) +
      '│ ' +
      'S3 Commit'.padEnd(11) +
      '│ ' +
      'S4 FalseSnaps'.padEnd(14) +
      '│ ' +
      'Haramain Commit (Δt_fork)'.padEnd(26) +
      '│ ' +
      'Delay vs PZ'.padEnd(12) +
      '│ ' +
      'Cruise Snaps'
  );
  console.log(sep);
  for (const r of report.hysteresisSweep) {
    const hStr =
      r.haramainCommitSec !== null
        ? `${fmt(r.haramainCommitSec, 2)}s (${fmtSigned(r.haramainAfterForkSec, 2, 's')})`
        : 'Never';
    console.log(
      ' ' +
        r.configLabel.padEnd(17) +
        '│ ' +
        `${fmt(r.theoryDelayS3Sec, 2)} s`.padEnd(13) +
        '│ ' +
        `${fmt(r.s3SignedCommitMs, 0)} ms`.padEnd(11) +
        '│ ' +
        String(r.s4FalseSnaps).padEnd(14) +
        '│ ' +
        hStr.padEnd(26) +
        '│ ' +
        fmtSigned(r.haramainLeadVsPoseZeroSec, 2, ' s').padEnd(12) +
        '│ ' +
        String(r.haramainCruiseFalseSnaps)
    );
  }

  console.log('\n' + sep);
  console.log(' 2. MODULE ABLATION TABLE (Cumulative Additive Progression — Synthetic S1/S2/S3/S5 + Haramain FLP & GPS)');
  console.log(sep);
  console.log(
    ' ' +
      'Ablation Configuration'.padEnd(44) +
      '│ ' +
      'S1 P95'.padEnd(8) +
      '│ ' +
      'S2 Ov/Lg'.padEnd(11) +
      '│ ' +
      'S3 Com'.padEnd(8) +
      '│ ' +
      'S5 Tun'.padEnd(8) +
      '│ ' +
      'FLP P95 (Δfork)'.padEnd(16) +
      '│ ' +
      'GPS P95 (Δfork)'
  );
  console.log(sep);
  for (const r of report.ablationTable) {
    console.log(
      ' ' +
        r.stage.padEnd(44) +
        '│ ' +
        `${fmt(r.s1P95AlongM)}m`.padEnd(8) +
        '│ ' +
        `${fmt(r.s2OverM)}/${fmt(r.s2LagM)}`.padEnd(11) +
        '│ ' +
        `${fmt(r.s3SignedCommitMs, 0)}ms`.padEnd(8) +
        '│ ' +
        `${fmt(r.s5TunnelAlongM)}m`.padEnd(8) +
        '│ ' +
        `${fmt(r.flpP95AlongM)}m (${fmtSigned(r.flpAfterForkSec, 2, 's')})`.padEnd(16) +
        '│ ' +
        `${fmt(r.gpsP95AlongM)}m (${fmtSigned(r.gpsAfterForkSec, 2, 's')})`
    );
  }

  console.log('\n' + sep);
  console.log(' 3. FILTER CONSISTENCY — NEES (Synthetic Truth) & NIS (Synthetic + Haramain FLP/GPS)');
  console.log(sep);
  console.log(
    ' ' +
      'Consistency Metric'.padEnd(32) +
      '│ ' +
      'DOF'.padEnd(4) +
      '│ ' +
      'N'.padEnd(6) +
      '│ ' +
      'Mean'.padEnd(7) +
      '│ ' +
      '95% χ² Bounds (Mean)'.padEnd(22) +
      '│ ' +
      '<=χ²_95%'.padEnd(9) +
      '│ ' +
      'Candid Diagnosis'
  );
  console.log(sep);
  for (const s of [...report.consistency.nees, ...report.consistency.nis]) {
    console.log(
      ' ' +
        s.name.padEnd(32) +
        '│ ' +
        String(s.dof).padEnd(4) +
        '│ ' +
        String(s.sampleCount).padEnd(6) +
        '│ ' +
        fmt(s.meanValue, 2).padEnd(7) +
        '│ ' +
        `[${fmt(s.ci95Lower, 2)}, ${fmt(s.ci95Upper, 2)}]`.padEnd(22) +
        '│ ' +
        `${fmt(s.inBounds95Pct, 1)}%`.padEnd(9) +
        '│ ' +
        s.assessment
    );
  }

  const rp = report.runtimeProfile;
  const totalSteps = rp.buckets[0]?.count ?? 0;
  console.log('\n' + sep);
  console.log(
    ` 4. WORST-CASE RUNTIME PROFILE — ${rp.osmEdgeCount}-Edge Real OSM Graph (5 Warmed Full Passes = ${totalSteps.toLocaleString('en-US')} step() calls)`
  );
  console.log(
    `    Hardware: ${rp.cpuModel} (${rp.logicalCores} logical cores, ${rp.platformArch}) | Node ${rp.nodeVersion} (V8 ${rp.v8Version})`
  );
  console.log(`    Cold First-Pass Max (incl. JIT + graph compile): ${fmt(rp.coldFirstPassMaxMs, 3)} ms`);
  console.log(sep);
  console.log(
    ' ' +
      'Frame Category'.padEnd(40) +
      '│ ' +
      'Count'.padEnd(8) +
      '│ ' +
      'P50 (ms)'.padEnd(11) +
      '│ ' +
      'P95 (ms)'.padEnd(11) +
      '│ ' +
      'P99 (ms)'.padEnd(11) +
      '│ ' +
      'Max (ms)'
  );
  console.log(sep);
  for (const b of rp.buckets) {
    console.log(
      ' ' +
        b.category.padEnd(40) +
        '│ ' +
        String(b.count).padEnd(8) +
        '│ ' +
        fmt(b.p50Ms, 4).padEnd(11) +
        '│ ' +
        fmt(b.p95Ms, 4).padEnd(11) +
        '│ ' +
        fmt(b.p99Ms, 4).padEnd(11) +
        '│ ' +
        fmt(b.maxMs, 4)
    );
  }
  console.log(sep + '\n');
}

main();

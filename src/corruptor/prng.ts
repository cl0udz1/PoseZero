/**
 * Seeded deterministic Mulberry32 PRNG + Box-Muller standard normal sampler.
 */
export class SeededPrng {
  private state: number;
  private spareNormal: number | null = null;

  constructor(seed: number) {
    this.state = (seed >>> 0) || 0x6d2b79f5;
  }

  /** Uniform float in [0, 1) */
  nextUniform(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Uniform float in [min, max) */
  nextRange(min: number, max: number): number {
    return min + (max - min) * this.nextUniform();
  }

  /** Standard normal N(0, 1) via Box-Muller */
  nextGaussian(): number {
    if (this.spareNormal !== null) {
      const val = this.spareNormal;
      this.spareNormal = null;
      return val;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = this.nextUniform();
    while (v <= 1e-12) v = this.nextUniform();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const z0 = mag * Math.cos(2.0 * Math.PI * v);
    this.spareNormal = mag * Math.sin(2.0 * Math.PI * v);
    return z0;
  }
}
